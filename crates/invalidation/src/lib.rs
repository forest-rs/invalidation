// Copyright 2026 the Invalidation Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Invalidation: generic primitives for dependency-aware invalidation.
//!
//! This crate helps incremental systems track what changed, propagate that
//! invalidation through dependency edges, and drain the affected work in a
//! clear order.
//!
//! Most applications should start with [`InvalidationTracker`]. It is the
//! coordinator that owns dependency edges, invalidation state, channel
//! cascades, cross-channel edges, and drain entry points.
//!
//! The lower-level pieces are available when an embedder already owns part of
//! that coordination:
//!
//! - **Tracker** ([`InvalidationTracker`]): The common high-level API for
//!   graph mutation, marking, propagation, cascades, cross-channel edges, and
//!   draining.
//! - **Channels** ([`Channel`], [`ChannelSet`]): Named domains for invalidation
//!   tracking (for example, layout, paint, accessibility).
//! - **Dependency graphs** ([`InvalidationGraph`]): DAG of "A depends on B" edges,
//!   with cycle detection and bidirectional traversal.
//! - **Invalidation sets** ([`InvalidationSet`]): Accumulated invalidated keys
//!   per channel with
//!   operation generation tracking for stale-observation detection.
//! - **Propagation policies** ([`PropagationPolicy`], [`EagerPolicy`], [`LazyPolicy`]):
//!   Pluggable strategies for how invalidation spreads through the graph.
//! - **Topological drain** ([`DrainSorted`]): Kahn's algorithm to yield invalidated
//!   keys in dependency order.
//! - **Channel cascades** ([`ChannelCascade`]): DAG of "invalidation on channel A
//!   also marks channel B" rules, with precomputed transitive closure.
//! - **Cross-channel edges** ([`CrossChannelEdges`]): Sparse `(key, channel) →
//!   (key, channel)` edges for cross-key cross-channel dependencies.
//! - **Scratch buffers** ([`TraversalScratch`]): Reusable traversal state for
//!   tight loops to avoid repeated allocations.
//!
//! This crate owns invalidation primitives. It explicitly does not own
//! recomputation, caching, or scheduling policy.
//!
//! ## Quick Start
//!
//! ```rust
//! use invalidation::{Channel, InvalidationTracker, EagerPolicy};
//!
//! const LAYOUT: Channel = Channel::new(0);
//! const PAINT: Channel = Channel::new(1);
//!
//! let mut tracker = InvalidationTracker::<u32>::new();
//! // `u32` is fine for compact 0-based IDs. Sparse/external IDs should be
//! // interned first so dense storage grows with node count, not key magnitude.
//!
//! // Build dependency graph: 3 depends on 2, 2 depends on 1
//! tracker.add_dependency(2, 1, LAYOUT).unwrap();
//! tracker.add_dependency(3, 2, LAYOUT).unwrap();
//!
//! // Mark with eager propagation (marks 1, 2, 3)
//! tracker.mark_with(1, LAYOUT, &EagerPolicy);
//!
//! // Or mark manually without propagation
//! tracker.mark(1, PAINT);
//!
//! // Drain in topological order: 1, 2, 3
//! for key in tracker.drain(LAYOUT).run() {
//!     let _ = key;
//! }
//! ```
//!
//! ## Choosing An API
//!
//! - Use [`InvalidationTracker`] when one coordinator should own dependency
//!   edges, invalidation state, channel cascades, and cross-channel edges.
//! - Use [`InvalidationGraph`] plus [`InvalidationSet`] separately if your
//!   embedder already owns propagation or scheduling policy and just wants the
//!   primitives.
//! - Configure a [`DrainBuilder`] with [`InvalidationTracker::drain`] or,
//!   for a standalone graph and set, [`DrainBuilder::new`].
//! - Use [`intern::Interner`] when your natural keys are not already compact
//!   `Copy` identifiers.
//!
//! ## Marking Work
//!
//! - Use [`InvalidationTracker::mark_with`] for normal update workflows. It
//!   applies the chosen [`PropagationPolicy`], channel cascades, and
//!   cross-channel edges until the invalidation closure is complete, and
//!   returns a [`MarkReport`] saying how many keys became invalidated, and in
//!   which channels. [`InvalidationTracker::mark_with_trace`] does the same
//!   while recording why each `(key, channel)` became invalidated; see
//!   [`trace`].
//! - Use [`InvalidationTracker::mark_many_with`] when several keys changed
//!   at once: it marks them as one closure, so work they share is done once.
//! - Use [`InvalidationTracker::mark`] only when you intentionally want a
//!   direct mark without same-channel graph traversal or cross-channel edge
//!   traversal. It still applies same-key channel cascades.
//!
//! ## Reserving Graph Storage
//!
//! When importing a graph with a known dense key span, reserve its tables in
//! each channel before adding edges:
//!
//! ```
//! use invalidation::{Channel, InvalidationTracker};
//!
//! const LAYOUT: Channel = Channel::new(0);
//! let mut tracker = InvalidationTracker::<u32>::new();
//! tracker.reserve_keys(LAYOUT, 1_000); // Indices 0 through 999.
//! tracker.add_dependency(999, 998, LAYOUT).unwrap();
//! ```
//!
//! [`InvalidationTracker::reserve_keys`] reserves the channel's outer graph
//! tables and shared channel caches. It adds no keys or edges; individual edge
//! lists still allocate as dependencies are added. The span is the largest
//! expected [`DenseKey::index`] plus one, not the number of distinct keys.
//!
//! For owned keys, [`intern::Interner::with_capacity`] and
//! [`intern::Interner::reserve`] preallocate the key table and id index.
//! For pending work, [`InvalidationTracker::reserve_invalidated`] and
//! [`InvalidationSet::reserve`] reserve additional entries in one channel
//! without marking keys or advancing the invalidation generation.
//!
//! ## Using Components Separately
//!
//! While [`InvalidationTracker`] coordinates the common workflow, you can also
//! use the lower-level types directly for more control:
//!
//! ```rust
//! use invalidation::{
//!     Channel, CycleHandling, DrainBuilder, EagerPolicy, InvalidationGraph, InvalidationSet,
//!     PropagationPolicy,
//! };
//!
//! const LAYOUT: Channel = Channel::new(0);
//!
//! // Build the dependency graph
//! let mut graph = InvalidationGraph::<u32>::new();
//! // Dense storage expects compact key spaces; sparse/owned keys should be
//! // interned first.
//! graph.add_dependency(2, 1, LAYOUT, CycleHandling::Error).unwrap();
//! graph.add_dependency(3, 2, LAYOUT, CycleHandling::Error).unwrap();
//!
//! // Maintain invalidation state separately
//! let mut invalidated = InvalidationSet::new();
//! let eager = EagerPolicy;
//!
//! // Propagate invalidation marks
//! eager.propagate(1, LAYOUT, &graph, &mut invalidated);
//!
//! assert!(invalidated.is_invalidated(1, LAYOUT));
//! assert!(invalidated.is_invalidated(2, LAYOUT));
//! assert!(invalidated.is_invalidated(3, LAYOUT));
//!
//! let work: Vec<_> = DrainBuilder::new(&mut invalidated, &graph, LAYOUT)
//!     .within_dependencies_of(2)
//!     .run()
//!     .collect();
//! assert_eq!(work, [1, 2]);
//! assert!(invalidated.is_invalidated(3, LAYOUT));
//! ```
//!
//! ## Propagation Policies
//!
//! The crate provides two built-in policies:
//!
//! - [`EagerPolicy`]: Immediately marks all transitive dependents when a key
//!   is marked invalidated. Use this when you need to know the full invalidation set
//!   immediately after marking. Drain with `tracker.drain(channel).run()`.
//! - [`LazyPolicy`]: Defer same-channel dependency expansion until
//!   `tracker.drain(channel).affected().run()`. The tracker's affected drain follows the
//!   cascades and cross-channel edges of the keys it drains, marking their
//!   targets as roots, so drain a channel before the channels it feeds.
//!
//! You can implement [`PropagationPolicy`] for custom strategies.
//!
//! ## Choosing a Drain
//!
//! - [`DrainBuilder`] yields marked keys in dependency order by default.
//!   Use [`affected`](DrainBuilder::affected) to include dependents. Combine
//!   scope, deterministic ordering, scratch reuse and tracing before `run()`.
//!   The iterator restores unyielded keys on drop.
//! - [`drain_sorted`] and [`drain_affected_sorted`] remain available as
//!   shortcuts for the two common modes.
//! - [`InvalidationTracker::drain_into`] / [`InvalidationSet::drain_into`]:
//!   Take all current marks immediately into a reusable [`InvalidationBatch`]
//!   and check membership in your own traversal order. Skipped keys are not
//!   restored. This does not expand lazy roots.
//!
//! ## Cycle Detection
//!
//! [`InvalidationGraph::add_dependency`] supports configurable cycle handling via
//! [`CycleHandling`]:
//!
//! - `DebugAssert` (default): Panic in debug builds, ignore in release.
//! - `Error`: Return `Err(CycleError)` if a cycle would be created.
//! - `Ignore`: Silently ignore the dependency.
//! - `Allow`: Skip reachability checks. The graph still ignores self-dependencies.
//!
//! An [`InvalidationTracker`] also checks for cycles across channels in
//! [`add_dependency`](InvalidationTracker::add_dependency),
//! [`add_cross_dependency`](InvalidationTracker::add_cross_dependency) (which
//! returns [`CrossCycleError`]), and
//! [`add_cascade`](InvalidationTracker::add_cascade). Cascades alone must
//! always be acyclic. A cycle through a cross-channel edge would make
//! each affected drain mark work for the next one. A cheap channel-level check
//! rules most of them out, so cross-channel edges that only lead downstream
//! cost almost nothing to check. [`ChannelCascade`] and [`CrossChannelEdges`]
//! used on their own cannot see the rest of the graph, so they do not check.
//!
//! ## `no_std` Support
//!
//! This crate is `no_std` and uses `alloc`. It does not depend on `std`.
//!
//! ## Common Mistakes
//!
//! - `add_dependency(a, b, ...)` means `a` depends on `b`.
//! - [`InvalidationTracker::mark`] does not follow graph dependents or
//!   cross-channel edges; [`InvalidationTracker::mark_with`] is the usual
//!   full-closure marking API.
//! - With [`LazyPolicy`], call [`DrainBuilder::affected`] to include dependents.
//! - Graph edges require compact, unique, stable [`DenseKey`] indices. Arena
//!   generations must not alias while both remain in related state; intern the
//!   complete key when needed. Drains also support sparse isolated keys.
//! - If cycles are allowed, topological drains can stall. The stuck keys stay
//!   invalidated; [`DrainSorted::remaining_keys`] names them. A cycle through
//!   cross-channel edges does not stall a drain, but each affected drain then
//!   marks work for the next.

#![no_std]

extern crate alloc;

mod adaptive;
mod cascade;
mod channel;
mod cross_channel;
mod cycles;
mod drain;
mod drain_builder;
mod graph;
pub mod intern;
mod policy;
mod scratch;
mod set;
pub mod trace;
mod tracker;

pub use cascade::{CascadeCycleError, ChannelCascade};
pub use channel::{Channel, ChannelNames, ChannelSet, ChannelSetIter};
pub use cross_channel::CrossChannelEdges;
pub use cycles::CrossCycleError;
pub use drain::{
    DenseKey, DrainCompletion, DrainSorted, DrainSortedDeterministic, drain_affected_sorted,
    drain_affected_sorted_deterministic, drain_affected_sorted_with_trace, drain_sorted,
    drain_sorted_deterministic,
};
pub use drain_builder::{AnyOrder, DeterministicOrder, DrainBuilder};
pub use graph::{AddDependency, CycleError, CycleHandling, DependencyChanges, InvalidationGraph};
pub use intern::InternId;
pub use policy::{EagerPolicy, LazyPolicy, PropagationPolicy};
pub use scratch::TraversalScratch;
pub use set::{InvalidationBatch, InvalidationSet};
pub use trace::{InvalidationCause, InvalidationTrace, OneParentRecorder};
pub use tracker::{DrainedChannels, InvalidationTracker, MarkReport};
