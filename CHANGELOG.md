<!-- Instructions

This changelog follows the patterns described here: <https://keepachangelog.com/en/>.

Subheadings to categorize changes are `added, changed, deprecated, removed, fixed, security`.

-->

# Changelog

The latest Invalidation release is [0.3.2](#032-2026-12-30), dated 2026-12-30.
You can find its changes [documented below](#032-2026-12-30).

## [Unreleased]

## [0.3.2][] (2026-12-30)

This release has an [MSRV][] of 1.88. Existing 0.3.1 callers need no changes.

### Added

- `InvalidationTracker::drain_into` and `InvalidationSet::drain_into` transfer
  one channel's current marks into a reusable `InvalidationBatch`. Check
  membership in your own traversal order while recording new marks for the
  next pass. The transfer is immediate and skips dependency expansion,
  sorting, and restoration on drop. Pair `InvalidationBatch::with_capacity`
  with `reserve_invalidated` to preallocate both buffers. ([#22][] by [@waywardmonkeys][])
- `DrainBuilder::new(&mut invalidated, &graph, channel)` lets standalone
  graph and set users combine expansion, scope, ordering, scratch reuse
  and tracing. Existing drain helpers remain available. Use
  `tracker.drain(channel)` for tracker-managed cross-channel rules. ([#23][] by [@waywardmonkeys][])

### Changed

- The minimum `hashbrown` version is now 0.17.2, which fixes an overflow
  in hash table probing. ([#21][] by [@waywardmonkeys][])
- Clarified how affected drains report first discoveries, how
  `MarkReport::steps` counts multiple roots, and how the graph handles
  self-dependencies under `CycleHandling::Allow`. ([#23][] by [@waywardmonkeys][])

### Fixed

- `InvalidationTracker::add_cascade` now rejects a cross-channel cycle only
  when it uses the proposed cascade. A cycle previously permitted with
  `CycleHandling::Allow` could cause an unrelated cascade to be rejected. ([#23][] by [@waywardmonkeys][])

## [0.3.1][] (2026-11-01)

This release has an [MSRV][] of 1.88. Existing 0.3.0 callers need no changes.

### Added

- Added `InvalidationGraph::reserve_keys` and
  `InvalidationTracker::reserve_keys` to reserve dense graph tables for a
  known key span in one channel without adding keys or edges. ([#20][] by [@waywardmonkeys][])
- Added `Interner::with_capacity` and `Interner::reserve` to preallocate
  owned-key and id tables without changing existing interned IDs. ([#20][] by [@waywardmonkeys][])
- Added `InvalidationSet::reserve` and
  `InvalidationTracker::reserve_invalidated` to reserve pending-work capacity
  per channel without marking keys or advancing the invalidation generation. ([#20][] by [@waywardmonkeys][])

### Fixed

- The interner indexes owned keys directly by ID instead of allocating a
  candidate vector for each distinct hash. IDs, collision handling, and
  key ownership remain unchanged. ([#20][] by [@waywardmonkeys][])
- Cycle checks skip graph traversal when no existing dependency can reach
  the proposed dependent. Building rising-key chains with cycle checks no
  longer searches the growing chain for every new key. Checks for cycles
  through other channels remain in place. ([#20][] by [@waywardmonkeys][])
- Re-adding an existing dependency returns `AddDependency::AlreadyPresent`
  even when it belongs to a cycle previously permitted with
  `CycleHandling::Allow`. Stricter policies used to reject the duplicate or
  panic in debug builds, despite it adding no edge. ([#20][] by [@waywardmonkeys][])
- The dependency graph's adjacency and channel tables use amortized growth.
  Exact reservation for each new highest key could repeatedly reallocate and
  copy the tables, making construction quadratic for keys arriving in
  increasing order. ([#20][] by [@waywardmonkeys][])

## [0.3.0][] (2026-10-14)

This release has an [MSRV][] of 1.88.

### Added

- Added `DrainBuilder::retain_out_of_scope`. A targeted affected drain
  (`within_keys` or `within_dependencies_of`) expands dependents only inside
  its scope, so under `LazyPolicy` a key outside the scope that depends on a
  drained key lost its pending work. With this option the drain marks each such
  direct dependent invalidated and reports the `(dependent, drained key)` edges
  so callers can attach causes. The default behavior is unchanged.
- Added `remaining_keys` to `DrainSorted` and `DrainSortedDeterministic`,
  naming the keys a drain has not yielded, such as those behind a cycle after a
  stall.
- Added `InvalidationTracker::mark_with_trace`, which records why each
  `(key, channel)` in the closure became invalidated: the root, a dependency, a
  channel cascade, or a cross-channel edge.
- Added `InvalidationTracker::mark_many_with`, which marks a batch of roots as
  one closure, so dependents and edges that several roots reach are walked
  once. Marking 1024 roots of a 4096-key DAG and draining takes 0.54 ms this
  way, against 160 ms with a `mark_with` call per root.
- Added `PropagationPolicy::marks_only_root` (`true` for `LazyPolicy`) and
  `CrossChannelEdges::source_channels` / `has_sources_in`.
- `InvalidationTracker` detects cycles that run through channel cascades and
  cross-channel edges, with its cycle handling, in `add_dependency`,
  `replace_dependencies`, `add_cross_dependency`, `replace_cross_dependents`,
  and `add_cascade`. Such a cycle made every affected drain mark work for the
  next, so a drain-until-clean loop never ended. A channel-level check rules
  most cycles out cheaply; cross-channel edges that only lead downstream
  cost almost nothing to check. Added `add_cross_dependency_with`,
  `CrossCycleError`, and `CrossChannelEdges::channel_pairs`.
- Added summary queries: `InvalidationSet::channels` (channels with pending
  work), `InvalidationGraph::edges`, `edge_count`, and `channels`, and
  `CrossChannelEdges::edges` and `len`.
- Channels combine into sets with `|`: `LAYOUT | PAINT`, `set | PAINT`, and
  `set |= PAINT`.
- Added `ChannelNames`, a `const`-buildable table of channel names, and
  `InvalidationTracker::set_channel_names` so the tracker's `Debug` output
  names channels.
- Added `InvalidationGraph::dependency_path`, a shortest chain of dependencies
  between two keys, answering "why does this key depend on that one?".

### Fixed

- With `LazyPolicy`, work that crossed channels was lost: a tracker's affected
  drain expanded dependents in its own channel only, so with layout cascading
  to paint, a relaid-out dependent was never repainted, and a cross-channel
  edge from it was never followed. A tracker's affected drain now follows the
  cascades and cross-channel edges of every key it takes, and of the keys
  `retain_out_of_scope` keeps, marking their targets in their channels as
  roots.
- The sorted drains' `size_hint` claimed every remaining key as a lower bound,
  but keys on or behind a cycle are never yielded; with a two-key cycle a drain
  promised at least two items and yielded none. The lower bound is now the
  number of keys ready to yield.

### Changed

- Breaking: a drain no longer loses the keys it does not yield. Keys still
  leave the invalidated set when a drain is created, but when the drain is
  dropped every key it has not yielded is marked invalidated again, so a drain
  stopped early or stalled on a cycle leaves that work pending. The drain
  iterators therefore borrow the `InvalidationSet` (and the free drain
  functions take it for as long as the drain lives). Peeks are unaffected.
- Breaking: `InvalidationTracker::drain_channels_sorted` returns
  `DrainedChannels`, which lists the channels whose drain stalled alongside the
  drained keys.
- Breaking: `CycleError` and `CascadeCycleError` carry the existing chain the
  rejected edge would close (`path`, as `(key, channel)` pairs for
  `CycleError`, since a tracker's cycle can cross channels), and their
  messages print the whole cycle.
  Both are `#[non_exhaustive]`. With the default `CycleHandling::DebugAssert`,
  the debug-build panic now names the keys, channel, and cycle instead of only
  saying that one exists.
- Breaking: `InvalidationTracker::add_cross_dependency` returns
  `Result<AddDependency, CrossCycleError>`, and `replace_cross_dependents`
  returns `Result<DependencyChanges<(K, Channel)>, CrossCycleError>`, since
  either can now be refused for closing a cycle.
- Breaking: `add_dependency` (on the graph and the tracker) returns
  `AddDependency`, which tells a new edge from one that already existed and
  from one dropped because it would have created a cycle; all three used to be
  `true` or `false`. `replace_dependencies` returns `DependencyChanges`, listing
  the dependencies it added, removed, and dropped as cycles.
- `InvalidationTracker::mark_with` returns a `MarkReport` with the number of
  `(key, channel)` pairs it newly invalidated and the channels they are in, so
  a caller can tell a no-op from a change without comparing the set before and
  after. It also counts the closure's work: the steps it propagated from, and
  the dependents it walked.
- Breaking: traces now explain invalidation across channels.
  `InvalidationCause` has `Root`, `Dependency`, `Cascade`, and `CrossChannel`
  variants (`Because` became `Dependency`) and is `#[non_exhaustive]`;
  `InvalidationTrace` has a single `record` method taking the cause; and
  `OneParentRecorder::explain_path` returns `(key, channel)` pairs.
  `EagerPolicy::propagate_with_trace` moved to the `PropagationPolicy` trait,
  whose default reports only the root.
- `mark_with` no longer does quadratic work when it follows cascades or
  cross-channel edges. It walked every reached key's dependents again, and
  re-ran `EagerPolicy` on keys an earlier step had already covered; marking the
  head of a 4096-key DAG with a layout-to-paint cascade took 124 ms and now
  takes under 1 ms. `PropagationPolicy` gains `marks_all_dependents` (default
  `false`, `true` for `EagerPolicy`); when it is true the tracker marks the
  dependents itself, in one walk shared by every step of the closure, so
  cross-channel edges that reconverge on a shared tail no longer re-walk it
  once per edge. The closure now takes its steps first-in, first-out, so the
  first cause a trace records for a pair may differ from before. With a
  custom policy that marks some dependents, the closure follows the edges of
  keys that are invalidated when its walk first reaches them; a key such a
  policy invalidates only in a later step no longer has its edges followed.
- `DrainBuilder::scratch` after `DrainBuilder::trace` replaces the scratch and
  keeps the trace, instead of failing a debug assertion and dropping the trace
  in release builds.
- Drains keep in-degrees in a table indexed by key while the drained keys are
  compact, and hash only keys too sparse for that. Draining 4096 keys with
  `drain_sorted` takes 66 µs instead of 173 µs and peaks at 49 KB of heap
  instead of 172 KB; a few keys with huge indices cost a hash entry each, not
  a table reaching up to them. A deterministic drain of such keys used to
  panic.
- `mark_with` tracks the pairs its closure visits in a table indexed by key
  while the keys are compact, rather than hash sets, and walks an
  `EagerPolicy` mark itself even without cascades or cross-channel edges.
  Marking a 4096-key DAG eagerly takes 108 µs instead of 138 µs, and 256 µs
  instead of 368 µs with a cascade, with less heap.
- Traversals (`transitive_dependents`, `TraversalScratch`, affected-drain
  expansion, targeted drains, and the cycle check in `add_dependency`) track
  visited keys in a bitset while the keys are compact, rather than a hash set.
  `transitive_dependents` over 4096 keys takes 48 µs instead of 129 µs and
  1 KB of heap instead of 62 KB; a lazy mark and affected drain takes 107 µs
  instead of 312 µs; building a 1024-key DAG with cycle checks takes half
  the time.
- `mark_with` with `LazyPolicy` no longer walks the marked key's dependents
  when cascades or cross-channel edges are configured; affected drains follow
  those dependents' edges when they take them. Lazily marking every key of a
  4096-key chain with a cascade took 88 ms and now takes under 0.5 ms. Marks
  and drains in a channel with no cascades or cross-channel edges out of it
  no longer pay for edges elsewhere.
- A drain scoped with `within_keys` checks the scope in a set built from the
  slice instead of scanning the slice for every key: an affected drain scoped
  to 16384 keys takes 0.25 ms instead of 17 ms.
- `Debug` for `InvalidationTracker`, `InvalidationGraph`, `InvalidationSet`,
  `ChannelCascade`, and `CrossChannelEdges` shows only channels in use, with
  edges as `from -> to`, instead of dumping 64 slots per direction.

## [0.2.0][] (2026-04-25)

This release has an [MSRV][] of 1.88.

### Added

- Added bulk cross-channel edge mutation APIs:
  `CrossChannelEdges::replace_dependents`,
  `CrossChannelEdges::clear_dependents`,
  `CrossChannelEdges::clear_dependencies`, and the corresponding
  `InvalidationTracker` wrappers.
- Added `ChannelCascade::from_edges` and
  `InvalidationTracker::with_cascades` for static cascade setup.
- Added runnable examples for cascade/cross-channel workflows and retained
  node-scoped multi-phase invalidation.

### Changed

- Updated docs to position `InvalidationTracker` as the common entry point and
  clarify tracker orchestration, invalidation generation semantics, channel
  edge usage, and `mark` versus `mark_with`.
- Updated `hashbrown` to 0.17.

### Removed

- Removed `InvalidationTracker::graph_mut`. Use
  `InvalidationTracker::from_graph` or
  `InvalidationTracker::from_graph_with_cycle_handling` to seed a tracker from
  an existing graph while keeping later graph mutations behind the tracker API.
- Removed `InvalidationTracker::invalidated_mut`. Use the tracker's `mark`,
  `mark_with`, `clear`, `clear_all`, and drain methods for coordinated
  invalidation state changes, or use a standalone `InvalidationSet` with the
  free drain helpers when bypassing tracker orchestration is intentional.
- Removed `InvalidationTracker::set_cycle_handling`. Use
  `InvalidationTracker::with_cycle_handling` or
  `InvalidationTracker::from_graph_with_cycle_handling` to choose the tracker's
  default, and use `add_dependency_with` or `replace_dependencies_with` when an
  operation needs a different cycle policy.

## [0.1.1][] (2026-04-05)

This release has an [MSRV][] of 1.88.

### Added

- Added standalone `ChannelCascade` and `CrossChannelEdges` primitives for
  modeling channel-to-channel and cross-key cross-channel invalidation. Added
  cross-channel invalidation support to `InvalidationTracker`, including
  multi-channel draining and cross-channel reachability queries. ([#2][] by [@waywardmonkeys][])

### Changed

- `InvalidationTracker::mark` and `InvalidationTracker::mark_with` now apply
  configured channel cascades, and `mark_with` follows configured
  cross-channel edges for the built-in eager and lazy policies. ([#2][] by [@waywardmonkeys][])

## [0.1.0][] (2026-03-11)

This release has an [MSRV][] of 1.92.

This is the initial release.

[#2]: https://github.com/forest-rs/invalidation/pull/2
[#20]: https://github.com/forest-rs/invalidation/pull/20
[#21]: https://github.com/forest-rs/invalidation/pull/21
[#22]: https://github.com/forest-rs/invalidation/pull/22
[#23]: https://github.com/forest-rs/invalidation/pull/23

[@waywardmonkeys]: https://github.com/waywardmonkeys

[Unreleased]: https://github.com/forest-rs/invalidation/compare/v0.3.2...HEAD
[0.3.2]: https://github.com/forest-rs/invalidation/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/forest-rs/invalidation/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/forest-rs/invalidation/releases/tag/v0.3.0
[0.2.0]: https://github.com/forest-rs/invalidation/releases/tag/v0.2.0
[0.1.1]: https://github.com/forest-rs/invalidation/releases/tag/v0.1.1
[0.1.0]: https://github.com/forest-rs/invalidation/releases/tag/v0.1.0

[MSRV]: README.md#minimum-supported-rust-version-msrv
