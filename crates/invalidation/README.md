# invalidation

`invalidation` provides dependency-aware invalidation primitives for
incremental systems.

It is a small `#![no_std]` crate for situations where upstream changes must
flow through a dependency graph and downstream work should be processed in a
clear, explicit order.

The crate is centered on a small set of building blocks:

- `Channel` and `ChannelSet` for named invalidation domains
- `InvalidationGraph` for dependency edges and cycle handling
- `InvalidationSet` for accumulated invalidated keys
- `EagerPolicy` and `LazyPolicy` for propagation strategy
- `InvalidationTracker` for coordinated graph, set, cascade, and cross-channel workflows
- `DrainBuilder` for dependency order, deterministic tie-breaking and scope
- `InvalidationBatch` for membership checks during a traversal you control

It intentionally does not own recomputation, caching, or scheduling. Those
remain in your application.

## Quick Start

```rust
use invalidation::{Channel, InvalidationTracker, EagerPolicy};

const LAYOUT: Channel = Channel::new(0);

let mut tracker = InvalidationTracker::<u32>::new();
tracker.add_dependency(2, 1, LAYOUT).unwrap();
tracker.add_dependency(3, 2, LAYOUT).unwrap();

tracker.mark_with(1, LAYOUT, &EagerPolicy);

let ordered: Vec<_> = tracker.drain(LAYOUT).run().collect();
assert_eq!(ordered, vec![1, 2, 3]);
```

## Concepts

- key: a node identifier in your system
- channel: an invalidation domain such as layout or paint
- dependency: `A depends on B` means `B` must be processed before `A`
- invalidated root: a key you explicitly mark invalidated
- affected key: an invalidated root or one of its transitive dependents
- sorted drain: yield work in dependency order and restore unyielded keys
  when the iterator is dropped
- batch: take all current marks from one channel for membership checks in
  your own traversal order

## Choosing The Main API

- Use `InvalidationTracker` when one coordinator should own dependency edges,
  invalidation state, channel cascades, and cross-channel edges.
- Use `InvalidationGraph` plus `InvalidationSet` separately if your embedder
  already owns propagation or scheduling policy and only wants the primitives.
- Configure a `DrainBuilder` with `tracker.drain(channel)` or, for a standalone
  graph and set, `DrainBuilder::new(&mut invalidated, &graph, channel)`.
  Combine expansion, scope, ordering, scratch reuse and tracing before
  calling `.run()`. Only the tracker supplies cross-channel rules.
- Use `intern::Interner` when your natural keys are strings or other non-`Copy`
  values.

## Reserving Graph Storage

For a known dense key span, call `tracker.reserve_keys(channel, key_span)`
before adding edges. The span is the highest expected dense index plus one,
not the number of distinct keys. This reserves the selected channel's outer
graph tables and shared channel caches; individual edge lists still allocate
as dependencies are added. Standalone graphs expose the same method.

Use `Interner::with_capacity(key_count)` for a known number of owned keys,
or `interner.reserve(additional)` before adding another batch. Interned IDs
remain stable across reservation.
Both the owned-key table and ID index are preallocated; interning the
requested number of distinct keys does not grow either table.

For a known batch of pending work, use
`tracker.reserve_invalidated(channel, additional)` or the standalone
`InvalidationSet::reserve(channel, additional)`. Reservation does not mark
keys or advance the invalidation generation. Clearing, sorted drains and
`InvalidationSet::drain` retain the channel's capacity.

When you own the traversal order, use `drain_into(channel, &mut batch)`
and test `batch.contains(key)` as you visit each key. All current marks
transfer immediately. Skipped keys are discarded when you drop or reuse the
batch. Marks made during traversal remain pending for the next pass.
To expand lazy roots, use `.affected().run()` on a drain builder.

Each `drain_into` swaps the channel's storage with the batch's, even when
the channel is empty. To preallocate both buffers, pair
`tracker.reserve_invalidated(channel, n)` with `InvalidationBatch::with_capacity(n)`.

## Eager vs Lazy

Two workflows are intentionally first-class:

- With `EagerPolicy`, propagate at mark time and call
  `tracker.drain(channel).run()`.
- With `LazyPolicy`, mark roots and then expand with
  `tracker.drain(channel).affected().run()`. A tracker's affected
  drain also follows the cascades and cross-channel edges of the keys it
  drains, marking their targets as roots, so drain a channel before the
  channels it feeds, and drain those with affected drains too.

```rust
use invalidation::{Channel, EagerPolicy, InvalidationTracker, LazyPolicy};

const LAYOUT: Channel = Channel::new(0);

let mut eager = InvalidationTracker::<u32>::new();
eager.add_dependency(2, 1, LAYOUT).unwrap();
eager.add_dependency(3, 2, LAYOUT).unwrap();
eager.mark_with(1, LAYOUT, &EagerPolicy);
assert!(eager.invalidated().is_invalidated(3, LAYOUT));

let mut lazy = InvalidationTracker::<u32>::new();
lazy.add_dependency(2, 1, LAYOUT).unwrap();
lazy.add_dependency(3, 2, LAYOUT).unwrap();
lazy.mark_with(1, LAYOUT, &LazyPolicy);
assert!(!lazy.invalidated().is_invalidated(3, LAYOUT));

let ordered: Vec<_> = lazy.drain(LAYOUT).affected().run().collect();
assert_eq!(ordered, vec![1, 2, 3]);
```

## Marking Work

Use `mark_with` for normal update workflows. It applies the chosen propagation
policy, same-key channel cascades, and cross-channel edges until the
invalidation closure is complete, and returns a `MarkReport` saying how many
keys became invalidated, and in which channels. `mark_with_trace` does the same
while recording why each `(key, channel)` became invalidated, through
dependencies, cascades, and cross-channel edges.

Use `mark` only when you intentionally want a direct mark without same-channel
graph traversal or cross-channel edge traversal. It still applies same-key
channel cascades.

## Cascades And Cross-Channel Edges

Use the tracker for the common case. `ChannelCascade` and `CrossChannelEdges`
are the standalone primitives; `InvalidationTracker` owns them and applies them
as part of marking. See the runnable `cascade_cross_channel` example for the
same workflow in a complete program, and `retained_pipeline` for a node-scoped
multi-phase example.

```rust
use invalidation::{Channel, EagerPolicy, InvalidationTracker};

const LAYOUT: Channel = Channel::new(0);
const PAINT: Channel = Channel::new(1);

let mut tracker = InvalidationTracker::<u32>::new();

// Same key, different channel: invalidating layout also invalidates paint.
tracker.add_cascade(LAYOUT, PAINT).unwrap();

// Different key and channel: node 1 layout feeds node 2 paint.
tracker.add_cross_dependency(1, LAYOUT, 2, PAINT).unwrap();

tracker.mark_with(1, LAYOUT, &EagerPolicy);

assert!(tracker.is_invalidated(1, LAYOUT));
assert!(tracker.is_invalidated(1, PAINT));
assert!(tracker.is_invalidated(2, PAINT));
```

## Deterministic And Targeted Drains

When ties must be stable, or you only want to process part of the invalidated
region, use `DrainBuilder`:

```rust
use invalidation::{Channel, InvalidationTracker};

const LAYOUT: Channel = Channel::new(0);

let mut tracker = InvalidationTracker::<u32>::new();
tracker.add_dependency(2, 1, LAYOUT).unwrap();
tracker.add_dependency(3, 1, LAYOUT).unwrap();
tracker.add_dependency(4, 2, LAYOUT).unwrap();
tracker.add_dependency(5, 3, LAYOUT).unwrap();

tracker.mark(1, LAYOUT);
tracker.mark(2, LAYOUT);
tracker.mark(3, LAYOUT);
tracker.mark(4, LAYOUT);
tracker.mark(5, LAYOUT);

let focused: Vec<_> = tracker
    .drain(LAYOUT)
    .within_dependencies_of(4)
    .deterministic()
    .run()
    .collect();

assert_eq!(focused, vec![1, 2, 4]);
assert!(tracker.invalidated().is_invalidated(3, LAYOUT));
assert!(tracker.invalidated().is_invalidated(5, LAYOUT));
```

## Non-`Copy` Keys

`invalidation` keeps its core APIs keyed by `K: Copy` so hot paths stay
predictable. If your natural keys are strings or other owned values, intern
them first:

```rust
use invalidation::{Channel, InvalidationTracker, LazyPolicy, intern::Interner};

const STYLE: Channel = Channel::new(0);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Key(&'static str);

let mut ids = Interner::<Key>::new();
let stylesheet = ids.intern(Key("styles.css"));
let button = ids.intern(Key("button"));

let mut tracker = InvalidationTracker::new();
tracker.add_dependency(button, stylesheet, STYLE).unwrap();
tracker.mark_with(stylesheet, STYLE, &LazyPolicy);

let affected: Vec<_> = tracker.drain(STYLE).affected().run().collect();
assert_eq!(affected, vec![stylesheet, button]);
```

## Gotchas

- `add_dependency(a, b, ...)` means `a` depends on `b`, not the reverse.
- `mark` does not follow graph dependents or cross-channel edges; use
  `mark_with` for the usual full-closure update path.
- With `LazyPolicy`, call `.affected()` before `.run()` to include dependents.
- Graph edges require compact, unique, stable dense indices. Distinct arena
  generations must not share an index while both remain in related state;
  intern the complete key when needed. Drains also support sparse isolated keys.
- If cycles are allowed, topological drains can stall. The stuck keys stay
  invalidated; `remaining_keys` on the drain names them. The tracker also
  rejects cycles through cascades and cross-channel edges, which would make
  each affected drain mark work for the next.

## Minimum Supported Rust Version (MSRV)

This version of `invalidation` has been verified to compile with **Rust
1.88** and later.

Future versions might increase the Rust version requirement. That is not
treated as a breaking change and may happen in minor or patch releases.
