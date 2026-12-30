# invalidation

`invalidation` is a small Rust workspace centered on
[`crates/invalidation`](./crates/invalidation), a `no_std` crate for generic
dependency-aware invalidation.

It is intended for incremental systems where upstream changes must mark
downstream work dirty, then process that work in a clear dependency order.

Most applications should start with `InvalidationTracker`. It coordinates the
dependency graph, invalidated keys, channel cascades, cross-channel edges, and
drain entry points. Use `tracker.drain(channel)` to configure a
`DrainBuilder`. If you manage a standalone graph and set, start with
`DrainBuilder::new(&mut invalidated, &graph, channel)`. Both builders
combine expansion, scope, ordering, scratch reuse and tracing.

## Quick Start

```rust
use invalidation::{Channel, EagerPolicy, InvalidationTracker};

const LAYOUT: Channel = Channel::new(0);

let mut tracker = InvalidationTracker::<u32>::new();
tracker.add_dependency(2, 1, LAYOUT).unwrap();
tracker.add_dependency(3, 2, LAYOUT).unwrap();

tracker.mark_with(1, LAYOUT, &EagerPolicy);

let ordered: Vec<_> = tracker.drain(LAYOUT).run().collect();
assert_eq!(ordered, vec![1, 2, 3]);
```

## Common Workflows

| Goal | Use |
| --- | --- |
| Mark and eagerly propagate one changed key | `InvalidationTracker::mark_with` + `EagerPolicy` |
| Mark roots now and expand affected work later | `LazyPolicy` + `tracker.drain(channel).affected().run()` |
| Process marked keys in dependency order | `tracker.drain(channel).run()` |
| Check marks during your own traversal | `drain_into` with an `InvalidationBatch` |
| Break ties deterministically | `tracker.drain(channel).deterministic().run()` |
| Limit a drain to part of the graph | `DrainBuilder::within_keys` or `DrainBuilder::within_dependencies_of` |
| Cascade one key across channels | `InvalidationTracker::add_cascade` |
| Connect different keys across channels | `InvalidationTracker::add_cross_dependency` |
| Use owned or sparse domain keys | `intern::Interner` |
| Explain why a key was invalidated | `OneParentRecorder` with tracing APIs |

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

## Examples

Runnable examples:

- `cargo run -p invalidation_examples --bin tracker_basics`
- `cargo run -p invalidation_examples --bin eager_vs_lazy`
- `cargo run -p invalidation_examples --bin cascade_cross_channel`
- `cargo run -p invalidation_examples --bin retained_pipeline`
- `cargo run -p invalidation_examples --bin tracing`
- `cargo run -p invalidation_examples --bin interner`

## Gotchas

- Edge direction matters: `add_dependency(a, b, ...)` means `a` depends on `b`.
- `mark` is a direct mark plus same-key cascades; use `mark_with` for graph
  propagation and cross-channel edges.
- With `LazyPolicy`, call `.affected()` before `.run()` to include dependents.
- Graph edges require compact, unique, stable dense indices. Distinct arena
  generations must not share an index while both remain in related state;
  intern the complete key when needed. Drains also support sparse isolated keys.
- If you allow cycles, topological drains can stall. The stuck keys stay
  invalidated; `remaining_keys` on the drain names them.

## Minimum supported Rust Version (MSRV)

This version of Invalidation has been verified to compile with **Rust 1.88** and later.

Future versions of Invalidation might increase the Rust version requirement.
It will not be treated as a breaking change and as such can even happen with small patch releases.
