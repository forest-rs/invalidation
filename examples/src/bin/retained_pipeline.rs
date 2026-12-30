// Copyright 2026 the Invalidation Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Model retained UI-style phase invalidation on node IDs.

use invalidation::{Channel, InvalidationBatch, InvalidationTracker, LazyPolicy};

const SELECTOR_INPUTS: Channel = Channel::new(0);
const STYLE: Channel = Channel::new(1);
const MEASURE: Channel = Channel::new(2);
const ARRANGE: Channel = Channel::new(3);
const SURFACE: Channel = Channel::new(4);
const PAINT: Channel = Channel::new(5);
const SEMANTICS: Channel = Channel::new(6);

const BUTTON: u32 = 1;
const LABEL: u32 = 2;
const TOOLTIP: u32 = 3;

fn main() {
    let mut tracker = InvalidationTracker::<u32>::with_cascades([
        (SELECTOR_INPUTS, STYLE),
        (STYLE, MEASURE),
        (STYLE, PAINT),
        (STYLE, SEMANTICS),
        (MEASURE, ARRANGE),
        (ARRANGE, SURFACE),
        (ARRANGE, PAINT),
    ])
    .unwrap();

    // Same-channel graph dependency: arranging the button affects its label.
    tracker.add_dependency(LABEL, BUTTON, ARRANGE).unwrap();

    // Sparse derived relationship: the button anchors a tooltip surface.
    tracker
        .add_cross_dependency(BUTTON, ARRANGE, TOOLTIP, SURFACE)
        .unwrap();

    // A pseudo-class or selector input changed on the button. Lazy marking
    // records phase roots now; affected drains expand same-channel dependents
    // when a phase is processed.
    tracker.mark_with(BUTTON, SELECTOR_INPUTS, &LazyPolicy);

    assert!(
        tracker.is_invalidated(BUTTON, STYLE),
        "selector input changes should cascade to style"
    );
    assert!(
        tracker.is_invalidated(BUTTON, ARRANGE),
        "style and measure changes should cascade to arrange"
    );
    assert!(
        tracker.is_invalidated(BUTTON, PAINT),
        "style and arrange changes should cascade to paint"
    );
    assert!(
        tracker.is_invalidated(BUTTON, SEMANTICS),
        "style changes should cascade to semantics"
    );
    assert!(
        tracker.is_invalidated(TOOLTIP, SURFACE),
        "button arrange should invalidate the anchored tooltip surface"
    );
    assert!(
        !tracker.is_invalidated(LABEL, ARRANGE),
        "lazy marking defers same-channel graph expansion until drain time"
    );

    let arrange_work: Vec<_> = tracker
        .drain(ARRANGE)
        .affected()
        .deterministic()
        .run()
        .collect();
    assert_eq!(
        arrange_work,
        vec![BUTTON, LABEL],
        "arrange drains expand from the changed node to same-channel dependents"
    );

    // Arranging the label cascades to its surface and paint too: the arrange
    // drain passed that work on as it expanded to the label.
    assert!(
        tracker.is_invalidated(LABEL, PAINT),
        "the label's arrange change should cascade to its paint"
    );

    let surface_work: Vec<_> = tracker.drain(SURFACE).deterministic().run().collect();
    assert_eq!(
        surface_work,
        vec![BUTTON, LABEL, TOOLTIP],
        "surface work includes the cascaded button and label and the anchored tooltip"
    );

    // The painter owns its traversal order. All paint marks are ready now
    // because the affected arrange drain already expanded the lazy roots.
    let mut paint = InvalidationBatch::new();
    tracker.drain_into(PAINT, &mut paint);
    let mut painted = Vec::new();
    for node in [BUTTON, LABEL, TOOLTIP] {
        if paint.contains(node) {
            painted.push(node);
            if node == BUTTON {
                // An animated button needs another frame.
                tracker.mark(BUTTON, PAINT);
            }
        }
    }
    assert_eq!(painted, [BUTTON, LABEL], "only arranged nodes need paint");
    assert!(
        tracker.is_invalidated(BUTTON, PAINT),
        "animation requested another frame"
    );
    assert!(
        !tracker.is_invalidated(LABEL, PAINT),
        "the label was painted once"
    );

    println!("arrange work: {arrange_work:?}");
    println!("surface work: {surface_work:?}");
    println!("painted: {painted:?}");
}
