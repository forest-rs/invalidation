// Copyright 2025 the Invalidation Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared configuration and execution for topological drains.

use alloc::vec::Vec;
use core::hash::Hash;
use core::marker::PhantomData;

use hashbrown::HashSet;

use crate::Channel;
use crate::DenseKey;
use crate::DrainSorted;
use crate::DrainSortedDeterministic;
use crate::InvalidationGraph;
use crate::InvalidationSet;
use crate::TraversalScratch;
use crate::adaptive::KeySet;
use crate::cascade::ChannelCascade;
use crate::cross_channel::CrossChannelEdges;
use crate::trace::{InvalidationCause, InvalidationTrace};

/// Type-level marker for “any” drain ordering (ties are not specified).
#[derive(Copy, Clone, Debug, Default)]
pub struct AnyOrder;

/// Type-level marker for deterministic drain ordering (ties broken by `Ord`).
#[derive(Copy, Clone, Debug, Default)]
pub struct DeterministicOrder;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DrainMode {
    InvalidatedOnly,
    Affected,
}

#[derive(Copy, Clone, Debug)]
enum Within<'w, K> {
    All,
    Keys(&'w [K]),
    DependenciesOf(K),
}

/// A tracker's cascade and cross-channel rules, so that work an affected
/// drain discovers in its channel reaches the channels that depend on it.
pub(crate) struct CrossRules<'a, K> {
    pub(crate) cascade: &'a ChannelCascade,
    pub(crate) edges: &'a CrossChannelEdges<K>,
}

impl<K> Clone for CrossRules<'_, K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> Copy for CrossRules<'_, K> {}

impl<K> CrossRules<'_, K>
where
    K: Copy + Eq + Hash,
{
    /// Marks the cascade and cross-channel successors of each `(key, channel)`
    /// in `newly`, and theirs, transitively.
    ///
    /// Successors in `channel` that this drain is about to yield are skipped:
    /// the drain does that work itself.
    fn follow(
        self,
        invalidated: &mut InvalidationSet<K>,
        channel: Channel,
        newly: impl IntoIterator<Item = K>,
        drained: &[K],
        mut trace: Option<&mut dyn InvalidationTrace<K>>,
    ) {
        let mut work: Vec<(K, Channel, InvalidationCause<K>)> = Vec::new();
        let push_successors = |work: &mut Vec<_>, key: K, ch: Channel| {
            for to in self.cascade.cascades_from(ch) {
                work.push((key, to, InvalidationCause::Cascade { channel: ch }));
            }
            for (to_key, to_ch) in self.edges.dependents(key, ch) {
                work.push((
                    to_key,
                    to_ch,
                    InvalidationCause::CrossChannel { key, channel: ch },
                ));
            }
        };
        for key in newly {
            push_successors(&mut work, key, channel);
        }
        if work.is_empty() {
            return;
        }

        let mut drained_set: Option<HashSet<K>> = None;
        let mut seen: HashSet<(K, Channel)> = HashSet::new();
        while let Some((key, ch, cause)) = work.pop() {
            if !seen.insert((key, ch)) {
                continue;
            }
            if ch == channel
                && drained_set
                    .get_or_insert_with(|| drained.iter().copied().collect())
                    .contains(&key)
            {
                continue;
            }
            let newly_invalidated = invalidated.mark(key, ch);
            if let Some(t) = trace.as_deref_mut() {
                t.record(key, ch, cause, newly_invalidated);
            }
            push_successors(&mut work, key, ch);
        }
    }
}

/// A builder that configures and performs a drain.
///
/// Start with [`InvalidationTracker::drain`](crate::InvalidationTracker::drain)
/// or [`DrainBuilder::new`] for a standalone graph and set. Combine expansion,
/// scope, ordering, scratch reuse and tracing before calling `run()`.
/// Only [`deterministic`](Self::deterministic) requires `K: Ord`.
///
/// # Targeted drains
///
/// The `within_*` methods provide targeted drains that do **not** require the
/// “global drain then restore” pattern: invalidated roots outside the target
/// remain invalidated for subsequent drains.
///
/// An affected targeted drain expands dependents only inside its scope. Use
/// [`DrainBuilder::retain_out_of_scope`] to keep dependents of drained keys
/// that lie outside the scope invalidated, rather than losing their work.
pub struct DrainBuilder<'d, 'g, 's, K, O = AnyOrder>
where
    K: Copy + Eq + Hash + DenseKey,
{
    invalidated: &'d mut InvalidationSet<K>,
    graph: &'g InvalidationGraph<K>,
    channel: Channel,
    mode: DrainMode,
    within: Within<'d, K>,
    out_of_scope: Option<&'d mut Vec<(K, K)>>,
    rules: Option<CrossRules<'d, K>>,
    scratch: Option<&'s mut TraversalScratch<K>>,
    trace: Option<&'s mut dyn InvalidationTrace<K>>,
    _order: PhantomData<O>,
}

impl<K, O> core::fmt::Debug for DrainBuilder<'_, '_, '_, K, O>
where
    K: Copy + Eq + Hash + DenseKey,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DrainBuilder")
            .field("channel", &self.channel)
            .field("mode", &self.mode)
            .field("retains_out_of_scope", &self.out_of_scope.is_some())
            .finish_non_exhaustive()
    }
}

impl<'d, 'g, K> DrainBuilder<'d, 'g, 'd, K, AnyOrder>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Configures a drain for one channel of a standalone set and graph.
    ///
    /// By default, `run()` takes only the marked keys in dependency order.
    /// Use [`affected`](Self::affected) to expand their dependents. Dropping
    /// the iterator restores any keys it has yet to yield.
    ///
    /// For a tracker, start with [`InvalidationTracker::drain`](crate::InvalidationTracker::drain)
    /// so affected drains also follow its cascades and cross-channel edges.
    ///
    /// # Example
    ///
    /// ```
    /// use invalidation::{Channel, CycleHandling, DrainBuilder, InvalidationGraph, InvalidationSet};
    ///
    /// let layout = Channel::new(0);
    /// let mut graph = InvalidationGraph::<u32>::new();
    /// graph.add_dependency(3, 1, layout, CycleHandling::Error).unwrap();
    /// graph.add_dependency(2, 1, layout, CycleHandling::Error).unwrap();
    /// let mut pending = InvalidationSet::new();
    /// pending.mark(1, layout);
    /// pending.mark(9, layout);
    ///
    /// let work: Vec<_> = DrainBuilder::new(&mut pending, &graph, layout)
    ///     .affected()
    ///     .within_keys(&[1, 2, 3])
    ///     .deterministic()
    ///     .run()
    ///     .collect();
    /// assert_eq!(work, [1, 2, 3]);
    /// assert!(pending.is_invalidated(9, layout));
    /// ```
    #[must_use]
    pub fn new(
        invalidated: &'d mut InvalidationSet<K>,
        graph: &'g InvalidationGraph<K>,
        channel: Channel,
    ) -> Self {
        Self {
            invalidated,
            graph,
            channel,
            mode: DrainMode::InvalidatedOnly,
            within: Within::All,
            out_of_scope: None,
            rules: None,
            scratch: None,
            trace: None,
            _order: PhantomData,
        }
    }
}

impl<'d, 'g, K> DrainBuilder<'d, 'g, 'd, K, AnyOrder>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Applies a tracker's cross-channel rules to keys an affected drain expands.
    pub(crate) fn with_rules(mut self, rules: CrossRules<'d, K>) -> Self {
        self.rules = Some(rules);
        self
    }
}

impl<'d, 'g, 's, K, O> DrainBuilder<'d, 'g, 's, K, O>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Drains exactly the keys currently marked invalidated (topologically sorted).
    ///
    /// This is the default; it is included for symmetry with
    /// [`DrainBuilder::affected`].
    #[must_use]
    pub fn invalidated_only(mut self) -> Self {
        self.mode = DrainMode::InvalidatedOnly;
        self
    }

    /// Drains roots plus all transitive dependents (“affected” keys), then
    /// topologically sorts the result.
    ///
    /// This is the “lazy at mark-time, eager at drain-time” workflow, intended
    /// for use with [`LazyPolicy`](crate::LazyPolicy).
    ///
    /// In a drain made by
    /// [`InvalidationTracker::drain`](crate::InvalidationTracker::drain), the
    /// drain also passes work on to other channels: for every key it takes,
    /// the keys its channel cascades and cross-channel edges lead to are
    /// marked invalidated in their channels, and theirs in turn,
    /// transitively. They are marked as roots, the way
    /// [`LazyPolicy`](crate::LazyPolicy) marks: their dependents in those
    /// channels are not marked, so drain those channels with an affected
    /// drain too. Drain a channel before the channels it cascades or feeds
    /// into, so that work it passes on is drained in the same pass.
    #[must_use]
    pub fn affected(mut self) -> Self {
        self.mode = DrainMode::Affected;
        self
    }

    /// Restricts the drain to keys contained in `keys`.
    ///
    /// Invalidated roots outside `keys` remain invalidated for later drains.
    ///
    /// Note: `keys` is borrowed for the lifetime of the builder, so it must
    /// outlive the drain call.
    #[must_use]
    pub fn within_keys(mut self, keys: &'d [K]) -> Self {
        self.within = Within::Keys(keys);
        self
    }

    /// Restricts the drain to the transitive dependency-closure of `key` (plus
    /// `key` itself) in this channel.
    ///
    /// Invalidated roots outside the closure remain invalidated for later drains.
    #[must_use]
    pub fn within_dependencies_of(mut self, key: K) -> Self {
        self.within = Within::DependenciesOf(key);
        self
    }

    /// Keeps dependents of drained keys that lie outside a targeted drain's
    /// scope invalidated, and reports them.
    ///
    /// An [`affected`](DrainBuilder::affected) drain restricted by
    /// [`within_keys`](DrainBuilder::within_keys) or
    /// [`within_dependencies_of`](DrainBuilder::within_dependencies_of) takes
    /// every invalidated root inside the scope but expands dependents only
    /// inside it. Without this option, a key outside the scope that depends on
    /// a drained key (for example a sibling of the target reading the same
    /// root) is never marked, so under [`LazyPolicy`](crate::LazyPolicy) its
    /// pending work is lost.
    ///
    /// With this option, every **direct** dependent of a drained key that lies
    /// outside the scope is marked invalidated in this channel, and each such
    /// `(dependent, drained key)` edge is appended to `out_of_scope`. Lazy
    /// expansion from those marks covers their own dependents on a later
    /// affected drain. The pairs let callers attach causes, for example to
    /// explain the retained work from its real root. With
    /// [`deterministic`](DrainBuilder::deterministic) the appended pairs are
    /// sorted by `(dependent, drained key)`; otherwise their order is
    /// unspecified. Pairs already in `out_of_scope` are kept. Every edge is
    /// reported, not one per dependent, so a dependent of several drained
    /// keys appears once for each.
    ///
    /// This has no effect on untargeted drains, which leave nothing outside
    /// their scope, or on [`invalidated_only`](DrainBuilder::invalidated_only)
    /// drains, which never take responsibility for dependents. Marking is
    /// idempotent, so keys already invalidated (for example by
    /// [`EagerPolicy`](crate::EagerPolicy)) are simply reported again.
    ///
    /// Retained keys are not reported to a [`trace`](DrainBuilder::trace)
    /// recorder as retained; the pairs appended to `out_of_scope` are the
    /// record of why they were. In a drain made by
    /// [`InvalidationTracker::drain`](crate::InvalidationTracker::drain), their
    /// cascades and cross-channel edges are followed, as for the keys the
    /// drain takes (see [`affected`](DrainBuilder::affected)).
    #[must_use]
    pub fn retain_out_of_scope(mut self, out_of_scope: &'d mut Vec<(K, K)>) -> Self {
        self.out_of_scope = Some(out_of_scope);
        self
    }

    /// Reuses `scratch` for internal traversals (affected expansion, targeted
    /// dependency closure computation).
    ///
    /// [`DrainBuilder::trace`] also configures scratch reuse. Calling this
    /// after it replaces the scratch and keeps the trace.
    #[must_use]
    pub fn scratch<'s2>(
        self,
        scratch: &'s2 mut TraversalScratch<K>,
    ) -> DrainBuilder<'d, 'g, 's2, K, O>
    where
        's: 's2,
    {
        let DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            trace,
            ..
        } = self;
        DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            scratch: Some(scratch),
            trace: trace.map(|trace| trace as &'s2 mut dyn InvalidationTrace<K>),
            _order: PhantomData,
        }
    }

    /// Records a best-effort explanation while expanding affected keys.
    ///
    /// Expansion happens when the drain is built. A sink can observe several
    /// causes for a key. See [`InvalidationTrace::record`] for how to interpret
    /// the discovery flag. [`OneParentRecorder`](crate::OneParentRecorder)
    /// keeps the first cause it sees for each pair.
    ///
    /// This also configures scratch reuse; you do not need to call
    /// [`DrainBuilder::scratch`] separately.
    #[must_use]
    pub fn trace<'s2, T>(
        self,
        scratch: &'s2 mut TraversalScratch<K>,
        trace: &'s2 mut T,
    ) -> DrainBuilder<'d, 'g, 's2, K, O>
    where
        T: InvalidationTrace<K>,
    {
        let DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            ..
        } = self;
        DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            scratch: Some(scratch),
            trace: Some(trace),
            _order: PhantomData,
        }
    }
}

impl<'d, 'g, 's, K> DrainBuilder<'d, 'g, 's, K, AnyOrder>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Switches the drain to deterministic tie-breaking (`Ord`).
    #[must_use]
    pub fn deterministic(self) -> DrainBuilder<'d, 'g, 's, K, DeterministicOrder>
    where
        K: Ord + DenseKey,
    {
        let DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            scratch,
            trace,
            ..
        } = self;
        DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            scratch,
            trace,
            _order: PhantomData,
        }
    }
}

impl<'d, 'g, 's, K, O> DrainBuilder<'d, 'g, 's, K, O>
where
    K: Copy + Eq + Hash + DenseKey,
{
    fn is_allowed(within: &Within<'d, K>, key: K, allowed: Option<&KeySet<K>>) -> bool {
        match *within {
            Within::All => true,
            Within::Keys(_) | Within::DependenciesOf(_) => {
                allowed.is_some_and(|set| set.contains(key))
            }
        }
    }

    fn compute_allowed_dependencies(
        graph: &InvalidationGraph<K>,
        channel: Channel,
        key: K,
        scratch: Option<&mut TraversalScratch<K>>,
    ) -> KeySet<K> {
        let mut allowed = KeySet::default();
        allowed.insert(key);

        match scratch {
            Some(s) => {
                s.reset();
                s.stack.push(key);
                while let Some(next) = s.stack.pop() {
                    for dep in graph.dependencies(next, channel) {
                        if allowed.insert(dep) {
                            s.stack.push(dep);
                        }
                    }
                }
            }
            None => {
                let mut stack = Vec::new();
                stack.push(key);
                while let Some(next) = stack.pop() {
                    for dep in graph.dependencies(next, channel) {
                        if allowed.insert(dep) {
                            stack.push(dep);
                        }
                    }
                }
            }
        }

        allowed
    }

    fn take_roots(
        invalidated: &mut InvalidationSet<K>,
        channel: Channel,
        within: &Within<'d, K>,
        allowed: Option<&KeySet<K>>,
    ) -> Vec<K> {
        match within {
            Within::All => invalidated.drain(channel).collect(),
            Within::Keys(_) | Within::DependenciesOf(_) => {
                let roots: Vec<K> = invalidated
                    .iter(channel)
                    .filter(|&k| Self::is_allowed(within, k, allowed))
                    .collect();
                for &k in &roots {
                    let _ = invalidated.take(k, channel);
                }
                roots
            }
        }
    }

    /// Marks and reports dependents of `drained` that lie outside `within`.
    ///
    /// Returns the index in `out` where this drain's pairs start.
    fn retain_out_of_scope_dependents(
        invalidated: &mut InvalidationSet<K>,
        graph: &InvalidationGraph<K>,
        channel: Channel,
        within: &Within<'d, K>,
        allowed: Option<&KeySet<K>>,
        drained: &[K],
        out: &mut Vec<(K, K)>,
    ) -> usize {
        let start = out.len();
        if matches!(within, Within::All) {
            return start;
        }
        for &because in drained {
            for dependent in graph.dependents(because, channel) {
                if !Self::is_allowed(within, dependent, allowed) {
                    out.push((dependent, because));
                }
            }
        }
        for &(dependent, _) in &out[start..] {
            let _ = invalidated.mark(dependent, channel);
        }
        start
    }

    fn collect_affected<'t>(
        graph: &InvalidationGraph<K>,
        channel: Channel,
        roots: Vec<K>,
        within: &Within<'d, K>,
        allowed: Option<&KeySet<K>>,
        scratch: Option<&'t mut TraversalScratch<K>>,
        mut trace: Option<&'t mut dyn InvalidationTrace<K>>,
    ) -> Vec<K> {
        // Affected drains need a visited set that persists across roots.
        match scratch {
            Some(s) => {
                s.reset();
                Self::collect_affected_with_state(
                    graph,
                    channel,
                    roots,
                    within,
                    allowed,
                    &mut s.stack,
                    &mut s.visited,
                    &mut trace,
                )
            }
            None => {
                let mut visited = KeySet::default();
                let mut stack: Vec<K> = Vec::new();
                Self::collect_affected_with_state(
                    graph,
                    channel,
                    roots,
                    within,
                    allowed,
                    &mut stack,
                    &mut visited,
                    &mut trace,
                )
            }
        }
    }

    fn collect_affected_with_state(
        graph: &InvalidationGraph<K>,
        channel: Channel,
        roots: Vec<K>,
        within: &Within<'d, K>,
        allowed: Option<&KeySet<K>>,
        stack: &mut Vec<K>,
        visited: &mut KeySet<K>,
        trace: &mut Option<&mut dyn InvalidationTrace<K>>,
    ) -> Vec<K> {
        let mut out = Vec::new();

        for root in roots {
            if !Self::is_allowed(within, root, allowed) {
                continue;
            }
            let newly = visited.insert(root);
            if newly {
                out.push(root);
                stack.push(root);
            }
            if let Some(t) = trace.as_deref_mut() {
                t.record(root, channel, InvalidationCause::Root, newly);
            }
        }

        while let Some(because) = stack.pop() {
            for dependent in graph.dependents(because, channel) {
                if !Self::is_allowed(within, dependent, allowed) {
                    continue;
                }
                let newly = visited.insert(dependent);
                if let Some(t) = trace.as_deref_mut() {
                    t.record(
                        dependent,
                        channel,
                        InvalidationCause::Dependency { key: because },
                        newly,
                    );
                }
                if newly {
                    out.push(dependent);
                    stack.push(dependent);
                }
            }
        }

        out
    }
}

impl<'d, 'g: 'd, 's, K, O> DrainBuilder<'d, 'g, 's, K, O>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Takes this drain's keys out of the invalidated set, expanding and
    /// retaining as configured, and passes work found for other channels on.
    ///
    /// Returns the keys to drain, with the set and graph the drain needs.
    fn take_keys(
        self,
        order_retained: impl FnOnce(&mut [(K, K)]),
    ) -> (
        Vec<K>,
        &'d mut InvalidationSet<K>,
        &'g InvalidationGraph<K>,
        Channel,
    ) {
        let DrainBuilder {
            invalidated,
            graph,
            channel,
            mode,
            within,
            out_of_scope,
            rules,
            mut scratch,
            mut trace,
            ..
        } = self;

        let allowed_set_storage;
        let allowed = match within {
            Within::DependenciesOf(key) => {
                allowed_set_storage =
                    Self::compute_allowed_dependencies(graph, channel, key, scratch.as_deref_mut());
                Some(&allowed_set_storage)
            }
            Within::Keys(keys) => {
                // A set, so that checking the scope does not scan the slice.
                let mut set = KeySet::default();
                for &key in keys {
                    set.insert(key);
                }
                allowed_set_storage = set;
                Some(&allowed_set_storage)
            }
            Within::All => None,
        };

        let roots = Self::take_roots(invalidated, channel, &within, allowed);

        let keys = match mode {
            DrainMode::InvalidatedOnly => roots,
            DrainMode::Affected => {
                let keys = Self::collect_affected(
                    graph,
                    channel,
                    roots,
                    &within,
                    allowed,
                    scratch,
                    trace
                        .as_deref_mut()
                        .map(|t| t as &mut dyn InvalidationTrace<K>),
                );
                let mut retained: &[(K, K)] = &[];
                if let Some(out) = out_of_scope {
                    let start = Self::retain_out_of_scope_dependents(
                        invalidated,
                        graph,
                        channel,
                        &within,
                        allowed,
                        &keys,
                        out,
                    );
                    order_retained(&mut out[start..]);
                    retained = &out[start..];
                }
                if let Some(rules) = rules {
                    let retained = retained.iter().map(|&(dependent, _)| dependent);
                    rules.follow(
                        invalidated,
                        channel,
                        keys.iter().copied().chain(retained),
                        &keys,
                        trace.map(|t| t as &mut dyn InvalidationTrace<K>),
                    );
                }
                keys
            }
        };

        (keys, invalidated, graph, channel)
    }
}

impl<'d, 'g: 'd, 's, K> DrainBuilder<'d, 'g, 's, K, AnyOrder>
where
    K: Copy + Eq + Hash + DenseKey,
{
    /// Executes the drain and returns an iterator in topological order.
    ///
    /// The iterator borrows the invalidated set: keys it does not yield are
    /// marked invalidated again when it is dropped. See [`DrainSorted`].
    pub fn run(self) -> DrainSorted<'d, K> {
        let (keys, invalidated, graph, channel) = self.take_keys(|_| {});
        DrainSorted::from_keys(keys, graph, channel).returning_to(invalidated)
    }
}

impl<'d, 'g: 'd, 's, K> DrainBuilder<'d, 'g, 's, K, DeterministicOrder>
where
    K: Copy + Eq + Hash + Ord + DenseKey,
{
    /// Executes the drain and returns an iterator in deterministic topological order.
    ///
    /// The iterator borrows the invalidated set: keys it does not yield are
    /// marked invalidated again when it is dropped. See [`DrainSorted`].
    pub fn run(self) -> DrainSortedDeterministic<'d, K> {
        let (keys, invalidated, graph, channel) =
            self.take_keys(|retained| retained.sort_unstable());
        DrainSortedDeterministic::from_keys(keys, graph, channel).returning_to(invalidated)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use alloc::vec;

    use crate::CycleHandling;
    use crate::InvalidationTracker;
    use crate::LazyPolicy;
    use crate::trace::OneParentRecorder;

    const LAYOUT: Channel = Channel::new(0);

    #[test]
    fn standalone_drain_restores_unyielded_work_in_its_channel() {
        let paint = Channel::new(1);
        let mut graph = InvalidationGraph::<u32>::new();
        graph
            .add_dependency(2, 1, LAYOUT, CycleHandling::Error)
            .unwrap();
        let mut pending = InvalidationSet::new();
        pending.mark(1, LAYOUT);
        pending.mark(1, paint);

        let mut drain = DrainBuilder::new(&mut pending, &graph, LAYOUT)
            .affected()
            .run();
        assert_eq!(drain.next(), Some(1));
        drop(drain);
        assert!(!pending.is_invalidated(1, LAYOUT));
        assert!(pending.is_invalidated(2, LAYOUT));
        assert!(pending.is_invalidated(1, paint));
        assert!(!pending.is_invalidated(2, paint));
    }

    #[test]
    fn within_keys_does_not_clear_outside_roots() {
        let mut t = InvalidationTracker::<u32>::new();
        t.mark(1, LAYOUT);
        t.mark(2, LAYOUT);

        let subset = [1];
        let order: Vec<_> = t
            .drain(LAYOUT)
            .invalidated_only()
            .within_keys(&subset)
            .run()
            .collect();
        assert_eq!(order, vec![1]);
        assert!(t.is_invalidated(2, LAYOUT));
    }

    #[test]
    fn within_dependencies_of_filters_invalidated_only() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // 1 <- 2 <- 3 and unrelated 9.
        t.add_dependency(2, 1, LAYOUT).unwrap();
        t.add_dependency(3, 2, LAYOUT).unwrap();

        t.mark(1, LAYOUT);
        t.mark(2, LAYOUT);
        t.mark(3, LAYOUT);
        t.mark(9, LAYOUT);

        let order: Vec<_> = t
            .drain(LAYOUT)
            .invalidated_only()
            .within_dependencies_of(3)
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 3]);
        assert!(t.is_invalidated(9, LAYOUT));
    }

    #[test]
    fn affected_with_trace_records_one_plausible_path() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // 1 <- 2 <- 3
        t.add_dependency(2, 1, LAYOUT).unwrap();
        t.add_dependency(3, 2, LAYOUT).unwrap();

        t.mark(1, LAYOUT);

        let mut scratch = TraversalScratch::new();
        let mut rec = OneParentRecorder::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .trace(&mut scratch, &mut rec)
            .run()
            .collect();

        assert_eq!(order, vec![1, 2, 3]);
        assert_eq!(
            rec.explain_path(3, LAYOUT).unwrap(),
            vec![(1, LAYOUT), (2, LAYOUT), (3, LAYOUT)]
        );
    }

    /// `a` and `b` both depend on `x`, `c` depends on `a`, and `q` depends on
    /// `b`. A drain scoped to `c` takes `x` but must not lose `b` (and so `q`).
    fn siblings(t: &mut InvalidationTracker<u32>) {
        let (x, a, b, c, q) = (1, 2, 3, 4, 5);
        t.add_dependency(a, x, LAYOUT).unwrap();
        t.add_dependency(b, x, LAYOUT).unwrap();
        t.add_dependency(c, a, LAYOUT).unwrap();
        t.add_dependency(q, b, LAYOUT).unwrap();
    }

    #[test]
    fn scoped_affected_drain_loses_siblings_by_default() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        siblings(&mut t);
        t.mark_with(1, LAYOUT, &LazyPolicy);

        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(4)
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 4]);
        // The default keeps the historical behavior: `b` was never marked.
        assert!(!t.is_invalidated(3, LAYOUT));
        assert_eq!(t.drain(LAYOUT).affected().run().count(), 0);
    }

    #[test]
    fn retain_out_of_scope_keeps_siblings_and_their_dependents() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        siblings(&mut t);
        t.mark_with(1, LAYOUT, &LazyPolicy);

        let mut retained = Vec::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(4)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 4]);
        assert_eq!(retained, vec![(3, 1)]);
        assert!(t.is_invalidated(3, LAYOUT));

        // Lazy expansion from the retained mark reaches `q` behind it.
        let rest: Vec<_> = t.drain(LAYOUT).affected().deterministic().run().collect();
        assert_eq!(rest, vec![3, 5]);
    }

    #[test]
    fn retain_out_of_scope_reports_every_boundary_edge_sorted() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // Target 10 reads 1 and 2; outside readers: 20 reads 1 and 2, 30 reads 2.
        for (from, to) in [(10, 1), (10, 2), (20, 1), (20, 2), (30, 2)] {
            t.add_dependency(from, to, LAYOUT).unwrap();
        }
        t.mark_with(1, LAYOUT, &LazyPolicy);
        t.mark_with(2, LAYOUT, &LazyPolicy);

        let mut retained = vec![(99, 99)];
        let _ = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(10)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .count();
        // Existing contents are kept; this drain's pairs are appended in order.
        assert_eq!(retained, vec![(99, 99), (20, 1), (20, 2), (30, 2)]);
    }

    #[test]
    fn retain_out_of_scope_applies_to_within_keys() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        siblings(&mut t);
        t.mark_with(1, LAYOUT, &LazyPolicy);

        let scope = [1, 2, 4];
        let mut retained = Vec::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_keys(&scope)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 4]);
        assert_eq!(retained, vec![(3, 1)]);
        assert!(t.is_invalidated(3, LAYOUT));
    }

    #[test]
    fn retain_out_of_scope_covers_scopes_not_closed_under_dependencies() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // x <- a <- c, but the scope names only x and c.
        let (x, a, c) = (1, 2, 3);
        t.add_dependency(a, x, LAYOUT).unwrap();
        t.add_dependency(c, a, LAYOUT).unwrap();
        t.mark_with(x, LAYOUT, &LazyPolicy);

        let scope = [x, c];
        let mut retained = Vec::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_keys(&scope)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        // Expansion stops at `a`, which lies outside the scope; `c` is only
        // reachable through it.
        assert_eq!(order, vec![x]);
        assert_eq!(retained, vec![(a, x)]);

        let rest: Vec<_> = t.drain(LAYOUT).affected().deterministic().run().collect();
        assert_eq!(rest, vec![a, c]);
    }

    #[test]
    fn chained_scoped_drains_drain_every_key_once() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // x <- a <- t1, a <- b <- t2, b <- q.
        let (x, a, t1, b, t2, q) = (1, 2, 3, 4, 5, 6);
        t.add_dependency(a, x, LAYOUT).unwrap();
        t.add_dependency(t1, a, LAYOUT).unwrap();
        t.add_dependency(b, a, LAYOUT).unwrap();
        t.add_dependency(t2, b, LAYOUT).unwrap();
        t.add_dependency(q, b, LAYOUT).unwrap();
        t.mark_with(x, LAYOUT, &LazyPolicy);

        let mut retained = Vec::new();
        let first: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(t1)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(first, vec![x, a, t1]);
        assert_eq!(retained, vec![(b, a)]);

        retained.clear();
        let second: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(t2)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(second, vec![b, t2]);
        assert_eq!(retained, vec![(q, b)]);

        let rest: Vec<_> = t.drain(LAYOUT).affected().deterministic().run().collect();
        assert_eq!(rest, vec![q]);
    }

    #[test]
    fn retain_out_of_scope_is_idempotent_under_eager_marking() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        siblings(&mut t);
        // Eager marking already invalidated every dependent, including `b` and `q`.
        t.mark_with(1, LAYOUT, &crate::EagerPolicy);

        let mut retained = Vec::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .within_dependencies_of(4)
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 4]);
        assert_eq!(retained, vec![(3, 1)]);
        let rest: Vec<_> = t
            .drain(LAYOUT)
            .invalidated_only()
            .deterministic()
            .run()
            .collect();
        assert_eq!(rest, vec![3, 5]);
    }

    #[test]
    fn retain_out_of_scope_ignores_untargeted_and_invalidated_only_drains() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        siblings(&mut t);
        t.mark_with(1, LAYOUT, &LazyPolicy);

        let mut retained = Vec::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .invalidated_only()
            .within_dependencies_of(4)
            .retain_out_of_scope(&mut retained)
            .run()
            .collect();
        assert_eq!(order, vec![1]);
        assert!(retained.is_empty());

        t.mark_with(1, LAYOUT, &LazyPolicy);
        let all: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .retain_out_of_scope(&mut retained)
            .deterministic()
            .run()
            .collect();
        assert_eq!(all, vec![1, 2, 3, 4, 5]);
        assert!(retained.is_empty());
        assert_eq!(t.drain(LAYOUT).affected().run().count(), 0);
    }

    #[test]
    fn deterministic_diamond_is_total() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        // 1 <- 2, 1 <- 3, 2 <- 4, 3 <- 4
        t.add_dependency(2, 1, LAYOUT).unwrap();
        t.add_dependency(3, 1, LAYOUT).unwrap();
        t.add_dependency(4, 2, LAYOUT).unwrap();
        t.add_dependency(4, 3, LAYOUT).unwrap();

        t.mark(1, LAYOUT);
        t.mark(2, LAYOUT);
        t.mark(3, LAYOUT);
        t.mark(4, LAYOUT);

        let order: Vec<_> = t
            .drain(LAYOUT)
            .invalidated_only()
            .deterministic()
            .run()
            .collect();
        assert_eq!(order, vec![1, 2, 3, 4]);
    }

    #[test]
    fn scratch_after_trace_keeps_the_trace() {
        let mut t = InvalidationTracker::<u32>::with_cycle_handling(CycleHandling::Error);
        t.add_dependency(2, 1, LAYOUT).unwrap();
        t.mark_with(1, LAYOUT, &LazyPolicy);

        let mut first = TraversalScratch::new();
        let mut second = TraversalScratch::new();
        let mut rec = OneParentRecorder::new();
        let order: Vec<_> = t
            .drain(LAYOUT)
            .affected()
            .trace(&mut first, &mut rec)
            .scratch(&mut second)
            .run()
            .collect();
        assert_eq!(order, vec![1, 2]);
        assert_eq!(
            rec.explain_path(2, LAYOUT).unwrap(),
            vec![(1, LAYOUT), (2, LAYOUT)]
        );
    }
}
