// Copyright 2025 the Invalidation Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Invalidation set: accumulated invalidated keys per channel.

use core::fmt;
use core::hash::Hash;

use hashbrown::HashSet;

use crate::channel::{Channel, ChannelNames, ChannelSet};

/// Maximum number of channels supported (64).
const MAX_CHANNELS: usize = 64;

/// An owned, unordered snapshot of the keys drained from one channel.
///
/// Reuse a batch with [`InvalidationTracker::drain_into`](crate::InvalidationTracker::drain_into)
/// when the caller already has a traversal order and only needs membership
/// checks. Later marks and removals do not change the snapshot. Dropping the
/// batch or replacing it never restores unprocessed keys.
#[derive(Debug)]
pub struct InvalidationBatch<K> {
    keys: HashSet<K>,
}

impl<K: Copy + Eq + Hash> Default for InvalidationBatch<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Eq + Hash> InvalidationBatch<K> {
    /// Creates an empty batch without allocating.
    #[must_use]
    pub fn new() -> Self {
        Self {
            keys: HashSet::new(),
        }
    }

    /// Creates an empty batch with room for at least `capacity` keys.
    ///
    /// The first drain gives this storage to the channel. To preallocate
    /// both buffers, also call [`InvalidationSet::reserve`] or
    /// [`InvalidationTracker::reserve_invalidated`](crate::InvalidationTracker::reserve_invalidated)
    /// before marking the first keys.
    ///
    /// # Panics
    ///
    /// Panics if the requested storage exceeds addressable capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            keys: HashSet::with_capacity(capacity),
        }
    }

    /// Returns whether the snapshot contains `key`.
    #[must_use]
    pub fn contains(&self, key: K) -> bool {
        self.keys.contains(&key)
    }

    /// Returns the number of distinct keys in this snapshot.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns whether the snapshot is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Visits the keys in unspecified order without consuming the snapshot.
    pub fn iter(&self) -> impl Iterator<Item = K> + '_ {
        self.keys.iter().copied()
    }
}

/// Accumulated invalidated keys per channel with operation generation tracking.
///
/// `InvalidationSet` maintains a set of invalidated keys for each channel, along with a
/// generation counter that advances on invalidation-state operations. The
/// generation can be used for coarse stale-observation checks, but it is not a
/// content hash: some operations advance it even when the set's contents do not
/// change.
///
/// # Type Parameters
///
/// - `K`: The key type, typically a node identifier. Must be `Copy + Eq + Hash`.
///   If your natural key is owned/structured, see [`intern::Interner`](crate::intern::Interner).
///
/// # Example
///
/// ```
/// use invalidation::{Channel, InvalidationSet};
///
/// const LAYOUT: Channel = Channel::new(0);
/// const PAINT: Channel = Channel::new(1);
///
/// let mut invalidated = InvalidationSet::<u32>::new();
///
/// // Mark nodes invalidated
/// invalidated.mark(1, LAYOUT);
/// invalidated.mark(2, LAYOUT);
/// invalidated.mark(1, PAINT);
///
/// assert!(invalidated.is_invalidated(1, LAYOUT));
/// assert!(invalidated.is_invalidated(2, LAYOUT));
/// assert!(invalidated.is_invalidated(1, PAINT));
/// assert!(!invalidated.is_invalidated(2, PAINT));
///
/// // Drain returns and clears invalidated keys for a channel
/// let layout_invalidated: Vec<_> = invalidated.drain(LAYOUT).collect();
/// assert_eq!(layout_invalidated.len(), 2);
/// assert!(!invalidated.is_invalidated(1, LAYOUT));
/// ```
///
/// # See Also
///
/// - [`InvalidationTracker`](crate::InvalidationTracker): Coordinator for graph,
///   set, cascade, and cross-channel workflows.
/// - [`drain_sorted`](crate::drain_sorted): Drain a [`InvalidationSet`] in topological order given a graph.
/// - [`drain_affected_sorted`](crate::drain_affected_sorted): Drain affected keys (roots + dependents), useful with [`LazyPolicy`](crate::LazyPolicy).
pub struct InvalidationSet<K>
where
    K: Copy + Eq + Hash,
{
    /// Per-channel invalidated key sets.
    channels: [HashSet<K>; MAX_CHANNELS],
    /// Operation generation counter.
    generation: u64,
}

impl<K> Default for InvalidationSet<K>
where
    K: Copy + Eq + Hash,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K> InvalidationSet<K>
where
    K: Copy + Eq + Hash,
{
    /// Creates a new empty invalidation set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            channels: core::array::from_fn(|_| HashSet::new()),
            generation: 0,
        }
    }

    /// Reserves space for at least `additional` more invalidated keys in `channel`.
    ///
    /// Existing marks and other channels are unchanged. This does not advance
    /// [`generation`](Self::generation), since reservation changes no
    /// invalidation state. [`clear`](Self::clear) and [`drain`](Self::drain)
    /// retain capacity. [`drain_into`](Self::drain_into) exchanges it with
    /// the batch's capacity, even when the channel is empty.
    ///
    /// # Panics
    ///
    /// Panics if the requested storage exceeds addressable capacity. An
    /// allocation failure is handled by the allocator.
    pub fn reserve(&mut self, channel: Channel, additional: usize) {
        self.channels[channel.index() as usize].reserve(additional);
    }

    /// Returns the current operation generation.
    ///
    /// The generation advances on invalidation-state operations such as
    /// [`mark`](Self::mark), [`drain`](Self::drain), [`clear`](Self::clear), and
    /// [`clear_all`](Self::clear_all). It is intentionally coarse: marking an
    /// already-invalidated key or clearing an empty channel may still advance the
    /// generation.
    ///
    /// Use this to detect that invalidation state was touched since a previous
    /// observation, not to prove that the set contents changed.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Marks a key as invalidated in the given channel.
    ///
    /// Returns `true` if the key was newly inserted, `false` if it was already invalidated.
    #[inline]
    pub fn mark(&mut self, key: K, channel: Channel) -> bool {
        self.generation = self.generation.wrapping_add(1);
        self.channels[channel.index() as usize].insert(key)
    }

    /// Returns `true` if the key is invalidated in the given channel.
    #[inline]
    #[must_use]
    pub fn is_invalidated(&self, key: K, channel: Channel) -> bool {
        self.channels[channel.index() as usize].contains(&key)
    }

    /// Returns `true` if there are any invalidated keys in the given channel.
    #[inline]
    #[must_use]
    pub fn has_invalidated(&self, channel: Channel) -> bool {
        !self.channels[channel.index() as usize].is_empty()
    }

    /// Returns `true` if there are no invalidated keys in any channel.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.iter().all(HashSet::is_empty)
    }

    /// Returns the channels that have at least one invalidated key.
    ///
    /// This is the set of channels with pending work.
    #[must_use]
    pub fn channels(&self) -> ChannelSet {
        let mut channels = ChannelSet::EMPTY;
        for channel in ChannelSet::ALL {
            if self.has_invalidated(channel) {
                channels.insert(channel);
            }
        }
        channels
    }

    /// Formats the invalidated keys per channel, naming channels with `names`.
    pub(crate) fn debug_with<'a>(&'a self, names: &'a ChannelNames) -> impl fmt::Debug + 'a
    where
        K: fmt::Debug,
    {
        PendingKeys { set: self, names }
    }

    /// Returns the number of invalidated keys in the given channel.
    #[must_use]
    pub fn len(&self, channel: Channel) -> usize {
        self.channels[channel.index() as usize].len()
    }

    /// Returns an iterator over the invalidated keys in the given channel.
    ///
    /// This does not clear the invalidation state. Use [`drain`](Self::drain) to
    /// consume and clear.
    pub fn iter(&self, channel: Channel) -> impl Iterator<Item = K> + '_ {
        self.channels[channel.index() as usize].iter().copied()
    }

    /// Drains and returns the invalidated keys for the given channel.
    ///
    /// Dropping the iterator discards any remaining keys. Use
    /// [`drain_into`](Self::drain_into) for a snapshot that can outlive the
    /// borrow of the set.
    #[inline]
    pub fn drain(&mut self, channel: Channel) -> impl Iterator<Item = K> + '_ {
        self.generation = self.generation.wrapping_add(1);
        self.channels[channel.index() as usize].drain()
    }

    /// Removes `key` from the given channel.
    ///
    /// Returns `true` if `key` was present.
    #[inline]
    pub fn take(&mut self, key: K, channel: Channel) -> bool {
        let removed = self.channels[channel.index() as usize].remove(&key);
        if removed {
            self.generation = self.generation.wrapping_add(1);
        }
        removed
    }

    /// Replaces `batch` with the keys currently marked in `channel`.
    ///
    /// Clears the previous snapshot and swaps its storage with the channel.
    /// All keys leave the channel immediately, even if the batch is dropped
    /// without reading it.
    /// This advances the operation generation once, even for an empty channel.
    pub fn drain_into(&mut self, channel: Channel, batch: &mut InvalidationBatch<K>) {
        batch.keys.clear();
        core::mem::swap(
            &mut self.channels[channel.index() as usize],
            &mut batch.keys,
        );
        self.generation = self.generation.wrapping_add(1);
    }

    /// Clears all invalidated keys in the given channel.
    pub fn clear(&mut self, channel: Channel) {
        self.generation = self.generation.wrapping_add(1);
        self.channels[channel.index() as usize].clear();
    }

    /// Clears all invalidated keys in all channels.
    pub fn clear_all(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        for set in &mut self.channels {
            set.clear();
        }
    }

    /// Removes a specific key from all channels.
    ///
    /// This is useful when a node is removed from the tree entirely.
    pub fn remove_key(&mut self, key: K) {
        let mut removed = false;
        for set in &mut self.channels {
            removed |= set.remove(&key);
        }
        if removed {
            self.generation = self.generation.wrapping_add(1);
        }
    }
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "`channels` is shown through `debug_with`, which skips empty channels"
)]
impl<K> fmt::Debug for InvalidationSet<K>
where
    K: Copy + Eq + Hash + fmt::Debug,
{
    /// Shows the generation and the invalidated keys of each channel that has
    /// any.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InvalidationSet")
            .field("generation", &self.generation)
            .field("invalidated", &self.debug_with(&ChannelNames::new()))
            .finish()
    }
}

/// Formats a set's invalidated keys as a map from channel to keys.
struct PendingKeys<'a, K>
where
    K: Copy + Eq + Hash,
{
    set: &'a InvalidationSet<K>,
    names: &'a ChannelNames,
}

impl<K> fmt::Debug for PendingKeys<'_, K>
where
    K: Copy + Eq + Hash + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.set.channels().iter().map(|channel| {
                (
                    self.names.display(channel),
                    &self.set.channels[channel.index() as usize],
                )
            }))
            .finish()
    }
}

impl<K> Clone for InvalidationSet<K>
where
    K: Copy + Eq + Hash,
{
    fn clone(&self) -> Self {
        Self {
            channels: core::array::from_fn(|i| self.channels[i].clone()),
            generation: self.generation,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    const LAYOUT: Channel = Channel::new(0);
    const PAINT: Channel = Channel::new(1);

    #[test]
    fn preallocated_batch_and_channel_exchange_storage_without_growing() {
        let mut set = InvalidationSet::new();
        let mut batch = InvalidationBatch::with_capacity(64);
        set.reserve(LAYOUT, 32);
        let mut channel_capacity = set.channels[LAYOUT.index() as usize].capacity();
        let mut batch_capacity = batch.keys.capacity();
        assert!(batch_capacity >= 64);
        for start in [0, 32, 64] {
            for key in start..start + 32 {
                set.mark(key, LAYOUT);
            }
            set.drain_into(LAYOUT, &mut batch);
            assert_eq!(batch.len(), 32);
            assert_eq!(batch.keys.capacity(), channel_capacity);
            assert_eq!(
                set.channels[LAYOUT.index() as usize].capacity(),
                batch_capacity
            );
            core::mem::swap(&mut channel_capacity, &mut batch_capacity);
        }
    }

    #[test]
    fn batch_reuses_capacity_and_replaces_the_previous_snapshot() {
        let mut set = InvalidationSet::new();
        let mut batch = InvalidationBatch::new();
        set.reserve(LAYOUT, 32);
        let capacity = set.channels[LAYOUT.index() as usize].capacity();
        set.mark(1, LAYOUT);
        set.mark(1, PAINT);
        let generation = set.generation();
        set.drain_into(LAYOUT, &mut batch);
        assert_eq!(set.generation(), generation + 1);
        assert!(set.is_invalidated(1, PAINT));
        assert_eq!(batch.keys.capacity(), capacity);
        assert_eq!(batch.iter().collect::<Vec<_>>(), [1]);

        set.drain_into(LAYOUT, &mut batch);
        assert_eq!(set.generation(), generation + 2);
        assert!(batch.is_empty());
        assert_eq!(set.channels[LAYOUT.index() as usize].capacity(), capacity);
        assert!(!set.has_invalidated(LAYOUT));
    }

    #[test]
    fn reservation_preserves_marks_generation_and_other_channels() {
        let mut invalidated = InvalidationSet::new();
        invalidated.reserve(LAYOUT, 0);
        assert_eq!(invalidated.channels[LAYOUT.index() as usize].capacity(), 0);
        invalidated.mark(99, LAYOUT);
        let generation = invalidated.generation();
        invalidated.reserve(LAYOUT, 32);
        let capacity = invalidated.channels[LAYOUT.index() as usize].capacity();
        assert_eq!(invalidated.generation(), generation);
        assert!(invalidated.is_invalidated(99, LAYOUT));
        assert_eq!(invalidated.len(LAYOUT), 1);
        assert_eq!(invalidated.channels[PAINT.index() as usize].capacity(), 0);

        for key in 0..32 {
            invalidated.mark(key, LAYOUT);
        }
        assert_eq!(invalidated.len(LAYOUT), 33);
        assert_eq!(
            invalidated.channels[LAYOUT.index() as usize].capacity(),
            capacity
        );
        assert_eq!(invalidated.drain(LAYOUT).count(), 33);
        assert_eq!(
            invalidated.channels[LAYOUT.index() as usize].capacity(),
            capacity
        );
        invalidated.mark(100, LAYOUT);
        invalidated.clear(LAYOUT);
        assert_eq!(
            invalidated.channels[LAYOUT.index() as usize].capacity(),
            capacity
        );
    }

    #[test]
    fn mark_and_query() {
        let mut invalidated = InvalidationSet::<u32>::new();

        assert!(!invalidated.is_invalidated(1, LAYOUT));
        assert!(invalidated.is_empty());

        let inserted = invalidated.mark(1, LAYOUT);
        assert!(inserted);
        assert!(invalidated.is_invalidated(1, LAYOUT));
        assert!(!invalidated.is_empty());
        assert!(invalidated.has_invalidated(LAYOUT));

        // Marking again returns false
        let inserted_again = invalidated.mark(1, LAYOUT);
        assert!(!inserted_again);
    }

    #[test]
    fn channel_independence() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(2, PAINT);

        assert!(invalidated.is_invalidated(1, LAYOUT));
        assert!(!invalidated.is_invalidated(1, PAINT));
        assert!(!invalidated.is_invalidated(2, LAYOUT));
        assert!(invalidated.is_invalidated(2, PAINT));
    }

    #[test]
    fn drain_clears_channel() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(2, LAYOUT);
        invalidated.mark(1, PAINT);

        let drained: Vec<_> = invalidated.drain(LAYOUT).collect();
        assert_eq!(drained.len(), 2);
        assert!(!invalidated.has_invalidated(LAYOUT));
        assert!(invalidated.has_invalidated(PAINT));
    }

    #[test]
    fn take_removes_single_key() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(2, LAYOUT);

        assert!(invalidated.take(1, LAYOUT));
        assert!(!invalidated.is_invalidated(1, LAYOUT));
        assert!(invalidated.is_invalidated(2, LAYOUT));

        // Taking again returns false.
        assert!(!invalidated.take(1, LAYOUT));
    }

    #[test]
    fn clear_specific_channel() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(1, PAINT);

        invalidated.clear(LAYOUT);
        assert!(!invalidated.has_invalidated(LAYOUT));
        assert!(invalidated.has_invalidated(PAINT));
    }

    #[test]
    fn clear_all() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(2, PAINT);

        invalidated.clear_all();
        assert!(invalidated.is_empty());
    }

    #[test]
    fn remove_key_from_all_channels() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(1, PAINT);
        invalidated.mark(2, LAYOUT);

        invalidated.remove_key(1);
        assert!(!invalidated.is_invalidated(1, LAYOUT));
        assert!(!invalidated.is_invalidated(1, PAINT));
        assert!(invalidated.is_invalidated(2, LAYOUT));
    }

    #[test]
    fn generation_increments() {
        let mut invalidated = InvalidationSet::<u32>::new();
        let initial = invalidated.generation();

        invalidated.mark(1, LAYOUT);
        assert_eq!(invalidated.generation(), initial + 1);

        invalidated.mark(2, LAYOUT);
        assert_eq!(invalidated.generation(), initial + 2);

        let _ = invalidated.drain(LAYOUT).count();
        assert_eq!(invalidated.generation(), initial + 3);

        invalidated.clear(PAINT);
        assert_eq!(invalidated.generation(), initial + 4);
    }

    #[test]
    fn len_and_iter() {
        let mut invalidated = InvalidationSet::<u32>::new();

        invalidated.mark(1, LAYOUT);
        invalidated.mark(2, LAYOUT);
        invalidated.mark(3, LAYOUT);

        assert_eq!(invalidated.len(LAYOUT), 3);
        assert_eq!(invalidated.len(PAINT), 0);

        let keys: Vec<_> = invalidated.iter(LAYOUT).collect();
        assert_eq!(keys.len(), 3);
    }
}
