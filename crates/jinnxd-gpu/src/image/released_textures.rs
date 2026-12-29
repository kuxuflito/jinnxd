//! Textures a pool released, kept so that a pool asking for one again finds
//! it instead of creating and loading it again.
//!
//! An entry holds one texture reference. These lists only record entries
//! and the textures' entry keys; `TextureCache` takes and releases the
//! references.
use super::{TextureId, auto_delete_cache::MAX_CAPACITY, texture_arena::TextureArena};
use crate::TextureDescriptor;
use std::collections::{BTreeMap, HashMap};

/// Ticks (presented frames) a released texture is kept: 4 s at 60 FPS,
/// 8 s at 30 FPS.
pub(super) const RELEASED_TICKS: u64 = 240;
/// The memory and count bounds end no entry younger than this: a pool that
/// asks for a texture again within this time finds it unless it was
/// invalidated.
const MINIMUM_TICKS: u64 = 2;
/// Released textures may hold the texture memory budget divided by this.
const BUDGET_DIVISOR: u64 = 8;
/// The most host bytes released textures may hold. The least follows from
/// the texture memory budget's own minimum.
const MAX_BUDGET: u64 = 256 * 1024 * 1024;

struct Released {
    texture: TextureId,
    descriptor: TextureDescriptor,
    invalidated_sequence: i32,
    /// The tick of the release.
    tick: u64,
    host_bytes: u64,
}

/// What a descriptor lookup found.
pub(super) enum ReleasedLookup {
    Found(TextureId),
    /// The texture was invalidated since its release; its entry ended and
    /// the caller releases the entry's reference.
    Ended(TextureId),
    Missing,
}

/// Released textures, ended oldest first after [`RELEASED_TICKS`], or
/// sooner while they exceed their memory or count bound.
pub(super) struct ReleasedTextures {
    /// Entries by id; ids grow, so the first is the oldest.
    entries: BTreeMap<u64, Released>,
    lookup: HashMap<TextureDescriptor, u64>,
    bytes: u64,
    budget: u64,
    next_id: u64,
    tick: u64,
}

impl ReleasedTextures {
    /// Lists bounded by a share of `texture_budget`, the texture memory
    /// budget.
    pub(super) fn new(texture_budget: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            lookup: HashMap::new(),
            bytes: 0,
            budget: (texture_budget / BUDGET_DIVISOR).min(MAX_BUDGET),
            next_id: 0,
            tick: 0,
        }
    }

    /// Keeps `texture`, released under `descriptor`, counted as
    /// `host_bytes`; the caller gives it a reference. Returns the texture of
    /// an older entry under the same descriptor, which ends; the caller
    /// releases that entry's reference.
    pub(super) fn add(
        &mut self,
        arena: &mut TextureArena,
        texture: TextureId,
        descriptor: TextureDescriptor,
        host_bytes: u64,
    ) -> Option<TextureId> {
        let entry = arena.get_mut(texture)?;
        // A pool reference ends the previous entry before a release.
        debug_assert!(entry.released_entry.is_none());
        self.next_id += 1;
        let id = self.next_id;
        entry.released_entry = Some(id);
        self.bytes += host_bytes;
        self.entries.insert(
            id,
            Released {
                texture,
                descriptor,
                invalidated_sequence: entry.invalidated_sequence(),
                tick: self.tick,
                host_bytes,
            },
        );
        let replaced = self.lookup.insert(descriptor, id)?;
        self.end(arena, replaced)
    }

    /// The texture released under `descriptor`. One invalidated since its
    /// release ends.
    pub(super) fn find(
        &mut self,
        arena: &mut TextureArena,
        descriptor: &TextureDescriptor,
    ) -> ReleasedLookup {
        if self.lookup.is_empty() {
            return ReleasedLookup::Missing;
        }
        let Some(&id) = self.lookup.get(descriptor) else {
            return ReleasedLookup::Missing;
        };
        let entry = &self.entries[&id];
        if arena
            .get(entry.texture)
            .is_some_and(|texture| entry.invalidated_sequence == texture.invalidated_sequence())
        {
            return ReleasedLookup::Found(entry.texture);
        }
        match self.end(arena, id) {
            Some(texture) => ReleasedLookup::Ended(texture),
            None => ReleasedLookup::Missing,
        }
    }

    /// Ends the texture's entry. True when the caller must release the
    /// entry's reference.
    pub(super) fn remove(&mut self, arena: &mut TextureArena, texture: TextureId) -> bool {
        let Some(id) = arena.get(texture).and_then(|entry| entry.released_entry) else {
            return false;
        };
        self.end(arena, id).is_some()
    }

    /// Counts a presented frame.
    pub(super) fn tick(&mut self) {
        self.tick += 1;
    }

    /// Ends the oldest entry while the entries exceed their memory or count
    /// bound, sparing entries younger than [`MINIMUM_TICKS`]. Returns its
    /// texture; the caller releases the entry's reference.
    pub(super) fn end_over_bound(&mut self, arena: &mut TextureArena) -> Option<TextureId> {
        let over = self.bytes > self.budget || self.entries.len() > MAX_CAPACITY;
        self.end_oldest(arena, |age| over && age >= MINIMUM_TICKS)
    }

    /// Ends the oldest entry once it is [`RELEASED_TICKS`] old. Returns its
    /// texture; the caller releases the entry's reference.
    pub(super) fn end_expired(&mut self, arena: &mut TextureArena) -> Option<TextureId> {
        self.end_oldest(arena, |age| age >= RELEASED_TICKS)
    }

    fn end_oldest(
        &mut self,
        arena: &mut TextureArena,
        ends: impl FnOnce(u64) -> bool,
    ) -> Option<TextureId> {
        let (&id, oldest) = self.entries.first_key_value()?;
        if !ends(self.tick - oldest.tick) {
            return None;
        }
        self.end(arena, id)
    }

    /// Removes entry `id`, its lookup and its texture's key, and returns its
    /// texture.
    fn end(&mut self, arena: &mut TextureArena, id: u64) -> Option<TextureId> {
        let entry = self.entries.remove(&id)?;
        self.bytes -= entry.host_bytes;
        if self.lookup.get(&entry.descriptor) == Some(&id) {
            self.lookup.remove(&entry.descriptor);
        }
        if let Some(texture) = arena.get_mut(entry.texture)
            && texture.released_entry == Some(id)
        {
            texture.released_entry = None;
        }
        Some(entry.texture)
    }
}
