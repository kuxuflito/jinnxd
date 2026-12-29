//! Texture ids by what a texture is: its pool, storage offset and description.
//!
//! Games copy texture objects by value, finalize one copy and keep drawing with others, and
//! initialize the same texture again every frame. A texture's state is therefore shared by every
//! object initialized with the same storage and description and by their byte copies; finalizing
//! one of them releases nothing. The state lives until its memory pool is finalized, so the ids
//! in use are bounded by the distinct textures of the live pools.
//!
//! A byte copy can outlive the pool, and its id then names another texture. The game's object
//! therefore holds the number of the initialization that gave the id as well.
use super::Description;
use crate::objects::{self, Arena};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TextureKey {
    pub(crate) pool: u32,
    pub(crate) offset: u64,
    pub(crate) description: Description,
}

/// What the first eight bytes of the game's object hold: a texture's id and the number of the
/// initialization that gave it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureName {
    pub(crate) id: u32,
    pub(crate) number: u32,
}
impl TextureName {
    /// The name in the object's first eight bytes; none in an uninitialized or finalized object.
    pub(crate) fn from_object(stored: u64) -> Option<Self> {
        Some(Self {
            id: objects::decode_id(stored as u32)?,
            number: (stored >> 32) as u32,
        })
    }
    pub(crate) fn to_object(self) -> u64 {
        (u64::from(self.number) << 32) | (u64::from(self.id) + 1)
    }
}

#[derive(Default)]
pub(crate) struct TextureIds {
    slots: Arena<TextureKey>,
    by_pool: FxHashMap<u32, FxHashMap<(u64, Description), TextureName>>,
    /// The number of the last initialization that gave an id.
    last_number: u32,
}
impl TextureIds {
    /// The name of the texture `key` describes, when one was initialized.
    pub(crate) fn find(&self, key: &TextureKey) -> Option<TextureName> {
        self.by_pool
            .get(&key.pool)?
            .get(&(key.offset, key.description))
            .copied()
    }
    /// The pool, offset and description retained by texture `id`.
    pub(crate) fn key(&self, id: u32) -> Option<&TextureKey> {
        self.slots.get(id)
    }
    pub(crate) fn insert(&mut self, key: TextureKey) -> TextureName {
        self.last_number = self.last_number.wrapping_add(1);
        let name = TextureName {
            id: self.slots.insert(key),
            number: self.last_number,
        };
        self.by_pool
            .entry(key.pool)
            .or_default()
            .insert((key.offset, key.description), name);
        name
    }
    pub(crate) fn remove(&mut self, id: u32) {
        if let Some(key) = self.slots.remove(id)
            && let Some(pool_ids) = self.by_pool.get_mut(&key.pool)
        {
            pool_ids.remove(&(key.offset, key.description));
            if pool_ids.is_empty() {
                self.by_pool.remove(&key.pool);
            }
        }
    }
    /// Releases the ids of `pool`'s textures and passes each to `released`.
    pub(crate) fn release_pool(&mut self, pool: u32, mut released: impl FnMut(u32)) {
        if let Some(pool_ids) = self.by_pool.remove(&pool) {
            for TextureName { id, .. } in pool_ids.into_values() {
                self.slots.remove(id);
                released(id);
            }
        }
    }
}
