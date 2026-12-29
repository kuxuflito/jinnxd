//! The GPU thread's textures, in slots named by [`TextureId`].
use super::Texture;

/// A texture of the GPU thread's arena: its slot and the generation of the
/// slot's occupant. Some holders keep an id without a reference (a binding's
/// cached texture, an array cache entry, a group's storage), so an id
/// outlives its texture; the generation tells such an id from the texture
/// that reuses its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TextureId {
    index: u32,
    generation: u32,
}

struct Slot {
    generation: u32,
    texture: Option<Texture>,
}

/// The textures of one process's cache. Removing a texture frees its slot
/// for reuse with the next generation.
#[derive(Default)]
pub(super) struct TextureArena {
    slots: Vec<Slot>,
    free: Vec<u32>,
}

impl TextureArena {
    /// Adds the texture `create` builds for its id.
    pub(super) fn insert(&mut self, create: impl FnOnce(TextureId) -> Texture) -> TextureId {
        let index = match self.free.pop() {
            Some(index) => index,
            None => {
                self.slots.push(Slot {
                    generation: 0,
                    texture: None,
                });
                (self.slots.len() - 1) as u32
            }
        };
        let slot = &mut self.slots[index as usize];
        let id = TextureId {
            index,
            generation: slot.generation,
        };
        slot.texture = Some(create(id));
        id
    }

    pub(super) fn get(&self, id: TextureId) -> Option<&Texture> {
        self.slots
            .get(id.index as usize)
            .filter(|slot| slot.generation == id.generation)
            .and_then(|slot| slot.texture.as_ref())
    }

    pub(super) fn get_mut(&mut self, id: TextureId) -> Option<&mut Texture> {
        self.slots
            .get_mut(id.index as usize)
            .filter(|slot| slot.generation == id.generation)
            .and_then(|slot| slot.texture.as_mut())
    }

    /// Frees the slot of `id`; later lookups of `id` find nothing.
    pub(super) fn remove(&mut self, id: TextureId) -> Option<Texture> {
        let slot = self
            .slots
            .get_mut(id.index as usize)
            .filter(|slot| slot.generation == id.generation)?;
        let texture = slot.texture.take()?;
        slot.generation = slot.generation.wrapping_add(1);
        self.free.push(id.index);
        Some(texture)
    }
}
