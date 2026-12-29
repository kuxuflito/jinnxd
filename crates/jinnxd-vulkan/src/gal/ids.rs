//! Dense resource ids: the index of a resource's entry in the render thread's
//! table and the generation of the resource occupying it. Commands and caches
//! compare ids as plain data; a recycled index carries a new generation, so a
//! cached id never matches the resource that replaced it.
use std::{fmt, hash::Hash, marker::PhantomData, sync::Mutex};

#[repr(C)]
pub struct ResourceId<K> {
    index: u32,
    generation: u32,
    kind: PhantomData<fn() -> K>,
}
impl<K> ResourceId<K> {
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
    pub(crate) fn generation(self) -> u32 {
        self.generation
    }
}
impl<K> Clone for ResourceId<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for ResourceId<K> {}
impl<K> PartialEq for ResourceId<K> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}
impl<K> Eq for ResourceId<K> {}
impl<K> Hash for ResourceId<K> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (u64::from(self.generation) << 32 | u64::from(self.index)).hash(state);
    }
}
impl<K> fmt::Debug for ResourceId<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.index, self.generation)
    }
}

/// The resource kinds, which keep ids of different tables apart.
pub(super) mod kind {
    pub enum Buffer {}
    pub enum Texture {}
    pub enum TextureView {}
    pub enum Sampler {}
    pub enum Program {}
    pub enum BufferView {}
    pub enum ResourceArray {}
    pub enum BufferTexture {}
}
/// The id of a renderer buffer.
pub type BufferHandle = ResourceId<kind::Buffer>;
pub type TextureId = ResourceId<kind::Texture>;
pub type TextureViewId = ResourceId<kind::TextureView>;
pub(crate) type SamplerId = ResourceId<kind::Sampler>;
pub type ProgramId = ResourceId<kind::Program>;
pub type BufferViewId = ResourceId<kind::BufferView>;
pub type ResourceArrayId = ResourceId<kind::ResourceArray>;
pub type BufferTextureId = ResourceId<kind::BufferTexture>;

/// The ids of one kind. Creation and release are cold; ids are issued on the
/// GPU thread, background threads and the render thread and recycled on the
/// render thread, so the free list is shared behind a lock.
///
/// The id rule: an index is issued again only after the render thread ran the
/// deletion of the resource that held it (`recycle`). Every command naming a
/// generation, whether it reaches the render thread through the ring, the
/// foreign queue or a texture action's own creations, therefore runs before
/// any command naming a later generation of that index, and each table sees
/// an index's generations in increasing order.
pub(super) struct IdAllocator<K> {
    state: Mutex<AllocatorState>,
    kind: PhantomData<fn() -> K>,
}
#[derive(Default)]
struct AllocatorState {
    /// The generation each index carries next.
    generations: Vec<u32>,
    free: Vec<u32>,
}
impl<K> Default for IdAllocator<K> {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            kind: PhantomData,
        }
    }
}
impl<K> IdAllocator<K> {
    pub(super) fn allocate(&self) -> ResourceId<K> {
        let mut state = self.state.lock().unwrap();
        let index = match state.free.pop() {
            Some(index) => index,
            None => {
                let index = u32::try_from(state.generations.len()).expect("GAL ids exhausted");
                state.generations.push(0);
                index
            }
        };
        ResourceId {
            index,
            generation: state.generations[index as usize],
            kind: PhantomData,
        }
    }
    /// Returns `id`'s index for reuse once the render thread ran its
    /// deletion (see the id rule above). A repeated release, or the release
    /// of an id this allocator never issued, leaves the allocator unchanged.
    pub(super) fn recycle(&self, id: ResourceId<K>) {
        let mut state = self.state.lock().unwrap();
        let Some(generation) = state.generations.get_mut(id.index as usize) else {
            return;
        };
        if *generation != id.generation {
            return;
        }
        *generation = generation.wrapping_add(1);
        state.free.push(id.index);
    }
}
