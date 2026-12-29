//! The host descriptor tables: the textures and samplers registered in each texture and sampler
//! pool, as the executor reads them. The game registers on its threads, and each change reaches
//! the executor in submission order (`Work::Descriptors`), so a submission's draws read the
//! registrations made before the game submitted it, as the console's GPU, which runs the
//! submission right away, reads the pool's descriptors. The executor owns the tables: a draw
//! reads them without a lock.
mod ended;
mod snapshot;
pub(crate) use snapshot::DescriptorSnapshot;

use super::{images::AccessImageId, sampler::SamplerState, texture::Registration};
use jinnxd_shader::TextureShape;
use jinnxd_vulkan::driver::{BufferViewIndex, DriverRange, SamplerIndex, ViewIndex};

/// A change to the descriptor tables.
pub(crate) enum DescriptorChange {
    AddTexturePool {
        id: u32,
        slots: usize,
    },
    ReleaseTexturePool(u32),
    RegisterTexture {
        pool: u32,
        slot: u32,
        registration: Registration,
    },
    AddSamplerPool {
        id: u32,
        slots: usize,
    },
    ReleaseSamplerPool(u32),
    RegisterSampler {
        pool: u32,
        slot: u32,
        state: SamplerState,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorPool {
    Textures(u32),
    Samplers(u32),
}

impl DescriptorChange {
    /// The changed slot, or the whole pool when its allocation changes.
    pub(crate) fn target(&self) -> (DescriptorPool, Option<u32>) {
        match *self {
            Self::RegisterTexture { pool, slot, .. } => {
                (DescriptorPool::Textures(pool), Some(slot))
            }
            Self::RegisterSampler { pool, slot, .. } => {
                (DescriptorPool::Samplers(pool), Some(slot))
            }
            Self::AddTexturePool { id, .. } | Self::ReleaseTexturePool(id) => {
                (DescriptorPool::Textures(id), None)
            }
            Self::AddSamplerPool { id, .. } | Self::ReleaseSamplerPool(id) => {
                (DescriptorPool::Samplers(id), None)
            }
        }
    }
}

/// A registered sampler, and the host samplers draws resolved for it, by [`SamplerVariant`].
/// The host keeps its samplers for the executor's life, so a resolution stands while the
/// registration does.
#[derive(Clone, Copy)]
pub(crate) struct RegisteredSampler {
    pub(crate) state: SamplerState,
    pub(crate) resolved: [Option<SamplerIndex>; SamplerVariant::COUNT],
}
/// Which host sampler of a registered sampler a binding takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SamplerVariant {
    /// The sampler as the game made it.
    Own,
    /// The sampler with the Texture filtering level where it takes it, for textures that take it
    /// (`jinnxd_shader::anisotropy`).
    Forced,
}
impl SamplerVariant {
    const COUNT: usize = 2;
}
/// A registered texture, and the views draws last resolved for it.
#[derive(Clone)]
pub(crate) struct RegisteredTexture {
    pub(crate) registration: Registration,
    pub(crate) resolved: ResolvedViews,
}
/// A registration's resolved image and texel buffer views: one view per `(usage, shape)` and per
/// `(texel usage, format)`, released when the registration or its resolution drops.
#[derive(Clone, Default)]
pub(crate) struct ResolvedViews {
    views: smallvec::SmallVec<[ResolvedView; 2]>,
    texels: smallvec::SmallVec<[(ash::vk::BufferUsageFlags, ResolvedTexelBuffer); 1]>,
}
/// A buffer texture registration's host texel buffer view.
#[derive(Clone, Copy)]
pub(crate) struct ResolvedTexelBuffer {
    pub(crate) key: TexelViewKey,
    pub(crate) view: BufferViewIndex,
}
/// What a texel buffer view shows: `range` as `format`, made when the buffer index of `range`
/// had been freed `buffer_releases` times. A view whose key matches the one a binding needs
/// shows the same bytes, since its buffer index was not given to another buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TexelViewKey {
    pub(crate) buffer_releases: u32,
    pub(crate) format: ash::vk::Format,
    pub(crate) range: DriverRange,
}
impl ResolvedViews {
    /// The cached texel view matching `usage` and `key`, if present.
    pub(crate) fn find_texel(
        &self,
        usage: ash::vk::BufferUsageFlags,
        key: TexelViewKey,
    ) -> Option<BufferViewIndex> {
        let storage = usage.contains(ash::vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER);
        self.texels.iter().find_map(|&(entry_usage, resolved)| {
            (entry_usage.contains(ash::vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER) == storage
                && resolved.key == key)
                .then_some(resolved.view)
        })
    }
    /// Stores `resolved` for `usage` and its format, returning any stale view replaced for the
    /// same `(usage, format)` pair.
    pub(crate) fn insert_texel(
        &mut self,
        usage: ash::vk::BufferUsageFlags,
        resolved: ResolvedTexelBuffer,
    ) -> Option<BufferViewIndex> {
        let storage = usage.contains(ash::vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER);
        if let Some(entry) = self.texels.iter_mut().find(|(entry_usage, existing)| {
            entry_usage.contains(ash::vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER) == storage
                && existing.key.format == resolved.key.format
        }) {
            let previous = entry.1.view;
            entry.1 = resolved;
            return Some(previous);
        }
        self.texels.push((usage, resolved));
        None
    }
    /// The cached image view matching `(usage, shape)`, if present.
    pub(crate) fn find_view(
        &self,
        usage: ViewUsage,
        shape: Option<TextureShape>,
    ) -> Option<&ResolvedView> {
        self.views
            .iter()
            .find(|resolved| resolved.usage == usage && resolved.shape == shape)
    }
    /// Stores `resolved` for its `(usage, shape)`.
    pub(crate) fn insert_view(&mut self, resolved: ResolvedView) {
        self.views.push(resolved);
    }
    /// Moves every resolved image view and texel buffer view into the dropped lists.
    pub(crate) fn drop_into(
        self,
        views: &mut Vec<ViewIndex>,
        buffer_views: &mut Vec<BufferViewIndex>,
    ) {
        views.extend(
            self.views
                .into_iter()
                .filter_map(|resolved| resolved.view.map(|(view, _)| view)),
        );
        buffer_views.extend(self.texels.into_iter().map(|(_, texel)| texel.view));
    }
}
/// A registration's view for a shader's dimensions and usage: none for incompatible
/// dimensions. It stands until the registration changes or the surface it shows changes its
/// host image: a rebacking or an absorption drops it (`DescriptorTables::drop_resolution`).
#[derive(Clone)]
pub(crate) struct ResolvedView {
    pub(crate) shape: Option<TextureShape>,
    pub(crate) usage: ViewUsage,
    /// The view in the driver's table and the subresources it reaches.
    pub(crate) view: Option<(ViewIndex, ash::vk::ImageSubresourceRange)>,
    /// The access image a storage view shows in place of the surface.
    pub(crate) access: Option<AccessImageId>,
    /// The sampler variant a combined binding of the sampled view takes.
    pub(crate) sampler: SamplerVariant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ViewUsage {
    Sampled,
    Storage(rspirv::spirv::ImageFormat),
}

/// Each texture and sampler pool's slots, by pool id.
#[derive(Default)]
pub(crate) struct DescriptorTables {
    textures: Vec<Option<Box<[Option<RegisteredTexture>]>>>,
    samplers: Vec<Option<Box<[Option<RegisteredSampler>]>>>,
    /// The views of resolutions that changes dropped, for the driver's table to release.
    pub(crate) dropped_views: Vec<ViewIndex>,
    /// The texel buffer views of resolutions that changes dropped, for the driver's table to
    /// release.
    pub(crate) dropped_buffer_views: Vec<BufferViewIndex>,
    /// The registrations dropped with their images, until the game makes their textures again.
    pub(crate) ended: ended::EndedRegistrations,
}
impl DescriptorTables {
    pub(crate) fn apply(&mut self, change: DescriptorChange) {
        match change {
            DescriptorChange::AddTexturePool { id, .. }
            | DescriptorChange::ReleaseTexturePool(id) => {
                self.ended.remove_pool(id);
                if let Some(replaced) = slot_of(&mut self.textures, id).take() {
                    for registered in Vec::from(replaced).into_iter().flatten() {
                        registered
                            .resolved
                            .drop_into(&mut self.dropped_views, &mut self.dropped_buffer_views);
                    }
                }
                if let DescriptorChange::AddTexturePool { slots, .. } = change {
                    *slot_of(&mut self.textures, id) = Some(vec![None; slots].into_boxed_slice());
                }
            }
            DescriptorChange::RegisterTexture {
                pool,
                slot,
                registration,
            } => {
                self.drop_resolution(pool, slot);
                self.ended.remove((pool, slot));
                set(
                    &mut self.textures,
                    pool,
                    slot,
                    RegisteredTexture {
                        registration,
                        resolved: ResolvedViews::default(),
                    },
                )
            }
            DescriptorChange::AddSamplerPool { id, slots } => {
                *slot_of(&mut self.samplers, id) = Some(vec![None; slots].into_boxed_slice());
            }
            DescriptorChange::ReleaseSamplerPool(id) => *slot_of(&mut self.samplers, id) = None,
            DescriptorChange::RegisterSampler { pool, slot, state } => {
                let registered = RegisteredSampler {
                    state,
                    resolved: [None; SamplerVariant::COUNT],
                };
                set(&mut self.samplers, pool, slot, registered);
            }
        }
    }
    /// The texture registered at `slot` of texture pool `pool`.
    pub(crate) fn texture(&self, pool: u32, slot: u32) -> Option<Registration> {
        Some(slot_entry(&self.textures, pool, slot)?.registration)
    }
    /// The texture registered at `slot` of texture pool `pool`, with its resolved view.
    pub(crate) fn texture_mut(&mut self, pool: u32, slot: u32) -> Option<&mut RegisteredTexture> {
        self.textures
            .get_mut(pool as usize)?
            .as_mut()?
            .get_mut(slot as usize)?
            .as_mut()
    }
    /// Drops the views resolved for slot `slot` of texture pool `pool`; the next draw that binds
    /// the slot by handle resolves it again.
    pub(crate) fn drop_resolution(&mut self, pool: u32, slot: u32) {
        if let Some(resolved) = self
            .texture_mut(pool, slot)
            .map(|registered| std::mem::take(&mut registered.resolved))
        {
            resolved.drop_into(&mut self.dropped_views, &mut self.dropped_buffer_views);
        }
    }
    /// The registered slots of texture pool `pool`, each with the image id it names.
    pub(crate) fn registered_images(&self, pool: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.textures
            .get(pool as usize)
            .and_then(Option::as_ref)
            .into_iter()
            .flat_map(|slots| slots.iter().enumerate())
            .filter_map(|(slot, registered)| {
                Some((slot as u32, registered.as_ref()?.registration.texture.image))
            })
    }
    /// The sampler registered at `slot` of sampler pool `pool`.
    pub(crate) fn sampler(&self, pool: u32, slot: u32) -> Option<SamplerState> {
        Some(slot_entry(&self.samplers, pool, slot)?.state)
    }
    /// The sampler registered at `slot` of sampler pool `pool`, with its resolved sampler.
    pub(crate) fn sampler_mut(&mut self, pool: u32, slot: u32) -> Option<&mut RegisteredSampler> {
        self.samplers
            .get_mut(pool as usize)?
            .as_mut()?
            .get_mut(slot as usize)?
            .as_mut()
    }
    /// Drops the registrations of the textures whose image ids `released` holds, sorted, into
    /// `ended`, and returns each one's pool and slot.
    pub(crate) fn drop_textures_of(&mut self, released: &[u32]) -> Vec<(u32, u32)> {
        let mut dropped = Vec::new();
        for (pool, slots) in self.textures.iter_mut().enumerate() {
            for (slot, entry) in slots
                .iter_mut()
                .flat_map(|slots| slots.iter_mut().enumerate())
            {
                let named = |registered: &mut RegisteredTexture| {
                    released
                        .binary_search(&registered.registration.texture.image)
                        .is_ok()
                };
                if let Some(registered) = entry.take_if(named) {
                    registered
                        .resolved
                        .drop_into(&mut self.dropped_views, &mut self.dropped_buffer_views);
                    let slot = (pool as u32, slot as u32);
                    self.ended.insert(slot, registered.registration);
                    dropped.push(slot);
                }
            }
        }
        dropped
    }
    /// The slots of texture pool `texture` and of sampler pool `sampler`; zero for no pool.
    pub(crate) fn lengths(&self, texture: Option<u32>, sampler: Option<u32>) -> (u32, u32) {
        (
            length(&self.textures, texture),
            length(&self.samplers, sampler),
        )
    }
}

fn slot_of<T>(pools: &mut Vec<Option<T>>, id: u32) -> &mut Option<T> {
    let index = id as usize;
    if pools.len() <= index {
        pools.resize_with(index + 1, || None);
    }
    &mut pools[index]
}
/// Stores `value` at `slot` of pool `pool`; the game's call checked the slot against the pool.
fn set<T>(pools: &mut [Option<Box<[Option<T>]>>], pool: u32, slot: u32, value: T) {
    if let Some(Some(slots)) = pools.get_mut(pool as usize)
        && let Some(entry) = slots.get_mut(slot as usize)
    {
        *entry = Some(value);
    }
}
fn slot_entry<T>(pools: &[Option<Box<[Option<T>]>>], pool: u32, slot: u32) -> Option<&T> {
    pools
        .get(pool as usize)?
        .as_ref()?
        .get(slot as usize)?
        .as_ref()
}
fn length<T>(pools: &[Option<Box<[Option<T>]>>], pool: Option<u32>) -> u32 {
    pool.and_then(|pool| pools.get(pool as usize)?.as_ref())
        .map_or(0, |slots| slots.len() as u32)
}
