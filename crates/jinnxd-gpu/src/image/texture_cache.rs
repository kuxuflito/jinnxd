//! The textures of one process by memory range, their
//! lookup and creation, and the unmapping of their memory.
use super::{
    Texture, TextureContext, TextureId, TextureShared,
    auto_delete_cache::AutoDeleteCache,
    released_textures::{ReleasedLookup, ReleasedTextures},
    texture_arena::TextureArena,
    texture_compatibility::{
        self as compatibility, TextureMatchQuality, TextureSearchFlags, TextureViewCompatibility,
    },
    texture_group::TextureIncompatibleOverlap,
};
use crate::{
    GpuAddressSpace, MapError, TextureDescriptor, TextureDescriptorError, TextureInfo,
    TextureScaleMode, TextureTarget, memory::UnmapEventArgs,
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestMemoryError, MultiRange, MultiRangeList};
use jinnxd_texture::{LayoutError, TextureLayout};
use jinnxd_vulkan::{
    gal::ThreadedRenderer,
    graphics::{ImageHelperKind, ImageResidency},
};
use std::{
    collections::{HashMap, HashSet, TryReserveError},
    fmt,
    sync::{Arc, Mutex, RwLock},
};

const GIB: u64 = 1024 * 1024 * 1024;
const OVERLAPS_BUFFER_INITIAL_CAPACITY: usize = 10;
const OVERLAPS_BUFFER_MAX_CAPACITY: usize = 10_000;

#[derive(Debug)]
pub enum TextureCacheError {
    /// The request exceeds what the host supports at all.
    HostLimit,
    /// Host memory for texture data could not be allocated.
    HostMemory,
    InvalidMaximumId,
    Allocation(TryReserveError),
    Descriptor(TextureDescriptorError),
    Layout(LayoutError),
    Mapping(MapError),
    Memory(GuestMemoryError),
    Buffer(crate::BufferCacheError),
    Sampler(crate::SamplerError),
    /// Boxed: the renderer error is large and its path cold.
    Native(Box<jinnxd_vulkan::Error>),
    SharedNative(Arc<jinnxd_vulkan::Error>),
    MissingHostTexture,
    MissingGroup,
    /// The texture left the cache; an id kept without a reference names it.
    ReleasedTexture,
    MissingImageHelper(ImageHelperKind),
    Unsupported(&'static str),
}
impl fmt::Display for TextureCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostLimit => f.write_str("guest texture host storage limit exceeded"),
            Self::HostMemory => f.write_str("guest texture host memory allocation failed"),
            Self::InvalidMaximumId => f.write_str("invalid texture pool maximum ID"),
            Self::Allocation(e) => write!(f, "guest texture metadata allocation: {e}"),
            Self::Descriptor(e) => write!(f, "guest texture descriptor: {e}"),
            Self::Layout(e) => write!(f, "guest texture layout: {e}"),
            Self::Mapping(e) => write!(f, "guest texture mapping: {e}"),
            Self::Memory(e) => write!(f, "guest texture memory: {e}"),
            Self::Buffer(e) => write!(f, "guest texture buffer: {e}"),
            Self::Sampler(e) => write!(f, "guest texture sampler: {e}"),
            Self::Native(e) => write!(f, "guest texture native resource: {e}"),
            Self::SharedNative(e) => write!(f, "guest texture native resource: {e}"),
            Self::MissingHostTexture => f.write_str("texture has no host data"),
            Self::MissingGroup => f.write_str("texture has no group"),
            Self::ReleasedTexture => f.write_str("texture was released"),
            Self::MissingImageHelper(kind) => write!(f, "image helper {kind:?} is not ready"),
            Self::Unsupported(e) => write!(f, "unsupported guest texture: {e}"),
        }
    }
}
impl std::error::Error for TextureCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Descriptor(error) => Some(error),
            Self::Layout(error) => Some(error),
            Self::Mapping(error) => Some(error),
            Self::Memory(error) => Some(error),
            Self::Buffer(error) => Some(error),
            Self::Sampler(error) => Some(error),
            Self::Native(error) => Some(error.as_ref()),
            Self::SharedNative(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}
macro_rules! error_from {
    ($kind:ty, $variant:ident) => {
        impl From<$kind> for TextureCacheError {
            fn from(error: $kind) -> Self {
                Self::$variant(error)
            }
        }
    };
}
error_from!(TryReserveError, Allocation);
error_from!(TextureDescriptorError, Descriptor);
error_from!(LayoutError, Layout);
error_from!(MapError, Mapping);
error_from!(GuestMemoryError, Memory);
error_from!(crate::BufferCacheError, Buffer);
error_from!(crate::SamplerError, Sampler);
impl From<jinnxd_vulkan::Error> for TextureCacheError {
    #[cold]
    fn from(error: jinnxd_vulkan::Error) -> Self {
        Self::Native(Box::new(error))
    }
}
error_from!(Arc<jinnxd_vulkan::Error>, SharedNative);

/// The layout of a texture, or `None` for geometry no texture can have.
#[inline(never)]
fn texture_layout(info: &TextureInfo) -> Result<Option<Arc<TextureLayout>>, TextureCacheError> {
    match info
        .layout_descriptor()
        .map_err(TextureCacheError::from)
        .and_then(|descriptor| Ok(TextureLayout::new(descriptor)?))
    {
        Ok(layout) => Ok(Some(Arc::new(layout))),
        Err(
            TextureCacheError::Layout(LayoutError::InvalidGeometry)
            | TextureCacheError::Descriptor(TextureDescriptorError::Layout(
                LayoutError::InvalidGeometry,
            )),
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

fn upscale_compatible(info: &TextureInfo, with_upscale: bool) -> TextureScaleMode {
    if matches!(
        info.target,
        TextureTarget::Texture2D
            | TextureTarget::Texture2DArray
            | TextureTarget::Texture2DMultisample
    ) && !info.format.is_compressed()
    {
        return if upscale_safe(info) {
            if with_upscale {
                TextureScaleMode::Scaled
            } else {
                TextureScaleMode::Eligible
            }
        } else {
            TextureScaleMode::Undesired
        };
    }
    TextureScaleMode::Blacklisted
}

/// Selects scaling candidates by mip count, dimensions, alignment and format.
fn upscale_safe(info: &TextureInfo) -> bool {
    if info.levels > 3 || info.width < 8 || info.height < 8 {
        return false;
    }
    let width_alignment = (if info.is_linear {
        compatibility::STRIDE_ALIGNMENT
    } else {
        compatibility::GOB_ALIGNMENT
    }) / i32::from(info.format.bytes_per_block);
    let align_up = |value: i32| (value + width_alignment - 1) / width_alignment * width_alignment;
    let align_down = |value: i32| value / width_alignment * width_alignment;
    if !(info.format.format.is_depth_or_stencil() || info.format.components == 1)
        && align_up(info.width) == align_up(info.height)
    {
        return false;
    }
    if info.height < 360 {
        let aspect_width = ((info.height as f32 / 9.0) * 16.0).ceil() as i32;
        if info.width >= align_down(aspect_width) && info.width <= align_up(aspect_width) {
            return false;
        }
    }
    info.width != info.height.wrapping_mul(info.height)
}

/// The smallest width in the same GOB that
/// still covers `minimum_width`.
pub(crate) fn minimum_width_in_gob(
    width: i32,
    minimum_width: i32,
    bytes_per_pixel: i32,
    is_linear: bool,
) -> i32 {
    if is_linear || minimum_width as u32 >= width as u32 {
        return width;
    }
    let alignment = 64 / bytes_per_pixel;
    let width_aligned = (width + alignment - 1) / alignment * alignment;
    (width_aligned - alignment + 1).clamp(minimum_width, width_aligned)
}

fn should_discard(discard: bool, info: &TextureInfo, size_hint: Option<[i32; 2]>) -> bool {
    discard
        && info.depth_or_layers == 1
        && size_hint.is_some_and(|[width, height]| info.width <= width && info.height <= height)
}

/// The CPU address of the first mapped page of `size` bytes at `address`:
/// the base address the cache keys a texture over them by.
fn translate_first_mapped(maps: &GpuAddressSpace, address: u64, size: u64) -> Option<u64> {
    maps.cpu_runs(address, address.saturating_add(size))
        .find_map(|run| run.cpu_address)
}

/// A view-compatible overlap and the position of the new texture in it.
#[derive(Clone, Copy)]
struct OverlapInfo {
    compatibility: TextureViewCompatibility,
    first_layer: i32,
    first_level: i32,
}

/// What a texture lookup asks for, once its memory range is known.
struct Request<'a> {
    owner: &'a crate::host_sync::SyncRegistry,
    info: TextureInfo,
    layout: Arc<TextureLayout>,
    range: MultiRange,
    flags: TextureSearchFlags,
    scale_mode: TextureScaleMode,
    /// How device memory backs the host image of a new storage texture.
    residency: ImageResidency,
    size_hint: Option<[i32; 2]>,
}

/// The textures overlapping a lookup, with their view compatibility. The
/// lists are the cache's scratch, returned to it when the lookup ends.
struct Overlaps {
    textures: Vec<TextureId>,
    info: Vec<OverlapInfo>,
    fully_compatible: usize,
    preferred: Option<usize>,
}

/// The overlaps of a new texture, sorted: the first `view_compatible` become
/// its views or copy into it.
struct ClassifiedOverlaps {
    view_compatible: usize,
    set_data: bool,
    has_layer_views: bool,
    has_mip_views: bool,
    incompatible_overlaps: Vec<TextureIncompatibleOverlap>,
}

/// What the mapping thread reaches of a process's texture cache: the
/// textures by memory range and those that were partially mapped.
pub(crate) struct TextureCacheShared {
    context: Arc<TextureContext>,
    textures: RwLock<MultiRangeList<TextureShared>>,
    partially_mapped: Mutex<HashMap<TextureId, Arc<TextureShared>>>,
}

/// Texture cache owned by the GPU thread with the process's
/// buffer cache: the textures, lookups and creation, the auto-delete cache
/// and the overlap scratch lists.
pub(crate) struct TextureCache {
    shared: Arc<TextureCacheShared>,
    pub(super) arena: TextureArena,
    pub(super) auto_delete: AutoDeleteCache,
    released: ReleasedTextures,
    /// Converted texture data by content, for textures created again.
    pub(super) conversions: crate::texture_upload::ConversionCache,
    overlaps: Vec<TextureId>,
    overlap_info: Vec<OverlapInfo>,
    /// Scratch for range list lookups.
    overlap_items: Vec<Arc<TextureShared>>,
    /// The GPU addresses of textures too large for the device, each logged
    /// once.
    unfit: HashSet<u64>,
    /// The sparse-resident textures, which copies of their blocks find by
    /// GPU address; ids of deleted textures leave at the next search.
    pub(super) sparse: Vec<TextureId>,
}

impl TextureCacheShared {
    /// Handles unmapping on the mapping thread before the page table changes.
    /// After the change, two kinds of texture are invalidated and have
    /// their pool entries look them up again: those whose memory the changed
    /// range mapped, and partially mapped ones whose GPU range the change
    /// overlaps, whose unmapped parts no memory overlap finds. A partially
    /// mapped texture is translated from its creation address or from a
    /// pool entry's, so the translation of any other one reads no page the
    /// change wrote.
    pub(crate) fn memory_unmapped(
        self: &Arc<Self>,
        sender: &GpuAddressSpace,
        e: &mut UnmapEventArgs,
    ) {
        let unmapped = sender
            .physical_regions(e.address, e.size)
            .expect("texture unmap physical-region allocation failed for a validated GPU range");
        let mut overlaps = Vec::new();
        self.textures
            .read()
            .unwrap()
            .find_overlaps(&unmapped, &mut overlaps);
        for texture in &overlaps {
            texture.unmapped(&unmapped);
        }
        if overlaps.is_empty() && self.partially_mapped.lock().unwrap().is_empty() {
            return;
        }
        let cache = Arc::downgrade(self);
        let changed = e.address..e.address.saturating_add(e.size);
        e.add_remap_action(move || {
            let Some(cache) = cache.upgrade() else {
                return;
            };
            let textures = {
                let mut partially_mapped = cache.partially_mapped.lock().unwrap();
                let mut textures: Vec<_> = partially_mapped
                    .values()
                    .filter(|texture| {
                        texture.gpu_range_overlaps(&changed)
                            && overlaps.iter().all(|overlap| overlap.id() != texture.id())
                    })
                    .cloned()
                    .collect();
                for texture in overlaps {
                    partially_mapped.insert(texture.id(), texture.clone());
                    textures.push(texture);
                }
                textures
            };
            for texture in textures {
                texture.update_pool_mappings();
            }
        });
    }
}

impl TextureCache {
    pub(crate) fn new(
        renderer: ThreadedRenderer,
        memory: RetainedProcessMemory,
        sync: Arc<crate::host_sync::SyncState>,
        address_stores: Arc<crate::buffers::AddressStores>,
        res_scale: crate::render_scale::RenderScale,
        cpu_memory_size: u64,
        conversion: crate::TextureConversion,
    ) -> Self {
        let maximum_gpu_memory = renderer.device().capabilities().device_memory;
        let helpers = renderer.image_helpers().collect();
        let mut auto_delete = AutoDeleteCache::default();
        let budget = auto_delete.initialize(cpu_memory_size, maximum_gpu_memory);
        log::info!(target: "Gpu", "AutoDelete Cache Allocated VRAM : {} GiB", budget / GIB);
        Self {
            shared: Arc::new(TextureCacheShared {
                context: Arc::new(TextureContext::new(
                    renderer,
                    memory,
                    sync,
                    address_stores,
                    helpers,
                    res_scale,
                    conversion,
                )),
                textures: RwLock::new(MultiRangeList::default()),
                partially_mapped: Mutex::new(HashMap::new()),
            }),
            arena: TextureArena::default(),
            auto_delete,
            released: ReleasedTextures::new(budget),
            conversions: crate::texture_upload::ConversionCache::new(budget),
            overlaps: Vec::with_capacity(OVERLAPS_BUFFER_INITIAL_CAPACITY),
            overlap_info: Vec::with_capacity(OVERLAPS_BUFFER_INITIAL_CAPACITY),
            overlap_items: Vec::with_capacity(OVERLAPS_BUFFER_INITIAL_CAPACITY),
            unfit: HashSet::new(),
            sparse: Vec::new(),
        }
    }

    pub(crate) fn shared(&self) -> &Arc<TextureCacheShared> {
        &self.shared
    }

    pub(crate) fn context(&self) -> &Arc<TextureContext> {
        &self.shared.context
    }

    /// The texture `id` names, or `None` once it left the cache.
    pub(crate) fn get(&self, id: TextureId) -> Option<&Texture> {
        self.arena.get(id)
    }

    pub(crate) fn get_mut(&mut self, id: TextureId) -> Option<&mut Texture> {
        self.arena.get_mut(id)
    }

    /// The texture `id` names, for an operation that needs it.
    pub(crate) fn texture(&self, id: TextureId) -> Result<&Texture, TextureCacheError> {
        self.arena.get(id).ok_or(TextureCacheError::ReleasedTexture)
    }

    pub(crate) fn texture_mut(&mut self, id: TextureId) -> Result<&mut Texture, TextureCacheError> {
        self.arena
            .get_mut(id)
            .ok_or(TextureCacheError::ReleasedTexture)
    }

    pub(crate) fn res_scale(&self) -> f32 {
        self.context().res_scale()
    }

    /// The overlap lists, taken from the cache for one lookup.
    fn take_overlaps(&mut self) -> Overlaps {
        Overlaps {
            textures: std::mem::take(&mut self.overlaps),
            info: std::mem::take(&mut self.overlap_info),
            fully_compatible: 0,
            preferred: None,
        }
    }

    /// Returns the overlap lists of a finished lookup, emptied.
    fn restore_overlaps(&mut self, mut overlaps: Overlaps) {
        overlaps.textures.clear();
        overlaps.textures.shrink_to(OVERLAPS_BUFFER_MAX_CAPACITY);
        overlaps.info.clear();
        self.overlaps = overlaps.textures;
        self.overlap_info = overlaps.info;
    }

    /// The ids of the textures overlapping `range`, into `output`.
    pub(super) fn find_overlaps(&mut self, range: &MultiRange, output: &mut Vec<TextureId>) {
        let mut items = std::mem::take(&mut self.overlap_items);
        self.shared
            .textures
            .read()
            .unwrap()
            .find_overlaps(range, &mut items);
        output.clear();
        output.extend(items.iter().map(|item| item.id()));
        items.clear();
        items.shrink_to(OVERLAPS_BUFFER_MAX_CAPACITY);
        self.overlap_items = items;
    }

    pub(crate) fn lift(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        let evicted = match entry.cache_node {
            Some(node) => self.auto_delete.lift(&mut self.arena, node),
            None => {
                entry.reference_count += 1;
                self.auto_delete.add(&mut self.arena, texture)
            }
        };
        self.release_evicted(evicted, owner)
    }

    fn add(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        self.texture_mut(texture)?.reference_count += 1;
        let evicted = self.auto_delete.add(&mut self.arena, texture);
        self.release_evicted(evicted, owner)
    }

    /// Releases an evicted texture after it has left the auto-delete list.
    fn release_evicted(
        &mut self,
        evicted: Option<TextureId>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let Some(oldest) = evicted else {
            return Ok(());
        };
        if !self.check_modified(oldest, false)? {
            // A texture leaving the cache is flushed, untracked: other
            // overlapping textures are expected to have newer data.
            self.synchronize_dependents(oldest, owner)?;
            self.flush_modified(oldest, false)?;
        }
        self.decrement_reference_count(oldest)?;
        Ok(())
    }

    /// Removes an auto-delete entry and releases its reference.
    fn remove(&mut self, texture: TextureId, flush: bool) -> Result<bool, TextureCacheError> {
        if self
            .get(texture)
            .is_none_or(|entry| entry.cache_node.is_none())
        {
            return Ok(false);
        }
        if flush {
            self.flush_modified(texture, false)?;
        }
        self.auto_delete.remove(&mut self.arena, texture);
        self.decrement_reference_count(texture)
    }

    /// The texture a pool released under `descriptor`, while it is kept
    /// and valid.
    pub(crate) fn find_released(
        &mut self,
        descriptor: &TextureDescriptor,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        match self.released.find(&mut self.arena, descriptor) {
            ReleasedLookup::Found(texture) => Ok(Some(texture)),
            ReleasedLookup::Ended(texture) => {
                self.decrement_reference_count(texture)?;
                Ok(None)
            }
            ReleasedLookup::Missing => Ok(None),
        }
    }

    /// Keeps a texture whose only reference a pool released under
    /// `descriptor` (see `released_textures`). A view is counted at the
    /// bytes of the storage it keeps alive.
    pub(crate) fn add_released(
        &mut self,
        texture: TextureId,
        descriptor: TextureDescriptor,
    ) -> Result<(), TextureCacheError> {
        let storage = self.texture(texture)?.view_storage.unwrap_or(texture);
        let host_bytes = self.texture(storage)?.host_bytes();
        let replaced = self
            .released
            .add(&mut self.arena, texture, descriptor, host_bytes);
        self.increment_reference_count(texture)?;
        if let Some(replaced) = replaced {
            self.decrement_reference_count(replaced)?;
        }
        self.end_released_over_bound()
    }

    /// Ends the texture's released entry, if it has one.
    pub(crate) fn remove_released(&mut self, texture: TextureId) -> Result<(), TextureCacheError> {
        if self.released.remove(&mut self.arena, texture) {
            self.decrement_reference_count(texture)?;
        }
        Ok(())
    }

    fn end_released_over_bound(&mut self) -> Result<(), TextureCacheError> {
        while let Some(ended) = self.released.end_over_bound(&mut self.arena) {
            self.decrement_reference_count(ended)?;
        }
        Ok(())
    }

    /// Counts a presented frame: ends the released textures kept for their
    /// full time, then those beyond the bounds once they are old enough.
    pub(crate) fn tick(&mut self) -> Result<(), TextureCacheError> {
        self.released.tick();
        while let Some(ended) = self.released.end_expired(&mut self.arena) {
            self.decrement_reference_count(ended)?;
        }
        self.end_released_over_bound()
    }

    /// Updates the mapping; returns false when another texture compatible with the
    /// new mapping exists.
    pub(crate) fn update_mapping(
        &mut self,
        texture: TextureId,
        range: MultiRange,
    ) -> Result<bool, TextureCacheError> {
        let mut overlaps = self.take_overlaps();
        let result = self.update_mapping_with(&mut overlaps.textures, texture, range);
        self.restore_overlaps(overlaps);
        result
    }

    fn update_mapping_with(
        &mut self,
        overlaps: &mut Vec<TextureId>,
        texture: TextureId,
        range: MultiRange,
    ) -> Result<bool, TextureCacheError> {
        self.find_overlaps(&range, overlaps);
        let entry = self.texture(texture)?;
        for other in overlaps.iter().filter(|other| **other != texture) {
            // A sparse-resident texture coexists with its overlaps.
            let Some(other) = self
                .get(*other)
                .filter(|other| !other.is_sparse_resident() && !entry.is_sparse_resident())
            else {
                continue;
            };
            if entry
                .is_view_compatible(
                    &other.info,
                    &other.range,
                    true,
                    other.layer_size(),
                    TextureSearchFlags::NONE,
                )
                .0
                != TextureViewCompatibility::Incompatible
                || other
                    .is_view_compatible(
                        &entry.info,
                        &range,
                        true,
                        entry.layer_size(),
                        TextureSearchFlags::NONE,
                    )
                    .0
                    != TextureViewCompatibility::Incompatible
            {
                return Ok(false);
            }
        }
        let (shared, item) = (self.shared.clone(), entry.shared.clone());
        let mut textures = shared.textures.write().unwrap();
        textures.remove(&item);
        let result = self.replace_range(texture, range);
        textures.add(item);
        result.map(|()| true)
    }

    /// Invalidates the texture and makes its pool entries look it up again,
    /// as a mapping change over its range does.
    pub(crate) fn update_pool_mappings(&self, texture: TextureId) -> Result<(), TextureCacheError> {
        self.texture(texture)?.shared.update_pool_mappings();
        Ok(())
    }

    /// Whether mapping changes over the texture's GPU range reach it: it is
    /// retained as partially mapped.
    pub(crate) fn is_partially_mapped(&self, texture: TextureId) -> bool {
        self.shared
            .partially_mapped
            .lock()
            .unwrap()
            .contains_key(&texture)
    }

    /// Whether a pool that releases the texture under a descriptor at
    /// `gpu_address` may keep it for that descriptor. A partially mapped
    /// texture without a pool entry is invalidated by mapping changes over
    /// the address it was created at alone.
    pub(crate) fn keeps_released_at(
        &self,
        texture: TextureId,
        gpu_address: u64,
    ) -> Result<bool, TextureCacheError> {
        let entry = self.texture(texture)?;
        Ok(entry.has_one_reference()
            && (entry.shared.gpu_address() == gpu_address || !self.is_partially_mapped(texture)))
    }

    /// Translates the texture's current range, recording
    /// whether part of it is unmapped.
    pub(crate) fn update_partially_mapped(
        &self,
        maps: &GpuAddressSpace,
        address: u64,
        texture: TextureId,
    ) -> Result<MultiRange, TextureCacheError> {
        let entry = self.texture(texture)?;
        let mut partially_mapped = self.shared.partially_mapped.lock().unwrap();
        let range = maps.physical_regions(address, entry.size())?;
        partially_mapped.remove(&texture);
        let unmapped = range.sub_ranges().any(|range| range.is_unmapped());
        if unmapped {
            partially_mapped.insert(texture, entry.shared.clone());
        }
        entry.shared.set_sparse_space(unmapped.then_some(maps));
        Ok(range)
    }

    pub(crate) fn remove_texture_from_cache(&self, texture: TextureId) {
        if let Some(entry) = self.get(texture) {
            self.shared.textures.write().unwrap().remove(&entry.shared);
        }
        self.shared
            .partially_mapped
            .lock()
            .unwrap()
            .remove(&texture);
    }

    /// Finds a single-image texture a buffer copy of `x_count`
    /// by `y_count` elements of `surface` can write directly, unless several
    /// groups match.
    pub(crate) fn find_texture(
        &self,
        maps: &GpuAddressSpace,
        surface: &crate::CopySurface,
        x_count: u32,
        y_count: u32,
    ) -> Option<TextureId> {
        let bpp = surface.bytes_per_pixel as i32;
        let (x_count, y_count) = (x_count as i32, y_count as i32);
        let address = maps.translate(surface.address).ok()?;
        let textures = self.shared.textures.read().unwrap();
        let mut found: Option<&Texture> = None;
        for texture in textures
            .at_base_address(address)
            .filter_map(|item| self.get(item.id()))
        {
            let info = &texture.info;
            let matched =
                if info.depth_or_layers > 1 || info.levels > 1 || info.format.is_compressed() {
                    // Only a single uncompressed 2D image takes direct copies.
                    false
                } else if surface.linear {
                    info.is_linear && info.stride as i32 == surface.pitch && y_count == info.height
                } else {
                    // Widths compare in bytes, as the copy and texture formats can differ.
                    x_count * bpp == info.width * i32::from(info.format.bytes_per_block)
                        && surface.height as i32 == info.height
                        && !info.is_linear
                        && info.gob_blocks_y == surface.gob_y
                        && info.gob_blocks_z == surface.gob_z
                };
            if matched {
                match found {
                    None => found = Some(texture),
                    Some(previous) => {
                        let same_group = match (&previous.group, &texture.group) {
                            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                            _ => false,
                        };
                        if !same_group {
                            // Several textures match; the slow path decides.
                            return None;
                        }
                    }
                }
            }
        }
        found.map(Texture::id)
    }

    /// Finds or creates a texture using the info's layer stride. A given
    /// `range` replaces the translation of the info's GPU address.
    pub(crate) fn find_or_create_texture(
        &mut self,
        maps: Option<&GpuAddressSpace>,
        flags: TextureSearchFlags,
        info: TextureInfo,
        size_hint: Option<[i32; 2]>,
        range: Option<MultiRange>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        let mut layout = None;
        let address = match &range {
            Some(range) => range.sub_range(0).address,
            None => {
                let maps =
                    maps.ok_or(TextureCacheError::Unsupported("texture without a mapping"))?;
                // An unmapped start uses the first mapped page of the texture.
                match maps.translate(info.gpu_address) {
                    Ok(address) => address,
                    Err(_) => {
                        let Some(calculated) = texture_layout(&info)? else {
                            return Ok(None);
                        };
                        let address = translate_first_mapped(
                            maps,
                            info.gpu_address,
                            calculated.guest_size() as u64,
                        );
                        layout = Some(calculated);
                        // A fully unmapped texture has no data.
                        match address {
                            Some(address) => address,
                            None => return Ok(None),
                        }
                    }
                }
            }
        };
        if let Some(texture) = self.find_exact(maps, flags, &info, address, range.as_ref())? {
            if should_discard(
                flags.contains(TextureSearchFlags::DISCARD_DATA),
                &self.texture(texture)?.info,
                size_hint,
            ) {
                self.discard_data(texture)?;
            }
            self.synchronize_memory(texture, owner)?;
            return Ok(Some(texture));
        }
        if flags.contains(TextureSearchFlags::NO_CREATE) {
            return Ok(None);
        }
        let layout = match layout {
            Some(layout) => layout,
            None => match texture_layout(&info)? {
                Some(layout) => layout,
                None => return Ok(None),
            },
        };
        let size = layout.guest_size() as u64;
        let mut partially_mapped = None;
        // A texture over a range the caller gives binds all its memory.
        let mut residency = ImageResidency::Full;
        let range = match range {
            Some(range) => range,
            None => {
                let maps =
                    maps.ok_or(TextureCacheError::Unsupported("texture without a mapping"))?;
                let generation = maps.buffer_mapping_generation();
                let range = maps.physical_regions(info.gpu_address, size)?;
                if range.sub_ranges().any(|range| range.is_unmapped()) {
                    partially_mapped = Some((maps, generation));
                }
                let mapping = match partially_mapped {
                    Some(_) => super::host::RangeMapping::WithHoles,
                    None => super::host::RangeMapping::Whole,
                };
                residency =
                    super::host::residency(self.context(), &info, &layout, mapping, || {
                        maps.is_reserved(info.gpu_address, size)
                    })?;
                range
            }
        };
        if partially_mapped.is_some()
            && !super::host::fits_device(self.context(), &info, &layout, residency)?
        {
            if self.unfit.insert(info.gpu_address) {
                log::warn!(
                    target: "Gpu",
                    "A {}x{}x{} {:?} texture at GPU address {:#x} is larger than the device's memory and samples nothing",
                    info.width,
                    info.height,
                    info.depth_or_layers,
                    info.format.format,
                    info.gpu_address,
                );
            }
            return Ok(None);
        }
        let request = Request {
            owner,
            scale_mode: upscale_compatible(&info, flags.contains(TextureSearchFlags::WITH_UPSCALE)),
            residency,
            info,
            layout,
            range,
            flags,
            size_hint,
        };
        let created =
            self.create_missing_texture(request, partially_mapped.map(|(maps, _)| maps))?;
        // A mapping change whose remap actions ran after the translation
        // above began, before the texture was retained as partially mapped,
        // did not reach it. The mapping generation has a value only between
        // changes and advances after each one's remap actions.
        if let Some((maps, generation)) = partially_mapped
            && (generation.is_none() || maps.buffer_mapping_generation() != generation)
        {
            self.update_pool_mappings(created)?;
        }
        if residency == ImageResidency::Sparse {
            self.adopt_block_copies(created)?;
        }
        Ok(Some(created))
    }

    /// Creates a texture or a view of an overlapping one and adds it to the cache.
    #[cold]
    #[inline(never)]
    /// `partially_mapped` is the address space that left part of the range
    /// unmapped, if one did.
    fn create_missing_texture(
        &mut self,
        mut request: Request<'_>,
        partially_mapped: Option<&GpuAddressSpace>,
    ) -> Result<TextureId, TextureCacheError> {
        let (flags, owner) = (request.flags, request.owner);
        let mut overlaps = self.view_overlaps(&request);
        let mut result = self
            .create_or_view(&mut request, &mut overlaps)
            .and_then(|texture| {
                // Pools manage sampler textures; the auto-delete cache all others.
                let added = if flags.contains(TextureSearchFlags::FOR_SAMPLER) {
                    Ok(())
                } else {
                    self.add(texture, owner)
                };
                let item = self.texture(texture)?.shared.clone();
                self.shared.textures.write().unwrap().add(item.clone());
                if let Some(space) = partially_mapped {
                    item.set_sparse_space(Some(space));
                    self.shared
                        .partially_mapped
                        .lock()
                        .unwrap()
                        .insert(texture, item);
                }
                added.map(|()| texture)
            });
        for &overlap in &overlaps.textures {
            if let Err(error) = self.decrement_reference_count(overlap)
                && result.is_ok()
            {
                result = Err(error);
            }
        }
        self.restore_overlaps(overlaps);
        result
    }

    /// A texture at `address` with the same parameters and memory, the most
    /// recently modified one when several match.
    fn find_exact(
        &self,
        maps: Option<&GpuAddressSpace>,
        flags: TextureSearchFlags,
        info: &TextureInfo,
        address: u64,
        range: Option<&MultiRange>,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        let textures = self.shared.textures.read().unwrap();
        let mut texture: Option<&Texture> = None;
        let mut best_sequence = 0i64;
        for overlap in textures
            .at_base_address(address)
            .filter_map(|item| self.get(item.id()))
        {
            if overlap.is_exact_match(info, flags) == TextureMatchQuality::NoMatch {
                continue;
            }
            match (range, maps) {
                (Some(range), _) => {
                    if overlap.range != *range {
                        continue;
                    }
                }
                (None, Some(maps)) => {
                    // Another GPU address, or a GPU address that was ever
                    // unmapped, can still name the same memory.
                    if (overlap.info.gpu_address != info.gpu_address || overlap.changed_mapping())
                        && overlap.range
                            != maps.physical_regions(info.gpu_address, overlap.size())?
                    {
                        continue;
                    }
                }
                (None, None) => continue,
            }
            let sequence = overlap
                .group
                .as_ref()
                .map_or(0, |group| group.modified_sequence());
            if texture.is_none() || sequence.wrapping_sub(best_sequence) > 0 {
                texture = Some(overlap);
                best_sequence = sequence;
            }
        }
        Ok(texture.map(Texture::id))
    }

    /// The textures overlapping the request's range, with their view
    /// compatibility. Each holds a temporary reference until the lookup ends.
    fn view_overlaps(&mut self, request: &Request) -> Overlaps {
        let mut overlaps = self.take_overlaps();
        // A buffer texture is never a view, nor has views.
        if request.info.target != TextureTarget::TextureBuffer {
            self.find_overlaps(&request.range, &mut overlaps.textures);
        }
        // A sparse-resident texture is never a view nor has views, and no
        // copy dependency forms with one: it coexists with its overlaps.
        if request.residency == ImageResidency::Sparse {
            overlaps.textures.clear();
        }
        overlaps.textures.retain(|texture| {
            self.arena
                .get(*texture)
                .is_some_and(|texture| !texture.is_sparse_resident())
        });
        let layer_size = request.layout.layer_stride() as u64;
        let for_sampler = request.flags.contains(TextureSearchFlags::FOR_SAMPLER);
        let mut fully_compatible = 0;
        let mut preferred = None;
        let mut best_sequence = 0i64;
        for (index, &texture) in overlaps.textures.iter().enumerate() {
            let overlap = self.arena.get_mut(texture).unwrap();
            let (mut compatibility, first_layer, first_level) = overlap.is_view_compatible(
                &request.info,
                &request.range,
                for_sampler,
                layer_size,
                request.flags,
            );
            if compatibility >= TextureViewCompatibility::FormatAlias {
                if overlap.is_view() {
                    compatibility = TextureViewCompatibility::CopyOnly;
                } else {
                    fully_compatible += 1;
                    let sequence = overlap
                        .group
                        .as_ref()
                        .map_or(0, |group| group.modified_sequence());
                    if preferred.is_none() || sequence.wrapping_sub(best_sequence) > 0 {
                        preferred = Some(index);
                        best_sequence = sequence;
                    }
                }
            }
            overlaps.info.push(OverlapInfo {
                compatibility,
                first_layer,
                first_level,
            });
            // Temporary references keep the overlaps alive during the lookup.
            overlap.reference_count += 1;
        }
        overlaps.fully_compatible = fully_compatible;
        overlaps.preferred = preferred;
        overlaps
    }

    fn create_or_view(
        &mut self,
        request: &mut Request,
        overlaps: &mut Overlaps,
    ) -> Result<TextureId, TextureCacheError> {
        let owner = request.owner;
        let texture = match overlaps.preferred {
            Some(preferred) => Some(self.view_of(request, overlaps, preferred)?),
            None => self.copy_of(request, overlaps)?,
        };
        match texture {
            Some(texture) => {
                self.depend_on_overlaps(texture, overlaps, owner)?;
                self.synchronize_memory(texture, owner)?;
                Ok(texture)
            }
            None => self.create_texture(request, overlaps),
        }
    }

    /// A view of the preferred fully compatible overlap.
    fn view_of(
        &mut self,
        request: &mut Request,
        overlaps: &Overlaps,
        preferred: usize,
    ) -> Result<TextureId, TextureCacheError> {
        let owner = request.owner;
        let overlap = overlaps.textures[preferred];
        let position = overlaps.info[preferred];
        let aliased = position.compatibility == TextureViewCompatibility::FormatAlias;
        let overlap_info = &self.texture(overlap)?.info;
        if !request.flags.contains(TextureSearchFlags::FOR_SAMPLER) {
            // A texture for another use asks for one level, at a width that
            // can be narrower than the overlap's level while taking as many
            // GOBs per row or the same pitch: the same memory, whose texels
            // are the level's.
            // The view takes the level's size and the layout of that size,
            // which loads and flushes the whole host level view.
            let info = compatibility::info_for_level_view(
                &request.info,
                overlap_info,
                position.first_level,
                aliased,
            );
            let layout = TextureLayout::new(info.layout_descriptor()?)?;
            // One level of the same aligned size and layer stride takes the
            // same guest bytes, so the requested range still covers it.
            debug_assert_eq!(layout.guest_size(), request.layout.guest_size());
            request.info = info;
            request.layout = Arc::new(layout);
        } else if aliased {
            // The view takes the format of its parent.
            request.info.format = overlap_info.format;
        }
        let view = self.create_view(
            overlap,
            request.info.clone(),
            request.layout.clone(),
            request.range.clone(),
            (position.first_layer, position.first_level),
        )?;
        self.synchronize_memory(view, owner)?;
        Ok(view)
    }

    /// A new texture copying from an only copy compatible overlap, when no
    /// overlap is fully compatible.
    fn copy_of(
        &mut self,
        request: &Request,
        overlaps: &Overlaps,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        let owner = request.owner;
        if overlaps.fully_compatible != 0 {
            return Ok(None);
        }
        let Some(index) = overlaps
            .info
            .iter()
            .position(|position| position.compatibility == TextureViewCompatibility::CopyOnly)
        else {
            return Ok(None);
        };
        let overlap = overlaps.textures[index];
        let position = overlaps.info[index];
        let created = self.new_texture(
            request.info.clone(),
            request.layout.clone(),
            request.range.clone(),
            (request.scale_mode, request.residency),
        )?;
        // A texture larger than the overlap's level it lies at loads the rest
        // of its data from memory; otherwise the copy provides all of it.
        let overlap_info = &self.texture(overlap)?.info;
        let at_level = |size: i32| (size >> position.first_level).max(1);
        let update = request.info.width > at_level(overlap_info.width)
            || request.info.height > at_level(overlap_info.height)
            || request.info.depth() > at_level(overlap_info.depth());
        self.initialize_group(created, true, true, Vec::new())?;
        self.initialize_data(created, false, update, owner)?;
        self.synchronize_memory(overlap, owner)?;
        self.create_copy_dependency(
            overlap,
            created,
            (position.first_layer, position.first_level),
            true,
            owner,
        )?;
        Ok(Some(created))
    }

    /// A view can overlap textures of other storages; each one gets a copy
    /// dependency even where a view would do.
    fn depend_on_overlaps(
        &mut self,
        texture: TextureId,
        overlaps: &Overlaps,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let group = self
            .texture(texture)?
            .group
            .clone()
            .ok_or(TextureCacheError::MissingGroup)?;
        for (&overlap, position) in overlaps.textures.iter().zip(&overlaps.info) {
            if position.compatibility <= TextureViewCompatibility::LayoutIncompatible {
                let entry = self.texture(overlap)?;
                if !entry.is_view()
                    && self
                        .texture(texture)?
                        .data_overlaps(entry, position.compatibility)
                    && let Some(overlap_group) = entry.group.clone()
                {
                    self.register_incompatible_overlap(
                        &group,
                        TextureIncompatibleOverlap {
                            group: overlap_group,
                            compatibility: position.compatibility,
                        },
                        owner,
                    )?;
                }
            } else if self
                .texture(overlap)?
                .group
                .as_ref()
                .is_none_or(|other| !Arc::ptr_eq(other, &group))
            {
                self.synchronize_memory(overlap, owner)?;
                self.create_copy_dependency(
                    overlap,
                    texture,
                    (position.first_layer, position.first_level),
                    true,
                    owner,
                )?;
            }
        }
        Ok(())
    }

    /// No match: a new texture. View compatible overlaps become views of it.
    fn create_texture(
        &mut self,
        request: &Request,
        overlaps: &mut Overlaps,
    ) -> Result<TextureId, TextureCacheError> {
        let owner = request.owner;
        let created = self.new_texture(
            request.info.clone(),
            request.layout.clone(),
            request.range.clone(),
            (request.scale_mode, request.residency),
        )?;
        let classified = self.classify_overlaps(request, created, overlaps)?;
        self.initialize_group(
            created,
            classified.has_layer_views,
            classified.has_mip_views,
            classified.incompatible_overlaps,
        )?;
        // The data is loaded before the overlaps are copied in, or a later load
        // would overwrite their data.
        let discard = request.flags.contains(TextureSearchFlags::DISCARD_DATA);
        let discard = should_discard(discard, &self.texture(created)?.info, request.size_hint);
        self.initialize_data(created, false, classified.set_data && !discard, owner)?;
        let group = self
            .texture(created)?
            .group
            .clone()
            .ok_or(TextureCacheError::MissingGroup)?;
        self.initialize_overlaps(&group, owner)?;
        for index in 0..classified.view_compatible {
            self.adopt_overlap(
                &request.info,
                created,
                &group,
                overlaps.textures[index],
                overlaps.info[index],
                owner,
            )?;
        }
        self.synchronize_memory(created, owner)?;
        Ok(created)
    }

    /// Orders the view compatible overlaps of a new texture first, fully
    /// compatible ones before the rest. Others hold data the new texture
    /// overwrites; they are removed where possible.
    fn classify_overlaps(
        &mut self,
        request: &Request,
        created: TextureId,
        overlaps: &mut Overlaps,
    ) -> Result<ClassifiedOverlaps, TextureCacheError> {
        let info = &request.info;
        let mut classified = ClassifiedOverlaps {
            view_compatible: 0,
            set_data: request.flags.contains(TextureSearchFlags::FOR_SAMPLER)
                || overlaps.textures.is_empty()
                || request.flags.contains(TextureSearchFlags::FOR_COPY),
            has_layer_views: false,
            has_mip_views: false,
            incompatible_overlaps: Vec::new(),
        };
        let mut fully_compatible = 0;
        let (textures, overlap_info) = (&mut overlaps.textures, &mut overlaps.info);
        for index in 0..textures.len() {
            let overlap = textures[index];
            let (created_entry, entry) = (self.texture(created)?, self.texture(overlap)?);
            let overlap_in_cache = entry.cache_node.is_some();
            let (overlap_slices, overlap_levels) = (entry.info.slices(), entry.info.levels);
            let (mut compatibility, first_layer, first_level) = created_entry.is_view_compatible(
                &entry.info,
                &entry.range,
                true,
                entry.layer_size(),
                TextureSearchFlags::NONE,
            );
            if entry.is_view() && compatibility == TextureViewCompatibility::Full {
                compatibility = TextureViewCompatibility::CopyOnly;
            }
            if compatibility > TextureViewCompatibility::LayoutIncompatible {
                let position = OverlapInfo {
                    compatibility,
                    first_layer,
                    first_level,
                };
                let view_compatible = classified.view_compatible;
                overlap_info[view_compatible] = position;
                textures.swap(index, view_compatible);
                if compatibility == TextureViewCompatibility::Full {
                    if view_compatible != fully_compatible {
                        // Fully compatible views come first.
                        overlap_info[view_compatible] = overlap_info[fully_compatible];
                        textures.swap(view_compatible, fully_compatible);
                        overlap_info[fully_compatible] = position;
                    }
                    fully_compatible += 1;
                }
                classified.view_compatible += 1;
                classified.has_layer_views |= overlap_slices < info.slices();
                classified.has_mip_views |= overlap_levels < info.levels;
                continue;
            }
            let data_overlaps = created_entry.data_overlaps(entry, compatibility);
            let is_view = entry.is_view();
            if !is_view
                && data_overlaps
                && let Some(overlap_group) = &entry.group
                && !classified
                    .incompatible_overlaps
                    .iter()
                    .any(|incompatible| Arc::ptr_eq(&incompatible.group, overlap_group))
            {
                classified
                    .incompatible_overlaps
                    .push(TextureIncompatibleOverlap {
                        group: overlap_group.clone(),
                        compatibility,
                    });
            }
            let (always_flush, had_pool_owner) =
                (entry.always_flush_on_overlap(), entry.had_pool_owner());
            let is_buffer = entry.info.target == TextureTarget::TextureBuffer;
            let modified = self.check_modified(overlap, false)?;
            if overlap_in_cache || !classified.set_data {
                if !data_overlaps {
                    // Textures whose data does not overlap can coexist, such
                    // as level ranges of a layered texture.
                    continue;
                }
                // The overlap holds garbage once the new texture is drawn.
                // Data modified since its last use is likely meant for the
                // new texture; CPU-modified data is not flushed.
                let flush = overlap_in_cache && !modified && always_flush;
                classified.set_data |= modified || flush;
                if overlap_in_cache && (flush || had_pool_owner || is_view) {
                    self.remove(overlap, flush)?;
                }
            }
            // A modified incompatible overlap likely holds the new texture's
            // data, and garbage for itself.
            if modified && !is_buffer {
                self.remove_from_pools(overlap)?;
            }
        }
        Ok(classified)
    }

    /// A view compatible overlap of a new texture becomes its view, or copies
    /// from it when it is only copy compatible or already a view.
    fn adopt_overlap(
        &mut self,
        info: &TextureInfo,
        created: TextureId,
        group: &Arc<super::TextureGroup>,
        overlap: TextureId,
        position: OverlapInfo,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(overlap)?;
        if entry
            .group
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(other, group))
        {
            // The texture or its parent is already a view.
            return Ok(());
        }
        let overlap_info = entry.info.clone();
        if self.texture(created)?.scale_factor != entry.scale_factor {
            // The new texture can contain a scaled texture without being
            // scaled itself.
            self.propagate_scale(created, overlap)?;
        }
        if position.compatibility != TextureViewCompatibility::Full {
            // Copy only, or the overlap is already a view.
            self.synchronize_memory(overlap, owner)?;
            return self.create_copy_dependency(
                created,
                overlap,
                (position.first_layer, position.first_level),
                false,
                owner,
            );
        }
        let host = self
            .texture(created)?
            .host_texture
            .as_ref()
            .ok_or(TextureCacheError::MissingHostTexture)?;
        let new_view = super::host::create_view(
            self.context(),
            host,
            info,
            &overlap_info,
            position.first_layer,
            position.first_level,
        )?;
        self.synchronize_memory(overlap, owner)?;
        if let Some(overlap_host) = &self.texture(overlap)?.host_texture {
            super::host_copy::copy_to(
                self.context(),
                (overlap_host, &overlap_info),
                (&new_view, &overlap_info),
                0,
                0,
            )?;
        }
        self.replace_view(
            overlap,
            created,
            overlap_info,
            new_view,
            (position.first_layer, position.first_level),
            owner,
        )
    }
}

impl Drop for TextureCache {
    /// When the GPU thread retires the process, textures in the range list
    /// leave the arena and release their host textures, while their shared
    /// parts may be held elsewhere.
    fn drop(&mut self) {
        let textures = self.shared.textures.read().unwrap().items();
        for texture in textures {
            if let Some(entry) = self.arena.remove(texture.id())
                && let Err(error) = self.dispose_texture(entry)
            {
                log::error!(target: "Gpu", "Texture disposal failed: {error}");
            }
        }
    }
}
