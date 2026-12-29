//! The part of a texture that threads other than the GPU thread reach: the
//! flags CPU faults and unmaps set, the pool entries that reference it, the
//! group the mapping thread clears, and what a flush reads.
use super::{HostTexture, TextureContext, TextureGroup, TextureId, host, host_copy};
use crate::{
    TextureCacheError, TextureInfo, texture_pool::TexturePoolItems, texture_upload::Conversion,
};
use jinnxd_memory::{MultiRange, MultiRangeItem};
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::{
    gal::{BufferAccess, BufferRange, TextureIo},
    graphics::{ImageHelperKind, ImageResidency, ViewInfo},
};
use std::ops::Range;
use std::sync::{
    Arc, Mutex, RwLock, Weak,
    atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering},
};

/// A pool entry referencing a texture.
pub(crate) struct TexturePoolOwner {
    pub(crate) pool: Weak<TexturePoolItems>,
    pub(crate) id: i32,
    pub(crate) gpu_address: u64,
}

/// What a flush reads of the texture, as the GPU thread last published it.
struct FlushState {
    info: TextureInfo,
    conversion: Conversion,
    host_texture: Option<HostTexture>,
    scale_factor: f32,
    /// The 1x copy of a scaled host texture that flushes read.
    flush_host_texture: Option<HostTexture>,
}

pub(crate) struct TextureShared {
    id: TextureId,
    context: Arc<TextureContext>,
    layout: Arc<TextureLayout>,
    /// The GPU address the texture was created at.
    gpu_address: u64,
    /// Written by the GPU thread under the range list's write lock.
    range: RwLock<MultiRange>,
    /// The range's base address, read by range list lookups.
    base_address: AtomicU64,
    texel_view: Option<Arc<crate::texture_texel::TexelView>>,
    /// The CPU changed the texture's memory since its last synchronization.
    dirty: AtomicBool,
    /// The texture must signal its group again on its next modification.
    modified_stale: AtomicBool,
    changed_mapping: AtomicBool,
    invalidated_sequence: AtomicI32,
    pool_owners: Mutex<Vec<TexturePoolOwner>>,
    /// The group, for an unmap on the mapping thread.
    group: Mutex<Option<Arc<TextureGroup>>>,
    flush: Mutex<FlushState>,
    /// How device memory backs the host image, fixed at creation.
    residency: ImageResidency,
    /// The address space whose sparse pages the range's unmapped parts are,
    /// where write-backs of those parts go; none while the range is mapped.
    sparse_space: Mutex<Option<crate::GpuAddressSpace>>,
}

impl MultiRangeItem for TextureShared {
    fn range(&self) -> MultiRange {
        self.range.read().unwrap().clone()
    }

    fn base_address(&self) -> u64 {
        self.base_address.load(Ordering::Acquire)
    }
}

/// A host texture of `info` at `scale`,
/// created unless `storage` is given, with `host`'s data copied when `copy`
/// is set.
pub(super) fn scaled_host_texture(
    io: &mut impl TextureIo,
    context: &TextureContext,
    layout: &TextureLayout,
    (info, host): (&TextureInfo, Option<&HostTexture>),
    scale: f32,
    copy: bool,
    storage: Option<HostTexture>,
) -> Result<HostTexture, TextureCacheError> {
    let storage = match storage {
        Some(storage) => storage,
        // A scaled texture is never sparse-resident: its scale is blacklisted.
        None => {
            host::create_texture_with(io, context, info, layout, (scale, ImageResidency::Full))?
        }
    };
    if copy && let Some(host) = host {
        host_copy::copy_scaled_with(io, host, &storage)?;
    }
    Ok(storage)
}

impl TextureShared {
    pub(super) fn new(
        id: TextureId,
        context: &Arc<TextureContext>,
        layout: Arc<TextureLayout>,
        range: MultiRange,
        (info, conversion, scale_factor): (&TextureInfo, Conversion, f32),
        residency: ImageResidency,
    ) -> Self {
        Self {
            id,
            context: context.clone(),
            layout,
            gpu_address: info.gpu_address,
            base_address: AtomicU64::new(range.base_address()),
            range: RwLock::new(range),
            texel_view: (info.target == crate::TextureTarget::TextureBuffer)
                .then(|| Arc::new(crate::texture_texel::TexelView::default())),
            dirty: AtomicBool::new(true),
            modified_stale: AtomicBool::new(true),
            changed_mapping: AtomicBool::new(false),
            invalidated_sequence: AtomicI32::new(0),
            pool_owners: Mutex::new(Vec::new()),
            group: Mutex::new(None),
            flush: Mutex::new(FlushState {
                info: info.clone(),
                conversion,
                host_texture: None,
                scale_factor,
                flush_host_texture: None,
            }),
            residency,
            sparse_space: Mutex::new(None),
        }
    }

    /// Records where write-backs of the range's unmapped parts go: the
    /// address space that translated the range, while part of it is
    /// unmapped.
    pub(crate) fn set_sparse_space(&self, space: Option<&crate::GpuAddressSpace>) {
        *self.sparse_space.lock().unwrap() = space.map(crate::GpuAddressSpace::read_view);
    }

    /// Where write-backs of the unmapped parts of the range from byte
    /// `offset` go.
    pub(crate) fn sparse_writeback(&self, offset: u64) -> Option<super::SparseWriteback> {
        let space = self.sparse_space.lock().unwrap().as_ref()?.read_view();
        let address = self.flush.lock().unwrap().info.gpu_address + offset;
        Some(super::SparseWriteback { space, address })
    }

    pub(super) fn gpu_address(&self) -> u64 {
        self.gpu_address
    }

    pub(crate) fn id(&self) -> TextureId {
        self.id
    }

    pub(crate) fn context(&self) -> &Arc<TextureContext> {
        &self.context
    }

    pub(super) fn layout(&self) -> &Arc<TextureLayout> {
        &self.layout
    }

    pub(crate) fn size(&self) -> u64 {
        self.layout.guest_size() as u64
    }

    pub(crate) fn range(&self) -> MultiRange {
        self.range.read().unwrap().clone()
    }

    /// Replaces the guest memory range; the caller holds the range list's write lock.
    pub(super) fn set_range(&self, range: MultiRange) {
        self.base_address
            .store(range.base_address(), Ordering::Release);
        *self.range.write().unwrap() = range;
    }

    pub(super) fn texel_view(&self) -> Option<&Arc<crate::texture_texel::TexelView>> {
        self.texel_view.as_ref()
    }

    pub(crate) fn signal_group_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Consumes the dirty flag; a clean texture costs no atomic write.
    pub(super) fn take_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire) && self.dirty.swap(false, Ordering::AcqRel)
    }

    pub(super) fn clear_dirty(&self) {
        self.dirty.store(false, Ordering::Release);
    }

    pub(crate) fn signal_modified_dirty(&self) {
        self.modified_stale.store(true, Ordering::Release);
    }

    pub(super) fn modified_stale(&self) -> bool {
        self.modified_stale.load(Ordering::Acquire)
    }

    pub(super) fn clear_modified_stale(&self) {
        self.modified_stale.store(false, Ordering::Release);
    }

    pub(crate) fn changed_mapping(&self) -> bool {
        self.changed_mapping.load(Ordering::Acquire)
    }

    pub(crate) fn invalidated_sequence(&self) -> i32 {
        self.invalidated_sequence.load(Ordering::Acquire)
    }

    pub(super) fn invalidate(&self) {
        self.invalidated_sequence.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn set_group(&self, group: Option<Arc<TextureGroup>>) {
        *self.group.lock().unwrap() = group;
    }

    pub(super) fn add_pool_owner(&self, owner: TexturePoolOwner) {
        self.pool_owners.lock().unwrap().push(owner);
    }

    /// Removes the owner for entry `id` of `pool`, returning the number removed.
    pub(super) fn remove_pool_owners(&self, pool: &Arc<TexturePoolItems>, id: i32) -> usize {
        let mut owners = self.pool_owners.lock().unwrap();
        let before = owners.len();
        owners.retain(|owner| {
            !(std::ptr::eq(owner.pool.as_ptr(), Arc::as_ptr(pool)) && owner.id == id)
        });
        before - owners.len()
    }

    /// Whether `gpu_range` overlaps the texture's bytes at the GPU address
    /// it was created at or at one a pool entry names it at.
    pub(super) fn gpu_range_overlaps(&self, gpu_range: &Range<u64>) -> bool {
        let size = self.size();
        let overlaps = |address: u64| {
            address < gpu_range.end && gpu_range.start < address.saturating_add(size)
        };
        overlaps(self.gpu_address)
            || self
                .pool_owners
                .lock()
                .unwrap()
                .iter()
                .any(|owner| overlaps(owner.gpu_address))
    }

    pub(super) fn take_pool_owners(&self) -> Vec<TexturePoolOwner> {
        std::mem::take(&mut *self.pool_owners.lock().unwrap())
    }

    /// Handles a range unmap on the unmapping thread.
    pub(crate) fn unmapped(&self, unmap_range: &MultiRange) {
        self.changed_mapping.store(true, Ordering::Release);
        let group = self.group.lock().unwrap().clone();
        if let Some(group) = group
            && group.is_storage(self.id)
        {
            group.clear_modified_on_unmap(unmap_range);
        }
    }

    /// Makes the pools look the texture up again after
    /// its mapping changed.
    pub(crate) fn update_pool_mappings(&self) {
        self.changed_mapping.store(true, Ordering::Release);
        let owners = self.take_pool_owners();
        let mut address = 0;
        for owner in owners {
            let Some(pool) = owner.pool.upgrade() else {
                continue;
            };
            if address == 0 || address == owner.gpu_address {
                address = owner.gpu_address;
                pool.queue_update_mapping(self.id, owner.id);
            } else {
                // The first GPU address is kept; other mappings are removed.
                pool.force_remove_deferred(self.id, owner.id);
            }
        }
        self.invalidate();
    }

    /// Publishes the state a flush reads. A new host texture retires the 1x
    /// flush texture, which is returned to drop after the lock.
    #[must_use]
    pub(super) fn publish_flush_state(
        &self,
        info: &TextureInfo,
        conversion: Conversion,
        host_texture: Option<&HostTexture>,
        scale_factor: f32,
    ) -> Option<HostTexture> {
        let mut flush = self.flush.lock().unwrap();
        flush.info.clone_from(info);
        flush.conversion = conversion;
        flush.scale_factor = scale_factor;
        if flush.host_texture.as_ref() == host_texture {
            return None;
        }
        flush.host_texture = host_texture.cloned();
        flush.flush_host_texture.take()
    }

    /// Whether the texture's data can be flushed to guest memory.
    pub(super) fn can_flush(&self) -> bool {
        let flush = self.flush.lock().unwrap();
        super::texture_compatibility::can_texture_flush(self.context.renderer.device(), &flush.info)
    }

    /// How device memory backs the host image.
    pub(super) fn residency(&self) -> ImageResidency {
        self.residency
    }

    pub(super) fn flush_info(&self) -> TextureInfo {
        self.flush.lock().unwrap().info.clone()
    }

    /// The host texture a flush reads, at 1x scale.
    pub(super) fn get_flush_texture(&self) -> Result<HostTexture, TextureCacheError> {
        self.get_flush_texture_with(&mut &self.context.renderer)
    }

    pub(super) fn get_flush_texture_with(
        &self,
        io: &mut impl TextureIo,
    ) -> Result<HostTexture, TextureCacheError> {
        let (info, host, previous) = {
            let flush = self.flush.lock().unwrap();
            if flush.scale_factor == 1.0 {
                return flush
                    .host_texture
                    .clone()
                    .ok_or(TextureCacheError::MissingHostTexture);
            }
            (
                flush.info.clone(),
                flush.host_texture.clone(),
                flush.flush_host_texture.clone(),
            )
        };
        let texture = scaled_host_texture(
            io,
            &self.context,
            &self.layout,
            (&info, host.as_ref()),
            1.0,
            true,
            previous,
        )?;
        self.flush.lock().unwrap().flush_host_texture = Some(texture.clone());
        Ok(texture)
    }

    /// Reads an already selected flush texture; this path cannot rescale or
    /// queue a fallback texture operation on the render consumer.
    pub(super) fn read_host_texture_slice(
        &self,
        io: &mut impl TextureIo,
        texture: &HostTexture,
        region: &mut [u8],
        region_offset: usize,
        (layer, level): (i32, i32),
    ) -> Result<(), TextureCacheError> {
        io.with_texture_data(texture, Some([layer as u32, level as u32]), |host| {
            self.convert_slice_to_guest(region, region_offset, layer, level, host)
        })?
    }

    /// The (layer, z) pair of a slice: layers of a 3D texture are depth
    /// slices.
    fn slice_position(&self, layer: i32) -> (u32, u32) {
        if self.layout.is_3d()
            && self.layout.descriptor().layers == 1
            && self.layout.descriptor().depth > 1
        {
            (0, layer as u32)
        } else {
            (layer as u32, 0)
        }
    }

    /// Converts the host-layout slice `host` into guest bytes in `region`.
    pub(super) fn convert_slice_to_guest(
        &self,
        region: &mut [u8],
        region_offset: usize,
        layer: i32,
        level: i32,
        host: &[u8],
    ) -> Result<(), TextureCacheError> {
        let (slice_layer, z) = self.slice_position(layer);
        self.layout
            .swizzle_slice(level as u32, slice_layer, z, region_offset, host, region)?;
        Ok(())
    }

    /// Bytes of one host-layout slice of `level`.
    pub(super) fn host_slice_size(&self, level: i32) -> u64 {
        self.layout
            .mips()
            .get(level as usize)
            .map_or(0, |mip| mip.host_slice_stride as u64)
    }

    /// Copies one slice of `texture` into `range`, in the host layout
    /// `with_texture_data` reads.
    pub(super) fn copy_slice_to_buffer(
        &self,
        texture: &HostTexture,
        range: BufferRange,
        layer: i32,
        level: i32,
        stride: u32,
    ) -> Result<(), TextureCacheError> {
        let base = texture.info();
        let volume = texture.texture_info().image.kind == ash::vk::ImageType::TYPE_3D;
        let mip = base.mips.start + level as u32;
        let (layers, offset) = if volume {
            (0..1, [0, 0, layer as u32])
        } else {
            let layer = base.layers.start + layer as u32;
            (layer..layer + 1, [0, 0, 0])
        };
        let source = self.context.renderer.create_texture_view_with_format(
            texture.texture().clone(),
            ViewInfo {
                kind: if volume {
                    ash::vk::ImageViewType::TYPE_3D
                } else {
                    ash::vk::ImageViewType::TYPE_2D
                },
                mips: mip..mip + 1,
                layers,
                aspect: texture.texture_info().image.aspect(),
                components: ash::vk::ComponentMapping::default(),
            },
            texture.format(),
        )?;
        let extent = texture
            .texture_info()
            .image
            .extent
            .map(|n| (n >> mip).max(1));
        let conversion = self.flush.lock().unwrap().conversion;
        if let Conversion::DepthStencil(mode) = conversion {
            // The planes go through a temporary buffer and are packed into
            // the guest encoding.
            let pixels = u64::from(extent[0]) * u64::from(extent[1]);
            let scratch = self
                .context
                .renderer
                .create_buffer((pixels * 8) as i32, BufferAccess::DEFAULT)?;
            let packed = self
                .context
                .helper(ImageHelperKind::PlanarToGuest)
                .ok_or(TextureCacheError::MissingImageHelper(
                    ImageHelperKind::PlanarToGuest,
                ))
                .and_then(|helper| {
                    Ok(helper.copy_depth_stencil_to_buffer(
                        source.id(),
                        BufferRange::new(scratch, 0, (pixels * 8) as i32),
                        range,
                        mode,
                        stride,
                    )?)
                });
            self.context.renderer.delete_buffer(scratch)?;
            return packed;
        }
        let [block_width, _, bytes] = source.transfer_block()?;
        // A nonzero stride writes rows at the guest pitch.
        let row_bytes = if stride != 0 {
            stride
        } else {
            self.layout
                .mips()
                .get(level as usize)
                .ok_or(TextureCacheError::Unsupported("texture slice level"))?
                .host_row_stride as u32
        };
        self.context.renderer.pipeline().copy_texture_to_buffer(
            source.id(),
            range,
            offset,
            [extent[0], extent[1], 1],
            row_bytes / bytes * block_width,
            0,
        )?;
        Ok(())
    }
}
