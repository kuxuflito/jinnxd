//! The storage texture of a set of views, its
//! subresource tracking handles, CPU synchronization, GPU flushes and the
//! dependencies on overlapping textures of other groups.
//!
//! A group is shared: tracking actions, sync actions and the mapping thread
//! reach it. The GPU thread's state of a group lives in its storage
//! texture's [`GroupState`]; the GPU thread reaches its storage and views
//! through the texture cache.
use super::{
    TextureCache, TextureContext, TextureId, TextureShared, texture_compatibility,
    texture_compatibility::TextureViewCompatibility, texture_group_handle::TextureGroupHandle,
};
use crate::{TextureCacheError, TextureInfo, TextureTarget};
use jinnxd_memory::{MultiRange, RegionHandle};
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::{
    gal::{BufferAccess, BufferHandle, BufferRange},
    graphics::ImageResidency,
};
use std::{
    ops::Range,
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicI64, Ordering},
    },
};

#[path = "texture_group_io.rs"]
mod flush_io;

const GRANULAR_LAYER_THRESHOLD: i32 = 8;

#[derive(Clone)]
pub(crate) struct TextureIncompatibleOverlap {
    pub(crate) group: Arc<TextureGroup>,
    pub(crate) compatibility: TextureViewCompatibility,
}

/// The handle array and the granularity it was built for, replaced as one
/// value.
struct GroupLayout {
    handles: Vec<Arc<TextureGroupHandle>>,
    has_layer_views: bool,
    has_mip_views: bool,
}

/// The layout of a disposed group, or of a group whose storage is gone.
static DISPOSED_LAYOUT: GroupLayout = GroupLayout {
    handles: Vec::new(),
    has_layer_views: true,
    has_mip_views: true,
};

fn disposed_layout() -> Arc<GroupLayout> {
    Arc::new(GroupLayout {
        handles: Vec::new(),
        has_layer_views: true,
        has_mip_views: true,
    })
}

/// The GPU thread's state of a group, kept in its storage texture.
pub(super) struct GroupState {
    layout: Arc<GroupLayout>,
    load_needed: Vec<bool>,
    incompatible_overlaps: Vec<TextureIncompatibleOverlap>,
    incompatible_overlaps_dirty: bool,
}

#[derive(Clone, Copy)]
struct FlushBuffer {
    handle: BufferHandle,
    size: u64,
}

/// A contiguous run of handles a texture covers.
#[derive(Clone, Copy)]
struct HandleRange {
    base: usize,
    count: usize,
    split: bool,
}

pub(crate) struct TextureGroup {
    context: Arc<TextureContext>,
    storage: Weak<TextureShared>,
    storage_id: TextureId,
    is_linear: bool,
    is_3d: bool,
    is_buffer: bool,
    layers: i32,
    levels: i32,
    all_offsets: Vec<i64>,
    slice_sizes: Vec<i64>,
    flush_incompatible_overlaps: bool,
    has_copy_dependencies: AtomicBool,
    modified_sequence: AtomicI64,
    /// The handle layout as the mapping thread reads it; the GPU thread
    /// reads the copy in its `GroupState`.
    layout: RwLock<Arc<GroupLayout>>,
    /// The storage's views, for the mapping thread.
    views: Mutex<Vec<Arc<TextureShared>>>,
    /// Read by flushes on guest threads.
    flush_buffer: Mutex<Option<FlushBuffer>>,
    has_flush_buffer: AtomicBool,
}

fn has_depth_or_layers(target: TextureTarget) -> bool {
    matches!(
        target,
        TextureTarget::Texture3D
            | TextureTarget::Texture2DArray
            | TextureTarget::Texture2DMultisampleArray
            | TextureTarget::Cubemap
            | TextureTarget::CubemapArray
    )
}

impl TextureGroup {
    /// The group of `storage`, and its GPU-thread state.
    pub(super) fn new(
        storage: &Arc<TextureShared>,
        info: &TextureInfo,
        layout: &TextureLayout,
        incompatible_overlaps: Vec<TextureIncompatibleOverlap>,
    ) -> (Arc<Self>, GroupState) {
        let context = storage.context();
        let count = layout.subresource_count();
        let group = Arc::new(Self {
            context: context.clone(),
            storage: Arc::downgrade(storage),
            storage_id: storage.id(),
            is_linear: info.is_linear,
            is_3d: info.target == TextureTarget::Texture3D,
            is_buffer: info.target == TextureTarget::TextureBuffer,
            layers: info.slices(),
            levels: info.levels,
            all_offsets: (0..count)
                .map(|index| layout.subresource_offset(index).unwrap_or(0) as i64)
                .collect(),
            slice_sizes: layout
                .mips()
                .iter()
                .map(|mip| mip.slice_size as i64)
                .collect(),
            flush_incompatible_overlaps: texture_compatibility::is_format_host_incompatible(
                context.renderer.device(),
                info,
            ),
            has_copy_dependencies: AtomicBool::new(false),
            modified_sequence: AtomicI64::new(0),
            layout: RwLock::new(Arc::new(GroupLayout {
                handles: Vec::new(),
                has_layer_views: false,
                has_mip_views: false,
            })),
            views: Mutex::new(Vec::new()),
            flush_buffer: Mutex::new(None),
            has_flush_buffer: AtomicBool::new(false),
        });
        let state = GroupState {
            layout: group.layout.read().unwrap().clone(),
            load_needed: Vec::new(),
            incompatible_overlaps,
            incompatible_overlaps_dirty: true,
        };
        (group, state)
    }

    pub(crate) fn context(&self) -> &Arc<TextureContext> {
        &self.context
    }

    pub(crate) fn storage(&self) -> Option<Arc<TextureShared>> {
        self.storage.upgrade()
    }

    pub(crate) fn storage_id(&self) -> TextureId {
        self.storage_id
    }

    pub(crate) fn is_storage(&self, texture: TextureId) -> bool {
        self.storage_id == texture
    }

    pub(super) fn is_linear(&self) -> bool {
        self.is_linear
    }

    pub(crate) fn has_copy_dependencies(&self) -> bool {
        self.has_copy_dependencies.load(Ordering::Acquire)
    }

    pub(crate) fn set_has_copy_dependencies(&self) {
        self.has_copy_dependencies.store(true, Ordering::Release);
    }

    pub(crate) fn has_flush_buffer(&self) -> bool {
        self.has_flush_buffer.load(Ordering::Acquire)
    }

    pub(crate) fn modified_sequence(&self) -> i64 {
        self.modified_sequence.load(Ordering::Acquire)
    }

    fn signal_modified_sequence(&self) {
        self.modified_sequence.store(
            self.context.sync.next_modified_sequence(),
            Ordering::Release,
        );
    }

    fn propagate_granularity(&self, mut layer_views: bool, mut mip_views: bool) -> (bool, bool) {
        if self.is_3d {
            mip_views |= layer_views;
        } else {
            layer_views |= mip_views;
        }
        (layer_views, mip_views)
    }

    /// The handle runs a texture covers, given its view position and slice
    /// and level counts (`view_extent`).
    fn relevant_handles<'a>(
        &'a self,
        layout: &GroupLayout,
        texture: TextureId,
        (first_layer, first_level, slices, levels): (i32, i32, i32, i32),
    ) -> impl Iterator<Item = HandleRange> + 'a {
        let storage = self.is_storage(texture) || !(layout.has_mip_views || layout.has_layer_views);
        let (first_layer, first_level, slices, levels) = if storage {
            (0, 0, 0, 0)
        } else {
            (first_layer, first_level, slices, levels)
        };
        let full = storage.then_some(HandleRange {
            base: 0,
            count: layout.handles.len(),
            split: false,
        });
        full.into_iter().chain(self.relevant_handles_at(
            layout,
            first_layer,
            first_level,
            slices,
            levels,
        ))
    }

    fn relevant_handles_at(
        &self,
        layout: &GroupLayout,
        first_layer: i32,
        first_level: i32,
        mut slices: i32,
        mut levels: i32,
    ) -> impl Iterator<Item = HandleRange> + '_ {
        let target_layer_handles = if layout.has_layer_views { slices } else { 1 };
        let target_level_handles = if layout.has_mip_views { levels } else { 1 };
        let range = |base: i32, count: i32, split: bool| HandleRange {
            base: base.max(0) as usize,
            count: count.max(0) as usize,
            split,
        };
        let is_buffer = self.is_buffer;
        let is_3d = self.is_3d;
        let has_layer_views = layout.has_layer_views;
        let level_handles = if layout.has_mip_views { self.levels } else { 1 };
        let (mut level_index, mut layer_count) = self.level_range_3d(first_level);
        let split_depth = levels > 1 && slices < self.layers;
        let split_layers = slices > 1 && levels < self.levels;
        let mut layer_index = 0;
        let mut done = is_buffer || slices == 0 || levels == 0;
        std::iter::from_fn(move || {
            if done {
                return None;
            }
            if is_3d {
                if !has_layer_views {
                    done = true;
                    Some(range(first_level, target_level_handles, false))
                } else if split_depth {
                    if levels <= 1 {
                        done = true;
                        return None;
                    }
                    levels -= 1;
                    let result = range(first_layer + level_index, slices, false);
                    level_index += layer_count;
                    layer_count = (layer_count >> 1).max(1);
                    slices = (layer_count >> 1).max(1);
                    Some(result)
                } else {
                    done = true;
                    let mut total = layer_count.min(slices);
                    while levels > 1 {
                        levels -= 1;
                        layer_count = (layer_count >> 1).max(1);
                        total += layer_count;
                    }
                    Some(range(first_layer + level_index, total, false))
                }
            } else if split_layers {
                let result = range(
                    first_level + (first_layer + layer_index) * level_handles,
                    target_level_handles,
                    true,
                );
                layer_index += 1;
                done = layer_index == slices;
                Some(result)
            } else {
                done = true;
                Some(range(
                    first_level + first_layer * level_handles,
                    target_level_handles + (target_layer_handles - 1) * level_handles,
                    false,
                ))
            }
        })
    }

    fn level_range_3d(&self, mut level: i32) -> (i32, i32) {
        let mut index = 0;
        let mut count = self.layers;
        while level > 0 {
            level -= 1;
            index += count;
            count = (count >> 1).max(1);
        }
        (index, count)
    }

    fn handle_information(&self, layout: &GroupLayout, handle_index: usize) -> HandleInformation {
        let levels = if layout.has_mip_views { 1 } else { self.levels };
        let layers = if layout.has_layer_views {
            1
        } else {
            self.layers
        };
        let handle_index = handle_index as i32;
        let (base_layer, base_level, index) = if self.is_3d {
            if layout.has_layer_views {
                let mut remaining = handle_index;
                let mut base_level = 0;
                let mut level_layers = self.layers;
                while remaining >= level_layers {
                    remaining -= level_layers;
                    base_level += 1;
                    level_layers = (level_layers >> 1).max(1);
                }
                (remaining, base_level, handle_index)
            } else {
                (0, handle_index, self.level_range_3d(handle_index).0)
            }
        } else {
            let base_level = if layout.has_mip_views {
                handle_index % self.levels
            } else {
                0
            };
            let base_layer = if layout.has_mip_views {
                handle_index / self.levels
            } else {
                handle_index
            };
            (
                base_layer,
                base_level,
                base_level + base_layer * self.levels,
            )
        };
        HandleInformation {
            base_layer,
            base_level,
            levels,
            layers,
            index: index as usize,
        }
    }

    /// (layer, level) of a subresource index; the layer is z for 3D.
    fn layer_level_for_view(&self, index: usize) -> (i32, i32) {
        let mut index = index as i32;
        if self.is_3d {
            let mut base_level = 0;
            let mut level_layers = self.layers;
            while index >= level_layers {
                index -= level_layers;
                base_level += 1;
                level_layers = (level_layers >> 1).max(1);
            }
            (index, base_level)
        } else {
            (index / self.levels, index % self.levels)
        }
    }

    /// The offset in the storage of a view starting at `first_layer` and
    /// `first_level`.
    fn find_offset(&self, (first_layer, first_level): (i32, i32)) -> i64 {
        self.all_offsets
            .get(self.offset_index(first_layer, first_level))
            .copied()
            .unwrap_or(0)
    }

    fn offset_index(&self, layer: i32, level: i32) -> usize {
        (if self.is_3d {
            layer + self.level_range_3d(level).0
        } else {
            level + layer * self.levels
        }) as usize
    }

    fn generate_handle(&self, address: u64, size: u64) -> Result<RegionHandle, TextureCacheError> {
        Ok(self.context.memory.begin_tracking(
            address,
            size,
            super::TEXTURE_RESOURCE,
            jinnxd_memory::RegionFlags::NONE,
        )?)
    }

    fn inherit_handles(
        self: &Arc<Self>,
        old_handles: &[Arc<TextureGroupHandle>],
        handles: &[Arc<TextureGroupHandle>],
        relative_offset: i64,
    ) -> Result<(), TextureCacheError> {
        for group in handles {
            for handle in &group.handles {
                let mut dirty = false;
                for old_group in old_handles {
                    if group.overlaps_with(old_group.offset + relative_offset, old_group.size) {
                        for old_handle in &old_group.handles {
                            if overlaps(handle, old_handle.real_address(), old_handle.real_size()) {
                                dirty |= old_handle.dirty();
                            }
                        }
                        group.inherit(
                            old_group,
                            group.offset == old_group.offset + relative_offset,
                        );
                    }
                }
                if dirty && !handle.dirty() {
                    handle.reprotect(true)?;
                }
                if group.modified() {
                    self.register_flush_action(group, handle)?;
                }
            }
        }
        for old_group in old_handles {
            old_group.set_modified(false);
        }
        Ok(())
    }

    /// Registers the flush action of `group` on each of its region handles.
    pub(crate) fn register_action(
        self: &Arc<Self>,
        group: &Arc<TextureGroupHandle>,
    ) -> Result<(), TextureCacheError> {
        for handle in &group.handles {
            self.register_flush_action(group, handle)?;
        }
        Ok(())
    }

    fn register_flush_action(
        self: &Arc<Self>,
        group: &Arc<TextureGroupHandle>,
        handle: &RegionHandle,
    ) -> Result<(), TextureCacheError> {
        let (this, owner) = (Arc::downgrade(self), Arc::downgrade(group));
        handle.register_fallible_action(Some(Arc::new(move |_, _| {
            if let (Some(this), Some(owner)) = (this.upgrade(), owner.upgrade()) {
                this.flush_action(&owner)?;
            }
            Ok(())
        })))?;
        Ok(())
    }

    fn generate_handles(
        self: &Arc<Self>,
        storage_size: u64,
        parts: &[MappedPart],
        views: &[(Arc<TextureShared>, i64)],
        (view_start, view_count): (usize, usize),
        full: bool,
    ) -> Result<Arc<TextureGroupHandle>, TextureCacheError> {
        let view_end = view_start + view_count - 1;
        let (_, last_level) = self.layer_level_for_view(view_end);
        let offset = self.all_offsets[view_start];
        let end_offset = self.all_offsets[view_end] + self.slice_sizes[last_level as usize];
        let mut size = end_offset - offset;
        let mut result = Vec::new();
        for (bytes, address) in mapped_spans(parts, offset as u64..end_offset as u64) {
            result.push(self.generate_handle(address, bytes.end - bytes.start)?);
        }
        let (first_layer, first_level) = self.layer_level_for_view(view_start);
        if full {
            size = self.slice_sizes[first_level as usize];
        }
        let offset = self.all_offsets[view_start];
        let max_size = storage_size - offset as u64;
        let handle = TextureGroupHandle::new(
            self,
            offset,
            max_size.min(size as u64),
            (first_layer, first_level),
            (view_start as i32, view_count as i32),
            result,
        );
        handle.recalculate_overlaps(views);
        Ok(handle)
    }

    /// Stops handles overlapping `range` from flushing to unmapped or
    /// remapped memory, on the mapping thread.
    pub(crate) fn clear_modified_on_unmap(&self, range: &MultiRange) {
        let Some(storage) = self.storage() else {
            return;
        };
        let layout = self.layout.read().unwrap().clone();
        let views = self.views.lock().unwrap();
        self.clear_modified_with(
            range,
            None,
            (&storage, &storage.range()),
            &layout,
            views.iter().map(Arc::as_ref),
        );
    }

    /// Clears the modified flags of the handles overlapping `range` that
    /// have no copy dependency to `ignore`, so the textures do not flush to
    /// unmapped or remapped memory.
    fn clear_modified_with<'a>(
        &self,
        range: &MultiRange,
        ignore: Option<&TextureGroup>,
        (storage, storage_range): (&TextureShared, &MultiRange),
        layout: &GroupLayout,
        views: impl Iterator<Item = &'a TextureShared>,
    ) {
        for handle in &layout.handles {
            let sub_range = storage_range.slice(handle.offset as u64, handle.size as u64);
            if range.overlaps_with(&sub_range)
                && ignore.is_none_or(|ignore| !handle.has_dependency_to(ignore))
                && handle.modified()
            {
                handle.set_modified(false);
                handle.set_deferred_copy(None);
                storage.signal_modified_dirty();
                for texture in handle.overlaps.lock().unwrap().iter() {
                    texture.signal_modified_dirty();
                }
            }
        }
        storage.signal_modified_dirty();
        for texture in views {
            texture.signal_modified_dirty();
        }
    }

    /// The bytes of slice `slice_index` of the storage, written back to
    /// guest memory from what `read` puts in them.
    fn writeback_slice(
        &self,
        storage: &TextureShared,
        (storage_range, storage_size): (&MultiRange, u64),
        tracked: bool,
        slice_index: usize,
        read: impl FnOnce(&mut [u8], i64, i32, i32) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        let (layer, level) = self.layer_level_for_view(slice_index);
        let offset = self.all_offsets[slice_index];
        let end_offset = (offset + self.slice_sizes[level as usize]).min(storage_size as i64);
        let range = storage_range.slice(offset as u64, (end_offset - offset) as u64);
        let sparse = storage.sparse_writeback(offset as u64);
        super::writeback_range(&self.context, (&range, sparse), tracked, |region| {
            read(region, offset, layer, level)
        })
    }

    /// Writes slice `slice_index` back from the flush buffer.
    fn flush_buffered_slice(
        &self,
        storage: &TextureShared,
        slice_index: usize,
    ) -> Result<(), TextureCacheError> {
        self.writeback_slice(
            storage,
            (&storage.range(), storage.size()),
            false,
            slice_index,
            |region, offset, layer, level| {
                let buffer = *self.flush_buffer.lock().unwrap();
                if let Some(buffer) = buffer {
                    let size = storage
                        .host_slice_size(level)
                        .min(buffer.size - offset as u64);
                    let mut data = vec![0; size as usize];
                    self.context.renderer.get_buffer_data(
                        &buffer.handle,
                        offset as u64,
                        &mut data,
                    )?;
                    storage.convert_slice_to_guest(region, offset as usize, layer, level, &data)?;
                }
                Ok(())
            },
        )
    }

    /// Copies the handle's slices into the host
    /// flush buffer at a sync, so a later CPU read does not wait for the
    /// texture. False when the storage has no flush buffer.
    pub(crate) fn flush_into_buffer(
        &self,
        handle: &TextureGroupHandle,
        context: &mut dyn crate::host_sync::SyncContext,
    ) -> Result<bool, TextureCacheError> {
        let Some(storage) = self.storage() else {
            return Ok(false);
        };
        let info = storage.flush_info();
        let Some(buffer) = self.flush_buffer(&storage, &info, context)? else {
            return Ok(false);
        };
        let flush_texture = storage.get_flush_texture()?;
        for index in handle.base_slice..handle.base_slice + handle.slice_count {
            let (layer, level) = self.layer_level_for_view(index as usize);
            let offset = self.all_offsets[index as usize] as u64;
            let slice_size = storage.host_slice_size(level);
            let size = slice_size.min(buffer.size - offset);
            storage.copy_slice_to_buffer(
                &flush_texture,
                BufferRange::new(buffer.handle, offset as i32, size as i32),
                layer,
                level,
                0,
            )?;
        }
        Ok(true)
    }

    /// The flush buffer, created for a flushable texture that is not
    /// sparse-resident: a buffer of a whole sparse-resident image would take
    /// the memory its tiles leave unbound. Creating it blacklists the
    /// storage's scale, in the cache of its process.
    fn flush_buffer(
        &self,
        storage: &TextureShared,
        info: &TextureInfo,
        context: &mut dyn crate::host_sync::SyncContext,
    ) -> Result<Option<FlushBuffer>, TextureCacheError> {
        let renderer = &self.context.renderer;
        if let Some(buffer) = *self.flush_buffer.lock().unwrap() {
            return Ok(Some(buffer));
        }
        if !texture_compatibility::can_texture_flush(renderer.device(), info)
            || storage.residency() == ImageResidency::Sparse
        {
            return Ok(None);
        }
        let candidate = FlushBuffer {
            handle: renderer.create_buffer(storage.size() as i32, BufferAccess::HOST_MEMORY)?,
            size: storage.size(),
        };
        let (selected, published) = {
            let mut buffer = self.flush_buffer.lock().unwrap();
            if let Some(buffer) = *buffer {
                (buffer, false)
            } else {
                *buffer = Some(candidate);
                self.has_flush_buffer.store(true, Ordering::Release);
                (candidate, true)
            }
        };
        if published {
            if let Some(textures) = context.texture_cache(&self.context) {
                textures.blacklist_scale(self.storage_id)?;
            }
        } else {
            renderer.delete_buffer(candidate.handle)?;
        }
        Ok(Some(selected))
    }

    /// The tracking action of a modified handle: flushes its slices before a
    /// CPU access, on the accessing thread.
    fn flush_action(
        self: &Arc<Self>,
        handle: &Arc<TextureGroupHandle>,
    ) -> Result<(), TextureCacheError> {
        // Let a later GPU modification register another action while this one flushes.
        handle.clear_action_registered();
        if !handle.modified() {
            return Ok(());
        }
        let gpu_thread = self.context.renderer.is_gpu_thread();
        if gpu_thread {
            // No wait on the GPU thread: the flag clears at once.
            handle.set_modified(false);
        }
        let result = if gpu_thread {
            let this = self.clone();
            let handle = handle.clone();
            self.context
                .renderer
                .texture_io_action(move |io| {
                    this.flush_action_data(&handle, true, |storage, in_buffer| {
                        this.flush_action_slices(io, &handle, storage, in_buffer)
                    })
                })
                .map_err(TextureCacheError::from)
                .and_then(|result| result)
        } else {
            self.flush_action_data(handle, false, |storage, in_buffer| {
                self.flush_action_slices(
                    &mut flush_io::BackgroundFlushIo(storage),
                    handle,
                    storage,
                    in_buffer,
                )
            })
        };
        // Sync selection may clear modified before a later readback fails.
        // Keep the pending tracking action dirty so a retry cannot read stale bytes.
        result.inspect_err(|_| handle.set_modified(true))
    }

    fn flush_action_data(
        &self,
        handle: &Arc<TextureGroupHandle>,
        gpu_thread: bool,
        flush: impl FnOnce(&TextureShared, bool) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        let in_buffer = !gpu_thread && handle.sync(self)?;
        let Some(storage) = self.storage() else {
            return Ok(());
        };
        storage.signal_modified_dirty();
        for texture in handle.overlaps.lock().unwrap().iter() {
            texture.signal_modified_dirty();
        }
        if storage.can_flush() {
            flush(&storage, in_buffer)?;
        }
        Ok(())
    }

    fn flush_action_slices(
        &self,
        io: &mut impl jinnxd_vulkan::gal::TextureIo,
        handle: &TextureGroupHandle,
        storage: &TextureShared,
        in_buffer: bool,
    ) -> Result<(), TextureCacheError> {
        let flush_texture = storage.get_flush_texture_with(io)?;
        let slices = handle.base_slice..handle.base_slice + handle.slice_count;
        for index in slices {
            if in_buffer {
                self.flush_buffered_slice(storage, index as usize)?;
            } else {
                self.writeback_slice(
                    storage,
                    (&storage.range(), storage.size()),
                    false,
                    index as usize,
                    |region, offset, layer, level| {
                        storage.read_host_texture_slice(
                            io,
                            &flush_texture,
                            region,
                            offset as usize,
                            (layer, level),
                        )
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// The GPU thread's group operations. A group's state is in its storage
/// texture's entry; the storage and its views are found by id.
impl TextureCache {
    /// The GPU-thread state of `group`, while its storage holds it.
    fn group_state(&self, group: &TextureGroup) -> Option<&GroupState> {
        let storage = self.get(group.storage_id)?;
        storage
            .group
            .as_ref()
            .filter(|own| std::ptr::eq(Arc::as_ptr(own), group))
            .and(storage.group_state.as_ref())
    }

    fn group_state_mut(&mut self, group: &TextureGroup) -> Option<&mut GroupState> {
        let storage = self.get_mut(group.storage_id)?;
        if !storage
            .group
            .as_ref()
            .is_some_and(|own| std::ptr::eq(Arc::as_ptr(own), group))
        {
            return None;
        }
        storage.group_state.as_mut()
    }

    /// The handle layout of `group`, borrowed: the empty layout of a
    /// disposed group.
    fn group_layout(&self, group: &TextureGroup) -> &GroupLayout {
        self.group_state(group)
            .map_or(&DISPOSED_LAYOUT, |state| &state.layout)
    }

    /// The handle layout of `group`, for a walk that changes textures.
    fn group_layout_arc(&self, group: &TextureGroup) -> Arc<GroupLayout> {
        self.group_state(group)
            .map_or_else(disposed_layout, |state| state.layout.clone())
    }

    /// The storage's views with their offsets in the storage.
    fn view_offsets(&self, group: &TextureGroup) -> Vec<(Arc<TextureShared>, i64)> {
        let Some(storage) = self.get(group.storage_id) else {
            return Vec::new();
        };
        storage
            .views
            .iter()
            .filter_map(|view| self.get(*view))
            .map(|view| {
                let offset = group.find_offset((view.first_layer, view.first_level));
                (view.shared.clone(), offset)
            })
            .collect()
    }

    pub(super) fn initialize_group_handles(
        &mut self,
        group: &Arc<TextureGroup>,
        has_layer_views: bool,
        has_mip_views: bool,
    ) -> Result<(), TextureCacheError> {
        let Some(storage) = self.get(group.storage_id) else {
            return Ok(());
        };
        let info = &storage.info;
        let (layer_views, mip_views) =
            if has_depth_or_layers(info.target) && info.slices() > GRANULAR_LAYER_THRESHOLD {
                (true, true)
            } else {
                let (layer_views, mip_views) =
                    group.propagate_granularity(has_layer_views, has_mip_views);
                // A partially mapped texture is subdivided fully at once.
                if storage.range.sub_ranges().any(|range| range.is_unmapped()) {
                    (true, true)
                } else {
                    (layer_views, mip_views)
                }
            };
        self.recalculate_handle_regions(group, layer_views, mip_views, false)
    }

    pub(super) fn initialize_overlaps(
        &mut self,
        group: &Arc<TextureGroup>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let overlaps = self
            .group_state(group)
            .map(|state| state.incompatible_overlaps.clone())
            .unwrap_or_default();
        for overlap in &overlaps {
            if overlap.compatibility == TextureViewCompatibility::LayoutIncompatible {
                self.create_group_copy_dependency(group, &overlap.group, false, owner)?;
            }
            if let Some(other) = self.group_state_mut(&overlap.group) {
                other
                    .incompatible_overlaps
                    .push(TextureIncompatibleOverlap {
                        group: group.clone(),
                        compatibility: overlap.compatibility,
                    });
                other.incompatible_overlaps_dirty = true;
            }
        }
        if !overlaps.is_empty() {
            self.signal_incompatible_overlap_modified(group);
        }
        Ok(())
    }

    fn signal_all_dirty(&self, group: &TextureGroup) {
        let Some(storage) = self.get(group.storage_id) else {
            return;
        };
        storage.shared.signal_group_dirty();
        if storage
            .group
            .as_ref()
            .is_some_and(|own| std::ptr::eq(Arc::as_ptr(own), group))
        {
            for view in storage.views.iter().filter_map(|view| self.get(*view)) {
                view.shared.signal_group_dirty();
            }
        }
    }

    fn signal_incompatible_overlap_modified(&mut self, group: &TextureGroup) {
        if let Some(state) = self.group_state_mut(group) {
            state.incompatible_overlaps_dirty = true;
        }
        if group.flush_incompatible_overlaps {
            self.signal_all_dirty(group);
        }
    }

    pub(super) fn flush_incompatible_overlaps_if_needed(
        &mut self,
        group: &TextureGroup,
    ) -> Result<bool, TextureCacheError> {
        if !group.flush_incompatible_overlaps {
            return Ok(false);
        }
        let Some(state) = self.group_state_mut(group) else {
            return Ok(false);
        };
        if !state.incompatible_overlaps_dirty {
            return Ok(false);
        }
        state.incompatible_overlaps_dirty = false;
        let storages: Vec<_> = state
            .incompatible_overlaps
            .iter()
            .map(|overlap| overlap.group.storage_id)
            .collect();
        let mut flushed = false;
        for storage in storages {
            if self.get(storage).is_some() {
                flushed |= self.flush_modified(storage, true)?;
            }
        }
        Ok(flushed)
    }

    pub(crate) fn check_modified(
        &self,
        texture: TextureId,
        consume: bool,
    ) -> Result<bool, TextureCacheError> {
        let entry = self.texture(texture)?;
        let group = entry
            .group
            .as_deref()
            .ok_or(TextureCacheError::MissingGroup)?;
        let layout = self.group_layout(group);
        let mut dirty = false;
        for range in group.relevant_handles(layout, texture, entry.view_extent()) {
            for handle in handles(layout, range) {
                for region in &handle.handles {
                    if region.dirty() {
                        if consume {
                            region.reprotect(false)?;
                        }
                        dirty = true;
                    }
                }
            }
        }
        Ok(dirty)
    }

    /// Consumes the CPU writes the tracking regions of `group`, the group of
    /// a sparse-resident storage over `range`, recorded: `written` takes the
    /// texture bytes of each written region whose handle holds no GPU
    /// writes, and `modified` the bytes of each handle that does, whose GPU
    /// data wins over the guest's.
    pub(super) fn take_tile_writes(
        &self,
        group: &TextureGroup,
        range: &MultiRange,
        written: &mut Vec<Range<u64>>,
        modified: &mut Vec<Range<u64>>,
    ) -> Result<(), TextureCacheError> {
        let parts: Vec<_> = mapped_parts(range).collect();
        for handle in &self.group_layout(group).handles {
            let span = handle.offset as u64..(handle.offset + handle.size) as u64;
            let gpu = handle.modified();
            if gpu {
                modified.push(span.clone());
            }
            for (region, (bytes, _)) in handle.handles.iter().zip(mapped_spans(&parts, span)) {
                if region.dirty() {
                    region.reprotect(false)?;
                    if !gpu {
                        written.push(bytes);
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether a handle of `texture` holds data a GPU command wrote.
    pub(super) fn holds_gpu_data(&self, texture: TextureId) -> bool {
        let Some(entry) = self.get(texture) else {
            return false;
        };
        let Some(group) = entry.group.as_deref() else {
            return false;
        };
        let layout = self.group_layout(group);
        group
            .relevant_handles(layout, texture, entry.view_extent())
            .any(|range| handles(layout, range).any(|handle| handle.modified()))
    }

    pub(crate) fn discard_data(&self, texture: TextureId) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        let group = entry
            .group
            .as_deref()
            .ok_or(TextureCacheError::MissingGroup)?;
        let layout = self.group_layout(group);
        for range in group.relevant_handles(layout, texture, entry.view_extent()) {
            for handle in handles(layout, range) {
                handle.discard_data()?;
            }
        }
        entry.shared.clear_dirty();
        Ok(())
    }

    pub(super) fn synchronize_group_memory(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let group = self
            .texture(texture)?
            .group
            .clone()
            .ok_or(TextureCacheError::MissingGroup)?;
        self.flush_incompatible_overlaps_if_needed(&group)?;
        let Some(state) = self.group_state_mut(&group) else {
            return Ok(());
        };
        let layout = state.layout.clone();
        let mut load_needed = std::mem::take(&mut state.load_needed);
        let result = self.synchronize_handles(&group, &layout, texture, &mut load_needed, owner);
        if let Some(state) = self.group_state_mut(&group) {
            state.load_needed = load_needed;
        }
        result
    }

    fn synchronize_handles(
        &mut self,
        group: &TextureGroup,
        layout: &GroupLayout,
        texture: TextureId,
        load_needed: &mut Vec<bool>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let extent = self.texture(texture)?.view_extent();
        for range in group.relevant_handles(layout, texture, extent) {
            let mut dirty = false;
            let mut any_modified = false;
            let mut any_not_dirty = false;
            load_needed.resize(range.count, false);
            for (index, handle) in handles(layout, range).enumerate() {
                let modified = handle.modified();
                let mut handle_dirty = false;
                let mut handle_unmapped = false;
                for region in &handle.handles {
                    if region.dirty() {
                        region.reprotect(false)?;
                        handle_dirty = true;
                    } else {
                        handle_unmapped |= region.unmapped();
                    }
                }
                // Data written by the GPU is preferred while it is modified. A
                // CPU write flushes before writing, which clears the flag.
                if modified {
                    handle_dirty = false;
                }
                // A pending copy is preferred over this handle's own data.
                if handle.needs_copy() && self.copy_handle(handle, None, owner)? {
                    any_modified = true;
                    handle_dirty = false;
                } else {
                    any_modified |= modified;
                    dirty |= handle_dirty;
                }
                if handle.needs_copy() {
                    // The deferred copy remains pending; retry on the next use.
                    self.texture(texture)?.shared.signal_group_dirty();
                }
                let load = handle_dirty && !handle_unmapped;
                any_not_dirty |= !load;
                load_needed[index] = load;
            }
            if dirty {
                if any_not_dirty || (layout.handles.len() > 1 && (any_modified || range.split)) {
                    // Only the layers and levels with dirty handles are loaded.
                    self.synchronize_partial(group, layout, range, load_needed)?;
                } else {
                    self.synchronize_full(texture)?;
                }
            }
        }
        Ok(())
    }

    fn synchronize_partial(
        &mut self,
        group: &TextureGroup,
        layout: &GroupLayout,
        range: HandleRange,
        load_needed: &[bool],
    ) -> Result<(), TextureCacheError> {
        let storage_id = group.storage_id;
        let Some(storage) = self.get(storage_id) else {
            return Ok(());
        };
        let (storage_range, storage_size) = (storage.range.clone(), storage.size());
        let mut span_end_index = None;
        let mut span_base = 0;
        let mut data = Vec::new();
        for index in 0..range.count {
            if !load_needed[index] {
                continue;
            }
            let info = group.handle_information(layout, range.base + index);
            if span_end_index.is_none_or(|end| end < index) {
                let mut end_index = index;
                if group.is_3d {
                    // Load the following handles that need it in one read.
                    while end_index + 1 < range.count && load_needed[end_index + 1] {
                        end_index += 1;
                    }
                }
                span_end_index = Some(end_index);
                let end_info = if end_index == index {
                    info
                } else {
                    group.handle_information(layout, range.base + end_index)
                };
                span_base = group.all_offsets[info.index];
                let span_last = group.all_offsets
                    [end_info.index + (end_info.layers * end_info.levels) as usize - 1];
                let end_offset = (span_last
                    + group.slice_sizes[(end_info.base_level + end_info.levels - 1) as usize])
                    .min(storage_size as i64);
                data = super::read_range(
                    &group.context,
                    &storage_range.slice(span_base as u64, (end_offset - span_base) as u64),
                )?;
            }
            // Only one of layers and levels exceeds one: partial loads happen
            // only with sub-image views.
            for layer in 0..info.layers {
                for level in 0..info.levels {
                    let offset = group.all_offsets
                        [group.offset_index(info.base_layer + layer, info.base_level + level)];
                    self.set_data_slice_from_guest(
                        storage_id,
                        &data[(offset - span_base) as usize..],
                        offset as usize,
                        info.base_layer + layer,
                        info.base_level + level,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Synchronizes the textures that copy from the handles of `texture`.
    pub(super) fn synchronize_dependents(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        let Some(group) = entry.group.clone() else {
            return Ok(());
        };
        let extent = entry.view_extent();
        let layout = self.group_layout_arc(&group);
        for range in group.relevant_handles(&layout, texture, extent) {
            for handle in handles(&layout, range) {
                for storage in handle.deferred_copy_storages() {
                    if self.get(storage).is_some() {
                        self.synchronize_memory(storage, owner)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn should_flush_trigger_tracking(&self, group: &TextureGroup) -> bool {
        self.group_state(group).is_some_and(|state| {
            state
                .incompatible_overlaps
                .iter()
                .any(|overlap| overlap.group.flush_incompatible_overlaps)
        })
    }

    /// Writes slices of the storage back to guest memory from the GPU.
    fn flush_slices(
        &mut self,
        group: &TextureGroup,
        tracked: bool,
        slices: std::ops::Range<i32>,
    ) -> Result<(), TextureCacheError> {
        let storage = group.storage_id;
        for index in slices {
            let entry = self.texture(storage)?;
            let (range, size) = (entry.range.clone(), entry.size());
            let shared = entry.shared.clone();
            group.writeback_slice(
                &shared,
                (&range, size),
                tracked,
                index as usize,
                |region, offset, layer, level| {
                    self.texture_data_slice_from_gpu(
                        storage,
                        (region, offset as usize),
                        (layer, level),
                        tracked,
                    )
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn flush_group_modified(
        &mut self,
        texture: TextureId,
        tracked: bool,
    ) -> Result<bool, TextureCacheError> {
        let entry = self.texture(texture)?;
        let group = entry.group.clone().ok_or(TextureCacheError::MissingGroup)?;
        let extent = entry.view_extent();
        let tracked = tracked || self.should_flush_trigger_tracking(&group);
        if self.get(group.storage_id).is_none() {
            return Ok(false);
        }
        let layout = self.group_layout_arc(&group);
        let sparse = self
            .get(group.storage_id)
            .is_some_and(super::Texture::is_sparse_resident);
        let mut flushed = false;
        for range in group.relevant_handles(&layout, texture, extent) {
            let mut start_slice = 0;
            let mut end_slice = 0;
            let mut all_modified = true;
            for handle in handles(&layout, range) {
                if handle.modified() {
                    if end_slice < handle.base_slice {
                        if end_slice > start_slice {
                            self.flush_slices(&group, tracked, start_slice..end_slice)?;
                            flushed = true;
                        }
                        start_slice = handle.base_slice;
                    }
                    end_slice = handle.base_slice + handle.slice_count;
                    if tracked {
                        handle.set_modified(false);
                        for view in handle.overlaps.lock().unwrap().iter() {
                            view.signal_modified_dirty();
                        }
                    }
                } else {
                    all_modified = false;
                }
            }
            if end_slice > start_slice {
                // A sparse-resident image is read back slice by slice.
                if all_modified && !range.split && !sparse {
                    self.flush(texture, tracked)?;
                } else {
                    self.flush_slices(&group, tracked, start_slice..end_slice)?;
                }
                flushed = true;
            }
        }
        if let Some(storage) = self.get(group.storage_id) {
            storage.shared.signal_modified_dirty();
        }
        Ok(flushed)
    }

    /// Stops overlapping groups' handles from flushing over `texture`, which
    /// holds their memory's data. The overlap list is taken out of the group's
    /// state for the walk, so no group reference is cloned.
    fn clear_incompatible_overlaps(&mut self, texture: TextureId) -> Result<(), TextureCacheError> {
        let Some(state) = self.texture_group_state_mut(texture) else {
            return Ok(());
        };
        if !state.incompatible_overlaps_dirty {
            return Ok(());
        }
        state.incompatible_overlaps_dirty = false;
        let overlaps = std::mem::take(&mut state.incompatible_overlaps);
        {
            let entry = self.texture(texture)?;
            let own = entry.group.as_deref();
            for incompatible in &overlaps {
                self.clear_modified_gpu(&incompatible.group, &entry.range, own);
            }
        }
        for incompatible in &overlaps {
            self.signal_incompatible_overlap_modified(&incompatible.group);
        }
        if let Some(state) = self.texture_group_state_mut(texture) {
            debug_assert!(state.incompatible_overlaps.is_empty());
            state.incompatible_overlaps = overlaps;
        }
        Ok(())
    }

    /// The state of the group of `texture`.
    fn texture_group_state_mut(&mut self, texture: TextureId) -> Option<&mut GroupState> {
        let group = self.get(texture)?.group.as_ref()?;
        let (storage, group) = (group.storage_id, Arc::as_ptr(group));
        let storage = self.get_mut(storage)?;
        if !storage
            .group
            .as_ref()
            .is_some_and(|own| std::ptr::eq(Arc::as_ptr(own), group))
        {
            return None;
        }
        storage.group_state.as_mut()
    }

    /// Clears modification state and signals the storage's views in the arena.
    fn clear_modified_gpu(
        &self,
        group: &TextureGroup,
        range: &MultiRange,
        ignore: Option<&TextureGroup>,
    ) {
        let Some(storage) = self.get(group.storage_id) else {
            return;
        };
        let views = storage
            .views
            .iter()
            .filter_map(|view| self.get(*view))
            .map(|view| &*view.shared);
        group.clear_modified_with(
            range,
            ignore,
            (&storage.shared, &storage.range),
            self.group_layout(group),
            views,
        );
    }

    /// Marks the handles covering `texture` as modified, updating binding state
    /// when `bound` is given. Returns true when a handle requests a host sync.
    pub(super) fn signal_group_modified(
        &mut self,
        texture: TextureId,
        bound: Option<bool>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<bool, TextureCacheError> {
        self.texture(texture)?
            .group
            .as_ref()
            .ok_or(TextureCacheError::MissingGroup)?
            .signal_modified_sequence();
        self.clear_incompatible_overlaps(texture)?;
        let entry = self.texture(texture)?;
        let group = entry
            .group
            .as_ref()
            .ok_or(TextureCacheError::MissingGroup)?;
        let layout = self.group_layout(group);
        let mut force_sync = false;
        for range in group.relevant_handles(layout, texture, entry.view_extent()) {
            for handle in handles(layout, range) {
                match bound {
                    None => handle.signal_modified(group, owner)?,
                    Some(bound) => force_sync |= handle.signal_modifying(group, bound, owner)?,
                }
            }
        }
        Ok(force_sync)
    }

    /// Adds `view` to the views of `group`'s storage, whose view list
    /// already holds it.
    pub(super) fn add_group_view(
        &mut self,
        group: &Arc<TextureGroup>,
        view: TextureId,
    ) -> Result<(), TextureCacheError> {
        *group.views.lock().unwrap() = self
            .view_offsets(group)
            .into_iter()
            .map(|(view, _)| view)
            .collect();
        let layout = self.group_layout_arc(group);
        let mut rebuilt = false;
        if !(layout.has_layer_views && layout.has_mip_views) {
            let (mut layer_views, mut mip_views) = (layout.has_layer_views, layout.has_mip_views);
            if let Some(storage) = self.get(group.storage_id) {
                for info in storage
                    .views
                    .iter()
                    .filter_map(|view| self.get(*view))
                    .map(|view| &view.info)
                {
                    if info.slices() < group.layers {
                        layer_views = true;
                    }
                    if info.levels < group.levels {
                        mip_views = true;
                    }
                }
            }
            let (layer_views, mip_views) = group.propagate_granularity(layer_views, mip_views);
            if layer_views != layout.has_layer_views || mip_views != layout.has_mip_views {
                self.recalculate_handle_regions(group, layer_views, mip_views, false)?;
                rebuilt = true;
            }
        }
        if !rebuilt {
            let view = self.texture(view)?;
            let offset = group.find_offset((view.first_layer, view.first_level));
            for handle in &layout.handles {
                handle.add_overlap(offset, &view.shared);
            }
        }
        self.signal_all_dirty(group);
        Ok(())
    }

    /// Removes `view` from the views of `group`'s storage, whose view list
    /// no longer holds it.
    pub(super) fn remove_group_view(&self, group: &TextureGroup, view: TextureId) {
        *group.views.lock().unwrap() = self
            .view_offsets(group)
            .into_iter()
            .map(|(view, _)| view)
            .collect();
        let Some(view) = self.get(view) else {
            return;
        };
        let offset = group.find_offset((view.first_layer, view.first_level));
        for handle in &self.group_layout(group).handles {
            handle.remove_overlap(offset, &view.shared);
        }
    }

    /// `group` takes the handle state and
    /// overlaps of `other`, the group of a texture that became its view.
    pub(super) fn inherit_group(
        &mut self,
        group: &Arc<TextureGroup>,
        other: &Arc<TextureGroup>,
    ) -> Result<(), TextureCacheError> {
        let layout = self.group_layout_arc(group);
        let other_layout = self.group_layout_arc(other);
        let layer_views = layout.has_layer_views || other_layout.has_layer_views;
        let mip_views = layout.has_mip_views || other_layout.has_mip_views;
        if layer_views != layout.has_layer_views || mip_views != layout.has_mip_views {
            self.recalculate_handle_regions(group, layer_views, mip_views, false)?;
        }
        let incompatible = self
            .group_state(other)
            .map(|state| state.incompatible_overlaps.clone())
            .unwrap_or_default();
        for overlap in incompatible {
            self.register_overlap(group, overlap.clone(), None)?;
            if let Some(state) = self.group_state_mut(&overlap.group) {
                state
                    .incompatible_overlaps
                    .retain(|entry| !Arc::ptr_eq(&entry.group, other));
            }
        }
        let (Some(storage), Some(other_storage)) =
            (self.get(group.storage_id), self.get(other.storage_id))
        else {
            return Ok(());
        };
        let relative_offset = storage
            .range
            .find_offset(&other_storage.range)
            .map_or(-1, |offset| offset as i64);
        group.inherit_handles(
            &other_layout.handles,
            &self.group_layout_arc(group).handles,
            relative_offset,
        )
    }

    fn replace_handles(
        &mut self,
        group: &Arc<TextureGroup>,
        layout: GroupLayout,
        range_changed: bool,
    ) -> Result<(), TextureCacheError> {
        let old = self.group_layout_arc(group);
        // A sparse-resident storage finds the pages a mapping change touches
        // by comparing its ranges, so its new handles start clean too.
        let tiles = self
            .get(group.storage_id)
            .is_some_and(super::Texture::is_sparse_resident);
        if !old.handles.is_empty() || old.has_layer_views || old.has_mip_views {
            // Replaced handles start clean.
            for handle in &layout.handles {
                if range_changed && !tiles {
                    // A range not in the previous mapping was newly mapped and
                    // must be synchronized.
                    if handle.handles.is_empty() {
                        continue;
                    }
                    for old_handle in &old.handles {
                        if !handle.overlaps_with(old_handle.offset, old_handle.size) {
                            continue;
                        }
                        for region in &handle.handles {
                            if old_handle.handles.iter().any(|old| {
                                old.real_address() == region.real_address()
                                    && old.real_size() == region.real_size()
                            }) {
                                region.reprotect(false)?;
                            }
                        }
                    }
                } else {
                    for region in &handle.handles {
                        region.reprotect(false)?;
                    }
                }
            }
            group.inherit_handles(&old.handles, &layout.handles, 0)?;
            for old_handle in &old.handles {
                for region in &old_handle.handles {
                    region.dispose()?;
                }
            }
        }
        let layout = Arc::new(layout);
        *group.layout.write().unwrap() = layout.clone();
        if let Some(state) = self.group_state_mut(group) {
            state.layout = layout;
        }
        Ok(())
    }

    fn recalculate_handle_regions(
        &mut self,
        group: &Arc<TextureGroup>,
        has_layer_views: bool,
        has_mip_views: bool,
        range_changed: bool,
    ) -> Result<(), TextureCacheError> {
        let Some(storage) = self.get(group.storage_id) else {
            return Ok(());
        };
        if group.is_buffer {
            return self.replace_handles(
                group,
                GroupLayout {
                    handles: Vec::new(),
                    has_layer_views,
                    has_mip_views,
                },
                range_changed,
            );
        }
        let (range, size) = (storage.range.clone(), storage.size());
        let views = self.view_offsets(group);
        let mut handles = Vec::new();
        if !(has_mip_views || has_layer_views) {
            // One dirty region.
            let mut regions = Vec::new();
            for (bytes, address) in mapped_parts(&range) {
                regions.push(group.generate_handle(address, bytes.end - bytes.start)?);
            }
            let handle = TextureGroupHandle::new(
                group,
                0,
                size,
                (0, 0),
                (0, group.all_offsets.len() as i32),
                regions,
            );
            handle.recalculate_overlaps(&views);
            handles.push(handle);
        } else {
            // A texture with mip views has layer views too (2D), and one with
            // layer views has mip views too (3D); view matching enforces it.
            let mut layer_handles = if has_layer_views { group.layers } else { 1 };
            let level_handles = if has_mip_views { group.levels } else { 1 };
            let full = has_layer_views && has_mip_views;
            let parts: Vec<_> = mapped_parts(&range).collect();
            if group.is_3d {
                for level in 0..level_handles {
                    let (start, count) = group.level_range_3d(level);
                    // A layer view is also a mip view.
                    let count = if has_layer_views { 1 } else { count };
                    for layer in 0..layer_handles {
                        handles.push(group.generate_handles(
                            size,
                            &parts,
                            &views,
                            ((start + layer) as usize, count as usize),
                            full,
                        )?);
                    }
                    layer_handles = (layer_handles >> 1).max(1);
                }
            } else {
                for layer in 0..layer_handles {
                    for level in 0..level_handles {
                        let start = level + layer * group.levels;
                        // A mip view is also a layer view.
                        let count = if has_mip_views { 1 } else { group.levels };
                        handles.push(group.generate_handles(
                            size,
                            &parts,
                            &views,
                            (start as usize, count as usize),
                            full,
                        )?);
                    }
                }
            }
        }
        self.replace_handles(
            group,
            GroupLayout {
                handles,
                has_layer_views,
                has_mip_views,
            },
            range_changed,
        )
    }

    pub(super) fn group_range_changed(
        &mut self,
        group: &Arc<TextureGroup>,
    ) -> Result<(), TextureCacheError> {
        self.recalculate_handle_regions(group, true, true, true)?;
        self.signal_all_dirty(group);
        Ok(())
    }

    fn ensure_full_subdivision(
        &mut self,
        group: &Arc<TextureGroup>,
    ) -> Result<(), TextureCacheError> {
        let full = {
            let layout = self.group_layout(group);
            layout.has_layer_views && layout.has_mip_views
        };
        if !full {
            self.recalculate_handle_regions(group, true, true, false)?;
        }
        Ok(())
    }

    /// Copy dependencies between the handles of `group` at `first_layer` and
    /// `first_level` and those of `other`.
    pub(super) fn create_group_texture_copy_dependency(
        &mut self,
        group: &Arc<TextureGroup>,
        other: TextureId,
        (first_layer, first_level): (i32, i32),
        copy_to: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let Some(other_group) = self.texture(other)?.group.clone() else {
            return Ok(());
        };
        self.ensure_full_subdivision(group)?;
        self.ensure_full_subdivision(&other_group)?;
        // The texture can be several disjoint regions of its storage, for
        // example a level of an array texture.
        let layout = self.group_layout_arc(group);
        let other_layout = self.group_layout_arc(&other_group);
        let other_entry = self.texture(other)?;
        let (slices, levels) = (other_entry.info.slices(), other_entry.info.levels);
        let other_extent = other_entry.view_extent();
        let mut target =
            group.relevant_handles_at(&layout, first_layer, first_level, slices, levels);
        let mut others = other_group.relevant_handles(&other_layout, other, other_extent);
        let (mut target_region, mut other_region) = ((0, 0), (0, 0));
        loop {
            if target_region.1 == 0 {
                let Some(next) = target.next() else { break };
                target_region = (next.base, next.count);
            }
            if other_region.1 == 0 {
                let Some(next) = others.next() else { break };
                other_region = (next.base, next.count);
            }
            let (Some(handle), Some(other_handle)) = (
                layout.handles.get(target_region.0),
                other_layout.handles.get(other_region.0),
            ) else {
                break;
            };
            target_region = (target_region.0 + 1, target_region.1 - 1);
            other_region = (other_region.0 + 1, other_region.1 - 1);
            handle.create_copy_dependency(other_handle, copy_to);
            // With copy_to this texture copies to the other, else the reverse.
            if copy_to {
                self.copy_handle(other_handle, Some(handle), owner)?;
            } else {
                self.copy_handle(handle, Some(other_handle), owner)?;
            }
        }
        Ok(())
    }

    fn create_group_copy_dependency(
        &mut self,
        group: &Arc<TextureGroup>,
        other: &Arc<TextureGroup>,
        copy_to: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let (Some(storage), Some(other_storage)) =
            (self.get(group.storage_id), self.get(other.storage_id))
        else {
            return Ok(());
        };
        let (range, other_range) = (storage.range.clone(), other_storage.range.clone());
        let (info, other_info) = (storage.info.clone(), other_storage.info.clone());
        for index in 0..group.all_offsets.len() {
            let (_, level) = group.layer_level_for_view(index);
            let base = range
                .slice(group.all_offsets[index] as u64, 1)
                .sub_range(0)
                .address;
            let other_count = self.group_layout(other).handles.len();
            for other_index in 0..other_count {
                let (_, other_level) = other.layer_level_for_view(other_index);
                let other_base = other_range
                    .slice(other.all_offsets[other_index] as u64, 1)
                    .sub_range(0)
                    .address;
                if base == other_base
                    && texture_compatibility::view_layout_compatible_levels(
                        &info,
                        &other_info,
                        level,
                        other_level,
                    )
                    && texture_compatibility::copy_size_matches(
                        &info,
                        &other_info,
                        level,
                        other_level,
                    )
                {
                    // The textures are copy compatible.
                    self.ensure_full_subdivision(group)?;
                    self.ensure_full_subdivision(other)?;
                    let (Some(handle), Some(other_handle)) = (
                        self.group_layout(group).handles.get(index).cloned(),
                        self.group_layout(other).handles.get(other_index).cloned(),
                    ) else {
                        continue;
                    };
                    handle.create_copy_dependency(&other_handle, copy_to);
                    if copy_to {
                        self.copy_handle(&other_handle, Some(&handle), owner)?;
                    } else {
                        self.copy_handle(&handle, Some(&other_handle), owner)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn register_incompatible_overlap(
        &mut self,
        group: &Arc<TextureGroup>,
        other: TextureIncompatibleOverlap,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        self.register_overlap(group, other, Some(owner))
    }

    fn register_overlap(
        &mut self,
        group: &Arc<TextureGroup>,
        other: TextureIncompatibleOverlap,
        copy_owner: Option<&crate::host_sync::SyncRegistry>,
    ) -> Result<(), TextureCacheError> {
        let known = self.group_state(group).is_some_and(|state| {
            state
                .incompatible_overlaps
                .iter()
                .any(|overlap| Arc::ptr_eq(&overlap.group, &other.group))
        });
        if !known {
            if let Some(owner) = copy_owner
                && other.compatibility == TextureViewCompatibility::LayoutIncompatible
            {
                self.create_group_copy_dependency(group, &other.group, false, owner)?;
            }
            if let Some(state) = self.group_state_mut(group) {
                state.incompatible_overlaps.push(other.clone());
            }
            if let Some(state) = self.group_state_mut(&other.group) {
                state
                    .incompatible_overlaps
                    .push(TextureIncompatibleOverlap {
                        group: group.clone(),
                        compatibility: other.compatibility,
                    });
            }
        }
        self.signal_incompatible_overlap_modified(&other.group);
        self.signal_incompatible_overlap_modified(group);
        Ok(())
    }

    /// Copies into `to` from `from`, or from its deferred copy when `from`
    /// is `None`. True when a copy happened.
    pub(super) fn copy_handle(
        &mut self,
        to: &Arc<TextureGroupHandle>,
        from: Option<&Arc<TextureGroupHandle>>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<bool, TextureCacheError> {
        let Some(from) = to.copy_source(from) else {
            return Ok(false);
        };
        let (Some(from_storage), Some(to_storage)) = (
            from.group().map(|group| group.storage_id),
            to.group().map(|group| group.storage_id),
        ) else {
            return Ok(false);
        };
        let (Some(source), Some(destination)) = (self.get(from_storage), self.get(to_storage))
        else {
            return Ok(false);
        };
        if source.scale_factor != destination.scale_factor {
            self.propagate_scale(to_storage, from_storage)?;
        }
        let (source, destination) = (self.texture(from_storage)?, self.texture(to_storage)?);
        if let (Some(from_host), Some(to_host)) = (&source.host_texture, &destination.host_texture)
        {
            super::host_copy::copy_slice(
                self.context(),
                (from_host, &source.info, from.position()),
                (to_host, &destination.info, to.position()),
            )?;
        }
        to.copied_from(&from, owner)?;
        Ok(true)
    }

    /// Releases the group using the GPU-thread state held by its storage.
    pub(super) fn dispose_group(
        &mut self,
        group: &Arc<TextureGroup>,
        state: Option<GroupState>,
    ) -> Result<(), TextureCacheError> {
        let layout = std::mem::replace(&mut *group.layout.write().unwrap(), disposed_layout());
        for handle in &layout.handles {
            handle.dispose()?;
        }
        group.views.lock().unwrap().clear();
        let overlaps = state
            .map(|state| state.incompatible_overlaps)
            .unwrap_or_default();
        for incompatible in overlaps {
            if let Some(state) = self.group_state_mut(&incompatible.group) {
                state
                    .incompatible_overlaps
                    .retain(|overlap| !Arc::ptr_eq(&overlap.group, group));
            }
        }
        let buffer = group.flush_buffer.lock().unwrap().take();
        group.has_flush_buffer.store(false, Ordering::Release);
        if let Some(buffer) = buffer {
            group.context.renderer.delete_buffer(buffer.handle)?;
        }
        Ok(())
    }
}
/// The mapped parts of `range`: their texture bytes and the CPU address of
/// their first byte, in order.
pub(super) fn mapped_parts(range: &MultiRange) -> impl Iterator<Item = MappedPart> + '_ {
    range
        .sub_ranges()
        .scan(0, |offset, part| {
            let start = *offset;
            *offset += part.size;
            Some((!part.is_unmapped()).then_some((start..*offset, part.address)))
        })
        .flatten()
}

/// A mapped part of a range: its texture bytes and the CPU address of its
/// first byte.
type MappedPart = (Range<u64>, u64);

/// The mapped parts of the texture bytes `span` of a range whose mapped
/// parts are `parts`, in order. A handle has one tracking region for each.
fn mapped_spans(parts: &[MappedPart], span: Range<u64>) -> impl Iterator<Item = MappedPart> + '_ {
    let first = parts.partition_point(|(bytes, _)| bytes.end <= span.start);
    parts[first..]
        .iter()
        .take_while(move |(bytes, _)| bytes.start < span.end)
        .map(move |(bytes, address)| {
            let start = bytes.start.max(span.start);
            let end = bytes.end.min(span.end);
            (start..end, address + (start - bytes.start))
        })
        .filter(|(bytes, _)| !bytes.is_empty())
}

#[derive(Clone, Copy)]
struct HandleInformation {
    base_layer: i32,
    base_level: i32,
    levels: i32,
    layers: i32,
    index: usize,
}

fn handles(
    layout: &GroupLayout,
    range: HandleRange,
) -> impl Iterator<Item = &Arc<TextureGroupHandle>> {
    layout.handles.iter().skip(range.base).take(range.count)
}

fn overlaps(handle: &RegionHandle, address: u64, size: u64) -> bool {
    handle.real_address() < address + size && address < handle.real_address() + handle.real_size()
}

#[cfg(test)]
#[path = "texture_group_tests.rs"]
mod tests;
