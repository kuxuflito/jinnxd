//! Guest descriptor pools and the texture references held by their entries.
mod arrays;
pub use arrays::TextureArraySource;

use crate::tracking_ids::POOL_RESOURCE;
use crate::{
    GpuAddressSpace, GpuArchitecture, GuestTexelSelection, TextureCache, TextureCacheError,
    TextureDescriptor, TextureFormatInfo, TextureInfo,
    image::{Texture, TextureId, TexturePoolOwner, TextureSearchFlags},
    lookup_texture_format,
    pool_sequence::PoolSequence,
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{MemoryRange, MultiRegionHandle, PAGE_SIZE};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, atomic::AtomicI32},
};

const DESCRIPTOR_SIZE: u64 = 32;

/// What a lookup does when a mapping change overtook it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Overtaken {
    /// Processes the entry's remap request before answering.
    Repair,
    /// Answers with the texture it found.
    Accept,
}

struct DereferenceRequest {
    remapped: bool,
    texture: TextureId,
    id: i32,
}

/// Why a pool entry without a texture has none.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryState {
    /// The next lookup looks the texture up.
    Unchecked,
    /// The descriptor names no texture until it changes.
    Invalid,
    /// No page of the texture's range mapped at this revision of the
    /// address space; a lookup at a later revision checks again.
    Unmapped { revision: u64 },
}

/// Textures of other formats over one texture.
struct TextureAliasList {
    texture: TextureId,
    aliases: Vec<(jinnxd_vulkan::Format, TextureId)>,
}

/// The part of the pool that textures reach from other threads: its items,
/// changed by forced removal and remapping, and the dereference queue the
/// GPU thread processes. Each item holds a reference to its texture.
pub(crate) struct TexturePoolItems {
    items: Mutex<Vec<Option<TextureId>>>,
    dereference_queue: Mutex<VecDeque<DereferenceRequest>>,
    alias_lists: Mutex<Vec<TextureAliasList>>,
}

impl TexturePoolItems {
    fn take(&self, id: i32) -> Option<TextureId> {
        self.items.lock().unwrap()[id as usize].take()
    }

    fn get(&self, id: usize) -> Option<TextureId> {
        self.items.lock().unwrap()[id]
    }

    fn set(&self, id: usize, texture: Option<TextureId>) {
        self.items.lock().unwrap()[id] = texture;
    }

    pub(crate) fn force_remove(
        &self,
        cache: &mut TextureCache,
        texture: TextureId,
        id: i32,
    ) -> Result<(), TextureCacheError> {
        self.take(id);
        cache.decrement_reference_count(texture)?;
        self.remove_alias_list(cache, texture)
    }

    /// Queues removal of the pool reference for the GPU thread.
    pub(crate) fn force_remove_deferred(&self, texture: TextureId, id: i32) {
        if self.take(id).is_some() {
            self.dereference_queue
                .lock()
                .unwrap()
                .push_back(DereferenceRequest {
                    remapped: false,
                    texture,
                    id: 0,
                });
        }
    }

    /// Queues another lookup because the texture can remain partly mapped.
    pub(crate) fn queue_update_mapping(&self, texture: TextureId, id: i32) {
        if self.take(id) == Some(texture) {
            self.dereference_queue
                .lock()
                .unwrap()
                .push_back(DereferenceRequest {
                    remapped: true,
                    texture,
                    id,
                });
        }
    }

    fn remove_alias_list(
        &self,
        cache: &mut TextureCache,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        let list = {
            let mut lists = self.alias_lists.lock().unwrap();
            lists
                .iter()
                .position(|list| list.texture == texture)
                .map(|index| lists.remove(index))
        };
        if let Some(list) = list {
            for (_, alias) in list.aliases {
                cache.decrement_reference_count(alias)?;
            }
        }
        Ok(())
    }
}

/// Page-tracked descriptor storage in guest memory.
pub(crate) struct TexturePool {
    owner: std::rc::Rc<crate::host_sync::SyncRegistry>,
    /// The texture header layout of the pool's entries.
    architecture: GpuArchitecture,
    address: u64,
    memory: RetainedProcessMemory,
    items: Arc<TexturePoolItems>,
    descriptor_cache: Vec<TextureDescriptor>,
    invalid: Vec<EntryState>,
    tracking: MultiRegionHandle,
    sequence: Arc<PoolSequence>,
    /// The address space of the latest lookup, for the remapping requests
    /// processed when the pool is dropped.
    maps: Option<GpuAddressSpace>,
}

impl TexturePool {
    pub(crate) fn array_sequence(&self) -> &Arc<PoolSequence> {
        &self.sequence
    }

    fn new(
        memory: RetainedProcessMemory,
        owner: std::rc::Rc<crate::host_sync::SyncRegistry>,
        context: Arc<AtomicI32>,
        address: u64,
        maximum_id: i32,
        architecture: GpuArchitecture,
    ) -> Result<Self, TextureCacheError> {
        // Maximum ID -1 is an empty pool.
        let count = maximum_id
            .checked_add(1)
            .filter(|&n| n >= 0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(TextureCacheError::InvalidMaximumId)?;
        let size = count as u64 * DESCRIPTOR_SIZE;
        let mut items = Vec::new();
        items.try_reserve_exact(count)?;
        items.resize(count, None);
        let mut descriptor_cache = Vec::new();
        descriptor_cache.try_reserve_exact(count)?;
        descriptor_cache.resize(count, TextureDescriptor::from_words([0; 8]));
        let mut invalid = Vec::new();
        invalid.try_reserve_exact(count)?;
        invalid.resize(count, EntryState::Unchecked);
        let tracking = memory.begin_granular_tracking(
            address,
            size,
            Vec::new(),
            PAGE_SIZE,
            POOL_RESOURCE,
            jinnxd_memory::RegionFlags::NONE,
        )?;
        let sequence = Arc::new(PoolSequence::new(context));
        let callback = sequence.clone();
        tracking.register_precise_action(
            address,
            size,
            Some(Arc::new(move |_, _, write| {
                if write {
                    callback.precise_write();
                }
                false
            })),
        )?;
        Ok(Self {
            address,
            memory,
            owner,
            architecture,
            items: Arc::new(TexturePoolItems {
                items: Mutex::new(items),
                dereference_queue: Mutex::new(VecDeque::new()),
                alias_lists: Mutex::new(Vec::new()),
            }),
            descriptor_cache,
            invalid,
            tracking,
            sequence,
            maps: None,
        })
    }

    pub(crate) fn modified_sequence(&self) -> i32 {
        self.sequence.modified()
    }

    /// Reads the descriptor of `id` in guest memory without synchronization;
    /// returns `None` beyond the pool.
    pub(crate) fn guest_descriptor(
        &self,
        id: u32,
    ) -> Result<Option<TextureDescriptor>, TextureCacheError> {
        let id = id as usize;
        if id >= self.descriptor_cache.len() {
            return Ok(None);
        }
        self.read_descriptor(id).map(Some)
    }

    fn read_descriptor(&self, id: usize) -> Result<TextureDescriptor, TextureCacheError> {
        let mut bytes = [0; 32];
        self.memory
            .device_view()
            .read_untracked(self.address + id as u64 * DESCRIPTOR_SIZE, &mut bytes)?;
        Ok(TextureDescriptor::from_bytes(&bytes)?)
    }

    /// The texture and descriptor of an entry for descriptor arrays, without
    /// synchronization.
    pub(crate) fn array_entry(
        &self,
        id: u32,
    ) -> Result<(Option<TextureId>, TextureDescriptor), TextureCacheError> {
        let id = id as usize;
        if id >= self.descriptor_cache.len() {
            return Ok((None, TextureDescriptor::from_words([0; 8])));
        }
        match self.items.get(id) {
            Some(texture) => Ok((Some(texture), self.descriptor_cache[id])),
            None => Ok((None, self.read_descriptor(id)?)),
        }
    }

    /// The buffer texture of an entry for descriptor arrays, in `format`
    /// when given, without synchronization or creation.
    pub(crate) fn array_texel_entry(
        &self,
        cache: &TextureCache,
        id: u32,
        format: Option<jinnxd_vulkan::Format>,
    ) -> Result<(Option<GuestTexelSelection>, TextureDescriptor), TextureCacheError> {
        let (texture, descriptor) = self.array_entry(id)?;
        let texture = texture.and_then(|texture| cache.get(texture));
        let texture = match (texture, format) {
            (Some(texture), Some(format)) if texture.info().format.format != format => self
                .items
                .alias_lists
                .lock()
                .unwrap()
                .iter()
                .find(|list| list.texture == texture.id())
                .and_then(|list| {
                    list.aliases
                        .iter()
                        .find(|(alias_format, _)| *alias_format == format)
                        .and_then(|(_, alias)| cache.get(*alias))
                }),
            (texture, _) => texture,
        };
        Ok((texture.and_then(Texture::texel_selection), descriptor))
    }

    /// Loads the CPU's changes to `texture`, which this pool selected.
    pub(crate) fn synchronize_selected(
        &self,
        cache: &mut TextureCache,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        cache.synchronize_memory(texture, &self.owner)
    }

    pub(crate) fn check_array_owner(&self, cache: &TextureCache) -> Result<(), TextureCacheError> {
        if !self.memory.same_memory_owner(&cache.context().memory) {
            return Err(TextureCacheError::Unsupported("texture pool process owner"));
        }
        Ok(())
    }

    /// Synchronizes descriptors and returns the sequence number of the latest change.
    pub(crate) fn check_modified(
        &mut self,
        cache: &mut TextureCache,
    ) -> Result<i32, TextureCacheError> {
        let context = self.sequence.context();
        if self.sequence.sequence() != context {
            self.sequence.assign(context);
            self.synchronize_memory(cache)?;
        }
        Ok(self.modified_sequence())
    }

    fn synchronize_memory(&mut self, cache: &mut TextureCache) -> Result<(), TextureCacheError> {
        let (start, end) = (
            self.address,
            self.address + self.descriptor_cache.len() as u64 * DESCRIPTOR_SIZE,
        );
        let mut ranges = Vec::new();
        self.tracking.query_modified(|address, size| {
            // Tracking reports whole pages; the pool's descriptors are clamped.
            let first = address.max(start);
            ranges.push(MemoryRange::new(first, (address + size).min(end) - first));
        })?;
        for range in &ranges {
            self.invalidate_range(cache, range.address, range.size)?;
        }
        if !ranges.is_empty() {
            self.sequence.publish_modified();
        }
        Ok(())
    }

    fn invalidate_range(
        &mut self,
        cache: &mut TextureCache,
        address: u64,
        size: u64,
    ) -> Result<(), TextureCacheError> {
        self.process_dereference_queue(cache, None)?;
        let first = ((address - self.address) / DESCRIPTOR_SIZE) as usize;
        let last = (address + size - self.address).div_ceil(DESCRIPTOR_SIZE) as usize;
        for id in first..last.min(self.descriptor_cache.len()) {
            if let Some(texture) = self.items.get(id) {
                let descriptor = self.read_descriptor(id)?;
                let cached = self.descriptor_cache[id];
                // The same descriptor names the same texture.
                if descriptor == cached {
                    continue;
                }
                if cache.keeps_released_at(texture, cached.gpu_address(self.architecture))? {
                    cache.add_released(texture, cached)?;
                }
                if self.items.take(id as i32).is_some() {
                    cache.decrement_pool_reference(texture, &self.items, id as i32)?;
                    self.items.remove_alias_list(cache, texture)?;
                }
            }
            self.invalid[id] = EntryState::Unchecked;
        }
        Ok(())
    }

    /// Releases queued references on the GPU thread. Returns the texture of
    /// entry `id` when a remapping put it back.
    fn process_dereference_queue(
        &mut self,
        cache: &mut TextureCache,
        id: Option<i32>,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        loop {
            let Some(request) = self.items.dereference_queue.lock().unwrap().pop_front() else {
                return Ok(None);
            };
            let texture = request.texture;
            // An unmapped storage texture without views or dependencies can
            // change its range.
            let entry = cache.texture(texture)?;
            let swappable = request.remapped
                && entry.group().is_some_and(|group| {
                    group.is_storage(texture) && !group.has_copy_dependencies()
                })
                && !entry.has_views();
            let Some(maps) = self
                .maps
                .as_ref()
                .filter(|_| swappable)
                .map(GpuAddressSpace::read_view)
            else {
                cache.decrement_reference_count(texture)?;
                self.items.remove_alias_list(cache, texture)?;
                continue;
            };
            let entry = request.id as usize;
            let descriptor = self.read_descriptor(entry)?;
            let address = descriptor.gpu_address(self.architecture);
            if descriptor != self.descriptor_cache[entry] {
                // The entry was already replaced.
                cache.decrement_reference_count(texture)?;
                continue;
            }
            let revision = maps.revision();
            let range = cache.update_partially_mapped(&maps, address, texture)?;
            // A texture that is not mapped at all loses its reference.
            if range.count() == 1 && range.sub_range(0).is_unmapped() {
                cache.decrement_reference_count(texture)?;
                continue;
            }
            self.items.set(entry, Some(texture));
            // A new pool reference, as the last one went with the unmap.
            cache.increment_pool_reference(
                texture,
                TexturePoolOwner {
                    pool: Arc::downgrade(&self.items),
                    id: request.id,
                    gpu_address: address,
                },
            )?;
            cache.decrement_reference_count(texture)?;
            // A mapping change published since the walk above found the
            // entry empty and queued no request, so the range is walked again.
            // An unchanged revision rules that out: a store advances the
            // revision before its remap actions look up the pool owners, and
            // the owner is restored above, before this second read, so a
            // later store finds it and queues a request.
            let entry = cache.texture(texture)?;
            let range = if maps.revision() == revision {
                range
            } else {
                maps.physical_regions(address, entry.size())?
            };
            if range != *entry.range() && !cache.update_mapping(texture, range)? {
                // Another texture collides with the new mapping.
                if self.items.take(request.id).is_some() {
                    cache.decrement_pool_reference(texture, &self.items, request.id)?;
                }
                continue;
            }
            if Some(request.id) == id {
                return Ok(Some(texture));
            }
            self.items.remove_alias_list(cache, texture)?;
        }
    }

    /// Whether any page of the texture `descriptor` names at `address` is
    /// mapped; None for geometry no texture has. The walk steps over absent
    /// page-table leaves, so a reserved range costs one step per leaf.
    fn any_page_mapped(
        &self,
        maps: &GpuAddressSpace,
        descriptor: &TextureDescriptor,
        address: u64,
    ) -> Option<bool> {
        let info = descriptor.info(self.architecture).ok()?;
        let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().ok()?).ok()?;
        let end = address.saturating_add(layout.guest_size() as u64);
        Some(
            maps.cpu_runs(address, end)
                .any(|run| run.cpu_address.is_some()),
        )
    }

    /// Decodes texture metadata and logs an invalid format.
    fn texture_info(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<TextureInfo, TextureCacheError> {
        let info = descriptor.info(self.architecture)?;
        if let Some((format, srgb)) = info.invalid_format {
            log::error!(target: "Gpu", "Invalid texture format 0x{format:X} (sRGB: {srgb}).");
        }
        Ok(info)
    }

    /// Selects the entry's texture, synchronized, into `texture`
    /// (see [`get_for_binding`](Self::get_for_binding)).
    fn get_internal(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: usize,
        texture: &mut Option<TextureId>,
    ) -> Result<TextureDescriptor, TextureCacheError> {
        // The second pass follows a repair that invalidated the texture, so
        // its search compares ranges; it repairs nothing and always answers.
        if let Some(descriptor) = self.look_up(cache, maps, id, texture, Overtaken::Repair)? {
            return Ok(descriptor);
        }
        let descriptor = self.look_up(cache, maps, id, texture, Overtaken::Accept)?;
        Ok(descriptor.expect("a lookup that repairs nothing answers"))
    }

    /// One pass of `get_internal`. None when a mapping change overtook the
    /// lookup and its repair left the entry empty: the entry is looked up
    /// again.
    fn look_up(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: usize,
        texture: &mut Option<TextureId>,
        overtaken: Overtaken,
    ) -> Result<Option<TextureDescriptor>, TextureCacheError> {
        let descriptor = self.read_descriptor(id)?;
        *texture = self.items.get(id);
        if let Some(texture) = *texture {
            // A texture new to the pool is synchronized at creation.
            cache.synchronize_memory(texture, &self.owner)?;
            return Ok(Some(descriptor));
        }
        // An entry can point at an uninitialized slot of the guest heap; its
        // address is checked before any other field is used.
        let address = descriptor.gpu_address(self.architecture);
        if address == 0 {
            self.invalid[id] = EntryState::Invalid;
            return Ok(Some(descriptor));
        }
        let generation = maps.buffer_mapping_generation();
        let revision = maps.revision();
        match self.invalid[id] {
            EntryState::Invalid => return Ok(Some(descriptor)),
            EntryState::Unmapped { revision: checked } if checked == revision => {
                return Ok(Some(descriptor));
            }
            _ => {}
        }
        match maps.translate(address) {
            Ok(_) => {}
            // A sparse first page starts a texture with unmapped parts, which
            // exists while any of its pages maps.
            Err(crate::memory::MapError::Sparse { .. }) => {
                match self.any_page_mapped(maps, &descriptor, address) {
                    Some(true) => {}
                    Some(false) => {
                        self.invalid[id] = EntryState::Unmapped { revision };
                        return Ok(Some(descriptor));
                    }
                    None => {
                        self.invalid[id] = EntryState::Invalid;
                        return Ok(Some(descriptor));
                    }
                }
            }
            Err(_) => {
                self.invalid[id] = EntryState::Invalid;
                return Ok(Some(descriptor));
            }
        }
        let found = match cache.find_released(&descriptor)? {
            Some(found) => {
                cache.synchronize_memory(found, &self.owner)?;
                found
            }
            None => {
                // The dereference queue can put the texture back.
                if let Some(found) = self.process_dereference_queue(cache, Some(id as i32))? {
                    *texture = Some(found);
                    return Ok(Some(descriptor));
                }
                let info = self.texture_info(&descriptor)?;
                match cache.find_or_create_texture(
                    Some(maps),
                    TextureSearchFlags::FOR_SAMPLER,
                    info,
                    None,
                    None,
                    &self.owner,
                )? {
                    Some(found) => found,
                    None => {
                        // The texture address is invalid.
                        self.invalid[id] = EntryState::Invalid;
                        return Ok(Some(descriptor));
                    }
                }
            }
        };
        self.items.set(id, Some(found));
        cache.increment_pool_reference(
            found,
            TexturePoolOwner {
                pool: Arc::downgrade(&self.items),
                id: id as i32,
                gpu_address: address,
            },
        )?;
        self.descriptor_cache[id] = descriptor;
        // A mapping change whose remap actions ran while this lookup did
        // found a partially mapped texture without this entry as an owner
        // and queued no request for it. The mapping generation has a value
        // only between changes, and each change advances it after its remap
        // actions, so an equal value on both sides of the lookup rules that
        // out. Otherwise the entry's request is processed here, so that the
        // caller gets the texture with the range of the invalidation it
        // records; a request that left the entry empty repeats the lookup.
        let repair = overtaken == Overtaken::Repair
            && (generation.is_none() || maps.buffer_mapping_generation() != generation);
        if repair && cache.is_partially_mapped(found) {
            cache.update_pool_mappings(found)?;
            *texture = self.process_dereference_queue(cache, Some(id as i32))?;
            return Ok(texture.is_some().then_some(descriptor));
        }
        *texture = Some(found);
        Ok(Some(descriptor))
    }

    /// Looks up a texture after synchronizing the pool.
    pub(crate) fn get(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: i32,
        srgb_sampler: bool,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        if !self.is_valid_id(id) {
            return Ok(None);
        }
        self.check_modified(cache)?;
        let mut texture = None;
        self.get_for_binding(cache, maps, id, srgb_sampler, &mut texture)?;
        Ok(texture)
    }

    /// Returns the descriptor of `id` for a sampled binding, or the default
    /// descriptor beyond the pool, with its
    /// texture in `texture`. A binding passes the texture it holds, which is
    /// replaced only by another one. The binding commit has synchronized the
    /// pool (`check_modified`).
    pub(crate) fn get_for_binding(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: i32,
        srgb_sampler: bool,
        texture: &mut Option<TextureId>,
    ) -> Result<TextureDescriptor, TextureCacheError> {
        let Some(id) = self.valid_index(id) else {
            *texture = None;
            return Ok(TextureDescriptor::from_words([0; 8]));
        };
        self.maps = Some(maps.read_view());
        if !srgb_sampler {
            // Without sRGB conversion in the sampler, the texture takes the
            // linear format.
            let descriptor = self.read_descriptor(id)?;
            if descriptor.is_srgb()
                && let Some(format) = lookup_texture_format(descriptor.format_encoding(), false)
            {
                return self.get_with_format(cache, maps, id, format, texture);
            }
        }
        self.get_internal(cache, maps, id, texture)
    }

    /// For a binding that declares its format, selects a texture viewed in
    /// `format` from the entry's alias list into `texture`, as
    /// [`get_for_binding`](Self::get_for_binding) does. Without a format, uses
    /// the entry's own. The binding commit has synchronized the pool.
    pub(crate) fn get_formatted_for_binding(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: i32,
        format: Option<jinnxd_vulkan::Format>,
        texture: &mut Option<TextureId>,
    ) -> Result<TextureDescriptor, TextureCacheError> {
        let Some(format) = format else {
            return self.get_for_binding(cache, maps, id, true, texture);
        };
        let Some(id) = self.valid_index(id) else {
            *texture = None;
            return Ok(TextureDescriptor::from_words([0; 8]));
        };
        self.maps = Some(maps.read_view());
        self.get_with_format(
            cache,
            maps,
            id,
            crate::shader_textures::format_info(format)?,
            texture,
        )
    }

    /// [`get_formatted_for_binding`](Self::get_formatted_for_binding) after
    /// the pool is synchronized, for a descriptor array element.
    pub(crate) fn get_formatted(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: i32,
        format: Option<jinnxd_vulkan::Format>,
    ) -> Result<Option<TextureId>, TextureCacheError> {
        if !self.is_valid_id(id) {
            return Ok(None);
        }
        self.check_modified(cache)?;
        let mut texture = None;
        self.get_formatted_for_binding(cache, maps, id, format, &mut texture)?;
        Ok(texture)
    }

    fn is_valid_id(&self, id: i32) -> bool {
        self.valid_index(id).is_some()
    }
    fn valid_index(&self, id: i32) -> Option<usize> {
        usize::try_from(id)
            .ok()
            .filter(|&id| id < self.descriptor_cache.len())
    }

    fn get_with_format(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: usize,
        format: TextureFormatInfo,
        texture: &mut Option<TextureId>,
    ) -> Result<TextureDescriptor, TextureCacheError> {
        let descriptor = self.get_internal(cache, maps, id, texture)?;
        let Some(base) = *texture else {
            return Ok(descriptor);
        };
        if cache.texture(base)?.info().format.format == format.format {
            return Ok(descriptor);
        }
        let found = {
            let mut lists = self.items.alias_lists.lock().unwrap();
            let index = match lists.iter().position(|list| list.texture == base) {
                Some(index) => index,
                None => {
                    lists.push(TextureAliasList {
                        texture: base,
                        aliases: Vec::new(),
                    });
                    lists.len() - 1
                }
            };
            lists[index]
                .aliases
                .iter()
                .find(|(alias_format, _)| *alias_format == format.format)
                .map(|(_, alias)| *alias)
        };
        if found.is_some() {
            *texture = found;
            return Ok(descriptor);
        }
        let info = change_format(self.texture_info(&descriptor)?, format);
        if info.width == 0 {
            // No whole access of the format fits in a row, so every access is outside.
            *texture = None;
            return Ok(descriptor);
        }
        let alias = cache.find_or_create_texture(
            Some(maps),
            TextureSearchFlags::FOR_SAMPLER,
            info,
            None,
            None,
            &self.owner,
        )?;
        if let Some(alias) = alias {
            cache.increment_reference_count(alias)?;
            let mut lists = self.items.alias_lists.lock().unwrap();
            if let Some(list) = lists.iter_mut().find(|list| list.texture == base) {
                list.aliases.push((format.format, alias));
            }
        }
        *texture = alias;
        Ok(descriptor)
    }

    /// Selects a buffer texture binding: the memory and
    /// format the binding takes as its buffer storage.
    pub(crate) fn select_texel_buffer(
        &mut self,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        id: i32,
        format: Option<jinnxd_vulkan::Format>,
    ) -> Result<Option<GuestTexelSelection>, TextureCacheError> {
        let texture = self.get_formatted(cache, maps, id, format)?;
        Ok(texture
            .and_then(|texture| cache.get(texture))
            .and_then(Texture::texel_selection))
    }
}
impl TexturePool {
    /// Releases queued and current pool references.
    fn dispose(mut self, cache: &mut TextureCache) {
        let result = self.process_dereference_queue(cache, None).and_then(|_| {
            let items = std::mem::take(&mut *self.items.items.lock().unwrap());
            for (id, texture) in items.into_iter().enumerate() {
                if let Some(texture) = texture {
                    cache.decrement_pool_reference(texture, &self.items, id as i32)?;
                    self.items.remove_alias_list(cache, texture)?;
                }
            }
            Ok(())
        });
        if let Err(error) = result {
            log::error!(target: "Gpu", "Texture pool disposal failed: {error}");
        }
    }
}

/// Adjusts the width for a new format to preserve the row size.
fn change_format(mut info: TextureInfo, format: TextureFormatInfo) -> TextureInfo {
    if info.format.bytes_per_block != format.bytes_per_block {
        info.width = info
            .width
            .wrapping_mul(i32::from(info.format.bytes_per_block))
            / i32::from(format.bytes_per_block);
    }
    info.format = format;
    info
}

struct CachedPool {
    pool: TexturePool,
    timestamp: u64,
}
/// Recently used pools, aged at binding commits.
pub(crate) struct TexturePoolCache {
    owner: std::rc::Rc<crate::host_sync::SyncRegistry>,
    architecture: GpuArchitecture,
    memory: RetainedProcessMemory,
    sequence: Arc<AtomicI32>,
    pools: VecDeque<CachedPool>,
    timestamp: u64,
}
impl TexturePoolCache {
    pub(crate) fn new(
        memory: RetainedProcessMemory,
        owner: std::rc::Rc<crate::host_sync::SyncRegistry>,
        sequence: Arc<AtomicI32>,
        architecture: GpuArchitecture,
    ) -> Self {
        Self {
            memory,
            owner,
            architecture,
            sequence,
            pools: VecDeque::new(),
            timestamp: 0,
        }
    }
    pub(crate) fn tick(&mut self) {
        self.timestamp = self.timestamp.wrapping_add(1);
    }
    pub(crate) fn find_or_create(
        &mut self,
        cache: &mut TextureCache,
        address: u64,
        maximum_id: i32,
    ) -> Result<&mut TexturePool, TextureCacheError> {
        while self.pools.len() > 2
            && self
                .timestamp
                .wrapping_sub(self.pools.front().unwrap().timestamp)
                >= 20000
        {
            self.pools.pop_front().unwrap().pool.dispose(cache);
        }
        if let Some(index) = self.pools.iter().position(|p| p.pool.address == address) {
            if index + 1 != self.pools.len() {
                let pool = self.pools.remove(index).unwrap();
                self.pools.push_back(pool);
            }
            self.pools.back_mut().unwrap().timestamp = self.timestamp;
        } else {
            self.pools.try_reserve(1)?;
            let pool = TexturePool::new(
                self.memory.clone(),
                self.owner.clone(),
                self.sequence.clone(),
                address,
                maximum_id,
                self.architecture,
            )?;
            self.pools.push_back(CachedPool {
                pool,
                timestamp: self.timestamp,
            });
        }
        Ok(&mut self.pools.back_mut().unwrap().pool)
    }

    /// Disposes every pool, releasing their texture references.
    pub(crate) fn dispose(&mut self, cache: &mut TextureCache) {
        for cached in self.pools.drain(..) {
            cached.pool.dispose(cache);
        }
    }
}
