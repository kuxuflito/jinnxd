mod samplers;
mod texels;

use crate::{
    BufferCache, GpuAddressSpace, GuestTexelSelection, SamplerPool, TextureArraySource,
    TextureCache, TextureCacheError, TextureDescriptor, TextureHandleIds, TexturePool,
    TextureTarget, image::TextureId, pool_sequence::PoolSequence, sampler::GuestSampler,
};
use ash::vk;
use jinnxd_memory::MemoryRange;
use jinnxd_vulkan::{
    gal::{Binding, DescriptorBinding, ElementSlot, ImageSlot, ResourceArray, TextureView},
    graphics::{DescriptorDeclaration, ShaderLayout},
};
use std::sync::{Arc, Weak};

/// The physical texture-CB selection is part of the cache key. Native
/// set/binding numbers, CB slot numbers and sampler-CB selections are not.
pub struct TextureArrayBinding<'a> {
    pub declaration: DescriptorDeclaration,
    pub target: TextureTarget,
    pub source: TextureArraySource<'a>,
    pub texture_bounds: &'a [MemoryRange],
}

struct UsedEntry {
    ids: TextureHandleIds,
    texture: Option<TextureId>,
    texture_descriptor: TextureDescriptor,
    sampler: Option<Weak<GuestSampler>>,
    sampler_descriptor: Option<[u8; 32]>,
    texel: Option<GuestTexelSelection>,
}
/// A distinct texture of an image array's elements, with its invalidation
/// sequence and the view its elements hold.
struct RetainedTexture {
    id: TextureId,
    invalidated: i32,
    view: Option<TextureView>,
}
struct CapturedElement {
    slot: ImageSlot,
    texture: Option<TextureId>,
    sampler: Option<Arc<GuestSampler>>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayMode {
    Sampled(TextureTarget),
    Storage(TextureTarget, Option<jinnxd_vulkan::Format>),
    Sampler,
    Texel {
        storage: bool,
        format: Option<jinnxd_vulkan::Format>,
    },
}

/// The texel slots of a texel array binding.
pub(crate) struct GuestTexelArray {
    pub elements: Arc<[Option<ElementSlot>]>,
    /// The entry's array when the binding is one; its elements are set
    /// when they change, and the binding holds it.
    pub(crate) array: Option<ResourceArray>,
}

impl GuestTexelArray {
    /// The render consumer validates null-descriptor support before recording.
    pub(crate) fn materialize(
        &self,
        declaration: &DescriptorDeclaration,
    ) -> Result<DescriptorBinding, TextureCacheError> {
        if !matches!(
            declaration.kind,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER
        ) || self.elements.len() != declaration.count as usize
        {
            return Err(TextureCacheError::Unsupported(
                "texel array materialization kind/count",
            ));
        }
        if let Some(array) = &self.array {
            return Ok(array_binding(declaration, array));
        }
        let elements = jinnxd_vulkan::gal::binding_elements(self.elements.iter().map(|element| {
            element
                .as_ref()
                .map_or(Binding::NullTexelBuffer, Binding::from)
        }))?;
        Ok(DescriptorBinding {
            set: declaration.set,
            binding: declaration.binding,
            elements,
        })
    }
}

pub(crate) struct ImageCapture<'a> {
    pub slots: Arc<[ImageSlot]>,
    /// The distinct textures of the elements, held by the cache entry.
    textures: &'a [RetainedTexture],
    /// The entry's array; its elements are `slots`.
    pub array: Option<ResourceArray>,
}

struct CachedArray {
    texture_pool: Weak<PoolSequence>,
    sampler_pool: Option<Weak<PoolSequence>>,
    mode: ArrayMode,
    handle: Option<u32>,
    live: bool,
    count: u32,
    bounds: Vec<MemoryRange>,
    texture_words: Vec<u32>,
    sampler_words: Option<Vec<u32>>,
    used: Vec<UsedEntry>,
    /// The distinct textures of an image array's elements, by id.
    textures: Vec<RetainedTexture>,
    slots: Arc<[ImageSlot]>,
    buffer_slots: Arc<[Option<ElementSlot>]>,
    texture_sequence: i32,
    sampler_sequence: i32,
    confirmed_context: Option<i32>,
    /// The GPU mapping generation the elements were captured under; `None`
    /// when a mapping change overlapped the capture.
    mapping_generation: Option<(u64, u64)>,
    last_used: u64,
    /// The renderer's array, retained across replacement of the cache entry.
    array: Option<ResourceArray>,
}

/// Shared descriptor arrays use existing descriptor pools and texture owners.
/// Captured native slots retain allocations after later cache replacement.
#[derive(Default)]
pub(crate) struct GuestTextureArrayCache {
    entries: Vec<CachedArray>,
    timestamp: u64,
}
impl GuestTextureArrayCache {
    fn remove_dead_pools(&mut self) {
        self.entries.retain(|entry| {
            entry.texture_pool.strong_count() != 0
                && entry
                    .sampler_pool
                    .as_ref()
                    .is_none_or(|pool| pool.strong_count() != 0)
        });
    }

    fn replace(&mut self, position: Option<usize>, replacement: CachedArray) {
        if let Some(at) = position {
            self.entries[at] = replacement;
        } else {
            self.entries.push(replacement);
        }
    }

    /// The array of the entry replacing the one at `position`: the replaced
    /// entry's, or a new one for a binding of more than one element.
    fn entry_array(
        &mut self,
        cache: &TextureCache,
        position: Option<usize>,
        count: u32,
    ) -> Result<Option<ResourceArray>, TextureCacheError> {
        if let Some(array) = position.and_then(|at| self.entries[at].array.take()) {
            return Ok(Some(array));
        }
        Ok((count > 1)
            .then(|| cache.context().renderer.create_array(count))
            .transpose()?)
    }

    fn expire(&mut self, now: u64, matches_key: &impl Fn(&CachedArray) -> bool) {
        self.entries.retain(|entry| {
            entry.texture_pool.strong_count() != 0
                && entry
                    .sampler_pool
                    .as_ref()
                    .is_none_or(|pool| pool.strong_count() != 0)
                && (entry.handle.is_none()
                    || matches_key(entry)
                    || now.wrapping_sub(entry.last_used) < 20000)
        });
    }

    /// Captures a sampled or storage image array, reusing its cached entry
    /// while the pools, textures and handles match. `blacklist` disables
    /// scaling for each texture selected while filling the entry.
    #[expect(
        clippy::too_many_arguments,
        reason = "descriptor capture resolves texture and sampler pools with format and scaling policy"
    )]
    pub(crate) fn capture_shader_images(
        &mut self,
        textures: &mut TexturePool,
        samplers: Option<&mut SamplerPool>,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        binding: TextureArrayBinding<'_>,
        sampler_policy: f32,
        format: Option<jinnxd_vulkan::Format>,
        blacklist: bool,
    ) -> Result<ImageCapture<'_>, TextureCacheError> {
        let mode = if binding.declaration.kind == vk::DescriptorType::STORAGE_IMAGE {
            ArrayMode::Storage(binding.target, format)
        } else {
            ArrayMode::Sampled(binding.target)
        };
        self.capture_images(
            textures,
            samplers,
            cache,
            maps,
            binding,
            sampler_policy,
            mode,
            blacklist,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "cached descriptor arrays combine pool ownership, live handles and image interpretation"
    )]
    fn capture_images(
        &mut self,
        textures: &mut TexturePool,
        mut samplers: Option<&mut SamplerPool>,
        cache: &mut TextureCache,
        maps: &GpuAddressSpace,
        binding: TextureArrayBinding<'_>,
        sampler_policy: f32,
        mode: ArrayMode,
        blacklist: bool,
    ) -> Result<ImageCapture<'_>, TextureCacheError> {
        let storage = matches!(mode, ArrayMode::Storage(..));
        let storage_format = match mode {
            ArrayMode::Storage(_, format) => format,
            _ => None,
        };
        let direct = matches!(binding.source, TextureArraySource::Direct);
        if binding.declaration.kind
            != if storage {
                vk::DescriptorType::STORAGE_IMAGE
            } else if direct {
                vk::DescriptorType::SAMPLED_IMAGE
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            }
        {
            return Err(TextureCacheError::Unsupported(
                "sampled array declaration kind",
            ));
        }
        ShaderLayout {
            descriptors: vec![binding.declaration],
            push_constants: vec![],
        }
        .validate(&cache.context().renderer.device().limits())?;
        textures.check_array_owner(cache)?;
        if let Some(pool) = samplers.as_deref() {
            pool.check_memory_owner(&cache.context().memory)?;
        }
        let ArrayWords {
            handle,
            words,
            sampler_words,
            separate,
            live,
        } = source_words(&binding)?;
        let texture_pool = Arc::downgrade(textures.array_sequence());
        let sampler_pool = if storage {
            None
        } else {
            samplers
                .as_deref()
                .map(|pool| Arc::downgrade(pool.array_sequence()))
        };
        if !direct {
            self.timestamp = self.timestamp.wrapping_add(1);
        }
        let now = self.timestamp;
        let matches_key = |entry: &CachedArray| {
            Weak::ptr_eq(&entry.texture_pool, &texture_pool)
                && same_pool(&entry.sampler_pool, &sampler_pool)
                && entry.mode == mode
                && entry.handle == handle
                && entry.live == live
                && entry.count == binding.declaration.count
                && entry.bounds == binding.texture_bounds
        };
        self.expire(now, &matches_key);
        let position = self.entries.iter().position(matches_key);
        let texture_sequence = textures.check_modified(cache)?;
        let sampler_sequence = if let Some(pool) = samplers.as_deref_mut() {
            pool.check_modified(sampler_policy)?
        } else {
            0
        };
        let context = textures.array_sequence().context();
        let mut confirmed = position.and_then(|at| self.entries[at].confirmed_context);
        let mut reuse = false;
        if let Some(at) = position {
            let entry = &self.entries[at];
            let changed = entry.texture_sequence != texture_sequence
                || !direct && !storage && entry.sampler_sequence != sampler_sequence;
            let valid = entry.textures.iter().all(|retained| {
                cache
                    .get(retained.id)
                    .is_some_and(|texture| texture.invalidated_sequence() == retained.invalidated)
            });
            let modified = if direct {
                changed
            } else if changed {
                used_pool_changed(
                    entry,
                    textures,
                    if storage { None } else { samplers.as_deref() },
                )?
            } else {
                false
            };
            if valid && !modified {
                // A confirmed context sequence avoids rereading unchanged handles.
                if direct || confirmed == Some(context) {
                    reuse = true;
                } else {
                    confirmed = Some(context);
                    reuse = matches_source(entry, &binding.source, words, sampler_words, separate)?;
                }
            }
        }

        let count = binding.declaration.count as usize;
        let element = ElementSelection {
            target: binding.target,
            direct,
            storage,
            storage_format,
            sampler_policy,
            blacklist,
        };
        let generation = maps.buffer_mapping_generation();
        if reuse {
            let at = position.unwrap();
            // With the pools and GPU mappings unchanged since the capture, each
            // element selects the texture it selected then. A format alias is
            // looked up again, as its base texture is the one synchronized.
            let elements_current = storage_format.is_none()
                && generation.is_some()
                && self.entries[at].mapping_generation == generation;
            let entry = &mut self.entries[at];
            if elements_current {
                reselect_textures(textures, cache, entry, element)?;
            } else {
                recapture_elements(textures, samplers, cache, maps, entry, element)?;
                entry.mapping_generation =
                    generation.filter(|_| maps.buffer_mapping_generation() == generation);
            }
            entry.texture_sequence = texture_sequence;
            entry.sampler_sequence = sampler_sequence;
            entry.confirmed_context = confirmed;
            entry.last_used = now;
            return Ok(ImageCapture {
                slots: entry.slots.clone(),
                textures: &entry.textures,
                array: entry.array.clone(),
            });
        }
        if position.is_none() {
            self.entries.try_reserve_exact(1)?;
        }
        let mut replacement = CachedArray {
            texture_pool,
            sampler_pool,
            mode,
            handle,
            live,
            count: binding.declaration.count,
            bounds: copy(binding.texture_bounds)?,
            texture_words: copy(words)?,
            sampler_words: if separate {
                Some(copy(sampler_words)?)
            } else {
                None
            },
            used: Vec::new(),
            textures: Vec::new(),
            slots: Arc::default(),
            buffer_slots: Arc::default(),
            texture_sequence,
            sampler_sequence,
            confirmed_context: confirmed,
            mapping_generation: None,
            last_used: now,
            array: None,
        };
        replacement.used.try_reserve_exact(count)?;
        let mut output_slots = Vec::new();
        output_slots.try_reserve_exact(count)?;
        for index in 0..count {
            let ids = binding.source.resolve(index as u32)?;
            let (_, texture_descriptor) = textures.array_entry(ids.texture)?;
            let captured =
                capture_element(textures, samplers.as_deref_mut(), cache, maps, ids, element)?;
            let sampler_descriptor = if direct || storage {
                None
            } else {
                samplers
                    .as_deref()
                    .map(|pool| {
                        pool.array_entry(ids.sampler)
                            .map(|(_, descriptor)| descriptor)
                    })
                    .transpose()?
            };
            replacement.used.push(UsedEntry {
                ids,
                texture: captured.texture,
                texture_descriptor,
                sampler: captured.sampler.as_ref().map(Arc::downgrade),
                sampler_descriptor,
                texel: None,
            });
            output_slots.push(captured.slot);
        }
        replacement.mapping_generation =
            generation.filter(|_| maps.buffer_mapping_generation() == generation);
        replacement.slots = output_slots.into();
        replacement.textures = retained_textures(cache, &replacement.used, &replacement.slots)?;
        replacement.array = self.entry_array(cache, position, binding.declaration.count)?;
        set_elements(
            cache,
            replacement.array.as_ref(),
            replacement.slots.iter().map(Binding::from),
        )?;
        let slots = replacement.slots.clone();
        let array = replacement.array.clone();
        let at = position.unwrap_or(self.entries.len());
        self.replace(position, replacement);
        Ok(ImageCapture {
            slots,
            textures: &self.entries[at].textures,
            array,
        })
    }
}
impl ImageCapture<'_> {
    /// The distinct textures of the captured elements.
    pub(crate) fn textures(&self) -> impl Iterator<Item = TextureId> + '_ {
        self.textures.iter().map(|texture| texture.id)
    }
}

/// How the elements of an image array are selected.
#[derive(Clone, Copy)]
struct ElementSelection {
    target: TextureTarget,
    direct: bool,
    storage: bool,
    storage_format: Option<jinnxd_vulkan::Format>,
    sampler_policy: f32,
    blacklist: bool,
}

/// Captures one array element in the binding's format, disabling texture
/// scaling when requested and selecting a sampler for a sampled array.
fn capture_element(
    textures: &mut TexturePool,
    samplers: Option<&mut SamplerPool>,
    cache: &mut TextureCache,
    maps: &GpuAddressSpace,
    ids: TextureHandleIds,
    selection: ElementSelection,
) -> Result<CapturedElement, TextureCacheError> {
    let ElementSelection {
        target,
        direct,
        storage,
        storage_format,
        sampler_policy,
        blacklist,
    } = selection;
    let sampler = if direct || storage {
        None
    } else if let Some(pool) = samplers {
        pool.get(ids.sampler as i32, sampler_policy)?
    } else {
        None
    };
    let texture = textures.get_formatted(cache, maps, ids.texture as i32, storage_format)?;
    if blacklist && let Some(texture) = texture {
        cache.blacklist_scale(texture)?;
    }
    let native_sampler = sampler
        .as_ref()
        .map(|sampler| {
            sampler
                .for_texture(
                    texture
                        .and_then(|texture| cache.get(texture))
                        .is_some_and(|texture| texture.can_force_anisotropy()),
                )
                .ok_or(TextureCacheError::Unsupported("retired array sampler"))
        })
        .transpose()?;
    let mut view = None;
    if let Some(texture) = texture {
        let texture = cache.texture_mut(texture)?;
        if storage {
            texture.select_storage_texture(target, None, &mut view)?;
        } else {
            texture.select_target_texture(target, &mut view)?;
        }
    }
    Ok(CapturedElement {
        slot: ImageSlot {
            view,
            sampler: native_sampler,
        },
        texture,
        sampler,
    })
}

/// Loads the CPU's changes to the entry's textures and reselects their
/// views, for elements whose texture selection is unchanged since their
/// capture. Elements of a texture whose view changed take the new view.
fn reselect_textures(
    textures: &TexturePool,
    cache: &mut TextureCache,
    entry: &mut CachedArray,
    selection: ElementSelection,
) -> Result<(), TextureCacheError> {
    let mut changed = false;
    for retained in &mut entry.textures {
        textures.synchronize_selected(cache, retained.id)?;
        if selection.blacklist {
            cache.blacklist_scale(retained.id)?;
        }
        let texture = cache.texture_mut(retained.id)?;
        changed |= if selection.storage {
            texture.select_storage_texture(selection.target, None, &mut retained.view)?
        } else {
            texture.select_target_texture(selection.target, &mut retained.view)?
        };
    }
    if !changed {
        return Ok(());
    }
    let mut slots = Vec::new();
    slots.try_reserve_exact(entry.slots.len())?;
    for (used, slot) in entry.used.iter().zip(entry.slots.iter()) {
        let view = match used.texture {
            Some(id) => {
                let index = entry
                    .textures
                    .binary_search_by_key(&id, |texture| texture.id)
                    .map_err(|_| {
                        TextureCacheError::Unsupported("array element texture not retained")
                    })?;
                entry.textures[index].view.clone()
            }
            None => slot.view.clone(),
        };
        slots.push(ImageSlot {
            view,
            sampler: slot.sampler.clone(),
        });
    }
    entry.slots = slots.into();
    set_elements(
        cache,
        entry.array.as_ref(),
        entry.slots.iter().map(Binding::from),
    )
}

/// Looks every element of a reused entry up in the pools again, records
/// the textures selected and binds the slots that changed.
fn recapture_elements(
    textures: &mut TexturePool,
    mut samplers: Option<&mut SamplerPool>,
    cache: &mut TextureCache,
    maps: &GpuAddressSpace,
    entry: &mut CachedArray,
    selection: ElementSelection,
) -> Result<(), TextureCacheError> {
    let mut changed_slots: Option<Vec<ImageSlot>> = None;
    for (index, used) in entry.used.iter_mut().enumerate() {
        let captured = capture_element(
            textures,
            samplers.as_deref_mut(),
            cache,
            maps,
            used.ids,
            selection,
        )?;
        used.texture = captured.texture;
        let saved = &entry.slots[index];
        if saved.view != captured.slot.view || saved.sampler != captured.slot.sampler {
            if changed_slots.is_none() {
                let mut slots = Vec::new();
                slots.try_reserve_exact(entry.slots.len())?;
                slots.extend(entry.slots.iter().cloned());
                changed_slots = Some(slots);
            }
            changed_slots.as_mut().unwrap()[index] = captured.slot;
        }
    }
    if let Some(slots) = changed_slots {
        entry.slots = slots.into();
        set_elements(
            cache,
            entry.array.as_ref(),
            entry.slots.iter().map(Binding::from),
        )?;
    }
    entry.textures = retained_textures(cache, &entry.used, &entry.slots)?;
    Ok(())
}

/// The binding of `declaration` holding `array`.
pub(crate) fn array_binding(
    declaration: &DescriptorDeclaration,
    array: &ResourceArray,
) -> DescriptorBinding {
    DescriptorBinding {
        set: declaration.set,
        binding: declaration.binding,
        elements: std::iter::once(Binding::Array(array.id())).collect(),
    }
}
/// Sets the elements of `array`, marking absent elements as missing.
pub(crate) fn set_slot_elements(
    cache: &TextureCache,
    array: Option<&ResourceArray>,
    elements: &[Option<ElementSlot>],
) -> Result<(), TextureCacheError> {
    set_elements(
        cache,
        array,
        elements
            .iter()
            .map(|element| element.as_ref().map_or(Binding::Missing, Binding::from)),
    )
}
/// [`set_slot_elements`] of present elements.
fn set_elements(
    cache: &TextureCache,
    array: Option<&ResourceArray>,
    elements: impl ExactSizeIterator<Item = Binding>,
) -> Result<(), TextureCacheError> {
    if let Some(array) = array {
        let mut bindings = Vec::new();
        bindings.try_reserve_exact(elements.len())?;
        bindings.extend(elements);
        cache
            .context()
            .renderer
            .set_array_elements(array, 0, &bindings)?;
    }
    Ok(())
}
fn same_pool(left: &Option<Weak<PoolSequence>>, right: &Option<Weak<PoolSequence>>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => Weak::ptr_eq(left, right),
        (None, None) => true,
        _ => false,
    }
}
fn copy<T: Copy>(source: &[T]) -> Result<Vec<T>, TextureCacheError> {
    let mut result = Vec::new();
    result.try_reserve_exact(source.len())?;
    result.extend_from_slice(source);
    Ok(result)
}
fn used_pool_changed(
    entry: &CachedArray,
    textures: &TexturePool,
    samplers: Option<&SamplerPool>,
) -> Result<bool, TextureCacheError> {
    for used in &entry.used {
        let (texture, descriptor) = textures.array_entry(used.ids.texture)?;
        if used.texture != texture || texture.is_none() && descriptor != used.texture_descriptor {
            return Ok(true);
        }
        if let Some(pool) = samplers {
            let (sampler, descriptor) = pool.array_entry(used.ids.sampler)?;
            if !same_item(&used.sampler, sampler.map(Arc::as_ptr))
                || sampler.is_none() && Some(descriptor) != used.sampler_descriptor
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
/// Whether the entry recorded as `saved` holds the object at
/// `current`. The weak reference keeps the allocation, so its address
/// names no other object.
fn same_item<T>(saved: &Option<Weak<T>>, current: Option<*const T>) -> bool {
    match (saved, current) {
        (Some(saved), Some(current)) => Weak::as_ptr(saved) == current,
        (None, None) => true,
        _ => false,
    }
}

/// The distinct textures of `used`, with the views of their elements in
/// `slots`.
fn retained_textures(
    cache: &TextureCache,
    used: &[UsedEntry],
    slots: &[ImageSlot],
) -> Result<Vec<RetainedTexture>, TextureCacheError> {
    let mut retained = Vec::new();
    retained.try_reserve_exact(used.iter().filter(|used| used.texture.is_some()).count())?;
    for (used, slot) in used.iter().zip(slots) {
        let Some(id) = used.texture else { continue };
        retained.push(RetainedTexture {
            id,
            invalidated: cache
                .get(id)
                .map_or(0, |texture| texture.invalidated_sequence()),
            view: slot.view.clone(),
        });
    }
    retained.sort_unstable_by_key(|texture| texture.id);
    retained.dedup_by_key(|texture| texture.id);
    Ok(retained)
}
struct ArrayWords<'a> {
    handle: Option<u32>,
    words: &'a [u32],
    sampler_words: &'a [u32],
    separate: bool,
    live: bool,
}
fn source_words<'a>(
    binding: &TextureArrayBinding<'a>,
) -> Result<ArrayWords<'a>, TextureCacheError> {
    match &binding.source {
        TextureArraySource::Direct => {
            if !binding.texture_bounds.is_empty() {
                return Err(TextureCacheError::Unsupported(
                    "direct array constant-buffer footprint",
                ));
            }
            Ok(ArrayWords {
                handle: None,
                words: &[],
                sampler_words: &[],
                separate: false,
                live: false,
            })
        }
        TextureArraySource::Live { handle, .. } => {
            if handle.handle >> 28 > 3 {
                return Err(TextureCacheError::Unsupported("live array handle mode"));
            }
            Ok(ArrayWords {
                handle: Some(handle.handle),
                words: &[],
                sampler_words: &[],
                separate: false,
                live: true,
            })
        }
        TextureArraySource::Cached {
            handle,
            texture_words,
            sampler_words,
            ..
        } => {
            if handle.handle >> 28 > 3 {
                return Err(TextureCacheError::Unsupported("cached array handle mode"));
            }
            let bytes = binding
                .texture_bounds
                .iter()
                .try_fold(0u64, |size, run| size.checked_add(run.size))
                .ok_or(TextureCacheError::HostLimit)?;
            if u64::try_from(texture_words.len())
                .ok()
                .and_then(|words| words.checked_mul(4))
                != Some(bytes)
            {
                return Err(TextureCacheError::Unsupported(
                    "texture array constant-buffer footprint",
                ));
            }
            let (texture_slot, sampler_slot) = handle.slots(0);
            Ok(ArrayWords {
                handle: Some(handle.handle),
                words: texture_words,
                sampler_words,
                separate: texture_slot != sampler_slot,
                live: false,
            })
        }
    }
}
fn matches_source(
    entry: &CachedArray,
    source: &TextureArraySource<'_>,
    words: &[u32],
    sampler_words: &[u32],
    separate: bool,
) -> Result<bool, TextureCacheError> {
    if matches!(source, TextureArraySource::Live { .. }) {
        // Pool descriptors, mappings and ownership are checked separately.
        // Unselected CB words cannot change any entry's texture or sampler.
        for (index, used) in entry.used.iter().enumerate() {
            if used.ids != source.resolve(index as u32)? {
                return Ok(false);
            }
        }
        Ok(true)
    } else {
        Ok(matches_words(entry, words, sampler_words, separate))
    }
}
fn matches_words(
    entry: &CachedArray,
    words: &[u32],
    sampler_words: &[u32],
    separate: bool,
) -> bool {
    let sampler_offset = ((entry.handle.unwrap() >> 14) & 0x3fff) as usize;
    let cached_sampler = entry
        .sampler_words
        .as_deref()
        .unwrap_or(&entry.texture_words);
    entry.texture_words == words
        && (!separate
            || cached_sampler
                .get(sampler_offset)
                .zip(sampler_words.get(sampler_offset))
                .is_some_and(|(old, new)| old == new))
}
