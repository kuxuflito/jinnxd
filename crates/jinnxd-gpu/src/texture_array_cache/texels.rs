use super::*;
use jinnxd_vulkan::gal::GalProducer;

/// A texel array binding's cache key and the position of its entry.
struct TexelEntryKey<'a> {
    words: ArrayWords<'a>,
    texture_pool: Weak<PoolSequence>,
    sampler_pool: Option<Weak<PoolSequence>>,
    storage: bool,
    mode: ArrayMode,
    count: u32,
    now: u64,
    position: Option<usize>,
}
/// The pool sequence numbers an entry is valid for, the texture pool's
/// array context, and the context the entry was last confirmed in.
struct EntryValidity {
    texture: i32,
    sampler: i32,
    context: i32,
    confirmed: Option<i32>,
}
/// How the binding's texel capture is made.
struct TexelCapture<'s> {
    /// The producer through which buffer textures synchronize their storage.
    gal: &'s mut GalProducer,
    format: Option<jinnxd_vulkan::Format>,
    /// The pipeline stage used when creating the buffers.
    stage: crate::buffers::BufferStage,
    is_store: bool,
}
/// The entry the element loop reads its handles from, or fills.
enum TexelEntryFill<'e> {
    Reused(&'e CachedArray),
    New(&'e mut CachedArray),
}
impl GuestTextureArrayCache {
    /// Captures a texel array, reusing its cached entry while the pools,
    /// textures and handles match. Each selected buffer range is created
    /// before its binding is committed.
    #[expect(
        clippy::too_many_arguments,
        reason = "texel descriptors resolve image pools and buffer backings before committing stage bindings"
    )]
    pub(crate) fn capture_texels_format(
        &mut self,
        textures: &mut TexturePool,
        samplers: Option<&mut SamplerPool>,
        cache: &mut crate::TextureCache,
        buffers: &mut BufferCache,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        binding: TextureArrayBinding<'_>,
        sampler_policy: f32,
        is_store: bool,
        format: Option<jinnxd_vulkan::Format>,
        stage: crate::buffers::BufferStage,
        mut pending: Option<&mut crate::shader_textures::PendingTexels>,
    ) -> Result<GuestTexelArray, TextureCacheError> {
        let storage = check_texel_binding(
            textures,
            samplers.as_deref(),
            cache,
            buffers,
            &binding,
            is_store,
        )?;
        let key = self.get_texel_entry(textures, samplers.as_deref(), &binding, storage, format)?;
        let mut validity = EntryValidity {
            texture: textures.check_modified(cache)?,
            sampler: match samplers {
                Some(pool) => pool.check_modified(sampler_policy)?,
                None => 0,
            },
            context: textures.array_sequence().context(),
            confirmed: None,
        };
        let reuse = self.texel_entry_matches(
            (textures, cache),
            maps,
            &binding,
            &key,
            &mut validity,
            format,
        )?;
        let mut replacement = if reuse {
            None
        } else {
            Some(self.new_texel_entry(&binding, &key, &validity)?)
        };
        let fill = match &mut replacement {
            Some(entry) => TexelEntryFill::New(entry),
            None => TexelEntryFill::Reused(&self.entries[key.position.unwrap()]),
        };
        let mut capture = TexelCapture {
            gal,
            format,
            stage,
            is_store,
        };
        let elements = update_texel_elements(
            textures,
            cache,
            buffers,
            maps,
            &binding,
            fill,
            &mut capture,
            pending.as_deref_mut(),
        )?;
        let entry = self.commit_texel_entry(
            cache,
            &key,
            replacement,
            elements,
            &validity,
            pending.is_none(),
        )?;
        Ok(GuestTexelArray {
            elements: entry.buffer_slots.clone(),
            array: entry.array.clone(),
        })
    }
    /// Finds the binding's key and entry after expiring unused entries.
    fn get_texel_entry<'a>(
        &mut self,
        textures: &TexturePool,
        samplers: Option<&SamplerPool>,
        binding: &TextureArrayBinding<'a>,
        storage: bool,
        format: Option<jinnxd_vulkan::Format>,
    ) -> Result<TexelEntryKey<'a>, TextureCacheError> {
        let words = source_words(binding)?;
        let texture_pool = Arc::downgrade(textures.array_sequence());
        let sampler_pool = if storage {
            None
        } else {
            samplers.map(|pool| Arc::downgrade(pool.array_sequence()))
        };
        let mode = ArrayMode::Texel { storage, format };
        if words.handle.is_some() {
            self.timestamp = self.timestamp.wrapping_add(1);
        }
        let now = self.timestamp;
        let matches_key = |entry: &CachedArray| {
            entry.mode == mode
                && entry.count == binding.declaration.count
                && entry.handle == words.handle
                && entry.live == words.live
                && entry.bounds == binding.texture_bounds
                && Weak::ptr_eq(&entry.texture_pool, &texture_pool)
                && same_pool(&entry.sampler_pool, &sampler_pool)
        };
        self.expire(now, &matches_key);
        let position = self.entries.iter().position(matches_key);
        Ok(TexelEntryKey {
            words,
            texture_pool,
            sampler_pool,
            storage,
            mode,
            count: binding.declaration.count,
            now,
            position,
        })
    }
    /// Checks pools, texture selections and handles for reuse. `validity`
    /// receives the context in which the entry is confirmed.
    fn texel_entry_matches(
        &self,
        (textures, cache): (&mut TexturePool, &mut crate::TextureCache),
        maps: &GpuAddressSpace,
        binding: &TextureArrayBinding<'_>,
        key: &TexelEntryKey<'_>,
        validity: &mut EntryValidity,
        format: Option<jinnxd_vulkan::Format>,
    ) -> Result<bool, TextureCacheError> {
        let Some(at) = key.position else {
            return Ok(false);
        };
        let entry = &self.entries[at];
        let direct = key.words.handle.is_none();
        validity.confirmed = entry.confirmed_context;
        let mut changed = entry.texture_sequence != validity.texture
            || !direct && !key.storage && entry.sampler_sequence != validity.sampler;
        for used in &entry.used {
            let selected =
                textures.select_texel_buffer(cache, maps, used.ids.texture as i32, format)?;
            if !same_texel(&used.texel, &selected) {
                changed = true;
            }
        }
        if changed && !direct {
            changed = used_texels_changed(entry, (textures, cache), format)?;
        }
        if changed {
            return Ok(false);
        }
        if direct || validity.confirmed == Some(validity.context) {
            return Ok(true);
        }
        validity.confirmed = Some(validity.context);
        let words = &key.words;
        matches_source(
            entry,
            &binding.source,
            words.words,
            words.sampler_words,
            words.separate,
        )
    }
    /// Allocates an entry for the binding; the element loop fills it.
    fn new_texel_entry(
        &mut self,
        binding: &TextureArrayBinding<'_>,
        key: &TexelEntryKey<'_>,
        validity: &EntryValidity,
    ) -> Result<CachedArray, TextureCacheError> {
        if key.position.is_none() {
            self.entries.try_reserve_exact(1)?;
        }
        let mut used = Vec::new();
        used.try_reserve_exact(binding.declaration.count as usize)?;
        let words = &key.words;
        Ok(CachedArray {
            texture_pool: key.texture_pool.clone(),
            sampler_pool: key.sampler_pool.clone(),
            mode: key.mode,
            handle: words.handle,
            live: words.live,
            count: binding.declaration.count,
            bounds: copy(binding.texture_bounds)?,
            texture_words: copy(words.words)?,
            sampler_words: if words.separate {
                Some(copy(words.sampler_words)?)
            } else {
                None
            },
            used,
            slots: Arc::default(),
            buffer_slots: Arc::default(),
            texture_sequence: validity.texture,
            sampler_sequence: validity.sampler,
            confirmed_context: validity.confirmed,
            mapping_generation: None,
            textures: Vec::new(),
            last_used: key.now,
            array: None,
        })
    }
    /// Installs a replacement or updates a reused entry's changed elements.
    /// The renderer's array receives them unless `set_elements` is false,
    /// deferring the update to the binding commit.
    fn commit_texel_entry(
        &mut self,
        cache: &crate::TextureCache,
        key: &TexelEntryKey<'_>,
        replacement: Option<CachedArray>,
        elements: Vec<Option<ElementSlot>>,
        validity: &EntryValidity,
        set_elements: bool,
    ) -> Result<&CachedArray, TextureCacheError> {
        let position = key.position;
        if let Some(mut entry) = replacement {
            entry.buffer_slots = elements.into();
            entry.array = self.entry_array(cache, position, key.count)?;
            if set_elements {
                super::set_slot_elements(cache, entry.array.as_ref(), &entry.buffer_slots)?;
            }
            self.replace(position, entry);
            return Ok(&self.entries[position.unwrap_or(self.entries.len() - 1)]);
        }
        let entry = &mut self.entries[position.unwrap()];
        if *entry.buffer_slots != *elements {
            entry.buffer_slots = elements.into();
            if set_elements {
                super::set_slot_elements(cache, entry.array.as_ref(), &entry.buffer_slots)?;
            }
        }
        entry.texture_sequence = validity.texture;
        entry.sampler_sequence = validity.sampler;
        entry.confirmed_context = validity.confirmed;
        entry.last_used = key.now;
        Ok(entry)
    }
}

/// The declaration, pool and memory-owner checks of a texel array binding.
/// Returns whether it is a storage (image) binding.
fn check_texel_binding(
    textures: &TexturePool,
    samplers: Option<&SamplerPool>,
    cache: &crate::TextureCache,
    buffers: &BufferCache,
    binding: &TextureArrayBinding<'_>,
    is_store: bool,
) -> Result<bool, TextureCacheError> {
    let storage = binding.declaration.kind == vk::DescriptorType::STORAGE_TEXEL_BUFFER;
    if binding.target != TextureTarget::TextureBuffer
        || (!storage && binding.declaration.kind != vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
        || is_store && !storage
    {
        return Err(TextureCacheError::Unsupported(
            "texel array declaration/target",
        ));
    }
    ShaderLayout {
        descriptors: vec![binding.declaration],
        push_constants: vec![],
    }
    .validate(&cache.context().renderer.device().limits())?;
    textures.check_array_owner(cache)?;
    if !buffers.memory().same_memory_owner(&cache.context().memory) {
        return Err(TextureCacheError::Unsupported(
            "texel array buffer process owner",
        ));
    }
    if let Some(pool) = samplers {
        pool.check_memory_owner(&cache.context().memory)?;
    }
    Ok(storage)
}

/// Resolves each texture and its buffer storage, recording selections in
/// new entries. Captured bindings retain their selected buffer allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "entry updates resolve pool handles and record buffer selections in the pending capture"
)]
fn update_texel_elements(
    textures: &mut TexturePool,
    cache: &mut crate::TextureCache,
    buffers: &mut BufferCache,
    maps: &GpuAddressSpace,
    binding: &TextureArrayBinding<'_>,
    mut fill: TexelEntryFill<'_>,
    capture: &mut TexelCapture<'_>,
    mut pending: Option<&mut crate::shader_textures::PendingTexels>,
) -> Result<Vec<Option<ElementSlot>>, TextureCacheError> {
    let count = binding.declaration.count as usize;
    let mut elements = Vec::new();
    elements.try_reserve_exact(count)?;
    let commit = pending
        .as_deref_mut()
        .map(|pending| pending.reserve_binding(count))
        .transpose()?;
    for index in 0..count {
        let ids = match &fill {
            TexelEntryFill::Reused(entry) => entry.used[index].ids,
            TexelEntryFill::New(_) => binding.source.resolve(index as u32)?,
        };
        let (_, descriptor) = textures.array_texel_entry(cache, ids.texture, capture.format)?;
        let texture = textures.get_formatted(cache, maps, ids.texture as i32, capture.format)?;
        let selected = texture
            .and_then(|texture| cache.get(texture))
            .and_then(crate::image::Texture::texel_selection);
        if let Some(selected) = &selected {
            // The buffer must exist before the binding is committed.
            buffers.create_buffer_for_range(
                capture.gal,
                &selected.bounds().range,
                capture.stage,
            )?;
        }
        let element = if let Some(pending) = pending.as_deref_mut() {
            pending.slot(
                selected.clone(),
                capture.is_store,
                crate::buffers::BufferStage::default(),
                commit.unwrap(),
                index,
            );
            None
        } else if let Some(selected) = &selected {
            selected.bind(
                buffers,
                capture.gal,
                crate::buffers::BufferStage::default(),
                capture.is_store,
            )?
        } else {
            None
        };
        elements.push(element);
        if let TexelEntryFill::New(entry) = &mut fill {
            entry.used.push(UsedEntry {
                ids,
                texture: None,
                texture_descriptor: descriptor,
                sampler: None,
                sampler_descriptor: None,
                texel: selected,
            });
        }
    }
    Ok(elements)
}

fn same_texel(saved: &Option<GuestTexelSelection>, current: &Option<GuestTexelSelection>) -> bool {
    match (saved, current) {
        (Some(saved), Some(current)) => saved.same_selection(current),
        (None, None) => true,
        _ => false,
    }
}
fn used_texels_changed(
    entry: &CachedArray,
    (textures, cache): (&TexturePool, &crate::TextureCache),
    format: Option<jinnxd_vulkan::Format>,
) -> Result<bool, TextureCacheError> {
    for used in &entry.used {
        let (current, descriptor) = textures.array_texel_entry(cache, used.ids.texture, format)?;
        if !same_texel(&used.texel, &current)
            || current.is_none() && descriptor != used.texture_descriptor
        {
            return Ok(true);
        }
    }
    Ok(false)
}
