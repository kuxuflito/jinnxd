use super::*;

/// The captured elements and, for more than one, the array holding them.
type SamplerCapture = (Arc<[Option<ElementSlot>]>, Option<ResourceArray>);

impl GuestTextureArrayCache {
    /// Direct sampler arrays use both pool identities as cache keys, but do
    /// not read texture entries or capture constant-buffer words. Returns
    /// the elements and, for more than one, the entry's array holding them.
    pub(crate) fn capture_samplers(
        &mut self,
        textures: &mut TexturePool,
        samplers: &mut SamplerPool,
        cache: &mut crate::TextureCache,
        declaration: DescriptorDeclaration,
        sampler_policy: f32,
    ) -> Result<SamplerCapture, TextureCacheError> {
        if declaration.kind != vk::DescriptorType::SAMPLER {
            return Err(TextureCacheError::Unsupported(
                "sampler array declaration kind",
            ));
        }
        ShaderLayout {
            descriptors: vec![declaration],
            push_constants: vec![],
        }
        .validate(&cache.context().renderer.device().limits())?;
        textures.check_array_owner(cache)?;
        samplers.check_memory_owner(&cache.context().memory)?;
        let texture_sequence = textures.check_modified(cache)?;
        let sampler_sequence = samplers.check_modified(sampler_policy)?;
        let texture_pool = Arc::downgrade(textures.array_sequence());
        let sampler_pool = Some(Arc::downgrade(samplers.array_sequence()));
        self.remove_dead_pools();
        let position = self.entries.iter().position(|entry| {
            entry.mode == ArrayMode::Sampler
                && entry.count == declaration.count
                && Weak::ptr_eq(&entry.texture_pool, &texture_pool)
                && same_pool(&entry.sampler_pool, &sampler_pool)
        });
        let count = declaration.count as usize;
        if let Some(at) = position
            && self.entries[at].sampler_sequence == sampler_sequence
        {
            let entry = &self.entries[at];
            return Ok((entry.buffer_slots.clone(), entry.array.clone()));
        }
        if position.is_none() {
            self.entries.try_reserve_exact(1)?;
        }
        let mut output = Vec::new();
        output.try_reserve_exact(count)?;
        for index in 0..count {
            let sampler = samplers
                .get(index as i32, sampler_policy)?
                .map(|sampler| {
                    sampler
                        .for_texture(false)
                        .ok_or(TextureCacheError::Unsupported("retired array sampler"))
                })
                .transpose()?;
            output.push(sampler.map(ElementSlot::Sampler));
        }
        let output: Arc<[Option<ElementSlot>]> = output.into();
        let array = self.entry_array(cache, position, declaration.count)?;
        super::set_slot_elements(cache, array.as_ref(), &output)?;
        self.replace(
            position,
            CachedArray {
                texture_pool,
                sampler_pool,
                mode: ArrayMode::Sampler,
                handle: None,
                live: false,
                count: declaration.count,
                bounds: Vec::new(),
                texture_words: Vec::new(),
                sampler_words: None,
                used: Vec::new(),
                slots: Arc::default(),
                buffer_slots: output.clone(),
                texture_sequence,
                sampler_sequence,
                confirmed_context: None,
                mapping_generation: None,
                textures: Vec::new(),
                last_used: self.timestamp,
                array: array.clone(),
            },
        );
        Ok((output, array))
    }
}
