//! Stage commits: scalar selection and array-cache publication share the
//! synchronized pools, then publish into their owner's concrete binding sink.
use super::*;
use crate::buffers::BufferStage;
use crate::support_buffer::SupportBufferUpdater;
use crate::{BufferCache, GuestTextureArrayCache};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_shader::Stage;
use jinnxd_vulkan::{Format, graphics::DescriptorDeclaration};

pub(crate) struct BindingCommit<'a, 'b> {
    pub(super) pools: scalar::ScalarPools<'a>,
    pub(super) arrays: &'a mut GuestTextureArrayCache,
    pub(super) buffers: &'a mut BufferCache,
    pub(super) support: &'a mut SupportBufferUpdater,
    pub(super) gal: &'a mut GalProducer,
    pub(super) memory: &'a RetainedProcessMemory,
    pub(super) sink: &'a mut RendererBindings<'b>,
    pub(super) states: &'a mut TextureStates,
    pub(super) pool_modified: bool,
}
impl BindingCommit<'_, '_> {
    pub(crate) fn stage(&mut self, inputs: BindingRequest<'_>) -> Result<bool, ThreedError> {
        let BindingRequest {
            program,
            captured,
            config,
            render_target_size,
            stage,
            scale_stage,
            scale_base,
            specialization,
        } = inputs;
        let metadata = program
            .guest_metadata(stage)
            .ok_or_else(|| ThreedError::Invalid("missing shader stage metadata"))?;
        if metadata.textures.is_empty() && metadata.images.is_empty() {
            return Ok(true);
        }
        let bindings = program
            .texture_bindings(stage)
            .ok_or_else(|| ThreedError::Invalid("missing texture declaration"))?;
        let memory = self.memory;
        let mut matches = true;
        let mut scalar_handles = handles::Buffers::new(captured, memory);
        for (index, (descriptor, prepared)) in metadata
            .textures
            .iter()
            .chain(&metadata.images)
            .zip(bindings)
            .enumerate()
        {
            let declaration = prepared.declaration;
            // Texture and image bindings keep separate constant-buffer selections.
            if index == metadata.textures.len() {
                scalar_handles = handles::Buffers::new(captured, memory);
            }
            let handle = TextureHandle {
                constant_buffer_slot: descriptor.key.constant_buffer_slot,
                handle: descriptor.key.handle as u32,
            };
            let (texture_slot, sampler_slot) = handle.slots(config.texture_buffer_slot);
            let target = descriptor
                .shape
                .map(|shape| shader_target(shape.dimension, shape.array, shape.multisample))
                .transpose()?
                .unwrap_or(TextureTarget::Texture2D);
            let format = prepared.image_format().map_err(ThreedError::backend)?;
            let write = prepared.write;
            let texture_stage =
                BufferStage::storage(stage == Stage::Fragment, prepared.image_store);
            if descriptor.array_length == 1 {
                scalar_handles.update(texture_slot, sampler_slot);
                let ids = handle
                    .resolve_words(config.sampler_index, |sampler, word| {
                        scalar_handles.read_word(sampler, word)
                    })
                    .map_err(ThreedError::backend)?;
                let binding = scalar::ScalarBinding {
                    declaration: &declaration,
                    descriptor,
                    target,
                    ids,
                    scale_index: scale_base + index,
                    scale: scalar::ScaleContext {
                        stage: scale_stage,
                        render_target_size,
                    },
                    specialization: specialization
                        .map(|capture| scalar::Specialization { capture }),
                };
                matches &= self.scalar(&binding, format, texture_stage, write)?;
                continue;
            }
            let direct = descriptor.key.is_pool_indexed();
            let mut handles = handles::Buffers::new(captured, memory);
            if !direct {
                handles.update(texture_slot, sampler_slot);
            }
            let bounds = if direct {
                &[][..]
            } else {
                handles.texture_bounds()
            };
            let read = |sampler, word| handles.read_word(sampler, word);
            let source = if direct {
                TextureArraySource::Direct
            } else {
                TextureArraySource::Live {
                    handle,
                    read: &read,
                    sampler_index: config.sampler_index,
                }
            };
            self.array(
                TextureArrayBinding {
                    declaration,
                    target,
                    source,
                    texture_bounds: bounds,
                },
                descriptor,
                format,
                texture_stage,
                write,
            )?;
        }
        Ok(matches)
    }

    fn scalar(
        &mut self,
        binding: &scalar::ScalarBinding<'_>,
        format: Option<Format>,
        stage: BufferStage,
        write: bool,
    ) -> Result<bool, ThreedError> {
        let declaration = binding.declaration;
        let kind = match declaration.kind {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                return self.texel(binding, format, stage, write);
            }
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => StateKind::Texture,
            vk::DescriptorType::STORAGE_IMAGE => StateKind::Image,
            _ => return Err(ThreedError::Invalid("scalar texture declaration kind")),
        };
        let state = self
            .states
            .state(kind, declaration.binding)
            .map_err(ThreedError::backend)?;
        let committed = match kind {
            StateKind::Texture => scalar::commit_texture(
                &mut self.pools,
                self.support,
                binding,
                state,
                self.pool_modified,
            ),
            StateKind::Image => scalar::commit_image(
                &mut self.pools,
                self.support,
                binding,
                format,
                write,
                state,
                self.pool_modified,
            ),
        }
        .map_err(ThreedError::backend)?;
        if committed.changed {
            self.sink.set(self.gal, state.binding(declaration))?;
        }
        Ok(committed.specialization_matches)
    }

    /// A scalar texel buffer, outlined from the texture and image path.
    #[inline(never)]
    fn texel(
        &mut self,
        binding: &scalar::ScalarBinding<'_>,
        format: Option<Format>,
        stage: BufferStage,
        write: bool,
    ) -> Result<bool, ThreedError> {
        let texel = scalar::commit_texel(
            &mut self.pools,
            self.support,
            self.buffers,
            self.gal,
            binding,
            format,
            stage,
        )
        .map_err(ThreedError::backend)?;
        self.sink
            .buffer_textures()
            .texel(texel.selected, write, stage, *binding.declaration)
            .map_err(ThreedError::backend)?;
        Ok(texel.specialization_matches)
    }

    #[inline(never)]
    fn array(
        &mut self,
        binding: TextureArrayBinding<'_>,
        descriptor: &jinnxd_shader::TextureDescriptor,
        format: Option<Format>,
        stage: BufferStage,
        write: bool,
    ) -> Result<(), ThreedError> {
        let declaration = binding.declaration;
        if declaration.kind == vk::DescriptorType::SAMPLER {
            return self.samplers(declaration);
        }
        let native = match declaration.kind {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                let capture = self
                    .arrays
                    .capture_texels_format(
                        self.pools.textures,
                        self.pools.samplers.as_deref_mut(),
                        self.pools.cache,
                        self.buffers,
                        self.gal,
                        self.pools.maps,
                        binding,
                        self.pools.sampler_policy,
                        write,
                        format,
                        stage,
                        Some(self.sink.buffer_textures()),
                    )
                    .map_err(ThreedError::backend)?;
                self.sink.buffer_textures().commit(capture, declaration);
                return Ok(());
            }
            _ => {
                let capture = self
                    .arrays
                    .capture_shader_images(
                        self.pools.textures,
                        self.pools.samplers.as_deref_mut(),
                        self.pools.cache,
                        self.pools.maps,
                        binding,
                        self.pools.sampler_policy,
                        format,
                        descriptor.usage.resolution_scale_unsupported,
                    )
                    .map_err(ThreedError::backend)?;
                if write {
                    for texture in capture.textures() {
                        self.pools
                            .cache
                            .signal_modified(texture, self.pools.sync)
                            .map_err(ThreedError::backend)?;
                    }
                }
                match &capture.array {
                    Some(array) => crate::texture_array_cache::array_binding(&declaration, array),
                    None => DescriptorBinding {
                        set: declaration.set,
                        binding: declaration.binding,
                        elements: capture.slots.iter().map(Binding::from).collect(),
                    },
                }
            }
        };
        self.sink.set(self.gal, native)
    }

    #[inline(never)]
    fn samplers(&mut self, declaration: DescriptorDeclaration) -> Result<(), ThreedError> {
        let elements = match self.pools.samplers.as_deref_mut() {
            Some(pool) => {
                let (slots, array) = self
                    .arrays
                    .capture_samplers(
                        self.pools.textures,
                        pool,
                        self.pools.cache,
                        declaration,
                        self.pools.sampler_policy,
                    )
                    .map_err(ThreedError::backend)?;
                match array {
                    Some(array) => std::iter::once(Binding::Array(array.id())).collect(),
                    None => slots
                        .iter()
                        .map(|slot| slot.as_ref().map_or(Binding::Missing, Binding::from))
                        .collect(),
                }
            }
            None => jinnxd_vulkan::gal::binding_elements(std::iter::repeat_n(
                Binding::Missing,
                declaration.count as usize,
            ))
            .map_err(ThreedError::backend)?,
        };
        self.sink.set(
            self.gal,
            DescriptorBinding {
                set: declaration.set,
                binding: declaration.binding,
                elements,
            },
        )
    }
}
