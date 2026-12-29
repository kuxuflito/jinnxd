//! Guest shader texture selection and resource binding.
mod commit;
mod handles;
mod pending;
mod scalar;
mod state;
use crate::{
    ChannelResources, GpuAddressSpace, GuestResources, PoolConfig, TextureArrayBinding,
    TextureArraySource, TextureHandle, TextureTarget, ThreedError,
};
use ash::vk;
pub(crate) use commit::BindingCommit;
use jinnxd_vulkan::gal::{Binding, DescriptorBinding, GalProducer, Sampler};
pub(crate) use pending::PendingTexels;
use state::StateKind;
pub(crate) use state::TextureStates;
use std::sync::{Arc, Weak};

pub(crate) type TextureAndSampler = (Option<crate::image::TextureId>, Option<Sampler>);

/// Selects the texture and sampler IDs from the pools in `config`.
pub(crate) fn texture_and_sampler(
    resources: &mut ChannelResources,
    textures: &mut crate::TextureCache,
    maps: &GpuAddressSpace,
    config: PoolConfig,
    texture_id: i32,
    sampler_id: i32,
) -> Result<TextureAndSampler, ThreedError> {
    let sampler =
        match translated_pool(maps, config.sampler_address).map_err(ThreedError::backend)? {
            Some(cpu) => resources
                .samplers
                .find_or_create(cpu, config.sampler_maximum, resources.sampler_policy)
                .map_err(ThreedError::backend)?
                .get(sampler_id, resources.sampler_policy)
                .map_err(ThreedError::backend)?,
            None => None,
        };
    let texture_cpu = maps
        .translate(config.texture_address)
        .map_err(ThreedError::gpu_access("draw-texture texture pool"))?;
    let texture = resources
        .pools
        .find_or_create(textures, texture_cpu, config.texture_maximum)
        .map_err(ThreedError::backend)?
        .get(
            textures,
            maps,
            texture_id,
            sampler.as_ref().is_none_or(|sampler| sampler.is_srgb()),
        )
        .map_err(ThreedError::backend)?;
    let native = sampler
        .map(|sampler| {
            sampler
                .for_texture(
                    texture
                        .and_then(|texture| textures.get(texture))
                        .is_some_and(crate::image::Texture::can_force_anisotropy),
                )
                .ok_or_else(|| ThreedError::Invalid("retired direct sampler"))
        })
        .transpose()?;
    Ok((texture, native))
}

/// Checks that each scalar texture and image pool descriptor matches the
/// stage's specialization. Handles outside the pool are skipped; an unmapped
/// texture pool requires no comparison.
pub(crate) fn specialization_matches(
    resources: &mut ChannelResources,
    texture_cache: &mut crate::TextureCache,
    maps: &GpuAddressSpace,
    metadata: &jinnxd_shader::spirv::ShaderMetadata,
    capture: &jinnxd_shader::ResourceCapture,
    captured: &[Option<crate::CapturedUniform>],
    config: PoolConfig,
) -> Result<bool, ThreedError> {
    let mut specialized = metadata
        .textures
        .iter()
        .chain(&metadata.images)
        .enumerate()
        .filter(|(_, descriptor)| has_scalar_specialization(descriptor))
        .peekable();
    if specialized.peek().is_none() {
        return Ok(true);
    }
    let Some(texture_cpu) =
        translated_pool(maps, config.texture_address).map_err(ThreedError::backend)?
    else {
        return Ok(true);
    };
    let mut handles = handles::Buffers::new(captured, &resources.memory);
    let textures = resources
        .pools
        .find_or_create(texture_cache, texture_cpu, config.texture_maximum)
        .map_err(ThreedError::backend)?;
    for (index, descriptor) in specialized {
        let handle = TextureHandle {
            constant_buffer_slot: descriptor.key.constant_buffer_slot,
            handle: descriptor.key.handle as u32,
        };
        let (texture_slot, sampler_slot) = handle.slots(config.texture_buffer_slot);
        handles.update(texture_slot, sampler_slot);
        let ids = handle
            .resolve_words(config.sampler_index, |sampler, word| {
                handles.read_word(sampler, word)
            })
            .map_err(ThreedError::backend)?;
        let Some(pool_descriptor) = textures
            .guest_descriptor(ids.texture)
            .map_err(ThreedError::backend)?
        else {
            continue;
        };
        let Ok(current) = crate::shader_capture::texture_state(&pool_descriptor) else {
            return Ok(false);
        };
        if !capture.matches_texture_specialization(
            descriptor,
            current,
            index >= metadata.textures.len(),
        ) {
            return Ok(false);
        }
        if descriptor.usage.comparison {
            let current = crate::shader_capture::texture_comparison(&pool_descriptor, || {
                crate::shader_capture::read_sampler_comparison(
                    maps,
                    &resources.memory.device_view(),
                    config.sampler_address,
                    config.sampler_maximum.wrapping_add(1) as u32,
                    ids.sampler,
                )
            })
            .map_err(ThreedError::backend)?;
            if !capture.matches_comparison_specialization(descriptor, Some(current)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Reconciles scalar view types when shader bindings are set. Vulkan's
/// descriptor view type must match the selected program's image declaration;
/// a specialization change can select another declaration after the texture
/// commit. This boundary projects the cached guest object without adding a
/// target comparison or another pool lookup to scalar draw commits.
pub(crate) fn set_view_targets(
    program: &jinnxd_vulkan::graphics::ProgramMetadata,
    stage: jinnxd_shader::Stage,
    (states, textures): (&mut TextureStates, &mut crate::TextureCache),
    mut publish: impl FnMut(DescriptorBinding) -> Result<(), ThreedError>,
) -> Result<(), ThreedError> {
    let Some(metadata) = program.guest_metadata(stage) else {
        return Ok(());
    };
    let bindings = program
        .texture_bindings(stage)
        .ok_or_else(|| ThreedError::Invalid("missing texture declaration"))?;
    for (descriptor, prepared) in metadata
        .textures
        .iter()
        .chain(&metadata.images)
        .zip(bindings)
    {
        let declaration = &prepared.declaration;
        if descriptor.array_length != 1 {
            continue;
        }
        let kind = match declaration.kind {
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => StateKind::Texture,
            vk::DescriptorType::STORAGE_IMAGE => StateKind::Image,
            _ => continue,
        };
        let target = descriptor
            .shape
            .map(|shape| shader_target(shape.dimension, shape.array, shape.multisample))
            .transpose()?
            .unwrap_or(TextureTarget::Texture2D);
        let state = states
            .state(kind, declaration.binding)
            .map_err(ThreedError::backend)?;
        if state.target == Some(target) {
            continue;
        }
        state.target = Some(target);
        if state
            .select_cached_view(textures, kind, target)
            .map_err(ThreedError::backend)?
        {
            publish(state.binding(declaration))?;
        }
    }
    Ok(())
}

/// Pool identities retained across texture commits. Another pool at the same
/// address has a different identity; weak references retain allocation
/// identity after pool retirement.
pub(crate) struct BindingPools {
    texture: Weak<crate::pool_sequence::PoolSequence>,
    sampler: Option<Weak<crate::pool_sequence::PoolSequence>>,
}
impl BindingPools {
    fn same(
        &self,
        texture: &Arc<crate::pool_sequence::PoolSequence>,
        sampler: Option<&Arc<crate::pool_sequence::PoolSequence>>,
    ) -> bool {
        self.texture.as_ptr() == Arc::as_ptr(texture)
            && self.sampler.as_ref().map(Weak::as_ptr) == sampler.map(Arc::as_ptr)
    }
}

/// Texture setters use the renderer's retained binding slots. Buffer
/// textures wait for the buffer commit.
pub(crate) struct RendererBindings<'a>(pub(crate) &'a mut PendingTexels);
impl RendererBindings<'_> {
    fn set(&mut self, gal: &GalProducer, binding: DescriptorBinding) -> Result<(), ThreedError> {
        Ok(gal.pipeline().update_binding(binding)?)
    }
    fn buffer_textures(&mut self) -> &mut PendingTexels {
        self.0
    }
}
pub(crate) struct BindingRequest<'a> {
    /// The stage's texture specialization to compare scalar bindings against;
    /// `None` skips the comparisons.
    pub specialization: Option<&'a jinnxd_shader::ResourceCapture>,
    pub program: &'a jinnxd_vulkan::graphics::ProgramMetadata,
    pub stage: jinnxd_shader::Stage,
    pub captured: &'a [Option<crate::CapturedUniform>],
    pub config: PoolConfig,
    pub render_target_size: Option<[u32; 2]>,
    pub scale_stage: jinnxd_shader::Stage,
    pub scale_base: usize,
}
/// An engine's scalar binding states and the pool identities they were
/// selected from, retained between its commits.
pub(crate) struct RetainedBindings<'a> {
    pub(crate) states: &'a mut TextureStates,
    pub(crate) pools: &'a mut Option<BindingPools>,
}

/// Selects and synchronizes the pools once, then lends them to every stage
/// of the commit.
pub(crate) fn select<'a, 'b>(
    resources: &'a mut GuestResources<'_>,
    maps: &'a GpuAddressSpace,
    config: PoolConfig,
    sink: &'a mut RendererBindings<'b>,
    point: jinnxd_vulkan::gal::BindPoint,
    retained: RetainedBindings<'a>,
) -> Result<Option<BindingCommit<'a, 'b>>, ThreedError> {
    let texture_cpu =
        translated_pool(maps, config.texture_address).map_err(ThreedError::backend)?;
    if texture_cpu.is_none() && point == jinnxd_vulkan::gal::BindPoint::Compute {
        return Ok(None);
    }
    let sampler_cpu =
        translated_pool(maps, config.sampler_address).map_err(ThreedError::backend)?;
    let GuestResources {
        channel,
        buffers,
        textures: cache,
        renderer_resources,
        ..
    } = resources;
    let (support, gal) = renderer_resources.support(point);
    let sampler_policy = channel.sampler_policy;
    let mut textures = texture_cpu
        .map(|cpu| {
            channel
                .pools
                .find_or_create(cache, cpu, config.texture_maximum)
        })
        .transpose()
        .map_err(ThreedError::backend)?;
    let mut samplers = sampler_cpu
        .map(|cpu| {
            channel
                .samplers
                .find_or_create(cpu, config.sampler_maximum, sampler_policy)
        })
        .transpose()
        .map_err(ThreedError::backend)?;
    let texture_sequence = textures
        .as_deref_mut()
        .map(|pool| pool.check_modified(cache))
        .transpose()
        .map_err(ThreedError::backend)?;
    let sampler_sequence = samplers
        .as_deref_mut()
        .map(|pool| pool.check_modified(sampler_policy))
        .transpose()
        .map_err(ThreedError::backend)?;
    let RetainedBindings {
        states,
        pools: cached,
    } = retained;
    states.check_pools(texture_sequence, sampler_sequence);
    let texture = textures.as_ref().map(|pool| pool.array_sequence());
    let sampler = samplers.as_ref().map(|pool| pool.array_sequence());
    let same = match (&*cached, texture) {
        (Some(cached), Some(texture)) => cached.same(texture, sampler),
        (cached, texture) => cached.is_none() && texture.is_none(),
    };
    if !same {
        states.rebind();
        *cached = texture.map(|texture| BindingPools {
            texture: Arc::downgrade(texture),
            sampler: sampler.map(Arc::downgrade),
        });
    }
    let pool_modified = states.pool_modified();
    let Some(textures) = textures else {
        return Ok(None);
    };
    Ok(Some(BindingCommit {
        pools: scalar::ScalarPools {
            sync: &channel.sync,
            maps,
            cache,
            textures,
            samplers,
            sampler_policy,
        },
        arrays: &mut channel.arrays,
        buffers,
        support,
        gal,
        memory: &channel.memory,
        sink,
        states,
        pool_modified,
    }))
}

/// Commits a compute launch's textures and images into the compute binding
/// table, skipping bindings `retained` shows unchanged, and compares the
/// changed ones with `request.specialization` when it is given. Returns
/// whether every compared binding matches.
pub(crate) fn commit_compute(
    resources: &mut GuestResources,
    maps: &GpuAddressSpace,
    sink: &mut RendererBindings<'_>,
    retained: RetainedBindings<'_>,
    request: BindingRequest<'_>,
) -> Result<bool, ThreedError> {
    let metadata = request
        .program
        .guest_metadata(request.stage)
        .ok_or_else(|| ThreedError::Invalid("missing shader stage metadata"))?;
    if metadata.textures.is_empty() && metadata.images.is_empty() {
        return Ok(true);
    }
    request
        .program
        .texture_bindings(request.stage)
        .ok_or_else(|| ThreedError::Invalid("missing texture declaration"))?;
    match select(
        resources,
        maps,
        request.config,
        sink,
        jinnxd_vulkan::gal::BindPoint::Compute,
        retained,
    )? {
        Some(mut commit) => commit.stage(request),
        None => Ok(true),
    }
}

/// Whether a descriptor has one resource and can use scalar specialization.
fn has_scalar_specialization(descriptor: &jinnxd_shader::TextureDescriptor) -> bool {
    descriptor.array_length == 1
}
pub(crate) fn translated_pool(
    maps: &GpuAddressSpace,
    address: u64,
) -> Result<Option<u64>, crate::MapError> {
    match maps.translate(address) {
        Ok(cpu) => Ok(Some(cpu)),
        Err(crate::MapError::Unmapped { .. } | crate::MapError::Sparse { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn shader_target(
    dimension: rspirv::spirv::Dim,
    array: bool,
    multisample: bool,
) -> Result<TextureTarget, ThreedError> {
    use rspirv::spirv::Dim;
    Ok(match dimension {
        Dim::Dim1D | Dim::Dim2D => match (array, multisample) {
            (false, false) => TextureTarget::Texture2D,
            (true, false) => TextureTarget::Texture2DArray,
            (false, true) => TextureTarget::Texture2DMultisample,
            (true, true) => TextureTarget::Texture2DMultisampleArray,
        },
        Dim::Dim3D => TextureTarget::Texture3D,
        Dim::DimCube => {
            if array {
                TextureTarget::CubemapArray
            } else {
                TextureTarget::Cubemap
            }
        }
        Dim::DimBuffer => TextureTarget::TextureBuffer,
        _ => return Err(ThreedError::Invalid("unsupported shader texture target")),
    })
}

pub(crate) fn format_info(
    format: jinnxd_vulkan::Format,
) -> Result<crate::TextureFormatInfo, crate::TextureCacheError> {
    use jinnxd_vulkan::Format as F;
    let (bytes, components) = match format {
        F::R8Unorm | F::R8Snorm | F::R8Uint | F::R8Sint => (1, 1),
        F::R16Float | F::R16Unorm | F::R16Snorm | F::R16Uint | F::R16Sint => (2, 1),
        F::R32Float | F::R32Uint | F::R32Sint => (4, 1),
        F::R8G8Unorm | F::R8G8Snorm | F::R8G8Uint | F::R8G8Sint => (2, 2),
        F::R16G16Float | F::R16G16Unorm | F::R16G16Snorm | F::R16G16Uint | F::R16G16Sint => (4, 2),
        F::R32G32Float | F::R32G32Uint | F::R32G32Sint => (8, 2),
        F::R8G8B8A8Unorm
        | F::R8G8B8A8Snorm
        | F::R8G8B8A8Uint
        | F::R8G8B8A8Sint
        | F::R10G10B10A2Unorm
        | F::R10G10B10A2Uint => (4, 4),
        F::R16G16B16A16Float
        | F::R16G16B16A16Unorm
        | F::R16G16B16A16Snorm
        | F::R16G16B16A16Uint
        | F::R16G16B16A16Sint => (8, 4),
        F::R32G32B32A32Float | F::R32G32B32A32Uint | F::R32G32B32A32Sint => (16, 4),
        F::R11G11B10Float => (4, 3),
        _ => {
            return Err(crate::TextureCacheError::Unsupported(
                "shader image format info",
            ));
        }
    };
    Ok(crate::TextureFormatInfo {
        format,
        block_width: 1,
        block_height: 1,
        bytes_per_block: bytes,
        components,
    })
}
