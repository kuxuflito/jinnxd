//! Scalar texture and image commits. An unchanged selection stays bound;
//! otherwise the texture and sampler come from the pools. The renderer
//! receives bindings when their host objects change.
use super::state::{StateKind, TextureState};
use crate::buffers::BufferStage;
use crate::support_buffer::SupportBufferUpdater;
use crate::{
    BufferCache, GpuAddressSpace, SamplerPool, TextureCache, TextureCacheError, TextureHandleIds,
    TexturePool, TextureTarget,
    image::{Texture, TextureId},
};
use jinnxd_vulkan::gal::{Binding, DescriptorBinding, ElementSlot, GalProducer};
use jinnxd_vulkan::graphics::DescriptorDeclaration;

/// The pools a stage's scalar bindings select from, synchronized by the commit.
pub(super) struct ScalarPools<'a> {
    pub(super) sync: &'a crate::host_sync::SyncRegistry,
    pub(super) maps: &'a GpuAddressSpace,
    pub(super) cache: &'a mut TextureCache,
    pub(super) textures: &'a mut TexturePool,
    pub(super) samplers: Option<&'a mut SamplerPool>,
    pub(super) sampler_policy: f32,
}

/// One scalar binding of a stage: its declaration, the shader's texture
/// descriptor, the view target and the ids its handle selects.
pub(super) struct ScalarBinding<'a> {
    pub(super) declaration: &'a DescriptorDeclaration,
    pub(super) descriptor: &'a jinnxd_shader::TextureDescriptor,
    pub(super) target: TextureTarget,
    pub(super) ids: TextureHandleIds,
    /// The binding's render scale slot: vertex slots follow fragment slots,
    /// and images follow textures within each stage.
    pub(super) scale_index: usize,
    pub(super) scale: ScaleContext,
    /// The specialization assumed by this binding's translation; `None`
    /// commits without comparing.
    pub(super) specialization: Option<Specialization<'a>>,
}

/// The texture specialization of one stage of a program.
#[derive(Clone, Copy)]
pub(super) struct Specialization<'a> {
    pub(super) capture: &'a jinnxd_shader::ResourceCapture,
}
impl Specialization<'_> {
    /// Whether the selected texture and sampler fit the translation.
    fn matches(
        self,
        descriptor: &jinnxd_shader::TextureDescriptor,
        selected: &crate::TextureDescriptor,
        image: bool,
        sampler: Option<&crate::sampler::GuestSampler>,
    ) -> bool {
        crate::shader_capture::texture_state(selected).is_ok_and(|current| {
            self.capture
                .matches_texture_specialization(descriptor, current, image)
        }) && (!descriptor.usage.comparison
            || self.matches_comparison(descriptor, selected, sampler))
    }
    /// Whether the comparison the selected texture and sampler require fits the translation.
    fn matches_comparison(
        self,
        descriptor: &jinnxd_shader::TextureDescriptor,
        selected: &crate::TextureDescriptor,
        sampler: Option<&crate::sampler::GuestSampler>,
    ) -> bool {
        let Ok(current) = crate::shader_capture::texture_comparison(selected, || {
            Ok::<_, std::convert::Infallible>(sampler.map_or(
                jinnxd_shader::SamplerComparison::UNBOUND,
                crate::sampler::GuestSampler::comparison,
            ))
        });
        self.capture
            .matches_comparison_specialization(descriptor, Some(current))
    }
}

/// Whether the binding's host objects changed and whether the selected
/// descriptor matched the specialization.
pub(super) struct Committed {
    pub(super) changed: bool,
    pub(super) specialization_matches: bool,
}

/// Commits one scalar sampled-texture binding.
pub(super) fn commit_texture(
    pools: &mut ScalarPools<'_>,
    support: &mut SupportBufferUpdater,
    binding: &ScalarBinding<'_>,
    state: &mut TextureState,
    pool_modified: bool,
) -> Result<Committed, TextureCacheError> {
    let usage = binding.descriptor.usage;
    if !pool_modified
        && state.texture_id == binding.ids.texture
        && state.sampler_id == binding.ids.sampler
        && state.sampler_live()
        && let Some(texture) = state.valid_texture(pools.cache)
    {
        // The texture is already bound.
        pools.cache.synchronize_memory(texture, pools.sync)?;
        let rebind =
            usage.needs_scale_value && update_scale(support, pools.cache, Some(texture), binding)?;
        if rebind {
            state.select_cached_view(pools.cache, StateKind::Texture, binding.target)?;
        }
        return Ok(Committed {
            changed: rebind,
            specialization_matches: true,
        });
    }
    state.texture_id = binding.ids.texture;
    state.sampler_id = binding.ids.sampler;
    let sampler = match pools.samplers.as_deref_mut() {
        Some(pool) => pool.get(binding.ids.sampler as i32, pools.sampler_policy)?,
        None => None,
    };
    let srgb = sampler.as_ref().is_none_or(|sampler| sampler.is_srgb());
    // The cached texture is replaced only by another one.
    let mut texture = state.cached_texture.take();
    let descriptor = pools.textures.get_for_binding(
        pools.cache,
        pools.maps,
        binding.ids.texture as i32,
        srgb,
        &mut texture,
    )?;
    let specialization_matches = binding.specialization.is_none_or(|check| {
        check.matches(binding.descriptor, &descriptor, false, sampler.as_deref())
    });
    let mut changed = select_view(pools.cache, texture, binding.target, &mut state.texture)?;
    let host_sampler = sampler
        .as_ref()
        .map(|sampler| {
            sampler
                .for_texture(
                    texture
                        .and_then(|texture| pools.cache.get(texture))
                        .is_some_and(Texture::can_force_anisotropy),
                )
                .ok_or(TextureCacheError::Unsupported("retired sampler"))
        })
        .transpose()?;
    if state.sampler != host_sampler {
        state.sampler = host_sampler;
        changed = true;
    }
    if usage.needs_scale_value && update_scale(support, pools.cache, texture, binding)? {
        select_view(pools.cache, texture, binding.target, &mut state.texture)?;
        changed = true;
    }
    state.cache(pools.cache, texture, sampler);
    Ok(Committed {
        changed,
        specialization_matches,
    })
}

/// The view of `texture` for a sampled binding of `target` into the bound
/// slot `view`, empty without a texture. True when `view` changed.
fn select_view(
    cache: &mut TextureCache,
    texture: Option<TextureId>,
    target: TextureTarget,
    view: &mut Option<jinnxd_vulkan::gal::TextureView>,
) -> Result<bool, TextureCacheError> {
    match texture {
        Some(texture) => cache
            .texture_mut(texture)?
            .select_target_texture(target, view),
        None => Ok(view.take().is_some()),
    }
}

/// The storage view of `texture` for an image binding of `target` into the
/// bound slot `view`, empty without a texture. True when `view` changed.
fn select_storage_view(
    cache: &mut TextureCache,
    texture: Option<TextureId>,
    target: TextureTarget,
    view: &mut Option<jinnxd_vulkan::gal::TextureView>,
) -> Result<bool, TextureCacheError> {
    match texture {
        Some(texture) => cache
            .texture_mut(texture)?
            .select_storage_texture(target, None, view),
        None => Ok(view.take().is_some()),
    }
}

/// Commits one scalar image binding of `format`. `store` marks the selected
/// texture modified because the shader can write it.
pub(super) fn commit_image(
    pools: &mut ScalarPools<'_>,
    support: &mut SupportBufferUpdater,
    binding: &ScalarBinding<'_>,
    format: Option<jinnxd_vulkan::Format>,
    store: bool,
    state: &mut TextureState,
    pool_modified: bool,
) -> Result<Committed, TextureCacheError> {
    let usage = binding.descriptor.usage;
    if !pool_modified
        && state.texture_id == binding.ids.texture
        && state.image_format == format
        && let Some(texture) = state.valid_texture(pools.cache)
    {
        // The texture is already bound.
        pools.cache.synchronize_memory(texture, pools.sync)?;
        if store {
            pools.cache.signal_modified(texture, pools.sync)?;
        }
        let rebind =
            usage.needs_scale_value && update_scale(support, pools.cache, Some(texture), binding)?;
        if rebind {
            state.select_cached_view(pools.cache, StateKind::Image, binding.target)?;
        }
        return Ok(Committed {
            changed: rebind,
            specialization_matches: true,
        });
    }
    state.texture_id = binding.ids.texture;
    state.image_format = format;
    // The cached texture is replaced only by another one.
    let mut texture = state.cached_texture.take();
    let descriptor = pools.textures.get_formatted_for_binding(
        pools.cache,
        pools.maps,
        binding.ids.texture as i32,
        format,
        &mut texture,
    )?;
    let specialization_matches = binding
        .specialization
        .is_none_or(|check| check.matches(binding.descriptor, &descriptor, true, None));
    let mut changed =
        select_storage_view(pools.cache, texture, binding.target, &mut state.texture)?;
    if store && let Some(texture) = texture {
        pools.cache.signal_modified(texture, pools.sync)?;
    }
    if usage.needs_scale_value && update_scale(support, pools.cache, texture, binding)? {
        select_storage_view(pools.cache, texture, binding.target, &mut state.texture)?;
        changed = true;
    }
    state.cache(pools.cache, texture, None);
    Ok(Committed {
        changed,
        specialization_matches,
    })
}

/// A scalar texel buffer selection with its buffer created, ready for the
/// deferred buffer commit.
pub(super) struct TexelCommit {
    pub(super) selected: Option<crate::GuestTexelSelection>,
    pub(super) specialization_matches: bool,
}

/// Looks up a scalar texel binding and creates its buffer for the deferred
/// commit. If the selected texture is not a buffer, updates its scale when
/// requested by the shader.
#[inline(never)]
pub(super) fn commit_texel(
    pools: &mut ScalarPools<'_>,
    support: &mut SupportBufferUpdater,
    buffers: &mut BufferCache,
    gal: &mut GalProducer,
    binding: &ScalarBinding<'_>,
    format: Option<jinnxd_vulkan::Format>,
    stage: BufferStage,
) -> Result<TexelCommit, TextureCacheError> {
    let mut texture = None;
    let descriptor = pools.textures.get_formatted_for_binding(
        pools.cache,
        pools.maps,
        binding.ids.texture as i32,
        format,
        &mut texture,
    )?;
    let specialization_matches = binding.specialization.is_none_or(|check| {
        check.matches(
            binding.descriptor,
            &descriptor,
            binding.declaration.kind == ash::vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            None,
        )
    });
    if binding.descriptor.usage.needs_scale_value
        && !texture
            .and_then(|texture| pools.cache.get(texture))
            .is_some_and(Texture::is_buffer)
    {
        update_scale(support, pools.cache, texture, binding)?;
    }
    let selected = texture
        .and_then(|texture| pools.cache.get(texture))
        .and_then(Texture::texel_selection);
    if let Some(selected) = &selected {
        buffers.create_buffer_for_range(gal, &selected.bounds().range, stage)?;
    }
    Ok(TexelCommit {
        selected,
        specialization_matches,
    })
}

/// The binding of a scalar texel `declaration` holding `element`, or the
/// null texel buffer.
pub(super) fn texel_binding(
    declaration: &DescriptorDeclaration,
    element: Option<&ElementSlot>,
) -> DescriptorBinding {
    DescriptorBinding {
        set: declaration.set,
        binding: declaration.binding,
        elements: std::iter::once(element.map_or(Binding::NullTexelBuffer, Binding::from))
            .collect(),
    }
}

/// Writes a binding's render scale and reports whether its texture became
/// blacklisted for scaling, which changes the host texture.
fn update_scale(
    support: &mut SupportBufferUpdater,
    cache: &mut TextureCache,
    texture: Option<TextureId>,
    binding: &ScalarBinding<'_>,
) -> Result<bool, TextureCacheError> {
    let mut scale = 1.0;
    let mut changed = false;
    if let Some(texture) = texture {
        if binding.descriptor.usage.resolution_scale_unsupported {
            changed = cache.texture(texture)?.scale_mode() != crate::TextureScaleMode::Blacklisted;
            cache.blacklist_scale(texture)?;
        } else {
            scale = binding_scale(cache.texture(texture)?, binding.scale);
        }
    }
    support.update_render_scale(binding.scale_index, scale);
    Ok(changed)
}

/// The binding stage and render target size used to select a texture scale.
#[derive(Clone, Copy)]
pub(super) struct ScaleContext {
    pub(super) stage: jinnxd_shader::Stage,
    pub(super) render_target_size: Option<[u32; 2]>,
}

/// The scale value for a texture whose shader supports scaling. Fragment
/// bindings use a negative scale when the texture and render target have
/// matching aspect ratios.
fn binding_scale(texture: &Texture, context: ScaleContext) -> f32 {
    use jinnxd_shader::Stage;
    let scale = texture.scale_factor();
    match context.stage {
        Stage::Fragment
            if scale != 1.0
                && context.render_target_size.is_some_and(|size| {
                    let info = texture.info();
                    size[0] as f32 / info.width as f32 == size[1] as f32 / info.height as f32
                }) =>
        {
            -scale
        }
        Stage::Fragment | Stage::Vertex | Stage::Compute => scale,
        _ => 1.0,
    }
}
