//! The last selection and renderer objects for each scalar texture and image
//! binding, so commits can skip bindings whose selection did not change.
use crate::{
    TextureCache, TextureCacheError, TextureTarget, image::TextureId, sampler::GuestSampler,
};
use jinnxd_vulkan::gal::{Binding, DescriptorBinding, Sampler, TextureView};
use jinnxd_vulkan::graphics::DescriptorDeclaration;
use std::sync::Arc;

/// A scalar binding cache with declaration metadata reconciled when shader
/// bindings are set.
#[derive(Default)]
pub(super) struct TextureState {
    /// The host objects held by the renderer.
    pub(super) texture: Option<TextureView>,
    pub(super) sampler: Option<Sampler>,
    pub(super) texture_id: u32,
    pub(super) sampler_id: u32,
    pub(super) image_format: Option<jinnxd_vulkan::Format>,
    pub(super) target: Option<TextureTarget>,
    pub(super) invalidated_sequence: i32,
    pub(super) cached_texture: Option<TextureId>,
    pub(super) cached_sampler: Option<Arc<GuestSampler>>,
}
impl TextureState {
    /// The cached texture if it is live and its invalidation sequence matches.
    pub(super) fn valid_texture(&self, textures: &TextureCache) -> Option<TextureId> {
        self.cached_texture.filter(|texture| {
            textures
                .get(*texture)
                .is_some_and(|texture| texture.invalidated_sequence() == self.invalidated_sequence)
        })
    }
    /// Selects the valid cached texture's view of `target` for a binding of
    /// `kind` into the bound slot. True when the bound view changed; false
    /// without a valid cached texture.
    pub(super) fn select_cached_view(
        &mut self,
        textures: &mut TextureCache,
        kind: StateKind,
        target: TextureTarget,
    ) -> Result<bool, TextureCacheError> {
        let Some(texture) = self
            .valid_texture(textures)
            .and_then(|texture| textures.get_mut(texture))
        else {
            return Ok(false);
        };
        match kind {
            StateKind::Texture => texture.select_target_texture(target, &mut self.texture),
            StateKind::Image => texture.select_storage_texture(target, None, &mut self.texture),
        }
    }
    /// Whether the cached sampler is absent or has not been disposed.
    pub(super) fn sampler_live(&self) -> bool {
        self.cached_sampler
            .as_ref()
            .is_none_or(|sampler| !sampler.is_disposed())
    }
    /// Retains the selected texture, its invalidation sequence and the sampler.
    pub(super) fn cache(
        &mut self,
        textures: &TextureCache,
        texture: Option<TextureId>,
        sampler: Option<Arc<GuestSampler>>,
    ) {
        self.invalidated_sequence = texture
            .and_then(|texture| textures.get(texture))
            .map_or(0, |texture| texture.invalidated_sequence());
        self.cached_texture = texture;
        self.cached_sampler = sampler;
    }
    /// The binding of `declaration` holding the host objects.
    pub(super) fn binding(&self, declaration: &DescriptorDeclaration) -> DescriptorBinding {
        let sampler = self.sampler.as_ref().map(Sampler::id);
        let element = match &self.texture {
            Some(view) => Binding::Image {
                view: view.id(),
                sampler,
            },
            None => Binding::MissingImage { sampler },
        };
        DescriptorBinding {
            set: declaration.set,
            binding: declaration.binding,
            elements: std::iter::once(element).collect(),
        }
    }
}

/// Whether a binding is a texture or an image; each kind has its own states,
/// indexed by binding number.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StateKind {
    Texture,
    Image,
}

/// The binding states of one channel's graphics engine and the pool
/// sequences of its last commit.
#[derive(Default)]
pub(crate) struct TextureStates {
    textures: Vec<TextureState>,
    images: Vec<TextureState>,
    texture_pool_sequence: i32,
    sampler_pool_sequence: i32,
    pool_modified: bool,
}
impl TextureStates {
    /// Forces lookup and binding of every resource at the next commit.
    pub(crate) fn rebind(&mut self) {
        self.textures.clear();
        self.images.clear();
    }

    /// Records the sequence of each selected pool and whether either changed
    /// since the previous commit.
    pub(super) fn check_pools(
        &mut self,
        texture_sequence: Option<i32>,
        sampler_sequence: Option<i32>,
    ) {
        self.pool_modified = false;
        if let Some(sequence) = texture_sequence
            && sequence != self.texture_pool_sequence
        {
            self.pool_modified = true;
            self.texture_pool_sequence = sequence;
        }
        if let Some(sequence) = sampler_sequence
            && sequence != self.sampler_pool_sequence
        {
            self.pool_modified = true;
            self.sampler_pool_sequence = sequence;
        }
    }

    pub(super) fn pool_modified(&self) -> bool {
        self.pool_modified
    }

    /// The state of `binding`, initially empty and allocated on demand.
    pub(super) fn state(
        &mut self,
        kind: StateKind,
        binding: u32,
    ) -> Result<&mut TextureState, std::collections::TryReserveError> {
        let states = match kind {
            StateKind::Texture => &mut self.textures,
            StateKind::Image => &mut self.images,
        };
        let index = binding as usize;
        if index >= states.len() {
            states.try_reserve(index + 1 - states.len())?;
            states.resize_with(index + 1, TextureState::default);
        }
        Ok(&mut states[index])
    }
}
