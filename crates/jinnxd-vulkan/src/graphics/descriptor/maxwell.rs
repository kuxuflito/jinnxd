use crate::Result;
use crate::graphics::{ImageView, ProgramMetadata, resource::SamplerUse};
use ash::vk;

/// The image view a Maxwell texture or image binding declares: the view type,
/// multisampling and aspect that Vulkan requires of the bound view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeclaredView {
    kind: vk::ImageViewType,
    multisample: bool,
    shadow: bool,
    storage: bool,
}
impl DeclaredView {
    /// The view the texture or image at `set`/`binding` of `program`
    /// declares; `None` for other bindings, for separate samplers and for a
    /// declaration without a usable shape. The first stage in `Stage::ALL`
    /// order that declares the binding defines it, textures before images.
    pub(super) fn of(program: &ProgramMetadata, set: u32, binding: u32) -> Option<Self> {
        jinnxd_shader::Stage::ALL
            .iter()
            .filter_map(|stage| program.guest_metadata(*stage))
            .flat_map(|resources| {
                let textures = resources.textures.iter().map(|resource| (resource, false));
                textures.chain(resources.images.iter().map(|resource| (resource, true)))
            })
            .find(|(resource, _)| {
                resource.binding.set == set && resource.binding.binding == binding
            })
            .and_then(|(resource, storage)| Self::new(resource.shape?, storage).ok())
    }
    fn new(shape: jinnxd_shader::TextureShape, storage: bool) -> Result<Self> {
        Ok(Self {
            kind: crate::compute::native::guest_image_view_kind(shape, storage)?,
            multisample: shape.multisample,
            shadow: shape.shadow,
            storage,
        })
    }

    /// Whether `view` has the declared view type, sample count and aspect.
    /// Storage images are color views; shadow textures sample the depth
    /// aspect.
    pub(crate) fn admits(&self, view: &ImageView) -> bool {
        let aspect = view.range.aspect_mask;
        let aspect_admitted = if self.storage {
            aspect == vk::ImageAspectFlags::COLOR
        } else if self.shadow {
            aspect == vk::ImageAspectFlags::DEPTH
        } else {
            matches!(
                aspect,
                vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH
            )
        };
        view.kind == self.kind
            && self.multisample == (view.image().info().samples != vk::SampleCountFlags::TYPE_1)
            && aspect_admitted
    }
}

/// The sampler use for a combined image sampler at `set`/`binding`.
pub(super) fn combined_sampler_use(
    program: &ProgramMetadata,
    set: u32,
    binding: u32,
) -> Option<SamplerUse> {
    jinnxd_shader::Stage::ALL.iter().find_map(|stage| {
        program
            .guest_metadata(*stage)?
            .textures
            .iter()
            .find(|resource| {
                !resource.separate
                    && resource.binding.set == set
                    && resource.binding.binding == binding
            })
            .and_then(texture_sampler_use)
    })
}

/// A separate sampler has a required use when its paired textures agree.
pub(in crate::graphics) fn separate_sampler_use(
    program: &ProgramMetadata,
    set: u32,
    binding: u32,
) -> Option<SamplerUse> {
    merge_sampler_use(jinnxd_shader::Stage::ALL.iter().flat_map(|stage| {
        program
            .guest_metadata(*stage)
            .into_iter()
            .flat_map(move |metadata| {
                metadata
                    .sampled_image_samplers
                    .iter()
                    .filter(move |pair| pair.sampler.set == set && pair.sampler.binding == binding)
                    .filter_map(move |pair| {
                        metadata
                            .textures
                            .iter()
                            .find(|resource| resource.binding == pair.texture)
                            .and_then(texture_sampler_use)
                    })
            })
    }))
}

fn texture_sampler_use(texture: &jinnxd_shader::TextureDescriptor) -> Option<SamplerUse> {
    let shape = texture.shape?;
    Some(if shape.shadow {
        SamplerUse::Comparison
    } else if texture.usage.comparison {
        SamplerUse::TexelTaps
    } else {
        SamplerUse::Plain
    })
}

/// The use every item agrees on; `None` when there are none or they disagree. A fold keeps the
/// flattened per-stage iterator in one loop.
fn merge_sampler_use(uses: impl IntoIterator<Item = SamplerUse>) -> Option<SamplerUse> {
    uses.into_iter()
        .fold(None, |merged, usage| match merged {
            None => Some(Some(usage)),
            Some(Some(wanted)) if wanted == usage => merged,
            Some(_) => Some(None),
        })
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::{SamplerUse, merge_sampler_use};

    /// A separate sampler shared by shadow and plain textures has no single
    /// required use.
    #[test]
    fn shared_separate_sampler_has_no_required_use() {
        use SamplerUse::{Comparison, Plain};

        assert_eq!(merge_sampler_use([Comparison, Plain]), None);
        assert_eq!(merge_sampler_use([Plain, Plain]), Some(Plain));
        assert_eq!(merge_sampler_use([Comparison]), Some(Comparison));
        assert_eq!(merge_sampler_use([]), None);
    }
}
