use super::{
    BufferMemoryClass, BufferRange, DescriptorDeclaration, ImageInfo, ImageView,
    MemoryAllocationDomain, MemoryPoolClass, NativeBuffer, NativeImage, NativeSampler, RenderBatch,
    RenderCommand, SamplerInfo, ViewInfo, descriptor::DeclaredView,
};
use crate::{Error, Result};
use ash::vk;
use std::sync::Arc;

const CUBE_FACES: u32 = 6;
/// Zero bytes for one texel of every layer of the dummy texture variants.
const ZERO_BYTES: usize = CUBE_FACES as usize * 4;

/// Native defaults for absent slots. The texture is RGBA8 UNORM, one zero
/// texel; the sampler is nearest/repeat, without comparison, anisotropy or
/// LOD beyond zero. The buffer is a shared, uninitialized 64 KiB DeviceLocal
/// fallback when nullDescriptor is disabled.
pub(crate) struct DescriptorDefaults {
    image: Arc<ImageView>,
    /// Zero-filled views of other view types, sample counts and aspects, bound
    /// where a Maxwell declaration does not admit `image`.
    shaped: Vec<Arc<ImageView>>,
    sampler: Arc<NativeSampler>,
    buffer: Option<Arc<NativeBuffer>>,
}
impl DescriptorDefaults {
    pub(crate) fn prepare_native(
        queue: &mut crate::Queue,
        images: &MemoryAllocationDomain,
        staging: &MemoryAllocationDomain,
    ) -> Result<(Arc<Self>, super::RenderSubmission)> {
        let device = queue.device().clone();
        super::RenderRecorder::record_and_submit(
            queue,
            crate::resources::FencePurpose::Render,
            |recorder| {
                let (defaults, batch) =
                    Self::allocate(device, images, staging, &mut recorder.image_creation())?;
                batch.record_into(recorder)?;
                Ok(defaults)
            },
        )
    }

    fn allocate(
        device: Arc<crate::Device>,
        images: &MemoryAllocationDomain,
        staging: &MemoryAllocationDomain,
        creation: &mut super::ImageCreation<'_>,
    ) -> Result<(Arc<Self>, RenderBatch)> {
        if images.class() != MemoryPoolClass::OptimalImage
            || staging.class() != MemoryPoolClass::Buffer
            || !Arc::ptr_eq(images.device(), &device)
            || !Arc::ptr_eq(staging.device(), &device)
        {
            return Err(Error::Unsupported("descriptor default allocation owners"));
        }
        let mut info = ImageInfo::color([1, 1]);
        // The dummy texture also serves absent storage-image slots. Its fixed
        // format and geometry remain subject to program admission.
        info.usage |= vk::ImageUsageFlags::STORAGE;
        let flat = creation.allocate(images, info, &[])?;
        let image = flat.full_view()?;
        let zeros = BufferRange::new(staging.upload(&[0; ZERO_BYTES])?, 0, ZERO_BYTES as u64)?;
        let mut batch = RenderBatch::new(device.clone());
        batch.commands.push(RenderCommand::CopyBufferToImage {
            source: zeros.clone(),
            destination: image.clone(),
            destination_offset: [0; 3],
            extent: [1; 3],
            row_length: 0,
            image_height: 0,
        });
        let shaped = Self::allocate_shaped(
            &device,
            images,
            creation,
            &flat,
            &zeros,
            &mut batch.commands,
        )?;
        let sampler = NativeSampler::new(
            device.clone(),
            &SamplerInfo {
                address: [vk::SamplerAddressMode::REPEAT; 3],
                lod: [0.0, 0.0],
                ..Default::default()
            },
        )?;
        // The fallback is uninitialized and shared across uniform and storage
        // bindings; writes by earlier consumers remain visible to later users.
        let buffer = if device.enabled_features().null_descriptor {
            None
        } else {
            Some(staging.allocate(0x10000, BufferMemoryClass::DeviceLocal)?)
        };
        let defaults = Arc::new(Self {
            image,
            shaped,
            sampler,
            buffer,
        });
        Ok((defaults, batch))
    }

    /// Zero-filled dummy variants: array, volume, cube, multisample color and
    /// depth views for shadow textures. Each image has only the usage its views
    /// and initialization need. Unsupported variants are omitted; declarations
    /// without a matching variant fall back to the 2D color view.
    fn allocate_shaped(
        device: &Arc<crate::Device>,
        images: &MemoryAllocationDomain,
        creation: &mut super::ImageCreation<'_>,
        flat: &Arc<NativeImage>,
        zeros: &BufferRange,
        commands: &mut Vec<RenderCommand>,
    ) -> Result<Vec<Arc<ImageView>>> {
        use vk::ImageViewType as Kind;
        let cube_kinds: &[Kind] = if device.features().image_cube_array != 0 {
            &[Kind::CUBE, Kind::CUBE_ARRAY]
        } else {
            &[Kind::CUBE]
        };
        let color = ImageInfo {
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            ..ImageInfo::color([1, 1])
        };
        let volume = ImageInfo {
            kind: vk::ImageType::TYPE_3D,
            usage: color.usage | vk::ImageUsageFlags::STORAGE,
            ..color
        };
        let cube = ImageInfo {
            cube: true,
            layers: CUBE_FACES,
            ..color
        };
        let depth = ImageInfo {
            format: vk::Format::D16_UNORM,
            ..color
        };
        let depth_cube = ImageInfo {
            cube: true,
            layers: CUBE_FACES,
            ..depth
        };
        let mut views = vec![view(flat, Kind::TYPE_2D_ARRAY, 1)?];
        for (info, kinds) in [
            (volume, &[Kind::TYPE_3D][..]),
            (cube, cube_kinds),
            (depth, &[Kind::TYPE_2D, Kind::TYPE_2D_ARRAY][..]),
            (depth_cube, cube_kinds),
        ] {
            let Some(image) = allocate_supported(images, creation, info)? else {
                continue;
            };
            commands.push(RenderCommand::CopyBufferToImage {
                source: zeros.clone(),
                destination: image.full_view()?,
                destination_offset: [0; 3],
                extent: [1; 3],
                row_length: 0,
                image_height: 0,
            });
            for &kind in kinds {
                views.push(view(&image, kind, info.layers)?);
            }
        }
        // The lowest sample count the device supports for this image; buffer
        // copies cannot write multisample images, a clear can.
        let counts = device.limits().sampled_image_color_sample_counts.as_raw()
            & !vk::SampleCountFlags::TYPE_1.as_raw();
        for bit in 0..u32::BITS {
            let samples = vk::SampleCountFlags::from_raw(counts & (1 << bit));
            if samples.is_empty() {
                continue;
            }
            let multisample = ImageInfo { samples, ..color };
            if let Some(image) = allocate_supported(images, creation, multisample)? {
                let view = image.full_view()?;
                commands.push(RenderCommand::ClearColor {
                    view: view.clone(),
                    color: vk::ClearColorValue::default(),
                });
                views.push(view);
                break;
            }
        }
        Ok(views)
    }

    /// The dummy texture, or the variant whose view type, sample count and
    /// aspect `declared` admits.
    fn image_for(&self, declared: Option<DeclaredView>) -> &Arc<ImageView> {
        declared
            .and_then(|declared| {
                std::iter::once(&self.image)
                    .chain(&self.shaped)
                    .find(|view| declared.admits(view))
            })
            .unwrap_or(&self.image)
    }

    /// Uses an identity view for storage images, and a dummy variant for absent
    /// views or views whose type, sample count or aspect the declaration does
    /// not admit. Combined image samplers use the dummy sampler when none is set.
    pub(crate) fn image_element<'a>(
        &'a self,
        declaration: &DescriptorDeclaration,
        declared: Option<DeclaredView>,
        view: Option<&'a Arc<ImageView>>,
        sampler: Option<&'a Arc<NativeSampler>>,
    ) -> (&'a Arc<ImageView>, Option<&'a Arc<NativeSampler>>) {
        let combined = declaration.kind == vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let storage = declaration.kind == vk::DescriptorType::STORAGE_IMAGE;
        let view = view.map(|view| if storage { view.identity() } else { view });
        let view = match view {
            Some(view) if declared.is_none_or(|declared| declared.admits(view)) => view,
            _ => self.image_for(declared),
        };
        (view, combined.then(|| sampler.unwrap_or(&self.sampler)))
    }

    /// The fallback buffer, absent when the device has null descriptors.
    pub(crate) fn buffer(&self) -> Option<&Arc<NativeBuffer>> {
        self.buffer.as_ref()
    }
    /// The dummy sampler.
    pub(crate) fn sampler(&self) -> &Arc<NativeSampler> {
        &self.sampler
    }
}

/// A one-mip view of `layers` layers of `image`, with its full aspect.
fn view(image: &Arc<NativeImage>, kind: vk::ImageViewType, layers: u32) -> Result<Arc<ImageView>> {
    image.view(ViewInfo {
        kind,
        aspect: image.info().aspect(),
        mips: 0..1,
        layers: 0..layers,
        components: vk::ComponentMapping::default(),
    })
}

/// The image of `info`, or `None` when the device does not support its format,
/// type, usage or sample count. Support is decided by native image admission
/// before allocating; allocation errors propagate.
fn allocate_supported(
    images: &MemoryAllocationDomain,
    creation: &mut super::ImageCreation<'_>,
    info: ImageInfo,
) -> Result<Option<Arc<NativeImage>>> {
    match NativeImage::validate_info(images.device(), info) {
        Ok(()) => creation.allocate(images, info, &[]).map(Some),
        Err(Error::Unsupported(_) | Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)) => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::{MemoryAllocationDomain, MemoryPoolClass};

    /// A storage declaration binds a swizzled view through the identity view
    /// of the same image; a sampled declaration binds the swizzled view itself.
    #[test]
    #[ignore = "requires Vulkan"]
    fn a_swizzled_storage_view_binds_its_identity_view() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let domain = |class| MemoryAllocationDomain::new(device.clone(), class, Default::default());
        let images = domain(MemoryPoolClass::OptimalImage);
        let staging = domain(MemoryPoolClass::Buffer);
        let (defaults, initialize) =
            DescriptorDefaults::prepare_native(&mut queue, &images, &staging).unwrap();
        initialize.wait().unwrap();
        let mut info = ImageInfo::color([2, 2]);
        info.usage |= vk::ImageUsageFlags::STORAGE;
        let image = images.allocate_image(&queue, info, &[]).unwrap();
        let swizzled = image
            .view(ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping {
                    r: vk::ComponentSwizzle::B,
                    b: vk::ComponentSwizzle::R,
                    ..Default::default()
                },
            })
            .unwrap();
        let declaration = |kind| DescriptorDeclaration {
            set: 0,
            binding: 0,
            kind,
            count: 1,
            stages: vk::ShaderStageFlags::COMPUTE,
            min_size: 0,
        };
        let storage = vk::DescriptorType::STORAGE_IMAGE;
        let (view, _) = defaults.image_element(&declaration(storage), None, Some(&swizzled), None);
        assert!(Arc::ptr_eq(view.image(), &image));
        assert!(!Arc::ptr_eq(view, &swizzled));
        assert!(view.identity_components());
        let sampled = vk::DescriptorType::SAMPLED_IMAGE;
        let (view, _) = defaults.image_element(&declaration(sampled), None, Some(&swizzled), None);
        assert!(Arc::ptr_eq(view, &swizzled));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
