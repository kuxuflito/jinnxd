//! Raw image accesses of another size than the image's texels. On the console a raw load or
//! store moves the bytes from column `x * access size` of its row, and one at or past the row's
//! last whole access is outside the image. A Vulkan storage view needs a format of the image's
//! texel size, so such a binding shows an access image instead: an image of the viewed level
//! with one texel per access. The surface's bytes are copied into it before each draw or dispatch
//! that binds it and, where the shader stores, copied back after it. Parts of one surface texel
//! that several invocations store are texels of their own there, so no store takes another's
//! bytes with it. An access image belongs to the surface's host image and ends with it.
use super::{Host, HostImages};
use crate::{
    formats,
    texture::{Texture, View},
};
use ash::vk;
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::{
    compute::native_image_format,
    driver::{BufferImageDirection, DriverRecorder},
    graphics::{ImageInfo, ImageResidency, ImageView, ViewFormats, ViewInfo, texel_bytes},
};
use rspirv::spirv::ImageFormat;
use std::sync::Arc;

/// An access image, by its surface and its place in `Host::access_images`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct AccessImageId {
    surface: u32,
    index: u32,
}

/// What a storage image binding shows: a view of the surface or, for accesses of another size
/// than its texels, a view of an access image.
pub(crate) struct StorageView {
    pub(crate) view: Arc<ImageView>,
    pub(crate) access: Option<AccessImageId>,
}

/// The bytes of an image's texel and of an access of another size.
#[derive(Clone, Copy)]
pub(crate) struct OtherAccessSize {
    texel: u32,
    access: u32,
}
impl std::fmt::Display for OtherAccessSize {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { texel, access } = self;
        write!(formatter, "accesses of {access} bytes to texels of {texel}")
    }
}

pub(super) struct AccessImage {
    size: OtherAccessSize,
    /// The surface's level and layers, and the texels of a row that whole accesses cover.
    texels: Arc<ImageView>,
    width: u32,
    /// The whole access image.
    accesses: Arc<ImageView>,
}

impl AccessImage {
    /// Copies the surface's bytes into the access image.
    fn load(&self, recorder: &mut DriverRecorder) {
        self.copy(&self.texels, &self.accesses, recorder);
    }
    /// Copies the access image into the surface.
    fn store(&self, recorder: &mut DriverRecorder) {
        self.copy(&self.accesses, &self.texels, recorder);
    }
    /// Copies the bytes whole accesses cover between the two views of them, through a buffer:
    /// an image copy needs texels of one size.
    fn copy(&self, from: &Arc<ImageView>, to: &Arc<ImageView>, recorder: &mut DriverRecorder) {
        let [accesses, height, depth] = self.accesses.extent();
        let bytes = [accesses, height, depth, self.layers(), self.size.access]
            .map(u64::from)
            .iter()
            .product();
        let scratch = recorder.transfer_scratch(bytes);
        for (view, direction) in [
            (from, BufferImageDirection::OutOfImage),
            (to, BufferImageDirection::IntoImage),
        ] {
            let width = if Arc::ptr_eq(view, &self.texels) {
                self.width
            } else {
                accesses
            };
            let region = ([0; 3], [width, height, depth]);
            recorder.copy_buffer_image(scratch, view, region, (0, 0), direction);
        }
    }
    fn layers(&self) -> u32 {
        self.texels.subresources().layer_count
    }
}

/// The bytes of a texel of `base`, a view of `view` of `texture`, and of an access in `format`,
/// where they differ and an access image can serve `base`: a view of whole layers of a colour
/// image that holds the guest's texels.
///
/// # Errors
/// Returns the format error for a format no storage image takes.
pub(crate) fn other_access_size(
    base: &ImageView,
    (texture, view): (&Texture, &View),
    format: ImageFormat,
) -> Result<Option<OtherAccessSize>, HostDriverError> {
    let Some(access) = native_image_format(format)?.and_then(texel_bytes) else {
        return Ok(None);
    };
    let layered = matches!(
        base.kind(),
        vk::ImageViewType::TYPE_1D
            | vk::ImageViewType::TYPE_1D_ARRAY
            | vk::ImageViewType::TYPE_2D
            | vk::ImageViewType::TYPE_2D_ARRAY
            | vk::ImageViewType::TYPE_3D
    );
    if base.subresources().aspect_mask != vk::ImageAspectFlags::COLOR
        || base.image().info().samples != vk::SampleCountFlags::TYPE_1
        || base.depth_slices()
        || !layered
    {
        return Ok(None);
    }
    let [width, height, texel] = base.transfer_block()?;
    let holds_guest_texels = formats::block(view.format_of(texture)).is_some_and(|guest| {
        [guest.width, guest.height, guest.bytes] == [1, 1, texel] && [width, height] == [1, 1]
    });
    Ok(
        (holds_guest_texels && texel.is_power_of_two() && texel != access)
            .then_some(OtherAccessSize { texel, access }),
    )
}

impl Host {
    /// Loads every access image again: the surface's texels changed after the command being
    /// recorded loaded those it binds, whose copy back would undo the change.
    pub(super) fn load_access_images(&self, recorder: &mut DriverRecorder) {
        for image in &self.access_images {
            image.load(recorder);
        }
    }
}

impl HostImages {
    /// The view a storage image binding of `format` shows of `base`, a view of `view` of
    /// `texture`. None where no whole access fits in a row, so every access is outside.
    ///
    /// # Errors
    /// Returns the format or device error when the host cannot make the view.
    pub(crate) fn storage_view(
        &mut self,
        base: &Arc<ImageView>,
        (texture, view): (&Texture, &View),
        format: ImageFormat,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<StorageView>, HostDriverError> {
        let Some(size) = other_access_size(base, (texture, view), format)? else {
            return Ok(Some(StorageView {
                view: base.storage_view(format)?,
                access: None,
            }));
        };
        let OtherAccessSize { texel, access } = size;
        let row = base.extent()[0] * texel;
        if row < access {
            return Ok(None);
        }
        let surface = self.surface_of(texture.image).surface;
        let host = self
            .image_mut(surface)
            .host
            .as_mut()
            .expect("a viewed surface has a host image");
        let shown = base.subresources();
        let made = host.access_images.iter().position(|made| {
            let held = made.texels.subresources();
            made.size.access == access
                && held.base_mip_level == shown.base_mip_level
                && held.base_array_layer == shown.base_array_layer
                && held.layer_count == shown.layer_count
        });
        let index = match made {
            Some(index) => index,
            None => {
                let accesses = create(base, (row / access, access), recorder)?;
                log::info!(
                    target: "Nvn",
                    "the texture at {:#x} takes {size}: level {} of {:?} texels is copied for each use",
                    texture.address,
                    shown.base_mip_level,
                    base.extent()
                );
                host.access_images.push(AccessImage {
                    size,
                    texels: base.clone(),
                    width: row / access * access / texel,
                    accesses,
                });
                host.access_images.len() - 1
            }
        };
        let accesses = &host.access_images[index].accesses;
        let typed = accesses
            .image()
            .view(ViewInfo {
                kind: base.kind(),
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..shown.layer_count,
                components: vk::ComponentMapping::default(),
            })?
            .storage_view(format)?;
        Ok(Some(StorageView {
            view: typed,
            access: Some(AccessImageId {
                surface,
                index: index as u32,
            }),
        }))
    }
    /// Copies the surface's bytes into access image `id`, before the draw or dispatch that
    /// binds it. Copies nothing after the surface's host image was created again while the draw
    /// resolved its bindings, which then resolves them again.
    pub(crate) fn load_access_image(&self, id: AccessImageId, recorder: &mut DriverRecorder) {
        if let Some(image) = self.access_image(id) {
            image.load(recorder);
        }
    }
    /// Copies access image `id` into its surface, after the draw or dispatch that stored to it.
    pub(crate) fn store_access_image(&self, id: AccessImageId, recorder: &mut DriverRecorder) {
        self.bound_access_image(id).store(recorder);
    }
    /// The sizes access image `id`, which the command being recorded binds, serves.
    pub(crate) fn access_size(&self, id: AccessImageId) -> OtherAccessSize {
        self.bound_access_image(id).size
    }
    fn bound_access_image(&self, id: AccessImageId) -> &AccessImage {
        self.access_image(id)
            .expect("the command binds the access image")
    }
    fn access_image(&self, id: AccessImageId) -> Option<&AccessImage> {
        self.image(id.surface)
            .host
            .as_ref()?
            .access_images
            .get(id.index as usize)
    }
}

/// Creates the access image of the level and layers of `base`, with rows of `width` accesses of
/// `bytes` bytes.
fn create(
    base: &ImageView,
    (width, bytes): (u32, u32),
    recorder: &mut DriverRecorder,
) -> Result<Arc<ImageView>, HostDriverError> {
    let format = match bytes {
        1 => vk::Format::R8_UINT,
        2 => vk::Format::R16_UINT,
        4 => vk::Format::R32_UINT,
        8 => vk::Format::R32G32_UINT,
        _ => vk::Format::R32G32B32A32_UINT,
    };
    let [_, height, depth] = base.extent();
    let image = recorder.create_image(
        ImageInfo {
            kind: base.image().info().kind,
            cube: false,
            format,
            extent: [width, height, depth],
            mip_levels: 1,
            layers: base.subresources().layer_count,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            residency: ImageResidency::Full,
        },
        &[],
        ViewFormats::Mutable,
    )?;
    Ok(image.full_view()?)
}
