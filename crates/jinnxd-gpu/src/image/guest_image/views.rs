//! The views a host-driver image admits: those its texture declares when it is created, and
//! more when the game shows it in a format its image was not made for, which creates the image
//! again and copies its texels across.
use super::{GuestImage, GuestImages, SurfaceSave, host};
use crate::{
    TextureFormatInfo, TextureInfo, host_driver::HostDriverError, texture_multisample::ImageViews,
    texture_upload::Conversion,
};
use jinnxd_vulkan::{
    driver::DriverRecorder,
    graphics::{ImageInfo, ImageResidency, NativeImage, ViewInfo},
};
use std::sync::Arc;

/// The views the game declares for a guest image, which decide the views its host image
/// admits.
#[derive(Clone, Copy, Debug)]
pub enum DeclaredViews<'a> {
    /// The texture is declared for image load and store, which may take any format of its
    /// texel size.
    Image,
    /// The formats of the textures and texture views that show the image.
    Formats(&'a [TextureFormatInfo]),
}

impl GuestImages {
    /// Native storage for texture `info` that admits the views `views` declares: a texture
    /// declared for image use takes storage views, any other the host formats of the declared
    /// formats.
    pub(super) fn native_storage(
        &self,
        info: &TextureInfo,
        (conversion, native): (Conversion, ImageInfo),
        views: DeclaredViews<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<Arc<NativeImage>, HostDriverError> {
        let device = self.context.renderer.device();
        let DeclaredViews::Formats(declared) = views else {
            return Ok(crate::texture_multisample::create_native_storage(
                device,
                info,
                (conversion, native),
                ImageViews::Storage,
                recorder,
            )?);
        };
        let mut formats = Vec::with_capacity(declared.len());
        for &format in declared {
            let shown = TextureInfo {
                format,
                ..info.clone()
            };
            let (format, _) = host::view_format(&self.context, info, &shown, &native)?;
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
        Ok(crate::texture_multisample::create_native_storage(
            device,
            info,
            (conversion, native),
            ImageViews::Listed(&formats),
            recorder,
        )?)
    }
    /// Whether `image` admits a view in guest format `format`, and, when `storage`, image load
    /// and store.
    ///
    /// # Errors
    /// Returns the format error when the guest format has no host format.
    pub fn admits(
        &self,
        image: &GuestImage,
        format: TextureFormatInfo,
        storage: bool,
    ) -> Result<bool, HostDriverError> {
        let native = image.image.info();
        // Multisample storage usage follows the device's features alone.
        if storage
            && native.samples == ash::vk::SampleCountFlags::TYPE_1
            && !native.usage.contains(ash::vk::ImageUsageFlags::STORAGE)
        {
            return Ok(false);
        }
        let shown = TextureInfo {
            format,
            ..image.info.clone()
        };
        let (format, _) = host::view_format(&self.context, &image.info, &shown, &native)?;
        Ok(image.image.has_view_format(format))
    }
    /// Creates `image`'s host image again to admit the views `views` declares, and copies every
    /// texel of the old one into it after the recorder's commands so far. `save`, the image's
    /// save when it has one, reads the old image until the copy is submitted. The views made of
    /// the old image keep showing it. Virtually mapped and multisample images keep their image.
    ///
    /// # Errors
    /// Returns the format or device error when the image cannot be created.
    #[cold]
    pub fn widen(
        &self,
        image: &mut GuestImage,
        save: Option<&SurfaceSave>,
        views: DeclaredViews<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if image.pages.is_some() || image.sample_grid.is_some() {
            return Err(Box::new(jinnxd_vulkan::Error::Unsupported(
                "new views of a virtually mapped or multisample host image",
            )));
        }
        // The waiting levels convert into the image the copy reads.
        image.convert_waiting(recorder);
        let device = self.context.renderer.device();
        let old = image.image.info();
        let native = host::image_info(
            device,
            &image.info,
            &image.layout,
            old.format,
            ImageResidency::Full,
        )?;
        // A save made after this one reads the new image.
        let load = save.is_none().then(|| image.begin_whole_load(recorder));
        let widened =
            self.native_storage(&image.info, (image.conversion, native), views, recorder)?;
        copy_levels(&image.image, &widened, &image.base, recorder)?;
        if let Some(load) = load {
            load.sent(recorder);
        }
        if let Some(save) = save {
            let view = widened.view(image.base.clone())?;
            save.created_again(view, (&image.image, image.base.clone()), recorder);
        }
        image.image = widened;
        image.load_views.clear();
        Ok(())
    }
    /// Fills `image` with the texels of `source`, a host image of the same texture
    /// (`serves`) that holds the conversion of the bytes `image`'s storage holds too
    /// (`GuestImage::converted_from`), after the recorder's commands so far: the copy stands
    /// for the conversion a load of those bytes would run again.
    ///
    /// # Errors
    /// Returns the device error when a view of a level cannot be made.
    pub fn copy_converted(
        &self,
        source: &GuestImage,
        image: &mut GuestImage,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        copy_levels(&source.image, &image.image, &image.base, recorder)?;
        image.reloaded.clear();
        image.converted_from = source.converted_from;
        Ok(())
    }
}
/// Copies every texel of `from` into `to`, an image of the same extent, levels and layers that
/// `base` views whole, after the recorder's commands so far.
fn copy_levels(
    from: &Arc<NativeImage>,
    to: &Arc<NativeImage>,
    base: &ViewInfo,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let info = from.info();
    for level in 0..info.mip_levels {
        let view = ViewInfo {
            mips: level..level + 1,
            components: ash::vk::ComponentMapping::default(),
            ..base.clone()
        };
        let [width, height, depth] = info.extent.map(|extent| (extent >> level).max(1));
        let depth = if info.kind == ash::vk::ImageType::TYPE_3D {
            depth
        } else {
            1
        };
        recorder.copy_image_region(
            &from.view(view.clone())?,
            &to.view(view)?,
            ([0; 3], [0; 3], [width, height, depth]),
        );
    }
    Ok(())
}
