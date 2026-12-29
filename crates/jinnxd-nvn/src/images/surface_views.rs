//! The views each surface's host image admits, from what the game declares. A texture declared
//! for image load and store (`texture::IMAGE`) takes storage views in any format of its texel
//! size. Any other surface admits the formats of the textures and texture views that show it,
//! which keeps colour compression available on hosts that turn it off for images viewed in
//! formats of another channel layout. A surface learns a format when a registration, a render
//! target, a copy or the display shows it; one its host image does not admit creates the image
//! again with it and copies the texels across (`widen`), once per new format. A storage bind or
//! a resolve through a storage view of a surface that does not take image load and store
//! creates its image again with them, once.
use super::HostImages;
use crate::{
    guest_texture,
    texture::{self, Description, Texture, View},
};
use jinnxd_gpu::{DeclaredViews, HostDriverError, TextureFormatInfo};
use jinnxd_vulkan::driver::DriverRecorder;

/// The views the game declares for a surface.
pub(super) struct SurfaceViews {
    /// The formats of the textures and texture views that show the surface.
    formats: Vec<TextureFormatInfo>,
    /// Whether the surface takes image load and store: a texture that shows it is declared for
    /// image use, a shader binds it as a storage image, or a resolve writes it through a
    /// storage view. A host image of the surface is created with them.
    storage: bool,
}

impl SurfaceViews {
    /// The views of a surface made for a texture of `description`.
    pub(super) fn of(description: &Description) -> Self {
        Self {
            formats: guest_texture::format_info(description.format)
                .into_iter()
                .collect(),
            storage: description.flags & texture::IMAGE != 0,
        }
    }
    /// The views of this surface and of `absorbed`, which became part of it.
    pub(super) fn absorb(&mut self, absorbed: &Self) {
        for &format in &absorbed.formats {
            if !self.formats.contains(&format) {
                self.formats.push(format);
            }
        }
        self.storage |= absorbed.storage;
    }
    /// The views a host image of the surface is created for.
    pub(super) fn declared(&self) -> DeclaredViews<'_> {
        if self.storage {
            DeclaredViews::Image
        } else {
            DeclaredViews::Formats(&self.formats)
        }
    }
}

impl HostImages {
    /// Adds the views a texture of `description` that shows part of surface `surface` declares,
    /// while the surface has no host image. Once it has one, the formats arrive with the
    /// texture's registration and image load and store with its first storage bind.
    pub(super) fn declare_part(&mut self, surface: u32, description: &Description) {
        let image = self.image_mut(surface);
        if image.host.is_none() {
            image.views.absorb(&SurfaceViews::of(description));
        }
    }
    /// Makes the surface of `texture` admit views in the format `view` shows it in, before a
    /// view of it is made. True when the host image was created again for it.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(super) fn admit_view(
        &mut self,
        (texture, view): (&Texture, &View),
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        match self.note_view((texture, view)) {
            Some((surface, format)) => self.widen_unless_admitted(surface, format, recorder),
            None => Ok(false),
        }
    }
    /// Adds the format `view` shows `texture` in to its surface's formats. The surface and the
    /// format when the surface did not have it.
    pub(crate) fn note_view(
        &mut self,
        (texture, view): (&Texture, &View),
    ) -> Option<(u32, TextureFormatInfo)> {
        let format = guest_texture::format_info(view.format_of(texture))?;
        self.note_format(texture.image, format)
            .map(|surface| (surface, format))
    }
    /// Makes surface `id` admit views in `format`. True when the host image was created again
    /// for it.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn admit_format(
        &mut self,
        id: u32,
        format: TextureFormatInfo,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        match self.note_format(id, format) {
            Some(surface) => self.widen_unless_admitted(surface, format, recorder),
            None => Ok(false),
        }
    }
    /// Adds `format` to the formats of the surface of image `id`. The surface when it did not
    /// have it.
    fn note_format(&mut self, id: u32, format: TextureFormatInfo) -> Option<u32> {
        let surface = self.listed_surface(id)?;
        let formats = &mut self.image_mut(surface).views.formats;
        if formats.contains(&format) {
            return None;
        }
        formats.push(format);
        Some(surface)
    }
    /// Makes the surface of image `id` admit image load and store, before a storage view of it
    /// is made. True when the host image was created again for it.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn admit_storage(
        &mut self,
        id: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let Some(surface) = self.listed_surface(id) else {
            return Ok(false);
        };
        // A storage view writes and reads the levels a sampled view's minimum level keeps
        // waiting.
        self.convert_waiting_of(surface, recorder);
        let image = self.image_mut(surface);
        if std::mem::replace(&mut image.views.storage, true) {
            return Ok(false);
        }
        let format = image.views.formats.first().copied();
        match format {
            Some(format) => self.widen_unless_admitted(surface, format, recorder),
            None => Ok(false),
        }
    }
    /// Whether a host image was created again for new views since the last call; the views
    /// the bound targets hold may show the old one.
    pub(crate) fn take_widened(&mut self) -> bool {
        std::mem::take(&mut self.widened)
    }
    /// Whether a host image was created again for new views since the last `take_widened`.
    pub(crate) fn widened(&self) -> bool {
        self.widened
    }
    /// Creates surface `id`'s host image again unless it admits views in `format`, and image
    /// load and store where the surface takes them. True when it was created again.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn widen_unless_admitted(
        &mut self,
        id: u32,
        format: TextureFormatInfo,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let image = self.image(id);
        let (Some(host), Some(factory)) = (&image.host, &self.factory) else {
            return Ok(false);
        };
        if image.backing.is_paged() || factory.admits(&host.image, format, image.views.storage)? {
            return Ok(false);
        }
        self.widen(id, recorder)?;
        Ok(true)
    }
    /// Creates surface `id`'s host image again for the views it declares and copies its texels
    /// across, in command order, its waiting levels converted first. The views made of the old
    /// image are dropped; the texture pool slots that name the surface show the new image from
    /// their next use, and its save, when it has one, reads the new image once the copy is
    /// submitted.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    #[cold]
    fn widen(&mut self, id: u32, recorder: &mut DriverRecorder) -> Result<(), HostDriverError> {
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let image = self.images[id as usize].as_mut().expect("a listed surface");
        let host = image.host.as_mut().expect("checked by the caller");
        log::debug!(
            target: "Nvn",
            "the texture at {:#x} ({:?}) is created again for new views",
            image.address,
            image.description
        );
        factory.widen(
            &mut host.image,
            host.save.as_deref(),
            image.views.declared(),
            recorder,
        )?;
        host.views.clear();
        host.display.clear();
        host.sampled.clear();
        host.access_images.clear();
        self.restored_slots.extend_from_slice(&image.named);
        self.widened = true;
        // The image created again took its waiting levels converted.
        self.waiting_changed(id);
        Ok(())
    }
}
