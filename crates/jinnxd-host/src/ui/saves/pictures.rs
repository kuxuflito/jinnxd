//! The encoded pictures a screen shows, as RmlUi textures: the users'
//! pictures and the games' icons of the Saves screens, the users' pictures
//! and the avatars of the Users screens. Each distinct picture is decoded and
//! registered once while it is shown.
use crate::ui::view::{View, native_error};
use std::sync::Arc;

/// The decoded pictures share this many bytes; past it a picture shows the
/// name's first letter, as one that does not decode does.
const BUDGET: usize = 32 << 20;

/// Held by the frontend, which renders the screens: the textures of a
/// listing stay registered while the screens are open and go when a later
/// listing no longer shows them, or when the screens close.
pub(in crate::ui) struct Pictures {
    /// The textures' name prefix, one per screen.
    prefix: &'static str,
    pictures: Vec<Picture>,
    /// Names each new texture.
    registered: u64,
}
struct Picture {
    encoded: Arc<[u8]>,
    /// The texture's name and decoded size; `None` when the picture shows its letter.
    texture: Option<(String, usize)>,
    shown: bool,
}
impl Pictures {
    pub(in crate::ui) fn new(prefix: &'static str) -> Self {
        Self {
            prefix,
            pictures: Vec::new(),
            registered: 0,
        }
    }
    /// Registers the pictures of `shown` that have no texture yet; every
    /// other picture is released by the next [`Self::release_hidden`].
    pub(in crate::ui) fn show<'a>(
        &mut self,
        view: &mut View,
        shown: impl IntoIterator<Item = &'a Arc<[u8]>>,
    ) -> jinnxd_vulkan::Result<()> {
        for picture in &mut self.pictures {
            picture.shown = false;
        }
        for encoded in shown {
            if let Some(picture) = self
                .pictures
                .iter_mut()
                .find(|picture| *picture.encoded == **encoded)
            {
                picture.shown = true;
                continue;
            }
            let used: usize = self
                .pictures
                .iter()
                .filter(|picture| picture.shown)
                .filter_map(|picture| picture.texture.as_ref())
                .map(|(_, bytes)| bytes)
                .sum();
            let texture = match jinnxd_rmlui::Texture::decode(encoded) {
                Ok(texture) if used + texture.rgba.len() <= BUDGET => {
                    self.registered += 1;
                    let name = format!("{}/{:016x}.png", self.prefix, self.registered);
                    view.session()
                        .register_texture(&name, &texture)
                        .map_err(native_error)?;
                    Some((name, texture.rgba.len()))
                }
                _ => None,
            };
            self.pictures.push(Picture {
                encoded: encoded.clone(),
                texture,
                shown: true,
            });
        }
        Ok(())
    }
    /// The texture that shows `encoded`, if it has one.
    pub(in crate::ui) fn texture(&self, encoded: &[u8]) -> Option<&str> {
        let picture = self
            .pictures
            .iter()
            .find(|picture| *picture.encoded == *encoded)?;
        picture.texture.as_ref().map(|(name, _)| name.as_str())
    }
    /// Releases the textures no longer shown. Called once the slots that
    /// named them are rewritten: RmlUi keeps a texture while a document
    /// names it.
    pub(in crate::ui) fn release_hidden(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        for picture in self.pictures.iter().filter(|picture| !picture.shown) {
            if let Some((name, _)) = &picture.texture {
                view.session()
                    .unregister_texture(name)
                    .map_err(native_error)?;
            }
        }
        self.pictures.retain(|picture| picture.shown);
        Ok(())
    }
    /// Releases every texture, once no slot names one.
    pub(in crate::ui) fn release_all(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        for picture in &mut self.pictures {
            picture.shown = false;
        }
        self.release_hidden(view)
    }
    pub(in crate::ui) fn is_empty(&self) -> bool {
        self.pictures.is_empty()
    }
}
