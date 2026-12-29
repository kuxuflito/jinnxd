//! Consumer-owned buffer texture storage with lazily created native views.
use super::{
    BufferRange, ThreadedRenderer,
    ids::{BufferTextureId, kind},
    resources::{Release, Slabs},
};
use crate::graphics::NativeBufferView;
use ash::vk;
use std::sync::Arc;

/// A buffer texture of the renderer; dropping it queues its deletion, which
/// clears the descriptor references holding it.
pub struct OwnedBufferTexture {
    release: Release<kind::BufferTexture>,
}
impl OwnedBufferTexture {
    /// Assigns storage to this buffer texture and binds it to a shader slot.
    pub fn set_binding(
        &self,
        binding: jinnxd_shader::Binding,
        range: Option<BufferRange>,
    ) -> crate::Result<()> {
        let Some(renderer) = self.release.renderer.upgrade() else {
            return Err(crate::Error::Unsupported("GAL renderer closed"));
        };
        renderer.send(super::command::Command::BufferTextureBinding {
            texture: self.release.id,
            binding,
            range,
        })
    }
}
impl Drop for OwnedBufferTexture {
    fn drop(&mut self) {
        if let Err(error) = self.release.run()
            && self
                .release
                .renderer
                .upgrade()
                .is_some_and(|renderer| !renderer.is_closed())
        {
            log::error!(target: "Gpu", "Buffer texture deletion failed: {error}");
        }
    }
}
impl ThreadedRenderer {
    pub fn create_buffer_texture(&self, format: vk::Format) -> crate::Result<OwnedBufferTexture> {
        let release = Release::new(&self.shared);
        self.shared
            .send(super::command::Command::CreateBufferTexture {
                texture: release.id,
                format,
            })?;
        Ok(OwnedBufferTexture { release })
    }
}
enum Storage {
    Null,
    Empty(BufferRange),
    Range(BufferRange),
}
impl Storage {
    fn new(range: Option<BufferRange>) -> Self {
        match range {
            None => Self::Null,
            Some(range) if range.size == 0 => Self::Empty(range),
            Some(range) => Self::Range(range),
        }
    }
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Empty(a), Self::Empty(b)) | (Self::Range(a), Self::Range(b)) => {
                a.buffer == b.buffer && a.offset == b.offset && a.size == b.size
            }
            _ => false,
        }
    }
}
struct Texture {
    generation: u32,
    format: vk::Format,
    range: Storage,
    storage_generation: u64,
    view: Option<Arc<NativeBufferView>>,
}
/// The render thread's buffer textures, indexed by id.
#[derive(Default)]
pub(crate) struct BufferTextureMap(Vec<Option<Texture>>);
impl BufferTextureMap {
    pub(super) fn create(&mut self, texture: BufferTextureId, format: vk::Format) {
        if self.0.len() <= texture.index() {
            self.0.resize_with(texture.index() + 1, || None);
        }
        self.0[texture.index()] = Some(Texture {
            generation: texture.generation(),
            format,
            range: Storage::Null,
            storage_generation: 0,
            view: None,
        });
    }
    /// The caller clears descriptor references before retirement.
    pub(super) fn delete(&mut self, texture: BufferTextureId) {
        if self.texture(texture).is_some() {
            self.0[texture.index()] = None;
        }
    }
    fn texture(&mut self, texture: BufferTextureId) -> Option<&mut Texture> {
        self.0
            .get_mut(texture.index())
            .and_then(Option::as_mut)
            .filter(|entry| entry.generation == texture.generation())
    }
    pub(super) fn set_storage(
        &mut self,
        texture: BufferTextureId,
        range: Option<BufferRange>,
    ) -> crate::Result<u64> {
        let texture = self.texture(texture).ok_or(crate::Error::Unsupported(
            "GAL buffer texture is not available",
        ))?;
        let range = Storage::new(range);
        if !texture.range.same(&range) {
            texture.range = range;
            texture.view = None;
            texture.storage_generation += 1;
        }
        Ok(texture.storage_generation)
    }
}
pub(crate) struct TexelResolver<'a> {
    pub(crate) textures: &'a mut BufferTextureMap,
    pub(crate) slabs: &'a Slabs,
}
impl TexelResolver<'_> {
    pub(crate) fn resolve(
        &mut self,
        texture: BufferTextureId,
    ) -> crate::Result<Option<&Arc<NativeBufferView>>> {
        let texture = self
            .textures
            .texture(texture)
            .ok_or(crate::Error::Unsupported(
                "GAL buffer texture is not available",
            ))?;
        let range = match &texture.range {
            Storage::Null | Storage::Empty(_) => return Ok(None),
            Storage::Range(range) => range,
        };
        if texture.view.is_none() {
            // A deleted storage buffer reads as a null view.
            let Some(buffer) = self
                .slabs
                .buffers
                .find(range.buffer)
                .map_err(crate::Error::from)?
            else {
                return Ok(None);
            };
            texture.view = Some(NativeBufferView::new(
                buffer.clone(),
                texture.format,
                u64::from(range.offset as u32),
                u64::from(range.size as u32),
            )?);
        }
        Ok(texture.view.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gal::ids::IdAllocator;

    #[test]
    fn recycled_ids_cannot_match_retired_storage_or_textures() {
        let buffers = IdAllocator::<kind::Buffer>::default();
        let textures = IdAllocator::<kind::BufferTexture>::default();
        let mut map = BufferTextureMap::default();
        let texture = textures.allocate();
        map.create(texture, vk::Format::R8_UNORM);
        let old = buffers.allocate();
        let range = |buffer| Some(BufferRange::new(buffer, 0, 16));
        let first = map.set_storage(texture, range(old)).unwrap();
        assert_eq!(map.set_storage(texture, range(old)).unwrap(), first);
        buffers.recycle(old);
        let new = buffers.allocate();
        assert_eq!(new.index(), old.index());
        // Same index, offset and size: the view cached over the deleted
        // buffer is not reused for its successor.
        assert_ne!(map.set_storage(texture, range(new)).unwrap(), first);

        map.delete(texture);
        textures.recycle(texture);
        let next = textures.allocate();
        assert_eq!(next.index(), texture.index());
        map.create(next, vk::Format::R8_UNORM);
        assert!(map.set_storage(texture, None).is_err());
        map.delete(texture);
        assert!(map.set_storage(next, None).is_ok());
    }
}
