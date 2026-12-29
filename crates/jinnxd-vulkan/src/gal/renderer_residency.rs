//! Residency changes of sparse-resident textures.
use super::*;
use crate::gal::{command::ResidencyChange, ids::TextureId};

impl ThreadedRenderer {
    /// Makes the tiles of `texture`, created with
    /// [`ImageResidency::Sparse`](graphics::ImageResidency::Sparse), that
    /// `regions` cover resident, in order with the texture commands around
    /// it, so that uploads sent after it write them. A tile that was not
    /// resident binds memory that reads zero, for commands sent after it and
    /// for those still in flight alike. Each region keeps its tiles
    /// resident until a
    /// [`release_texture_regions`](Self::release_texture_regions) of the
    /// same region; the levels of the mip tail are always resident. Nothing
    /// changes for a texture whose creation failed.
    pub fn make_texture_resident(
        &self,
        texture: &Texture,
        regions: &[graphics::ImageRegion],
    ) -> crate::Result<()> {
        self.send_residency(texture, ResidencyChange::Resident, regions)
    }
    /// Releases `regions` of `texture` that
    /// [`make_texture_resident`](Self::make_texture_resident) made resident.
    /// A tile that no resident region covers any more reads zero for the
    /// commands sent after the release, and unbinds once the work sent
    /// before the release completes, its memory returning to the pool.
    pub fn release_texture_regions(
        &self,
        texture: &Texture,
        regions: &[graphics::ImageRegion],
    ) -> crate::Result<()> {
        self.send_residency(texture, ResidencyChange::Released, regions)
    }
    fn send_residency(
        &self,
        texture: &Texture,
        change: ResidencyChange,
        regions: &[graphics::ImageRegion],
    ) -> crate::Result<()> {
        let texture = texture.id();
        self.shared
            .send_copy(regions, |regions| Command::TextureResidency {
                texture,
                change,
                regions,
            })
    }
}

impl Renderer {
    pub(super) fn change_residency(
        &mut self,
        texture: TextureId,
        change: ResidencyChange,
        regions: &[graphics::ImageRegion],
    ) -> crate::Result<()> {
        let image = match self.slabs.textures.find(texture) {
            // The creation's result reports the failure; the texture has no
            // tiles to change.
            Err(_) => return Ok(()),
            Ok(image) => image
                .ok_or(crate::Error::Unsupported("residency of a deleted texture"))?
                .clone(),
        };
        // A bind is retained, and a release zeroes its tiles and waits, in
        // the next main submission, so one must follow: the open recording
        // is it.
        let recorder =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)?;
        match change {
            ResidencyChange::Resident => {
                self.sparse
                    .make_resident(&self.queue, recorder, &image, regions)
            }
            ResidencyChange::Released => {
                self.sparse
                    .release(recorder, &self.allocations.buffers, &image, regions)
            }
        }
    }
}
