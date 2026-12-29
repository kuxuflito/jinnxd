//! Transfers of the original blocks of converted ASTC surfaces.
use super::{Backing, HostImages, Reach, WrittenRegion};
use crate::{
    image_table::Subresource,
    texture::{Texture, View},
};
use jinnxd_gpu::{GuestImage, HostDriverError, PoolAddress};
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::driver::DriverRecorder;
use std::ops::Range;

fn prepared_image(images: &mut [Option<super::HostImage>], id: u32) -> &mut GuestImage {
    &mut images[id as usize]
        .as_mut()
        .expect("registered surface")
        .host
        .as_mut()
        .expect("prepared surface")
        .image
}

impl HostImages {
    fn raw_surface(
        &mut self,
        texture: &Texture,
        reach: Reach,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(Subresource, Option<PoolAddress>), HostDriverError> {
        let (at, _) = self.prepared(texture, reach, entry, pools, recorder)?;
        Ok((at, self.raw_storage(at.surface)))
    }

    /// The original blocks in a prepared ordinary surface's storage. Tiles retained by a
    /// raw writer supersede their corresponding storage bytes.
    pub(super) fn raw_storage(&self, surface: u32) -> Option<PoolAddress> {
        let owner = self.image(surface);
        match owner.backing {
            Backing::Storage(storage)
                if owner
                    .host
                    .as_ref()
                    .is_some_and(|h| !h.ahead_of_storage || h.image.has_raw_blocks()) =>
            {
                Some(storage.pool_address())
            }
            _ => None,
        }
    }

    fn original_storage(
        &self,
        at: Subresource,
    ) -> Option<(jinnxd_texture::TextureLayout, PoolAddress)> {
        let surface = self.images.get(at.surface as usize)?.as_ref()?;
        let Backing::Storage(storage) = surface.backing else {
            return None;
        };
        if surface.host.is_some() || storage.pool != surface.pool {
            return None;
        }
        Some((
            crate::texture::layout(&surface.description)?,
            storage.pool_address(),
        ))
    }

    /// Make the original blocks of a cold source current only when another image or queued
    /// buffer write reaches the GOBs of the selected mip, layer and rectangle.
    fn order_original_blocks(
        &mut self,
        range: Range<u64>,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut overlapping = std::mem::take(&mut self.overlapping);
        self.in_use
            .overlapping(range.start, range.end, &mut overlapping);
        overlapping.retain(|&id| self.needs_store(id));
        if !overlapping.is_empty() {
            self.store_rendered_surfaces(&mut overlapping, pools, recorder)?;
        } else {
            pools.load_ready(&range, recorder)?;
        }
        overlapping.clear();
        self.overlapping = overlapping;
        Ok(())
    }

    pub(crate) fn copy_compressed_layers(
        &mut self,
        source: (&Texture, &View, [u32; 2]),
        destination: (&Texture, &View, [u32; 2]),
        extent: [u32; 2],
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<(Range<u64>, WrittenRegion)>, HostDriverError> {
        if recorder.device().capabilities().astc {
            return Ok(None);
        }
        let src = self.surface_of(source.0.image);
        let original = self.original_storage(src);
        let src_storage = if original.is_some() {
            None
        } else {
            self.raw_surface(source.0, Reach::Blocks, entry, pools, recorder)?
                .1
        };
        let (dst, dst_storage) =
            self.raw_surface(destination.0, Reach::Write, entry, pools, recorder)?;
        let span = self.surface_storage(destination.0.image, entry)?;
        let region = |at: Subresource, v: &View, offset: [u32; 2], layer: u32| TexelRegion {
            level: at.level + u32::from(v.base_level),
            layer: at.layer + u32::from(v.first_layer) + layer,
            offset: [offset[0], offset[1], 0],
            extent: [extent[0], extent[1], 1],
        };
        let written = WrittenRegion::copied(ash::vk::ImageSubresourceRange {
            aspect_mask: ash::vk::ImageAspectFlags::COLOR,
            base_mip_level: dst.level + u32::from(destination.1.base_level),
            level_count: 1,
            base_array_layer: dst.layer + u32::from(destination.1.first_layer),
            layer_count: u32::from(destination.1.layer_count),
        });
        self.load_before_write(destination.0.image, &written, entry, pools, recorder)?;
        self.load_cpu_writes(&self.cpu_writes(destination.0.image), recorder)?;
        for layer in 0..u32::from(destination.1.layer_count) {
            let read_region = region(src, source.1, source.2, layer);
            let written_region = region(dst, destination.1, destination.2, layer);
            if let Some((layout, address)) = &original {
                let gobs = layout.enclosing_gobs(read_region)?;
                self.order_original_blocks(
                    address.address + gobs.start as u64..address.address + gobs.end as u64,
                    pools,
                    recorder,
                )?;
                self.factory
                    .as_ref()
                    .expect("an active executor")
                    .copy_original_astc_blocks(
                        (layout, *address, read_region),
                        (
                            prepared_image(&mut self.images, dst.surface),
                            dst_storage,
                            written_region,
                        ),
                        recorder,
                    )?;
            } else {
                let factory = self.factory.as_ref().expect("an active executor");
                let blocks = factory.read_astc_blocks(
                    prepared_image(&mut self.images, src.surface),
                    read_region,
                    src_storage,
                    recorder,
                )?;
                factory.write_astc_blocks(
                    prepared_image(&mut self.images, dst.surface),
                    blocks,
                    written_region,
                    dst_storage,
                    recorder,
                )?;
            }
        }
        self.count_paged(dst.surface);
        Ok(Some((span, written)))
    }
}
