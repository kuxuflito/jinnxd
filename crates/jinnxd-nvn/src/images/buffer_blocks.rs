//! Buffer transfers of original ASTC blocks address the same surface and layers as its view.
use super::HostImages;
use ash::vk;
use jinnxd_gpu::HostDriverError;
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::driver::{BufferImageDirection, DriverRecorder, TransferBytes};

impl HostImages {
    pub(crate) fn astc_buffer_storage(&self, image: u32) -> (u32, Option<jinnxd_gpu::PoolAddress>) {
        let id = self.surface_of(image).surface;
        (id, self.raw_storage(id))
    }

    pub(crate) fn transfer_astc_buffer(
        &mut self,
        (id, address): (u32, Option<jinnxd_gpu::PoolAddress>),
        layers: vk::ImageSubresourceRange,
        [x, y, width, height]: [u32; 4],
        (buffer, [row, rows]): (TransferBytes, [u32; 2]),
        direction: BufferImageDirection,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let factory = self.factory.as_ref().expect("an active transfer");
        let surface = self.images[id as usize]
            .as_mut()
            .expect("a prepared surface");
        let image = &mut surface.host.as_mut().expect("a prepared image").image;
        let pitch = u64::from(row) * u64::from(rows) * 16;
        for layer in 0..layers.layer_count {
            let region = TexelRegion {
                level: layers.base_mip_level,
                layer: layers.base_array_layer + layer,
                offset: [x, y, 0],
                extent: [width, height, 1],
            };
            let skip = u64::from(layer) * pitch;
            let blocks = (buffer.skip(skip), row);
            factory.copy_astc_buffer(image, region, address, blocks, direction, recorder)?;
        }
        Ok(())
    }
}
