use super::*;

/// A native result destination retained until its recording completes.
pub(super) struct ReadbackOutput {
    buffer: Arc<NativeBuffer>,
    offset: u64,
    length: usize,
}
impl ReadbackOutput {
    pub(super) fn read_into(&self, output: &mut [u8]) -> Result<()> {
        if output.len() != self.length {
            return Err(Error::Message("buffer read output size mismatch".into()));
        }
        self.buffer
            .staging_buffer()
            .read_range_into(self.offset, output)
    }
}
/// Native destinations for one recording's readbacks, in order.
fn allocate(
    device: &Arc<Device>,
    staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    sizes: &[u64],
) -> Result<Vec<ReadbackOutput>> {
    let mut allocated = Vec::new();
    allocated
        .try_reserve_exact(sizes.len())
        .map_err(|_| Error::Message("render readback metadata allocation failed".into()))?;
    for &size in sizes {
        let usage = vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = if let Some(staging) = staging {
            staging.allocate_staging(size, usage)?
        } else {
            let inner = Buffer::new(device.clone(), size, usage)?;
            NativeBuffer::destination_owner(inner, usage)
        };
        allocated.push(ReadbackOutput {
            buffer,
            offset: 0,
            length: host_length(size)?,
        });
    }
    Ok(allocated)
}
fn host_length(size: u64) -> Result<usize> {
    usize::try_from(size)
        .map_err(|_| Error::Message("render readback exceeds host address space".into()))
}

impl RenderRecorder {
    pub(super) fn record_readbacks(
        &mut self,
        readbacks: &[Arc<ImageView>],
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let recorder = self;
        let device = recorder.device.clone();
        let command = recorder.native.commands.buffers[0];
        if !readbacks.is_empty() {
            // SAFETY: The recorder retains main's lease and image dependencies;
            // rendering ends before the native readback barrier and transfers.
            unsafe {
                recorder
                    .scope
                    .end(&device, command, recorder.render.access());
                recorder.scope.barriers.readback(&device, command);
            }
        }
        let mut sizes = Vec::new();
        sizes
            .try_reserve_exact(readbacks.len())
            .map_err(|_| Error::Message("render readback metadata allocation failed".into()))?;
        for view in readbacks {
            if !view
                .image
                .info
                .usage
                .contains(vk::ImageUsageFlags::TRANSFER_SRC)
            {
                return Err(Error::Message(
                    "image readback requires transfer source".into(),
                ));
            }
            sizes.push(transfer::copy_size(view)?);
        }
        let allocated = allocate(&device, staging, &sizes)?;
        recorder
            .outputs
            .try_reserve_exact(allocated.len())
            .map_err(|_| Error::Message("render readback metadata allocation failed".into()))?;
        for ((readback, output), size) in readbacks.iter().zip(allocated).zip(sizes) {
            let length = usize::try_from(size)
                .map_err(|_| Error::Message("render readback exceeds host address space".into()))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(length)
                .map_err(|_| Error::Message("render readback output allocation failed".into()))?;
            bytes.resize(length, 0);
            recorder.results.readbacks.push(bytes);
            // SAFETY: Source usage/ranges and output capacity are validated;
            // their owners stay live through main's copy and completion.
            unsafe {
                device.raw.cmd_copy_image_to_buffer(
                    command,
                    readback.image.handle,
                    vk::ImageLayout::GENERAL,
                    output.buffer.staging_buffer().handle,
                    &[transfer::copy_region(readback).buffer_offset(output.offset)],
                );
            }
            recorder.outputs.push(output);
        }
        Ok(())
    }
}
