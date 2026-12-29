//! The driver's images on the recorder thread. Each image's first use records its transition to
//! the general layout, and the loads of its bytes, into the open part's upload command
//! buffer, which is submitted before the part's main one and ends with a full barrier. ASTC
//! planes the device cannot sample convert in the renderer's compute programs, batched by stage:
//! those of first loads record at the part's end, those in command order before the next other
//! command. Block-linear storage that a buffer over guest memory holds
//! loads in a compute pass and a copy, in command order. The thread stages the loads,
//! conversions and image helper parameters in its own ring.
use super::{
    DriverRange, Recorder,
    cut::TextureWork,
    staging::{ChunkRing, StagingLease, TransferBytes},
};
use crate::{
    Error, Result,
    gal::UploadBytes,
    graphics::{
        self, AstcBatchBlocks, AstcPlacement, AstcSource, BufferMemoryClass, BufferRange,
        ConversionRecorder, ImageView, NativeBuffer, NativeImage, RenderCommand,
    },
};
use ash::vk;
use std::sync::Arc;

/// The bytes of one staging chunk; a larger request gets a buffer of its own.
const STAGING_CHUNK_BYTES: u64 = 1 << 22;
/// The free staging chunks kept for later parts, 64 MiB: more than the parts in flight stage in
/// play, so only a load allocates and frees chunks.
const RETAINED_STAGING_CHUNKS: usize = 16;
/// The buffer index of the device-local transfer scratch, after the topology conversions' slots.
const TRANSFER_SCRATCH: u32 = super::topology::RESERVED_BUFFERS;
/// The first buffer index after the transfer scratch.
pub(super) const RESERVED_BUFFERS: u32 = TRANSFER_SCRATCH + 1;

/// Which of the open part's command buffers transfers record into.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TransferTarget {
    /// The upload command buffer: image loads and conversions.
    Upload,
    /// The main command buffer, in command order: copies, clears and helper draws.
    Main,
}

/// Where a load of an image records.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadOrder {
    /// Before the open part's other commands, in its upload command buffer: a new image's
    /// first load.
    BeforePart,
    /// After the commands recorded so far: a load of bytes the storage took after earlier
    /// commands used the image.
    InCommandOrder,
}
impl LoadOrder {
    fn target(self) -> TransferTarget {
        match self {
            Self::BeforePart => TransferTarget::Upload,
            Self::InCommandOrder => TransferTarget::Main,
        }
    }
}

/// The chunks the recorder thread stages into.
pub(super) struct StagingRing {
    chunks: ChunkRing,
    /// The open part keeps the current chunk.
    kept: bool,
}
impl Default for StagingRing {
    fn default() -> Self {
        Self {
            chunks: ChunkRing::new(STAGING_CHUNK_BYTES, RETAINED_STAGING_CHUNKS),
            kept: false,
        }
    }
}
impl StagingRing {
    /// A new part keeps the current chunk at its first staging.
    pub(super) fn part_started(&mut self) {
        self.kept = false;
    }
}

impl super::DriverRecorder {
    /// `size` bytes of device-local scratch for the transfers sent next. The range stays
    /// valid, across other commands and epochs, until the next call of this function or the
    /// next image copy (`copy_mapped_image`), which share the scratch. Each transfer records
    /// after a full barrier, so the users of the scratch are ordered one after another. The
    /// scratch is the recorder's own: the caller releases nothing.
    pub fn transfer_scratch(&mut self, size: u64) -> DriverRange {
        self.send(move |recorder| recorder.grow_transfer_scratch(size));
        DriverRange {
            buffer: super::BufferIndex::new(TRANSFER_SCRATCH),
            offset: 0,
            size,
        }
    }
}

impl Recorder {
    /// Grows the device-local transfer scratch to at least `size` bytes. A smaller buffer it
    /// replaces is dropped once the parts that used it completed.
    fn grow_transfer_scratch(&mut self, size: u64) -> Result<()> {
        let held = self
            .buffers
            .find(TRANSFER_SCRATCH)
            .map_or(0, |buffer| buffer.size());
        if held < size {
            let buffer = self.domain.allocate_gal_buffer(
                size.next_power_of_two(),
                crate::gal::BufferAccess::ADDRESSED_DEVICE_MEMORY,
            )?;
            self.buffers.replace(TRANSFER_SCRATCH, buffer);
        }
        Ok(())
    }
    /// The device-local transfer scratch, grown to at least `size` bytes, used by the open part.
    pub(super) fn transfer_scratch(&mut self, size: u64) -> Result<&Arc<NativeBuffer>> {
        self.grow_transfer_scratch(size)?;
        Ok(self.buffers.used(TRANSFER_SCRATCH, self.epoch))
    }
    /// `bytes` in staging kept with the open part, returning its Vulkan buffer and offset.
    pub(super) fn stage_buffer_offset(&mut self, bytes: &[u8]) -> Result<(vk::Buffer, u64)> {
        let size = (bytes.len() as u64).max(1);
        let (buffer, offset) = self.staging_space(size)?;
        buffer.inner.write_at(offset, bytes)?;
        Ok((buffer.inner.handle, offset))
    }
    /// `bytes` in staging kept with the open part, at an offset aligned for any buffer
    /// binding.
    pub(super) fn stage(&mut self, bytes: &[u8]) -> Result<BufferRange> {
        let size = (bytes.len() as u64).max(1);
        let (buffer, offset) = self.staging_space(size)?;
        buffer.inner.write_at(offset, bytes)?;
        BufferRange::new(buffer, offset, bytes.len() as u64)
    }
    /// `words` in staging kept with the open part.
    pub(super) fn stage_words(&mut self, words: &[u32]) -> Result<BufferRange> {
        const RUN: usize = 64;
        let size = (words.len() as u64 * 4).max(4);
        let (buffer, offset) = self.staging_space(size)?;
        let mut bytes = [0u8; RUN * 4];
        for (index, run) in words.chunks(RUN).enumerate() {
            for (target, word) in bytes.chunks_exact_mut(4).zip(run) {
                target.copy_from_slice(&word.to_ne_bytes());
            }
            let start = offset + (index * RUN * 4) as u64;
            buffer.inner.write_at(start, &bytes[..run.len() * 4])?;
        }
        BufferRange::new(buffer, offset, words.len() as u64 * 4)
    }
    /// A buffer and offset with `size` free bytes, kept with the open part.
    pub(super) fn staging_space(&mut self, size: u64) -> Result<(Arc<NativeBuffer>, u64)> {
        self.command()?;
        let alignment = self.device.capabilities().min_resource_alignment.max(256);
        if size > STAGING_CHUNK_BYTES {
            let buffer = self
                .domain
                .allocate(size, BufferMemoryClass::HostMappedNoCache)?;
            let lease = StagingLease::own(buffer.clone());
            self.kept().staging.push(Arc::new(lease));
            return Ok((buffer, 0));
        }
        if !self.staging.chunks.fits(size, alignment) {
            self.next_staging_chunk()?;
        }
        let (lease, start) = self.staging.chunks.take(size, alignment);
        let buffer = lease.buffer().clone();
        if !std::mem::replace(&mut self.staging.kept, true) {
            let lease = lease.clone();
            self.kept().staging.push(lease);
        }
        Ok((buffer, start))
    }
    #[cold]
    fn next_staging_chunk(&mut self) -> Result<()> {
        let domain = &self.domain;
        self.staging.chunks.advance(|| {
            domain.allocate(STAGING_CHUNK_BYTES, BufferMemoryClass::HostMappedNoCache)
        })?;
        self.staging.kept = false;
        Ok(())
    }

    /// The open part's upload command buffer, begun at its first use.
    pub(super) fn upload_command(&mut self) -> Result<vk::CommandBuffer> {
        self.command()?;
        if let Some(upload) = self.open.as_ref().and_then(|open| open.upload) {
            return Ok(upload);
        }
        let upload = self.begin_primary()?;
        // SAFETY: The command buffer was just begun on this thread.
        unsafe { crate::graphics::memory_barrier(&self.device, upload) };
        self.open.as_mut().expect("a part is open").upload = Some(upload);
        Ok(upload)
    }
    /// The command buffer the next transfer of `self.transfers` records into, outside
    /// rendering, after a full barrier from every command before it. The next command in the
    /// main command buffer that may read what a transfer wrote waits for it.
    pub(super) fn transfer_command(&mut self) -> Result<vk::CommandBuffer> {
        self.transfer_command_before(Followers::Any)
    }
    /// As [`Self::transfer_command`], but the barrier before the transfer holds back only the
    /// stages of `followers`; it is a full barrier only for [`Followers::Any`].
    pub(super) fn transfer_command_before(
        &mut self,
        followers: Followers,
    ) -> Result<vk::CommandBuffer> {
        let command = match self.transfers {
            TransferTarget::Upload => self.upload_command()?,
            TransferTarget::Main => {
                self.end_rendering()?;
                // A part opened here starts with an empty run, so the mark follows it.
                let command = self.command()?;
                match followers {
                    Followers::Transfers => self.run.transfers_wrote_everything(),
                    Followers::Any => self.run.wrote_everything(),
                }
                command
            }
        };
        match followers {
            Followers::Transfers => self.barrier_between(
                command,
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::AccessFlags::MEMORY_WRITE,
                ),
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                ),
            ),
            Followers::Any => self.full_barrier(command),
        }
        Ok(command)
    }

    /// Moves every subresource of `image` from the undefined to the general layout, before the
    /// part's other commands.
    pub(super) fn initialize_image(&mut self, image: Arc<NativeImage>) -> Result<()> {
        let command = self.upload_command()?;
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.info.aspect(),
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            });
        // SAFETY: Outside rendering in the upload command buffer, which runs before every
        // other use of the new image; the part keeps the image.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
        self.kept().images.push(image);
        Ok(())
    }
    /// Loads `bytes`, host-layout texels, into `view` in `order`: the whole view, or the region
    /// of `offset`, `extent` and row length in texels.
    pub(super) fn load_image(
        &mut self,
        view: Arc<ImageView>,
        bytes: UploadBytes,
        region: Option<([u32; 3], [u32; 3], u32)>,
        order: LoadOrder,
    ) -> Result<()> {
        self.texture_work_point()?;
        let (offset, extent, row_length) = region.unwrap_or(([0; 3], view.extent(), 0));
        let loaded = bytes.len() as u64;
        self.with_transfers(order.target(), |recorder| {
            recorder.record_transfer(RenderCommand::UploadImageRegion {
                view,
                bytes,
                offset,
                extent,
                row_length,
            })
        })?;
        self.cuts.texture_work(TextureWork::new(0, loaded));
        Ok(())
    }
    /// Converts the ASTC blocks of `source` into `view` in `order`: the plane joins the batch
    /// of `order` (`Self::astc`). While the programs compile it converts on the CPU.
    pub(super) fn convert_astc(
        &mut self,
        view: Arc<ImageView>,
        source: AstcSource,
        order: LoadOrder,
    ) -> Result<()> {
        let blocks = source.plane_blocks()?;
        let batched = if graphics::astc_blocks_are_zero(blocks) {
            AstcBatchBlocks::Zero
        } else {
            AstcBatchBlocks::Host(source.clone())
        };
        let programs = self.astc_programs.clone();
        let Some(pair) = programs.ready() else {
            return self.convert_astc_on_cpu(view, &source, order);
        };
        self.convert_blocks(view, source.plane, batched, pair, order)
    }
    fn convert_blocks(
        &mut self,
        view: Arc<ImageView>,
        plane: graphics::AstcPlane,
        batched: AstcBatchBlocks,
        pair: &graphics::AstcProgramPair,
        order: LoadOrder,
    ) -> Result<()> {
        self.texture_work_point()?;
        self.command()?;
        // Zero blocks take fills only, which cost as copies of their output do.
        let (texels, bytes) = match batched {
            AstcBatchBlocks::Zero => (0, plane.output_bytes()),
            _ => (plane.texels(), 0),
        };
        if order != self.astc_order {
            self.record_conversions()?;
            self.astc_order = order;
        }
        let written = (&plane, &*view);
        let mut placement = self
            .astc
            .place(&self.device, &self.domain, written, &batched)?;
        if matches!(placement, AstcPlacement::Full) {
            self.record_conversions()?;
            placement = self
                .astc
                .place(&self.device, &self.domain, written, &batched)?;
        }
        match placement {
            AstcPlacement::Placed(offsets) => {
                self.astc
                    .push(&self.device, pair, (plane, batched), offsets, None, view)?
            }
            AstcPlacement::Full => return Err(Error::Unsupported("ASTC conversion plane size")),
            AstcPlacement::Unbacked(error) => return Err(error),
        }
        self.cuts.texture_work(TextureWork::new(texels, bytes));
        Ok(())
    }
    /// Loads `slice` of the block-linear storage in `source` into `view` at `destination_offset`
    /// in `order`: the pass into the scratch and the copy into the image each follow a full
    /// barrier, so the pass reads `source` after every earlier command and the scratch after the
    /// previous load's copy.
    pub(super) fn load_block_linear(
        &mut self,
        view: Arc<ImageView>,
        source: TransferBytes,
        slice: &graphics::BlockLinearSlice,
        destination_offset: [u32; 3],
        order: LoadOrder,
    ) -> Result<()> {
        self.texture_work_point()?;
        let program = self
            .block_linear
            .ready()
            .ok_or(Error::Unsupported("a block-linear load before its program"))?
            .clone();
        let range = self.source_range(&source);
        let domain = self.domain.clone();
        let mut scratch = std::mem::take(&mut self.block_linear_scratch);
        let commands = graphics::block_linear_load_commands(
            (&program, &mut scratch, &domain),
            range,
            slice,
            |words| self.stage_words(words),
            (view, destination_offset),
        );
        self.block_linear_scratch = scratch;
        self.with_transfers(order.target(), |recorder| {
            commands?
                .into_iter()
                .try_for_each(|command| recorder.record_transfer(command))
        })?;
        self.keep_source(source);
        let read = u64::from(slice.rows) * u64::from(slice.row_bytes);
        self.cuts.texture_work(TextureWork::new(0, read));
        Ok(())
    }
    /// Converts the ASTC blocks of `source` on the CPU and loads them into `view`, after the
    /// planes that wait in the batch, which may write the same texels. A plane that
    /// fails to decode leaves only this texture without its texels, as in the renderer: the
    /// failure is the guest's data or the decode's allocation, and a recorder error would end
    /// the session.
    #[cold]
    fn convert_astc_on_cpu(
        &mut self,
        view: Arc<ImageView>,
        source: &AstcSource,
        order: LoadOrder,
    ) -> Result<()> {
        self.texture_work_point()?;
        self.record_conversions()?;
        let converted = match source.plane.convert_on_cpu(source.plane_blocks()?) {
            Ok(converted) => UploadBytes::from(converted),
            Err(error) => {
                log::warn!(target: "Gpu", "ASTC texture not converted: {error}");
                return Ok(());
            }
        };
        let loaded = converted.len() as u64;
        self.with_transfers(order.target(), |recorder| {
            graphics::record_converted_astc(recorder, &source.plane, converted, None, view)
        })?;
        self.cuts.texture_work(TextureWork::new(0, loaded));
        Ok(())
    }
    /// Records the open part's ASTC batch in its order.
    pub(super) fn record_conversions(&mut self) -> Result<()> {
        if self.astc.is_empty() {
            return Ok(());
        }
        let mut batch = std::mem::take(&mut self.astc);
        let domain = self.domain.clone();
        let recorded = self.with_transfers(self.astc_order.target(), |recorder| {
            batch.record(recorder, &domain)
        });
        self.astc = batch;
        recorded
    }
    /// Runs `record` with transfers going to `target`.
    pub(super) fn with_transfers<T>(
        &mut self,
        target: TransferTarget,
        record: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let previous = std::mem::replace(&mut self.transfers, target);
        let result = record(self);
        self.transfers = previous;
        result
    }
}

/// The commands recorded after a transfer command's barrier.
#[derive(Clone, Copy)]
pub(super) enum Followers {
    /// Transfers only.
    Transfers,
    /// Transfers, dispatches and helper passes.
    Any,
}

/// The batch records its stages into the transfer target, one barrier before each stage.
impl ConversionRecorder for Recorder {
    fn stage(&mut self, bytes: &[u8]) -> Result<BufferRange> {
        Recorder::stage(self, bytes)
    }
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        self.stage_words(words)
    }
    fn record_group(&mut self, commands: &[RenderCommand]) -> Result<()> {
        let command = self.transfer_command()?;
        for render in commands {
            self.record_native(command, render)?;
        }
        Ok(())
    }
    fn end_passes(&mut self) {}
}

impl super::DriverRecorder {
    /// Packs native samples into the guest sample grid, or loads the native image from the grid.
    pub fn copy_sample_grid(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        samples: vk::SampleCountFlags,
        direction: graphics::SampleCopy,
    ) {
        self.send(move |recorder| {
            let helpers = recorder.helpers.clone();
            recorder.with_transfers(TransferTarget::Main, |recorder| {
                helpers.copy_sample_grid(recorder, source, destination, samples, direction)
            })
        });
    }
}

impl super::DriverRecorder {
    /// Converts ASTC blocks held in the texels of a native image into the selected destination region.
    pub fn convert_image_blocks(
        &mut self,
        source: &Arc<ImageView>,
        offset: [u32; 3],
        destination: &Arc<ImageView>,
        plane: graphics::AstcPlane,
    ) {
        let blocks = AstcBatchBlocks::Texture {
            source: source.clone(),
            offset,
        };
        let destination = destination.clone();
        self.send_ordered_conversion(move |recorder| {
            recorder.convert_device_blocks(destination, plane, blocks)
        });
    }

    /// Converts a rectangle of ASTC blocks from a buffer with the given byte pitch. A caller that
    /// releases the buffer's index after each call has each conversion record alone.
    pub fn convert_buffer_blocks(
        &mut self,
        source: DriverRange,
        row_bytes: u64,
        destination: &Arc<ImageView>,
        plane: graphics::AstcPlane,
    ) {
        let destination = destination.clone();
        self.send_ordered_conversion(move |recorder| {
            let blocks = AstcBatchBlocks::Buffer {
                source: recorder.native_range(&source),
                row_bytes,
            };
            recorder.convert_device_blocks(destination, plane, blocks)
        });
    }
}

impl Recorder {
    fn convert_device_blocks(
        &mut self,
        destination: Arc<ImageView>,
        plane: graphics::AstcPlane,
        blocks: AstcBatchBlocks,
    ) -> Result<()> {
        let programs = self.astc_programs.clone();
        let pair = programs
            .wait_ready()
            .ok_or(Error::Unsupported("GPU ASTC block conversion programs"))?;
        self.convert_blocks(destination, plane, blocks, pair, LoadOrder::InCommandOrder)
    }
}
