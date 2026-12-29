//! Conversions recorded together by stage. The render thread adds each
//! plane a conversion command brings to the open batch, and records the
//! batch before any other command, at the end of a poll and before a plane
//! converts on the CPU (`Renderer::record_queued`). Recorded, a batch is: the
//! fills of zero planes and the copies of blocks out of textures, every
//! decode pass, every encode pass, then every copy into a destination. Each
//! plane has its own range of the scratch, so the passes and copies of one
//! stage touch disjoint bytes and the recorder orders each stage after the
//! one before it once, not each plane after the plane before it
//! (`hazards::barrier_group_len`). A batch records through
//! [`ConversionRecorder`]: the renderer's recording, or a command buffer of
//! the host driver's open part, the upload one for first loads and the main
//! one for conversions in command order.
use super::{
    AstcPlane, AstcProgramPair, AstcScratch, AstcSource, AstcTarget, BufferRange, ImageView,
    MAX_SCRATCH_BYTES, MemoryAllocationDomain, PlaneSizes, RenderCommand, ResultState, decode,
    encode, repeat, scratch_alignment, zero_bc7_blocks,
};
use crate::{
    Device, Error, Result,
    graphics::{RenderRecorder, hazards::MAX_GROUP_COMMANDS, views_overlap},
};
use std::sync::Arc;

/// Where a batch records: staging for its blocks and parameters, and its
/// stages, each as one group of commands that need no order among
/// themselves.
pub(crate) trait ConversionRecorder {
    /// `bytes` in staging kept until the recorded commands complete.
    fn stage(&mut self, bytes: &[u8]) -> Result<BufferRange>;
    /// `words` in staging kept until the recorded commands complete.
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange>;
    /// Records `commands` after everything recorded before them, in any
    /// order among themselves.
    fn record_group(&mut self, commands: &[RenderCommand]) -> Result<()>;
    /// Ends the passes before the copies into the destinations.
    fn end_passes(&mut self);
}

/// The renderer's recording, staging in its allocation domain.
impl ConversionRecorder for (&mut RenderRecorder, &Arc<MemoryAllocationDomain>) {
    fn stage(&mut self, bytes: &[u8]) -> Result<BufferRange> {
        self.0.stage(self.1, bytes)
    }
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        self.0.parameters(self.1, words)
    }
    fn record_group(&mut self, commands: &[RenderCommand]) -> Result<()> {
        self.0.record_command_run(commands, self.1)
    }
    fn end_passes(&mut self) {
        self.0.finish_helper();
    }
}

/// The ASTC blocks of a plane in a batch.
pub(crate) enum BatchBlocks {
    /// Host blocks, staged when the batch records.
    Host(AstcSource),
    /// Blocks a GPU command wrote into `source`, one block per texel from
    /// `offset`, copied into the block scratch when the batch records.
    Texture {
        source: Arc<ImageView>,
        offset: [u32; 3],
    },
    /// Storage bytes in a buffer whose rows may be wider than the conversion region.
    Buffer { source: BufferRange, row_bytes: u64 },
    /// Blocks that are all zero (`blocks_are_zero`), whose output needs no
    /// passes: zero texels, or for a BC7 target [`zero_bc7_blocks`]
    /// repeated.
    Zero,
}

/// Where a plane's ranges start in the two scratches of its batch, and
/// where the batch's use of each ends once the plane joins.
#[derive(Clone, Copy)]
pub(crate) struct ScratchOffsets {
    scratch: u64,
    blocks: u64,
    scratch_end: u64,
    blocks_end: u64,
}

/// Whether a plane joins the open batch.
pub(crate) enum Placement {
    /// It joins at these offsets.
    Placed(ScratchOffsets),
    /// The batch has no room for it, or holds a plane whose destination the
    /// plane's blocks are read from or the plane writes too: the batch
    /// records first.
    Full,
    /// The scratch could not grow to hold it.
    Unbacked(Error),
}

struct BatchPlane {
    plane: AstcPlane,
    sizes: PlaneSizes,
    blocks: BatchBlocks,
    offsets: ScratchOffsets,
    output: Option<(BufferRange, ResultState)>,
    destination: Arc<ImageView>,
}

/// The planes of the conversions received since the last other command,
/// not yet recorded. Until the batch records, they are as commands the
/// render thread has not taken from the stream: every observer of a
/// conversion's texels or stored result reaches them through a later
/// command, which records the batch first.
#[derive(Default)]
pub(crate) struct AstcBatch {
    planes: Vec<BatchPlane>,
    /// The commands of each stage while the batch records, empty between
    /// recordings; they keep their capacity for the next batch.
    stages: Stages,
    programs: Option<AstcProgramPair>,
    /// The scratch of the passes' texels and BC7 blocks.
    scratch: AstcScratch,
    /// The scratch of the ASTC blocks copied out of textures.
    blocks: AstcScratch,
    /// Bytes of each scratch the batch's planes use.
    scratch_end: u64,
    blocks_end: u64,
}

#[derive(Default)]
struct Stages {
    fills: Vec<RenderCommand>,
    decodes: Vec<RenderCommand>,
    encodes: Vec<RenderCommand>,
    copies: Vec<RenderCommand>,
}

impl AstcBatch {
    /// Where `plane`, converting `blocks`, joins the batch; [`Self::push`]
    /// adds it there. The scratches grow to hold it. The batch holds
    /// at most as many planes as the recorder takes as one group, so that
    /// each stage records as one, and at most [`MAX_SCRATCH_BYTES`] of each
    /// scratch. A plane whose blocks are read from a texture that a plane of
    /// the batch writes waits for the batch to record: the batch reads all
    /// blocks before it writes any destination. So does a plane into
    /// `destination` that writes texels of a plane of the batch: the copies
    /// of a batch have no order among themselves.
    pub(crate) fn place(
        &mut self,
        device: &Device,
        domain: &MemoryAllocationDomain,
        (plane, destination): (&AstcPlane, &ImageView),
        blocks: &BatchBlocks,
    ) -> Result<Placement> {
        let alignment = scratch_alignment(device);
        let scratch = self.scratch_end.next_multiple_of(alignment);
        let scratch_end = scratch + plane.scratch_bytes(device)?;
        if let BatchBlocks::Texture { source, .. } = blocks
            && self
                .planes
                .iter()
                .any(|planed| planed.destination.image.shares_memory(&source.image))
        {
            return Ok(Placement::Full);
        }
        if self.planes.iter().any(|planed| {
            planed.plane.shares_texels(plane) && views_overlap(&planed.destination, destination)
        }) {
            return Ok(Placement::Full);
        }
        let (offset, blocks_end) = match blocks {
            BatchBlocks::Texture { .. } | BatchBlocks::Buffer { .. } => {
                let offset = self.blocks_end.next_multiple_of(alignment);
                (offset, offset + plane.block_bytes())
            }
            BatchBlocks::Host(_) | BatchBlocks::Zero => (self.blocks_end, self.blocks_end),
        };
        if self.planes.len() == MAX_GROUP_COMMANDS
            || scratch_end > MAX_SCRATCH_BYTES
            || blocks_end > MAX_SCRATCH_BYTES
        {
            return Ok(Placement::Full);
        }
        let grown = self.scratch.require(domain, scratch_end).and_then(|_| {
            if blocks_end > self.blocks_end {
                self.blocks.require(domain, blocks_end)?;
            }
            Ok(())
        });
        if let Err(error) = grown {
            return Ok(Placement::Unbacked(error));
        }
        Ok(Placement::Placed(ScratchOffsets {
            scratch,
            blocks: offset,
            scratch_end,
            blocks_end,
        }))
    }

    /// Adds the conversion of `blocks`, of `plane`, into `destination` at
    /// `offsets` from [`Self::place`]. The last pass writes `output` when
    /// given, of the plane's output bytes, and the copy reads it from there;
    /// its state records the level written once the batch records.
    pub(crate) fn push(
        &mut self,
        device: &Device,
        programs: &AstcProgramPair,
        (plane, blocks): (AstcPlane, BatchBlocks),
        offsets: ScratchOffsets,
        output: Option<(BufferRange, ResultState)>,
        destination: Arc<ImageView>,
    ) -> Result<()> {
        if output
            .as_ref()
            .is_some_and(|(output, _)| output.size != plane.output_bytes())
        {
            return Err(Error::Unsupported("ASTC conversion output size"));
        }
        let sizes = plane
            .sizes(device)
            .ok_or(Error::Unsupported("ASTC conversion plane size"))?;
        self.planes
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("ASTC conversion batch metadata"))?;
        self.programs.get_or_insert_with(|| programs.clone());
        self.scratch_end = offsets.scratch_end;
        self.blocks_end = offsets.blocks_end;
        self.planes.push(BatchPlane {
            plane,
            sizes,
            blocks,
            offsets,
            output,
            destination,
        });
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// Drops the planes and the commands built from them, keeping the
    /// vectors' capacity: after the batch records, and after a failure,
    /// when nothing of them records.
    pub(crate) fn clear(&mut self) {
        self.planes.clear();
        let Stages {
            fills,
            decodes,
            encodes,
            copies,
        } = &mut self.stages;
        for stage in [fills, decodes, encodes, copies] {
            stage.clear();
        }
        self.scratch_end = 0;
        self.blocks_end = 0;
    }

    /// Drops both scratches, which grow again with the next conversions. The programs stay. The
    /// batch is empty.
    pub(crate) fn release_scratch(&mut self) {
        debug_assert!(self.is_empty(), "planes hold ranges of the scratches");
        self.scratch = AstcScratch::default();
        self.blocks = AstcScratch::default();
    }

    /// Records the batch's planes by stage on `recorder`, with the
    /// scratches in `domain`, and leaves the batch empty. The scratches
    /// already hold every range: [`Self::place`] grew them.
    pub(crate) fn record(
        &mut self,
        recorder: &mut dyn ConversionRecorder,
        domain: &MemoryAllocationDomain,
    ) -> Result<()> {
        let recorded = self.record_stages(recorder, domain);
        self.clear();
        recorded
    }

    fn record_stages(
        &mut self,
        recorder: &mut dyn ConversionRecorder,
        domain: &MemoryAllocationDomain,
    ) -> Result<()> {
        let programs = self
            .programs
            .as_ref()
            .ok_or(Error::Unsupported("ASTC conversion programs"))?;
        let scratch = self.scratch.require(domain, self.scratch_end)?;
        let block_scratch = (self.blocks_end > 0)
            .then(|| self.blocks.require(domain, self.blocks_end))
            .transpose()?;
        let Stages {
            fills,
            decodes,
            encodes,
            copies,
        } = &mut self.stages;
        for planed in &self.planes {
            let BatchPlane {
                plane,
                sizes,
                blocks,
                offsets,
                output,
                destination,
            } = planed;
            let output = output.as_ref().map(|(range, _)| range.clone());
            let base = offsets.scratch;
            let texels = match (plane.target, &output) {
                (AstcTarget::Rgba8, Some(output)) => output.clone(),
                _ => BufferRange::new(scratch.clone(), base, sizes.texels)?,
            };
            let source = match plane.target {
                AstcTarget::Rgba8 => texels.clone(),
                AstcTarget::Bc7 => match output {
                    Some(output) => output,
                    None => BufferRange::new(scratch.clone(), base + sizes.bc7_offset, sizes.bc7)?,
                },
            };
            let blocks = match blocks {
                BatchBlocks::Host(host) => Some(recorder.stage(host.plane_blocks()?)?),
                BatchBlocks::Texture { source, offset } => {
                    let range = BufferRange::new(
                        block_scratch
                            .clone()
                            .ok_or(Error::Unsupported("ASTC block scratch"))?,
                        offsets.blocks,
                        plane.block_bytes(),
                    )?;
                    let [columns, rows] = plane.blocks();
                    fills.push(RenderCommand::CopyImageToBuffer {
                        source: source.clone(),
                        destination: range.clone(),
                        source_offset: *offset,
                        extent: [columns, rows, 1],
                        row_length: 0,
                        image_height: 0,
                    });
                    Some(range)
                }
                BatchBlocks::Buffer { source, row_bytes } => {
                    let range = BufferRange::new(
                        block_scratch
                            .clone()
                            .ok_or(Error::Unsupported("ASTC block scratch"))?,
                        offsets.blocks,
                        plane.block_bytes(),
                    )?;
                    let rows = u64::from(plane.blocks()[1])
                        * u64::from(plane.extent[2])
                        * u64::from(plane.layers);
                    let row_size = range.size / rows;
                    let covered = (rows - 1)
                        .checked_mul(*row_bytes)
                        .and_then(|offset| offset.checked_add(row_size));
                    if *row_bytes < row_size || covered.is_none_or(|size| size > source.size) {
                        return Err(Error::Unsupported("ASTC source buffer rows"));
                    }
                    let (copies, copy_bytes) = if *row_bytes == row_size {
                        (1, range.size)
                    } else {
                        (rows, row_size)
                    };
                    for row in 0..copies {
                        fills.push(RenderCommand::CopyBuffer {
                            source: BufferRange::new(
                                source.buffer.clone(),
                                source.offset + row * row_bytes,
                                copy_bytes,
                            )?,
                            destination: BufferRange::new(
                                range.buffer.clone(),
                                range.offset + row * row_size,
                                copy_bytes,
                            )?,
                        });
                    }
                    Some(range)
                }
                BatchBlocks::Zero => {
                    match plane.target {
                        AstcTarget::Rgba8 => fills.push(RenderCommand::ClearBuffer {
                            range: texels.clone(),
                            value: 0,
                        }),
                        AstcTarget::Bc7 => {
                            // Only as many blocks as the output holds are
                            // staged.
                            let words = source.size as usize / size_of::<u32>();
                            let zero = zero_bc7_blocks();
                            let staged = recorder.parameters(&zero[..words.min(zero.len())])?;
                            repeat(fills, &staged, &source)?;
                        }
                    }
                    None
                }
            };
            if let Some(blocks) = blocks {
                let parameters = recorder.parameters(&plane.decode_parameters())?;
                decodes.push(decode(
                    &programs.decode,
                    plane,
                    parameters,
                    blocks,
                    texels.clone(),
                )?);
                if plane.target == AstcTarget::Bc7 {
                    let parameters = recorder.parameters(&plane.encode_parameters())?;
                    encodes.push(encode(
                        &programs.encode,
                        plane,
                        parameters,
                        texels,
                        source.clone(),
                    )?);
                }
            }
            copies.push(RenderCommand::CopyBufferToImage {
                source,
                destination: destination.clone(),
                destination_offset: plane.offset,
                extent: plane.extent,
                row_length: 0,
                image_height: 0,
            });
        }
        for stage in [&*fills, &*decodes, &*encodes] {
            if !stage.is_empty() {
                recorder.record_group(stage)?;
            }
        }
        recorder.end_passes();
        recorder.record_group(copies)?;
        for (_, state) in self
            .planes
            .iter()
            .filter_map(|planed| planed.output.as_ref())
        {
            state.level_written();
        }
        Ok(())
    }
}
