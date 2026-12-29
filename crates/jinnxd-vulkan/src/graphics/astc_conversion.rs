//! ASTC conversion in compute passes, for devices without ASTC sampling:
//! a decode pass writes RGBA8 texels and, for BC7 targets, an encode pass
//! writes BC7 blocks; a buffer-to-image copy then fills the texture. The
//! programs reproduce jinnxd-texture's CPU decoder and BC7 encoder byte for
//! byte (`shaders/texture-conversion/README.md`). The planes of consecutive
//! conversions record together by stage ([`AstcBatch`]), so that the GPU
//! waits once per stage rather than once per plane. A plane whose blocks are
//! all zero skips both passes, since its output is known: zero texels, or the
//! encoder's block of zero texels repeated. When the scratch cannot grow,
//! planes convert on the CPU with that decoder and encoder instead.
use super::{
    BufferMemoryClass, BufferRange, DescriptorBinding, DescriptorElement, Dispatch,
    DispatchCommand, HelperCommands, ImageView, MemoryAllocationDomain, NativeBuffer,
    RenderCommand, ShaderProgram,
};
use crate::{
    Device, Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, CompileTicket, ComputeCompiler, ComputeLayout,
        HostComputeSource, Priority, ShaderStatus,
    },
};
pub(crate) use batch::{AstcBatch, BatchBlocks, ConversionRecorder, Placement};
use jinnxd_texture::{AstcFormat, TextureExtent, encode_bc7};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

/// The most scratch one plane may use for its RGBA8 texels and BC7 blocks:
/// the smallest `maxStorageBufferRange` Vulkan allows, so that every binding
/// into the scratch is within the device's range. A batch also holds at
/// most this much, which bounds the scratch buffer.
const MAX_SCRATCH_BYTES: u64 = 1 << 27;
/// The scratch a first conversion allocates; it grows in powers of two.
const MIN_SCRATCH_BYTES: u64 = 1 << 20;
/// Invocations per work group along x and y in both programs.
const GROUP_SIZE: u32 = 8;
const ASTC_BLOCK_BYTES: u64 = 16;
const BC7_BLOCK_BYTES: u64 = 16;
const BC7_FOOTPRINT: u32 = 4;
const TEXEL_BYTES: u64 = 4;
/// Bytes of [`zero_bc7_blocks`]: whole blocks, few enough to stage for
/// every zero plane.
const ZERO_BC7_BLOCKS_BYTES: usize = 64 * 1024;
/// Bytes per step of the zero-block scan: each step is a loop the compiler
/// vectorizes, and the scan stops after the first step with a non-zero byte.
const ZERO_SCAN_BYTES: usize = 4096;

/// What ASTC blocks convert to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstcTarget {
    Rgba8,
    Bc7,
}

/// The texels of one upload whose ASTC blocks convert on the GPU: one mip
/// level with all its layers, or one layer or depth slice of it. A plane
/// exists only within the device's limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AstcPlane {
    footprint: [u32; 2],
    target: AstcTarget,
    extent: [u32; 3],
    layers: u32,
    offset: [u32; 3],
}

/// ASTC blocks that convert into a texture: `blocks[range]`, of `plane`.
#[derive(Clone)]
pub struct AstcSource {
    pub blocks: crate::gal::UploadBytes,
    pub range: std::ops::Range<usize>,
    pub plane: AstcPlane,
}

impl AstcSource {
    /// The plane's blocks; an error when the range does not hold exactly
    /// the plane's blocks.
    pub(crate) fn plane_blocks(&self) -> Result<&[u8]> {
        self.blocks
            .get(self.range.clone())
            .filter(|blocks| blocks.len() as u64 == self.plane.block_bytes())
            .ok_or(Error::Unsupported("ASTC conversion input size"))
    }
}

/// Whether every byte of `blocks` is zero. A zero ASTC block has a reserved
/// block mode, so the decoder rejects it and writes zero texels.
pub(crate) fn blocks_are_zero(blocks: &[u8]) -> bool {
    blocks
        .chunks(ZERO_SCAN_BYTES)
        .all(|chunk| chunk.iter().fold(0, |any, &byte| any | byte) == 0)
}

/// The CPU encoder's BC7 block for a tile of zero texels, repeated over
/// [`ZERO_BC7_BLOCKS_BYTES`], in native-order words for helper staging:
/// the BC7 output of every zero plane repeats it. The bytes are the same for
/// every device and plane, so the process encodes them once.
fn zero_bc7_blocks() -> &'static [u32] {
    static BLOCKS: OnceLock<Vec<u32>> = OnceLock::new();
    BLOCKS.get_or_init(|| {
        let tile = TextureExtent {
            width: BC7_FOOTPRINT,
            height: BC7_FOOTPRINT,
            depth: 1,
            levels: 1,
            layers: 1,
        };
        let texels = [0; (BC7_FOOTPRINT * BC7_FOOTPRINT) as usize * TEXEL_BYTES as usize];
        let block = encode_bc7(tile, &texels).expect("a 4x4 tile of RGBA8 texels encodes");
        block
            .chunks_exact(4)
            .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>()
            .repeat(ZERO_BC7_BLOCKS_BYTES / BC7_BLOCK_BYTES as usize)
    })
}

/// Whether a stored conversion result holds its bytes. The render thread,
/// its only writer, records the outcome of each level's conversion into the
/// result once the conversion's commands are recorded; its owner on another
/// thread reads it without waiting, which is why it is shared and atomic. No
/// other memory is published through it: commands that read the result are
/// ordered after its conversions on the queue.
#[derive(Clone)]
pub struct ResultState(Arc<AtomicU32>);

/// Where a stored conversion result stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultProgress {
    /// A level's conversion has yet to run.
    Queued,
    /// Every level's conversion filled the result.
    Written,
    /// The result's buffer or a level's conversion failed; it holds nothing.
    Failed,
}

/// The state value of a failed result; otherwise the value counts the
/// levels still to write.
const RESULT_FAILED: u32 = u32::MAX;

impl ResultState {
    /// A queued result of `levels` levels.
    pub fn new(levels: u32) -> Self {
        Self(Arc::new(AtomicU32::new(levels)))
    }

    pub fn progress(&self) -> ResultProgress {
        match self.0.load(Ordering::Relaxed) {
            0 => ResultProgress::Written,
            RESULT_FAILED => ResultProgress::Failed,
            _ => ResultProgress::Queued,
        }
    }

    /// The commands that fill one level's part of the result are recorded.
    pub(crate) fn level_written(&self) {
        // Only the render thread writes the state; a failed result stays
        // failed.
        let levels = self.0.load(Ordering::Relaxed);
        if levels != RESULT_FAILED && levels > 0 {
            self.0.store(levels - 1, Ordering::Relaxed);
        }
    }

    pub(crate) fn fail(&self) {
        self.0.store(RESULT_FAILED, Ordering::Relaxed);
    }
}

/// Where a conversion keeps its converted bytes: `range` of a stored result
/// whose state the conversion records.
#[derive(Clone)]
pub struct AstcOutput {
    pub range: crate::gal::BufferRange,
    pub state: ResultState,
}

/// An upload of a stored result taken before it was written: the blocks it
/// converts from, converted again on the render thread unless `state` says
/// the result was written.
#[derive(Clone)]
pub struct AstcFallback {
    pub state: ResultState,
    pub source: AstcSource,
}

/// Byte sizes of a plane's scratch: the RGBA8 texels, then the BC7 blocks
/// at an offset storage bindings accept and a buffer-to-image copy of BC7
/// blocks accepts (a multiple of the block size).
#[derive(Clone, Copy)]
struct PlaneSizes {
    texels: u64,
    bc7_offset: u64,
    bc7: u64,
}

impl AstcPlane {
    /// Whether the regions of two planes share texels, where the views they are copied into show
    /// a common subresource. Offsets count from the view's first texel, so two views of a volume
    /// must start at the same depth slice; the views conversions write show whole volumes.
    fn shares_texels(&self, other: &Self) -> bool {
        (0..3).all(|axis| {
            self.offset[axis] < other.offset[axis] + other.extent[axis]
                && other.offset[axis] < self.offset[axis] + self.extent[axis]
        })
    }
    /// A plane of `layers` images of `extent` texels (width, height, depth
    /// slices) in blocks of `footprint`, copied to texel `offset` of the
    /// destination view. None when its scratch or dispatches exceed the
    /// device's limits; the caller splits it into strips or converts it on
    /// the CPU.
    pub fn new(
        device: &Device,
        footprint: [u32; 2],
        target: AstcTarget,
        extent: [u32; 3],
        layers: u32,
        offset: [u32; 3],
    ) -> Option<Self> {
        let plane = Self {
            footprint,
            target,
            extent,
            layers,
            offset,
        };
        if !footprint.iter().all(|n| (4..=12).contains(n)) || extent.contains(&0) || layers == 0 {
            return None;
        }
        let sizes = plane.sizes(device)?;
        let limits = device.limits().max_compute_work_group_count;
        let within = |groups: [u32; 3]| groups.iter().zip(limits).all(|(n, max)| *n <= max);
        let groups = plane.decode_groups().zip(plane.encode_groups());
        (sizes.bc7_offset + sizes.bc7 <= MAX_SCRATCH_BYTES
            && groups.is_some_and(|(decode, encode)| {
                within(decode) && (target == AstcTarget::Rgba8 || within(encode))
            }))
        .then_some(plane)
    }

    /// ASTC bytes the plane converts: its layers, each block row by block
    /// row. A plane's scratch bounds its size, so this does not overflow.
    pub fn block_bytes(&self) -> u64 {
        let [width, height, depth] = self.extent.map(u64::from);
        let [block_width, block_height] = self.footprint.map(u64::from);
        width.div_ceil(block_width)
            * height.div_ceil(block_height)
            * depth
            * u64::from(self.layers)
            * ASTC_BLOCK_BYTES
    }

    /// The plane's block columns and rows, of one layer and slice.
    pub(crate) fn blocks(&self) -> [u32; 2] {
        [
            self.extent[0].div_ceil(self.footprint[0]),
            self.extent[1].div_ceil(self.footprint[1]),
        ]
    }

    /// The texels the plane's passes decode and encode.
    pub fn texels(&self) -> u64 {
        let [width, height, depth] = self.extent.map(u64::from);
        width * height * depth * u64::from(self.layers)
    }

    /// Bytes of the plane's converted texels or blocks, tightly packed as
    /// its copy into the destination reads them.
    pub fn output_bytes(&self) -> u64 {
        let [width, height, depth] = self.extent.map(u64::from);
        let layers = u64::from(self.layers);
        match self.target {
            AstcTarget::Rgba8 => width * height * depth * layers * TEXEL_BYTES,
            AstcTarget::Bc7 => {
                width.div_ceil(BC7_FOOTPRINT.into())
                    * height.div_ceil(BC7_FOOTPRINT.into())
                    * depth
                    * layers
                    * BC7_BLOCK_BYTES
            }
        }
    }

    /// Scratch bytes the plane uses.
    pub(crate) fn scratch_bytes(&self, device: &Device) -> Result<u64> {
        let sizes = self
            .sizes(device)
            .ok_or(Error::Unsupported("ASTC conversion plane size"))?;
        Ok(sizes.bc7_offset + sizes.bc7)
    }

    /// The plane's converted bytes, from its ASTC `blocks`, computed on the
    /// CPU by the decoder and encoder the programs reproduce.
    pub(crate) fn convert_on_cpu(&self, blocks: &[u8]) -> Result<Vec<u8>> {
        crate::fault_hooks::astc_cpu_conversion()?;
        let [width, height, depth] = self.extent;
        let extent = TextureExtent {
            width,
            height,
            depth,
            levels: 1,
            layers: self.layers,
        };
        let format = AstcFormat::new(self.footprint[0], self.footprint[1])
            .ok_or(Error::Unsupported("ASTC conversion footprint"))?;
        let (texels, _rejected) = format.decode(extent, blocks).map_err(Error::Texture)?;
        match self.target {
            AstcTarget::Rgba8 => Ok(texels),
            AstcTarget::Bc7 => encode_bc7(extent, &texels).map_err(Error::Texture),
        }
    }

    /// Texel rows of one image: a 3D level's slices form one image.
    fn rows(&self) -> u32 {
        self.extent[1] * self.extent[2]
    }

    fn sizes(&self, device: &Device) -> Option<PlaneSizes> {
        let [width, height, depth] = self.extent.map(u64::from);
        let layers = u64::from(self.layers);
        let texels = width
            .checked_mul(height)?
            .checked_mul(depth)?
            .checked_mul(layers)?
            .checked_mul(TEXEL_BYTES)?;
        let bc7 = match self.target {
            AstcTarget::Rgba8 => 0,
            AstcTarget::Bc7 => width
                .div_ceil(BC7_FOOTPRINT.into())
                .checked_mul(height.div_ceil(BC7_FOOTPRINT.into()))?
                .checked_mul(depth)?
                .checked_mul(layers)?
                .checked_mul(BC7_BLOCK_BYTES)?,
        };
        Some(PlaneSizes {
            texels,
            bc7_offset: texels.checked_next_multiple_of(scratch_alignment(device))?,
            bc7,
        })
    }

    /// Decode groups: block columns, block rows of one image, layers.
    fn decode_groups(&self) -> Option<[u32; 3]> {
        let block_rows = self.extent[1]
            .div_ceil(self.footprint[1])
            .checked_mul(self.extent[2])?;
        Some([
            self.extent[0]
                .div_ceil(self.footprint[0])
                .div_ceil(GROUP_SIZE),
            block_rows.div_ceil(GROUP_SIZE),
            self.layers,
        ])
    }

    /// Encode groups: block columns, block rows, slices.
    fn encode_groups(&self) -> Option<[u32; 3]> {
        Some([
            self.extent[0].div_ceil(BC7_FOOTPRINT).div_ceil(GROUP_SIZE),
            self.extent[1].div_ceil(BC7_FOOTPRINT).div_ceil(GROUP_SIZE),
            self.extent[2].checked_mul(self.layers)?,
        ])
    }

    /// The decode program's parameters for the plane.
    fn decode_parameters(&self) -> [u32; 6] {
        let [width, height, depth] = self.extent;
        let [block_width, block_height] = self.footprint;
        [
            width,
            self.rows(),
            width.div_ceil(block_width),
            height.div_ceil(block_height) * depth,
            block_width,
            block_height,
        ]
    }

    /// The encode program's parameters for the plane.
    fn encode_parameters(&self) -> [u32; 4] {
        let [width, height, _] = self.extent;
        [
            width,
            height,
            width.div_ceil(BC7_FOOTPRINT),
            height.div_ceil(BC7_FOOTPRINT),
        ]
    }
}

/// The alignment of every range a pass binds in a scratch, or a copy reads
/// from or writes to it: an offset storage bindings accept, and a multiple
/// of the 16-byte BC7 and ASTC blocks. Both are powers of two, so the larger
/// is a multiple of the other.
fn scratch_alignment(device: &Device) -> u64 {
    device
        .limits()
        .min_storage_buffer_offset_alignment
        .max(BC7_BLOCK_BYTES)
}

/// The two programs, compiled once per renderer. Only devices without ASTC
/// sampling convert ASTC textures; on others the programs stay unused.
pub(crate) struct AstcPrograms {
    decode: CompileTicket,
    encode: CompileTicket,
    ready: OnceLock<Option<AstcProgramPair>>,
    /// Set by the render thread when the scratch could not grow; producers
    /// read it to send later uploads down the CPU path.
    stopped: AtomicBool,
}

#[derive(Clone)]
pub(crate) struct AstcProgramPair {
    decode: Arc<ShaderProgram>,
    encode: Arc<ShaderProgram>,
}

impl AstcPrograms {
    /// Starts compiling the programs on the compiler's workers.
    pub(crate) fn prepare(compiler: &ComputeCompiler) -> Result<Self> {
        let compile = |words: &[u8], input: u64, output: u64| {
            compiler
                .try_compile(program(words, input, output), Priority::Demand)
                .map_err(|_| Error::Unsupported("backend ASTC conversion admission"))
        };
        Ok(Self {
            decode: compile(
                include_bytes!("../../shaders/texture-conversion/astc-decode.comp.spv"),
                ASTC_BLOCK_BYTES,
                TEXEL_BYTES,
            )?,
            encode: compile(
                include_bytes!("../../shaders/texture-conversion/bc7-encode.comp.spv"),
                TEXEL_BYTES,
                BC7_BLOCK_BYTES,
            )?,
            ready: OnceLock::new(),
            stopped: AtomicBool::new(false),
        })
    }

    /// Stops GPU conversions for good: later planes convert on the CPU.
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }

    /// Resolves both programs for a source whose blocks exist only in device memory.
    pub(crate) fn wait_ready(&self) -> Option<&AstcProgramPair> {
        if self.ready.get().is_none() && !self.stopped.load(Ordering::Relaxed) {
            self.decode.wait_shader();
            self.encode.wait_shader();
        }
        self.ready()
    }

    /// Both programs once compiled. None while either compiles, and for good
    /// once either failed (the compiler logged the failure) or conversions
    /// stopped.
    pub(crate) fn ready(&self) -> Option<&AstcProgramPair> {
        if self.stopped.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(ready) = self.ready.get() {
            return ready.as_ref();
        }
        let outcome = match (self.decode.poll(), self.encode.poll()) {
            (ShaderStatus::Ready(decode), ShaderStatus::Ready(encode)) => Some(AstcProgramPair {
                decode: ShaderProgram::from_compute_shader(decode),
                encode: ShaderProgram::from_compute_shader(encode),
            }),
            (ShaderStatus::Pending, _) | (_, ShaderStatus::Pending) => return None,
            _ => None,
        };
        self.ready.get_or_init(|| outcome).as_ref()
    }
}

/// One program's layout: parameters, the input it reads and the output it
/// writes, in set 0.
fn program(words: &[u8], input_unit: u64, output_unit: u64) -> HostComputeSource {
    let words = words
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let declaration = |binding, kind, access, min_size| BufferDeclaration {
        set: 0,
        binding,
        min_size,
        kind,
        access,
    };
    let layout = ComputeLayout::new(vec![
        declaration(0, BufferKind::Uniform, BufferAccess::Read, 16),
        declaration(1, BufferKind::Storage, BufferAccess::Read, input_unit),
        declaration(2, BufferKind::Storage, BufferAccess::Write, output_unit),
    ])
    .expect("fixed ASTC conversion layout");
    // SAFETY: Both modules declare exactly this layout and local size, and
    // use only core Vulkan 1.1 compute with 32-bit integers. Invocations
    // outside the parameters' block grid return before any access. Within
    // it, the decode program reads block `(z * blockRows + y) * blocksX + x`
    // and writes texels of rows below `rows` and columns below `width` of
    // image `z`; the encode program reads texels of slice `z` and writes
    // block `(z * blocksY + y) * blocksX + x`. `decode` and `encode` take
    // parameters from the plane and bind input and output ranges of exactly
    // the plane's sizes (`AstcPlane::sizes`), and dispatch at most the
    // plane's layers or slices along z.
    unsafe { HostComputeSource::new(words, [GROUP_SIZE, GROUP_SIZE, 1], layout) }
        .expect("fixed ASTC conversion module")
}

/// A device-local buffer the conversions on one queue share: the scratch
/// for their RGBA8 texels and BC7 blocks, or for the ASTC blocks they copy
/// out of textures. Each batch's commands order it after every earlier use
/// of the buffer ([`AstcBatch`]), so it is reused without waiting;
/// recordings retain the buffer they bind.
#[derive(Default)]
pub(crate) struct AstcScratch(Option<Arc<NativeBuffer>>);

impl AstcScratch {
    /// The scratch, with at least `size` bytes.
    pub(crate) fn require(
        &mut self,
        domain: &MemoryAllocationDomain,
        size: u64,
    ) -> Result<Arc<NativeBuffer>> {
        match &self.0 {
            Some(buffer) if buffer.size() >= size => Ok(buffer.clone()),
            _ => self.grow(domain, size),
        }
    }

    #[cold]
    fn grow(&mut self, domain: &MemoryAllocationDomain, size: u64) -> Result<Arc<NativeBuffer>> {
        crate::fault_hooks::astc_scratch()?;
        let size = size
            .next_power_of_two()
            .clamp(MIN_SCRATCH_BYTES, MAX_SCRATCH_BYTES);
        let buffer = domain.allocate(size, BufferMemoryClass::DeviceLocal)?;
        self.0 = Some(buffer.clone());
        Ok(buffer)
    }
}

/// Appends to `commands` copies that fill `destination` with `source`
/// repeated: `source`, then each time the filled start of the destination
/// after itself, so the copies double the filled bytes and stay few.
fn repeat(
    commands: &mut Vec<RenderCommand>,
    source: &BufferRange,
    destination: &BufferRange,
) -> Result<()> {
    let part = |range: &BufferRange, offset: u64, size: u64| {
        BufferRange::new(range.buffer.clone(), range.offset + offset, size)
    };
    let mut filled = source.size.min(destination.size);
    commands.push(RenderCommand::CopyBuffer {
        source: part(source, 0, filled)?,
        destination: part(destination, 0, filled)?,
    });
    // `filled` stays a multiple of `source`, so each copy continues it.
    while filled < destination.size {
        let size = filled.min(destination.size - filled);
        commands.push(RenderCommand::CopyBuffer {
            source: part(destination, 0, size)?,
            destination: part(destination, filled, size)?,
        });
        filled += size;
    }
    Ok(())
}

/// Records the upload of `converted`, the plane's bytes converted on the
/// CPU, into its region of `destination`, and the copy of `staged`, the same
/// bytes in staging, into `output` when given, as the passes leave them.
pub(crate) fn record_converted(
    commands: &mut dyn HelperCommands,
    plane: &AstcPlane,
    converted: crate::gal::UploadBytes,
    staged: Option<(BufferRange, BufferRange)>,
    destination: Arc<ImageView>,
) -> Result<()> {
    if let Some((staged, output)) = staged {
        if output.size != plane.output_bytes() || staged.size != output.size {
            return Err(Error::Unsupported("ASTC conversion output size"));
        }
        commands.record(RenderCommand::CopyBuffer {
            source: staged,
            destination: output,
        })?;
    }
    commands.record(RenderCommand::UploadImageRegion {
        view: destination,
        bytes: converted,
        offset: plane.offset,
        extent: plane.extent,
        row_length: 0,
    })
}

/// The decode pass of `plane`, from `blocks` into `texels`, with
/// `parameters` holding [`AstcPlane::decode_parameters`].
fn decode(
    program: &Arc<ShaderProgram>,
    plane: &AstcPlane,
    parameters: BufferRange,
    blocks: BufferRange,
    texels: BufferRange,
) -> Result<RenderCommand> {
    let groups = plane
        .decode_groups()
        .ok_or(Error::Unsupported("ASTC decode groups"))?;
    Ok(RenderCommand::Dispatch(dispatch(
        program, parameters, blocks, texels, groups,
    )))
}

/// The encode pass of `plane`, from `texels` into `encoded`, with
/// `parameters` holding [`AstcPlane::encode_parameters`].
fn encode(
    program: &Arc<ShaderProgram>,
    plane: &AstcPlane,
    parameters: BufferRange,
    texels: BufferRange,
    encoded: BufferRange,
) -> Result<RenderCommand> {
    let groups = plane
        .encode_groups()
        .ok_or(Error::Unsupported("BC7 encode groups"))?;
    Ok(RenderCommand::Dispatch(dispatch(
        program, parameters, texels, encoded, groups,
    )))
}

fn dispatch(
    program: &Arc<ShaderProgram>,
    parameters: BufferRange,
    input: BufferRange,
    output: BufferRange,
    groups: [u32; 3],
) -> Dispatch {
    let bindings = [parameters, input, output]
        .into_iter()
        .zip(0..)
        .map(|(range, binding)| DescriptorBinding {
            set: 0,
            binding,
            elements: vec![DescriptorElement::Buffer(range)],
        })
        .collect::<Vec<_>>();
    Dispatch {
        program: program.clone(),
        descriptors: bindings.into(),
        push_constants: vec![],
        command: DispatchCommand::Direct { groups },
    }
}

mod batch;
#[cfg(test)]
mod tests;
