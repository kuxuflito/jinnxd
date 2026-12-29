//! Loads of block-linear slices on the GPU: a compute pass reads the slice's GOBs from a buffer
//! over guest memory and writes its rows linearly into scratch, and a copy moves the rows into
//! the image. The program reproduces jinnxd-texture's CPU linearization of a 2D slice
//! (`shaders/texture-conversion/README.md`).
use super::{
    BufferMemoryClass, BufferRange, DescriptorBindings, Dispatch, DispatchCommand,
    MemoryAllocationDomain, NativeBuffer, RenderCommand, ShaderProgram,
};
use crate::{
    Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, CompileTicket, ComputeCompiler, ComputeLayout,
        HostComputeSource, Priority, ShaderStatus,
    },
};
use jinnxd_texture::{GobArrangement, SEGMENT_BYTES};
use std::sync::{Arc, OnceLock};

/// Invocations per work group along a row; each copies one segment.
const GROUP_SIZE: u32 = 64;
/// The work groups a dispatch may count along y on every device, one per row.
const MAX_GROUP_ROWS: u32 = 65535;
/// The most bytes one source or scratch binding spans: the smallest `maxStorageBufferRange`
/// Vulkan allows.
pub(super) const MAX_BLOCK_LINEAR_BYTES: u64 = 1 << 27;
/// The largest `minStorageBufferOffsetAlignment` Vulkan allows: a source range that starts at
/// a multiple of it binds on every device.
pub const BLOCK_LINEAR_SOURCE_ALIGNMENT: u64 = 256;
/// The scratch a first load allocates; it grows in powers of two.
const MIN_SCRATCH_BYTES: u64 = 1 << 20;

/// One 2D slice of block-linear storage and where its texels go in the image.
#[derive(Clone, Copy, Debug)]
pub struct BlockLinearSlice {
    /// The slice's first byte in the source range, a multiple of [`SEGMENT_BYTES`].
    pub base: u32,
    /// Rows of blocks, and the bytes of one row, a multiple of [`SEGMENT_BYTES`].
    pub rows: u32,
    pub row_bytes: u32,
    /// Linear buffer row length in texels for `vkCmdCopyBufferToImage` (`0` when tightly packed).
    pub row_length: u32,
    /// GOBs per GOB block along y.
    pub gob_height: u32,
    /// Bytes from one row of GOB blocks to the next, and from one GOB column of a row to the
    /// next.
    pub row_of_gobs: u32,
    pub column_stride: u32,
    pub arrangement: GobArrangement,
    /// The slice's texels in the image view.
    pub extent: [u32; 3],
}
impl BlockLinearSlice {
    /// Whether the pass can load the slice from a source range of `source_bytes`: every segment
    /// it addresses lies inside one row of GOB blocks, because a GOB column spans whole GOB
    /// blocks and the columns of a row fit in its row of GOB blocks; the addresses, the source
    /// and the linear rows fit one binding; and the rows fit one dispatch. Segments past the end
    /// of the source read as zero.
    pub fn fits(&self, source_bytes: u64) -> bool {
        let gob_block_rows = u64::from(jinnxd_texture::GOB_ROWS as u32 * self.gob_height);
        let block_rows = u64::from(self.rows).div_ceil(gob_block_rows.max(1));
        let end = u64::from(self.base) + block_rows * u64::from(self.row_of_gobs);
        let columns = u64::from(self.row_bytes).div_ceil(jinnxd_texture::GOB_ROW_BYTES as u64);
        let gob_block = jinnxd_texture::GOB_BYTES as u64 * u64::from(self.gob_height);
        self.base.is_multiple_of(SEGMENT_BYTES as u32)
            && self.row_bytes.is_multiple_of(SEGMENT_BYTES as u32)
            && self.gob_height > 0
            && u64::from(self.column_stride) >= gob_block
            && columns * u64::from(self.column_stride) <= u64::from(self.row_of_gobs)
            && end <= MAX_BLOCK_LINEAR_BYTES
            && source_bytes <= MAX_BLOCK_LINEAR_BYTES
            && self.linear_bytes() <= MAX_BLOCK_LINEAR_BYTES
            && self.rows <= MAX_GROUP_ROWS
    }
    /// The bytes of the linear rows.
    fn linear_bytes(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.row_bytes)
    }
    fn parameters(&self) -> [u32; 8] {
        let turing = match self.arrangement {
            GobArrangement::Tegra => 0,
            GobArrangement::Turing => 1,
        };
        [
            self.base,
            self.rows,
            self.row_bytes / SEGMENT_BYTES as u32,
            self.gob_height,
            self.row_of_gobs,
            self.column_stride,
            turing,
            0,
        ]
    }
}

/// The program, compiled once per renderer.
pub(crate) struct BlockLinearProgram {
    ticket: CompileTicket,
    ready: OnceLock<Option<Arc<ShaderProgram>>>,
}
impl BlockLinearProgram {
    /// Starts compiling the program on the compiler's workers.
    pub(crate) fn prepare(compiler: &ComputeCompiler) -> Result<Self> {
        let ticket = compiler
            .try_compile(program(), Priority::Demand)
            .map_err(|_| Error::Unsupported("block-linear load admission"))?;
        Ok(Self {
            ticket,
            ready: OnceLock::new(),
        })
    }
    /// The program once compiled; none while it compiles, and for good once it failed (the
    /// compiler logged the failure).
    pub(crate) fn ready(&self) -> Option<&Arc<ShaderProgram>> {
        if let Some(ready) = self.ready.get() {
            return ready.as_ref();
        }
        let outcome = match self.ticket.poll() {
            ShaderStatus::Ready(shader) => Some(ShaderProgram::from_compute_shader(shader)),
            ShaderStatus::Pending => return None,
            ShaderStatus::Failed(_) | ShaderStatus::Cancelled => None,
        };
        self.ready.get_or_init(|| outcome).as_ref()
    }
}

fn program() -> HostComputeSource {
    let words = include_bytes!("../../shaders/texture-conversion/block-linear-load.comp.spv")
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
    let segment = SEGMENT_BYTES as u64;
    let layout = ComputeLayout::new(vec![
        declaration(0, BufferKind::Uniform, BufferAccess::Read, 32),
        declaration(1, BufferKind::Storage, BufferAccess::Read, segment),
        declaration(2, BufferKind::Storage, BufferAccess::Write, segment),
    ])
    .expect("fixed block-linear load layout");
    // SAFETY: The module declares exactly this layout and local size, and uses only core
    // Vulkan 1.1 compute with 32-bit integers. Invocations outside `rows` by `rowSegments`
    // return before any access; the others write segment `y * rowSegments + x`, inside the
    // linear range `commands` binds, of `rows * row_bytes` bytes. Each reads the segment at the
    // slice's GOB address of its row and column; `commands` records only slices that
    // `BlockLinearSlice::fits` say lie inside the bound source range.
    unsafe { HostComputeSource::new(words, [GROUP_SIZE, 1, 1], layout) }
        .expect("fixed block-linear load module")
}

/// A device-local buffer the loads of one recorder share for their linear rows. Each load's
/// dispatch follows a full barrier after the copy of the load before it, so the scratch is
/// reused without waiting; recordings retain the buffer they bind.
#[derive(Default)]
pub(crate) struct BlockLinearScratch(Option<Arc<NativeBuffer>>);
impl BlockLinearScratch {
    fn require(&mut self, domain: &MemoryAllocationDomain, size: u64) -> Result<Arc<NativeBuffer>> {
        match &self.0 {
            Some(buffer) if buffer.size() >= size => Ok(buffer.clone()),
            _ => self.grow(domain, size),
        }
    }
    #[cold]
    fn grow(&mut self, domain: &MemoryAllocationDomain, size: u64) -> Result<Arc<NativeBuffer>> {
        let size = size.next_power_of_two().max(MIN_SCRATCH_BYTES);
        let buffer = domain.allocate(size, BufferMemoryClass::DeviceLocal)?;
        self.0 = Some(buffer.clone());
        Ok(buffer)
    }
}

/// The two commands of a load of `slice` from `source` into `destination` at `offset`: the pass
/// into the scratch, with `parameters` holding the slice's parameters, then the copy into the
/// image.
/// Each must follow a full barrier after the commands before it.
///
/// # Errors
/// Returns `Unsupported` when the slice does not fit `source` (callers check
/// [`BlockLinearSlice::fits`] first), and the allocation error when the scratch cannot grow.
pub(crate) fn commands(
    (program, scratch, domain): (
        &Arc<ShaderProgram>,
        &mut BlockLinearScratch,
        &MemoryAllocationDomain,
    ),
    source: BufferRange,
    slice: &BlockLinearSlice,
    parameters: impl FnOnce(&[u32]) -> Result<BufferRange>,
    (destination, offset): (Arc<super::ImageView>, [u32; 3]),
) -> Result<[RenderCommand; 2]> {
    let linear_bytes = slice.linear_bytes();
    if !slice.fits(source.size) {
        return Err(Error::Unsupported("a block-linear load outside its source"));
    }
    let linear = BufferRange::new(scratch.require(domain, linear_bytes)?, 0, linear_bytes)?;
    let parameters = parameters(&slice.parameters())?;
    let pass = pass(program, slice, parameters, source, linear.clone());
    let copy = RenderCommand::CopyBufferToImage {
        source: linear,
        destination,
        destination_offset: offset,
        extent: slice.extent,
        row_length: slice.row_length,
        image_height: 0,
    };
    Ok([pass, copy])
}

/// The pass of `slice` from `source` into `linear`, with `parameters` holding the slice's
/// parameters.
fn pass(
    program: &Arc<ShaderProgram>,
    slice: &BlockLinearSlice,
    parameters: BufferRange,
    source: BufferRange,
    linear: BufferRange,
) -> RenderCommand {
    let groups = [
        slice.row_bytes.div_ceil(SEGMENT_BYTES as u32 * GROUP_SIZE),
        slice.rows,
        1,
    ];
    RenderCommand::Dispatch(Dispatch {
        program: program.clone(),
        descriptors: DescriptorBindings::buffers([
            (0, 0, parameters),
            (0, 1, source),
            (0, 2, linear),
        ]),
        push_constants: vec![],
        command: DispatchCommand::Direct { groups },
    })
}

#[cfg(test)]
mod tests;
