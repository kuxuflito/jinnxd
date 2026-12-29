use crate::CommandWords;
use jinnxd_texture::{LayoutError, SurfaceLayout};
use std::fmt;

mod ampere_methods;
mod copy_class;
mod rectangle;

#[derive(Debug)]
pub enum TransferError {
    Register(crate::RegisterError),
    HostLimit,
    InvalidGeometry,
    Unsupported(&'static str),
    UnsupportedMethod { offset: u32, value: u32 },
    Layout(LayoutError),
    Memory(crate::MapError),
    Buffer(crate::BufferCacheError),
    Texture(crate::TextureCacheError),
    Native(jinnxd_vulkan::Error),
}
impl fmt::Display for TransferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for TransferError {
    /// Exposes cache and native causes.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Memory(error) => Some(error),
            Self::Buffer(error) => Some(error),
            Self::Texture(error) => Some(error),
            Self::Native(error) => Some(error),
            _ => None,
        }
    }
}
impl From<crate::RegisterError> for TransferError {
    fn from(e: crate::RegisterError) -> Self {
        Self::Register(e)
    }
}
impl From<LayoutError> for TransferError {
    fn from(e: LayoutError) -> Self {
        Self::Layout(e)
    }
}
impl From<crate::MapError> for TransferError {
    fn from(e: crate::MapError) -> Self {
        Self::Memory(e)
    }
}
impl From<crate::BufferCacheError> for TransferError {
    fn from(e: crate::BufferCacheError) -> Self {
        Self::Buffer(e)
    }
}
impl From<crate::TextureCacheError> for TransferError {
    fn from(e: crate::TextureCacheError) -> Self {
        Self::Texture(e)
    }
}
impl From<jinnxd_vulkan::Error> for TransferError {
    fn from(e: jinnxd_vulkan::Error) -> Self {
        Self::Native(e)
    }
}

/// Transfer effects use current GPU mappings at launch/finish time. Native
/// buffer and texture copies retain their allocations through host completion.
pub(crate) trait TransferSink {
    type Error: From<TransferError>;
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error>;
    fn read_untracked(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error>;
    fn write(&mut self, address: u64, input: &[u8], resource: bool) -> Result<(), Self::Error>;
    fn kind_at(&mut self, address: u64) -> Result<crate::MappingKind, Self::Error>;
    fn prepare_dma(&mut self) -> Result<(), Self::Error>;
    fn advance_sequence(&mut self);
    fn semaphore(&mut self, release: TransferRelease) -> Result<(), Self::Error>;
    fn blit(&mut self, request: &TwodBlit) -> Result<(), Self::Error>;
    fn inline_texture(&mut self, upload: &InlineUpload, data: &[u8]) -> Result<bool, Self::Error>;
    /// Runs a rectangle copy between pixels of one size that covers both
    /// whole surfaces through the texture cache: a texture-to-texture copy,
    /// or an upload of the source rows into the cached texture at the
    /// destination. False when neither applies; the caller then copies
    /// through guest memory.
    fn dma_texture(&mut self, copy: &DmaCopy) -> Result<bool, Self::Error>;
    fn copy_buffer(
        &mut self,
        source: u64,
        destination: u64,
        size: usize,
        required_kind: Option<crate::MappingKind>,
    ) -> Result<(), Self::Error>;
    fn clear_buffer(
        &mut self,
        destination: u64,
        size: usize,
        value: u32,
    ) -> Result<(), Self::Error>;
}
/// A semaphore release that a transfer launch performs after its data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransferRelease {
    pub(crate) address: u64,
    pub(crate) payload: u64,
    pub(crate) structure: crate::report_semaphore::Structure,
    pub(crate) reduction: Option<(crate::semaphore::Reduction, crate::semaphore::Signedness)>,
}
impl TransferRelease {
    /// The release the shared writer performs: a 64-bit value for the
    /// two-word structure, and a 32-bit one otherwise.
    pub(crate) fn semaphore_release(
        self,
    ) -> Result<crate::semaphore::SemaphoreRelease, crate::semaphore::Unsupported> {
        use crate::semaphore::{ReleaseOperation, Width};
        let width = match self.structure {
            crate::report_semaphore::Structure::TwoWords => Width::Eight,
            _ => Width::Four,
        };
        let operation = self
            .reduction
            .map_or(ReleaseOperation::Write, |(reduction, signedness)| {
                ReleaseOperation::Reduce(reduction, signedness)
            });
        self.structure
            .release(self.address, self.payload, width, operation)
    }
}
fn allocate(size: usize) -> Result<Vec<u8>, TransferError> {
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| TransferError::HostLimit)?;
    data.resize(size, 0);
    Ok(data)
}
fn register(state: &crate::RegisterState, offset: u32) -> u32 {
    state.read(offset).expect("known transfer register")
}
/// Upper address bits the transfer classes keep: Maxwell's 40-bit and
/// Switch 2's 49-bit GPU addresses.
const MAXWELL_ADDRESS_UPPER_MASK: u32 = 0xff;
const AMPERE_ADDRESS_UPPER_MASK: u32 = 0x1_ffff;
/// The GPU address in the register pair from `upper`.
fn gpu_address(
    state: &crate::RegisterState,
    upper: u32,
    architecture: crate::GpuArchitecture,
) -> u64 {
    let mask = match architecture {
        crate::GpuArchitecture::Maxwell => MAXWELL_ADDRESS_UPPER_MASK,
        crate::GpuArchitecture::Ampere => AMPERE_ADDRESS_UPPER_MASK,
    };
    u64::from(register(state, upper) & mask) << 32 | u64::from(register(state, upper + 4))
}

#[derive(Clone, Debug)]
pub(crate) struct CopySurface {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub pitch: i32,
    pub linear: bool,
    pub gob_y: u32,
    pub gob_z: u32,
    pub gob: jinnxd_texture::GobArrangement,
    pub x: u32,
    pub y: u32,
    pub bytes_per_pixel: u32,
}
impl CopySurface {
    /// Whether a copy of `width` by `height` pixels covers the surface: a
    /// pitch surface whose pitch is the width aligned to 32 bytes, or a
    /// block-linear surface from its origin whose width is the copy's
    /// aligned to one GOB and whose height is the copy's.
    pub(crate) fn is_complete(&self, width: u32, height: u32) -> bool {
        if self.linear {
            let alignment = 32 / self.bytes_per_pixel;
            self.pitch > 0
                && self.pitch as u32 / self.bytes_per_pixel
                    == width.wrapping_add(alignment - 1) & !(alignment - 1)
        } else {
            let alignment = 64 / self.bytes_per_pixel;
            self.x == 0
                && self.y == 0
                && self.width == width.wrapping_add(alignment - 1) & !(alignment - 1)
                && self.height == height
        }
    }
    fn addressing(&self) -> Result<PixelAddressing, TransferError> {
        if self.linear {
            let layout =
                SurfaceLayout::pitch(self.width, self.height, self.pitch, self.bytes_per_pixel)?;
            return Ok(PixelAddressing { layout, x_shift: 0 });
        }
        let alignment = 64 / self.bytes_per_pixel;
        let width = self.width.wrapping_add(alignment - 1) & !(alignment - 1);
        // Use a byte layout for row stride. Pixel X is shifted separately
        // by trailing_zeros(bytes_per_pixel), including non-power-of-two sizes.
        let layout = SurfaceLayout::block_linear(
            width
                .checked_mul(self.bytes_per_pixel)
                .ok_or(TransferError::InvalidGeometry)?,
            self.height,
            self.gob_y,
            self.gob_z,
            1,
            self.gob,
        )?;
        Ok(PixelAddressing {
            layout,
            x_shift: self.bytes_per_pixel.trailing_zeros(),
        })
    }
    /// Where the copy's rectangle lies relative to the surface address.
    fn range(
        &self,
        addressing: &PixelAddressing,
        width: u32,
        height: u32,
    ) -> Result<SurfaceSpan, TransferError> {
        let bytes_per_pixel = i64::from(self.bytes_per_pixel);
        if self.linear {
            let (mut start, size) = addressing
                .layout
                .rectangle_range(self.x, self.y, width, height)?;
            if self.pitch < 0 {
                start += i64::from(self.pitch) * i64::from(height - 1);
            }
            return Ok(SurfaceSpan {
                start,
                size,
                lowest_pixel: 0,
                highest_pixel: size as i64 - bytes_per_pixel,
            });
        }
        let start = addressing.offset(self.x, self.y)?;
        let last_x = self
            .x
            .checked_add(width - 1)
            .filter(|&x| u64::from(x) << addressing.x_shift <= u64::from(u32::MAX))
            .ok_or(TransferError::InvalidGeometry)?;
        let last_y = self
            .y
            .checked_add(height - 1)
            .ok_or(TransferError::InvalidGeometry)?;
        let last_start = addressing.offset(last_x, last_y)?;
        let last = last_start + bytes_per_pixel - 1;
        let size = usize::try_from(last - start + 1).map_err(|_| TransferError::InvalidGeometry)?;
        // Block-linear offsets grow with X, and with Y inside a row of
        // blocks. Across rows of blocks they grow too unless the surface is
        // narrower than one GOB: then each row of blocks starts again at the
        // offset of the first. The lowest pixel start is then the left pixel
        // of the second row of blocks' first line and the highest the right
        // pixel of the first row of blocks' last line, when those pass the
        // corners.
        let block_rows = 8 * self.gob_y;
        let mut span = SurfaceSpan {
            start,
            size,
            lowest_pixel: 0,
            highest_pixel: last_start - start,
        };
        let second_row = (self.y / block_rows + 1).checked_mul(block_rows);
        if let Some(second_row) = second_row.filter(|&row| row <= last_y) {
            let lowest = addressing.offset(self.x, second_row)? - start;
            let highest = addressing.offset(last_x, second_row - 1)? - start;
            span.lowest_pixel = span.lowest_pixel.min(lowest);
            span.highest_pixel = span.highest_pixel.max(highest);
        }
        Ok(span)
    }
}
/// The bytes from a copy rectangle's first corner to one past its last
/// corner pixel, and the span offsets of the lowest and highest pixel starts.
/// Every pixel starts between those two. They are the corners except on
/// block-linear surfaces narrower than one GOB, where they can fall outside
/// the span.
#[derive(Clone, Copy, Debug)]
struct SurfaceSpan {
    /// Offset of the span's first byte relative to the surface address.
    start: i64,
    size: usize,
    lowest_pixel: i64,
    highest_pixel: i64,
}
/// How a copy surface addresses pixels: its layout, and the left shift that
/// turns pixel X into the layout's X coordinate (bytes for block-linear
/// surfaces, pixels for pitch surfaces).
#[derive(Clone, Copy, Debug)]
struct PixelAddressing {
    layout: SurfaceLayout,
    x_shift: u32,
}
impl PixelAddressing {
    fn offset(&self, x: u32, y: u32) -> Result<i64, TransferError> {
        Ok(self.layout.offset(x.wrapping_shl(self.x_shift), y)?)
    }
    /// The row term of an offset whose rectangle `CopySurface::range` spans.
    fn row_offset(&self, y: u32) -> i64 {
        self.layout.row_offset(y)
    }
    /// The column term of an offset whose rectangle `CopySurface::range` spans.
    fn column_offset(&self, x: u32) -> i64 {
        self.layout.column_offset(x << self.x_shift)
    }
    fn contiguous_bytes(&self, x: u32) -> u64 {
        self.layout.contiguous_bytes(x << self.x_shift)
    }
}
/// `SET_DST_ORIGIN_BYTES_X` (bits 20:0) and `SET_DST_ORIGIN_SAMPLES_Y`
/// (bits 16:0) of the inline-to-memory class.
const INLINE_ORIGIN_X_MASK: u32 = 0x1f_ffff;
const INLINE_ORIGIN_Y_MASK: u32 = 0x1_ffff;
#[derive(Clone, Debug)]
pub(crate) struct InlineUpload {
    pub surface: CopySurface,
    pub line_length: u32,
    pub line_count: u32,
}
pub(crate) struct InlineEngine {
    registers: crate::RegisterState,
    architecture: crate::GpuArchitecture,
    upload: Option<InlineUpload>,
    data: Vec<u8>,
    filled: usize,
}
impl InlineEngine {
    pub(crate) fn new(architecture: crate::GpuArchitecture) -> Self {
        Self {
            registers: crate::RegisterState::new_unshadowed(0x3800),
            architecture,
            upload: None,
            data: Vec::new(),
            filled: 0,
        }
    }
    /// Store a register that does not perform a memory operation.
    pub(crate) fn write_register(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<bool, TransferError> {
        if offset == 0x1b4 {
            return Ok(false);
        }
        if self.architecture == crate::GpuArchitecture::Ampere {
            ampere_methods::admit_inline(offset, value)?;
        }
        self.registers.write(offset, value)?;
        if offset == 0x1b0 {
            self.launch(value)?;
        }
        Ok(true)
    }
    pub(crate) fn write<S: TransferSink>(
        &mut self,
        offset: u32,
        value: u32,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        if self.architecture == crate::GpuArchitecture::Ampere {
            ampere_methods::admit_inline(offset, value)?;
        }
        self.registers
            .write(offset, value)
            .map_err(TransferError::from)?;
        match offset {
            0x1b0 => self.launch(value)?,
            0x1b4 => self.load(CommandWords::from(&[value][..]), sink)?,
            _ => {}
        }
        Ok(())
    }
    /// 3D and compute embed inline transfer registers at the same offsets.
    /// Their launch snapshots share this upload consumer without a second bank.
    pub(crate) fn launch_from_state(
        &mut self,
        state: &[u32; 12],
        flags: u32,
    ) -> Result<(), TransferError> {
        for (i, &word) in state.iter().enumerate() {
            self.registers.write(0x180 + i as u32 * 4, word)?;
        }
        self.launch(flags)
    }
    fn launch(&mut self, value: u32) -> Result<(), TransferError> {
        let r = &self.registers;
        if self.architecture == crate::GpuArchitecture::Ampere {
            ampere_methods::admit_inline_launch(r, value)?;
        }
        let length = register(r, 0x180);
        let lines = register(r, 0x184);
        let size = usize::try_from(((u64::from(length) + 3) & !3) * u64::from(lines))
            .map_err(|_| TransferError::HostLimit)?;
        self.data
            .try_reserve_exact(size.saturating_sub(self.data.len()))
            .map_err(|_| TransferError::HostLimit)?;
        self.data.resize(size, 0);
        self.filled = 0;
        self.upload = Some(InlineUpload {
            surface: CopySurface {
                address: gpu_address(r, 0x188, self.architecture),
                width: register(r, 0x198),
                height: register(r, 0x19c),
                depth: register(r, 0x1a0),
                pitch: register(r, 0x190) as i32,
                linear: value & 1 != 0,
                gob_y: 1 << ((register(r, 0x194) >> 4) & 15),
                gob_z: 1 << ((register(r, 0x194) >> 8) & 15),
                gob: self.architecture.gob_arrangement(),
                x: register(r, 0x1a8) & INLINE_ORIGIN_X_MASK,
                y: register(r, 0x1ac) & INLINE_ORIGIN_Y_MASK,
                bytes_per_pixel: 1,
            },
            line_length: length,
            line_count: lines,
        });
        Ok(())
    }
    /// Whether the next data word belongs to an upload that writes its
    /// data as it arrives, and all four of its bytes reach memory.
    pub(crate) fn streams_next_word(&self) -> bool {
        self.upload.as_ref().is_some_and(|upload| {
            Self::streams(upload) && self.filled + 4 <= upload.line_length as usize
        })
    }
    /// Loads zero as the next data word, which `streams_next_word`
    /// admitted, and returns the GPU address its bytes went to, where the
    /// caller writes the word's value on the GPU.
    pub(crate) fn load_placeholder<S: TransferSink>(
        &mut self,
        sink: &mut S,
    ) -> Result<u64, S::Error> {
        let upload = self
            .upload
            .as_ref()
            .expect("a streamed word belongs to an upload");
        let address = upload.surface.address.wrapping_add(self.filled as u64);
        self.load(CommandWords::from(&[0][..]), sink)?;
        Ok(address)
    }
    pub(crate) fn remaining_words(&self) -> usize {
        self.upload
            .as_ref()
            .map_or(0, |_| (self.data.len() - self.filled) / 4)
    }
    pub(crate) fn load<S: TransferSink>(
        &mut self,
        words: CommandWords<'_>,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        let room = self.remaining_words();
        if self.architecture == crate::GpuArchitecture::Ampere
            && let Some(value) = words.get(room.min(words.len().saturating_sub(1)))
        {
            ampere_methods::admit_inline(0x1b4, value)?;
            self.registers
                .write(0x1b4, value)
                .map_err(TransferError::from)?;
        }
        let excess = self.architecture == crate::GpuArchitecture::Ampere && words.len() > room;
        if excess && room == 0 {
            return Err(inline_data_past_upload().into());
        }
        if self.upload.is_none() {
            return Ok(());
        }
        // Drop words past the data. A completed upload left armed calls finish
        // again without consuming any words.
        let count = words.len().min(room);
        let start = self.filled;
        let end = start + count * 4;
        words.range(0..count).read_into(&mut self.data[start..end]);
        self.filled = end;
        self.write_linear(start, sink)?;
        if self.filled == self.data.len() {
            self.finish(sink)?;
        }
        // An excess word fails after the accepted prefix reaches memory.
        if excess {
            return Err(inline_data_past_upload().into());
        }
        Ok(())
    }
    /// Whether an upload writes its data as it arrives, as the hardware
    /// does: a linear single-line upload, whose bytes are contiguous. A
    /// guest may read the written part before sending the rest; Mario Kart
    /// World places a compute QMD at the start of a 4 KiB upload and
    /// dispatches it after 256 bytes.
    fn streams(upload: &InlineUpload) -> bool {
        upload.surface.linear && upload.line_count == 1
    }
    /// Writes the data a streaming upload received from `start`.
    fn write_linear<S: TransferSink>(&self, start: usize, sink: &mut S) -> Result<(), S::Error> {
        let upload = self.upload.as_ref().unwrap();
        let end = self.filled.min(upload.line_length as usize);
        if !Self::streams(upload) || start >= end {
            return Ok(());
        }
        sink.write(
            upload.surface.address.wrapping_add(start as u64),
            &self.data[start..end],
            true,
        )
    }
    fn finish<S: TransferSink>(&mut self, sink: &mut S) -> Result<(), S::Error> {
        let upload = self.upload.as_ref().unwrap();
        let surface = &upload.surface;
        if Self::streams(upload) {
            // `load` wrote the data as it arrived.
        } else if !surface.linear && sink.inline_texture(upload, &self.data)? {
            // This early return leaves the upload armed for subsequent loads.
            return Ok(());
        } else {
            let pitch = (upload.line_length as usize + 3) & !3;
            let mut memory_surface = surface.clone();
            // Inline's byte-copy fallback addresses the first Z GOB only.
            memory_surface.gob_z = 1;
            // An upload with no bytes builds no layout, so it reports no layout error.
            if upload.line_length > 0 && upload.line_count > 0 {
                let addressing = memory_surface.addressing()?;
                for y in 0..upload.line_count {
                    let mut x = 0;
                    while x < upload.line_length {
                        let count = if (surface.x + x) & 15 == 0 && upload.line_length - x >= 16 {
                            16
                        } else {
                            1
                        };
                        let offset = addressing.offset(surface.x + x, surface.y + y)?;
                        let address = surface.address.wrapping_add(offset as u64);
                        let src = y as usize * pitch + x as usize;
                        sink.write(address, &self.data[src..src + count as usize], false)?;
                        x += count;
                    }
                }
            }
        }
        sink.advance_sequence();
        self.upload = None;
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn inline_data_past_upload() -> TransferError {
    TransferError::Unsupported("inline data past its upload")
}

#[derive(Clone, Debug)]
pub(crate) struct DmaCopy {
    pub source: CopySurface,
    pub destination: CopySurface,
    pub width: u32,
    pub height: u32,
    pub remap: Option<ComponentRemap>,
}
#[derive(Clone, Debug)]
pub(crate) struct ComponentRemap {
    pub component_size: u32,
    pub source_components: u32,
    pub destination_components: u32,
    pub mapping: [u32; 4],
    pub constants: [u32; 2],
}
impl ComponentRemap {
    /// Whether each destination component takes the source component of
    /// its own index.
    pub(crate) fn identity(&self) -> bool {
        self.mapping[..self.destination_components as usize]
            .iter()
            .enumerate()
            .all(|(i, &v)| v == i as u32)
    }
}
pub(crate) struct DmaEngine {
    registers: crate::RegisterState,
    architecture: crate::GpuArchitecture,
}
impl DmaEngine {
    pub(crate) fn new(architecture: crate::GpuArchitecture) -> Self {
        Self {
            registers: crate::RegisterState::new_unshadowed(0x3800),
            architecture,
        }
    }
    fn validate_method(&self, offset: u32, value: u32) -> Result<(), TransferError> {
        match self.architecture {
            crate::GpuArchitecture::Maxwell => Ok(()),
            crate::GpuArchitecture::Ampere => copy_class::admit(offset, value),
        }
    }
    pub(crate) fn read(&self, offset: u32) -> Result<u32, TransferError> {
        self.registers.read(offset).map_err(Into::into)
    }
    /// Store a register that does not perform a memory operation.
    pub(crate) fn write_register(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<bool, TransferError> {
        self.validate_method(offset, value)?;
        if offset == 0x300 {
            return Ok(false);
        }
        self.store(offset, value)?;
        Ok(true)
    }
    /// Stores a method's value, and on Switch 2 the 32-bit origins a packed
    /// origin sets.
    fn store(&mut self, offset: u32, value: u32) -> Result<(), crate::RegisterError> {
        self.registers.write(offset, value)?;
        if self.architecture == crate::GpuArchitecture::Ampere
            && let Some(origins) = copy_class::packed_origin(offset, value)
        {
            for (origin, value) in origins {
                self.registers.write(origin, value)?;
            }
        }
        Ok(())
    }
    pub(crate) fn write<S: TransferSink>(
        &mut self,
        offset: u32,
        value: u32,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        self.validate_method(offset, value)?;
        if offset == 0x300 && self.architecture == crate::GpuArchitecture::Ampere {
            // Decoding checks every field before the launch has an effect.
            let launch = copy_class::Launch::decode(&self.registers, value, self.remap())?;
            return copy_class::run(launch, sink);
        }
        self.store(offset, value).map_err(TransferError::from)?;
        if offset == 0x300 {
            self.copy(value, sink)?;
            let semaphore = (value >> 3) & 3;
            if semaphore != 0 {
                let r = &self.registers;
                // Maxwell semaphore addresses use all upper-register bits.
                sink.semaphore(TransferRelease {
                    address: u64::from(register(r, 0x240)) << 32 | u64::from(register(r, 0x244)),
                    payload: u64::from(register(r, 0x248)),
                    structure: if semaphore == 1 {
                        crate::report_semaphore::Structure::OneWord
                    } else {
                        crate::report_semaphore::Structure::FourWords
                    },
                    reduction: None,
                })?;
            }
        }
        Ok(())
    }
    fn remap(&self) -> ComponentRemap {
        let r = &self.registers;
        let word = register(r, 0x708);
        ComponentRemap {
            component_size: ((word >> 16) & 3) + 1,
            source_components: ((word >> 20) & 3) + 1,
            destination_components: ((word >> 24) & 3) + 1,
            mapping: std::array::from_fn(|i| (word >> (i * 4)) & 7),
            constants: [register(r, 0x700), register(r, 0x704)],
        }
    }
    fn surface(&self, base: u32, address: u64, pitch: u32, linear: bool, bpp: u32) -> CopySurface {
        let r = &self.registers;
        CopySurface {
            address,
            width: register(r, base + 4),
            height: register(r, base + 8),
            depth: register(r, base + 12),
            pitch: pitch as i32,
            linear,
            gob_y: 1 << ((register(r, base) >> 4) & 15),
            gob_z: 1 << ((register(r, base) >> 8) & 15),
            gob: self.architecture.gob_arrangement(),
            x: if linear {
                0
            } else {
                register(r, base + 20) & 0xffff
            },
            y: if linear {
                0
            } else {
                register(r, base + 20) >> 16
            },
            bytes_per_pixel: bpp,
        }
    }
    fn copy<S: TransferSink>(&self, flags: u32, sink: &mut S) -> Result<(), S::Error> {
        let r = &self.registers;
        let width = register(r, 0x418);
        if width == 0 {
            return Ok(());
        }
        let source = gpu_address(r, 0x400, self.architecture);
        let destination = gpu_address(r, 0x408, self.architecture);
        sink.prepare_dma()?;
        let remap = if flags & 0x400 != 0 {
            Some(self.remap())
        } else {
            None
        };
        if flags & 0x200 != 0 {
            let height = register(r, 0x41c);
            if height == 0 {
                return Ok(());
            }
            let src_bpp = remap
                .as_ref()
                .map_or(1, |m| m.component_size * m.source_components);
            let dst_bpp = remap
                .as_ref()
                .map_or(1, |m| m.component_size * m.destination_components);
            let copy = DmaCopy {
                source: self.surface(
                    0x728,
                    source,
                    register(r, 0x410),
                    flags & 0x80 != 0,
                    src_bpp,
                ),
                destination: self.surface(
                    0x70c,
                    destination,
                    register(r, 0x414),
                    flags & 0x100 != 0,
                    dst_bpp,
                ),
                width,
                height,
                remap,
            };
            if sink.dma_texture(&copy)? {
                return Ok(());
            }
            self.copy_rectangle(&copy, sink)?;
        } else if remap.as_ref().is_some_and(|m| {
            m.mapping == [4; 4]
                && m.source_components == 1
                && m.destination_components == 1
                && m.component_size == 4
        }) {
            let size = width as usize * 4;
            sink.clear_buffer(destination, size, remap.unwrap().constants[0])?;
        } else {
            let size = width as usize;
            let src_pitch = sink.kind_at(source)?.is_pitch();
            let dst_pitch = sink.kind_at(destination)?.is_pitch();
            if src_pitch == dst_pitch {
                sink.copy_buffer(source, destination, size, None)?;
            } else {
                let unit = if (source | destination | u64::from(width)) & 15 == 0 {
                    16
                } else {
                    1
                };
                let mut bytes = [0; 16];
                for offset in (0..size).step_by(unit) {
                    let src = source + offset as u64;
                    let dst = destination + offset as u64;
                    sink.read(
                        if src_pitch { src } else { gob_address(src) },
                        &mut bytes[..unit],
                    )?;
                    sink.write(
                        if dst_pitch { dst } else { gob_address(dst) },
                        &bytes[..unit],
                        false,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn copy_rectangle<S: TransferSink>(
        &self,
        copy: &DmaCopy,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        let src_addressing = copy.source.addressing()?;
        let src_span = copy
            .source
            .range(&src_addressing, copy.width, copy.height)?;
        let dst_addressing = copy.destination.addressing()?;
        let dst_span = copy
            .destination
            .range(&dst_addressing, copy.width, copy.height)?;
        let mut source = allocate(src_span.size)?;
        let mut destination = allocate(dst_span.size)?;
        sink.read(
            copy.source.address.wrapping_add(src_span.start as u64),
            &mut source,
        )?;
        let dst_address = copy.destination.address.wrapping_add(dst_span.start as u64);
        let identity = copy.remap.as_ref().is_none_or(ComponentRemap::identity);
        if identity
            && copy.source.is_complete(copy.width, copy.height)
            && copy.destination.is_complete(copy.width, copy.height)
            && (copy.source.linear || !copy.destination.linear)
            && src_addressing.layout == dst_addressing.layout
        {
            return sink.write(dst_address, &source, false);
        }

        sink.read_untracked(dst_address, &mut destination)?;
        let staged_source = rectangle::StagedSurface::new(&copy.source, src_addressing, src_span);
        let staged_destination =
            rectangle::StagedSurface::new(&copy.destination, dst_addressing, dst_span);
        rectangle::copy(
            copy,
            &source,
            &mut destination,
            &staged_source,
            &staged_destination,
        )?;
        sink.write(dst_address, &destination, false)
    }
}
fn gob_address(address: u64) -> u64 {
    (address & !0x1f0)
        | ((address & 0x40) >> 2)
        | ((address & 0x10) << 1)
        | ((address & 0x180) >> 1)
        | ((address & 0x20) << 3)
}

#[derive(Clone, Debug)]
pub(crate) struct TwodSurface {
    pub surface: CopySurface,
    pub format: u32,
    pub memory_layout: u32,
}
#[derive(Clone, Debug)]
pub(crate) struct TwodBlit {
    pub source: TwodSurface,
    pub destination: TwodSurface,
    pub source_region: [i32; 4],
    pub destination_region: [i32; 4],
    pub linear_filter: bool,
}
pub(crate) struct TwodEngine {
    registers: crate::RegisterState,
    architecture: crate::GpuArchitecture,
}
impl TwodEngine {
    pub(crate) fn new(architecture: crate::GpuArchitecture) -> Self {
        Self {
            registers: Self::initial_registers(),
            architecture,
        }
    }
    /// A 2D channel's registers before its first method.
    pub(crate) fn initial_registers() -> crate::RegisterState {
        crate::RegisterState::new_unshadowed(0x3800)
    }
    pub(crate) fn registers(&self) -> &crate::RegisterState {
        &self.registers
    }
    pub(crate) fn read(&self, offset: u32) -> Result<u32, TransferError> {
        self.registers.read(offset).map_err(Into::into)
    }
    /// Store a register that does not perform a memory operation.
    pub(crate) fn write_register(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<bool, TransferError> {
        if self.architecture == crate::GpuArchitecture::Ampere {
            ampere_methods::admit_twod(offset, value)?;
        }
        if offset == 0x8dc {
            return Ok(false);
        }
        self.registers.write(offset, value)?;
        Ok(true)
    }
    pub(crate) fn write<S: TransferSink>(
        &mut self,
        offset: u32,
        value: u32,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        if self.architecture == crate::GpuArchitecture::Ampere {
            ampere_methods::admit_twod(offset, value)?;
        }
        self.registers
            .write(offset, value)
            .map_err(TransferError::from)?;
        if offset == 0x8dc {
            sink.blit(&self.blit())?;
        }
        Ok(())
    }
    fn surface(&self, base: u32) -> TwodSurface {
        let r = &self.registers;
        TwodSurface {
            format: register(r, base),
            memory_layout: register(r, base + 8),
            surface: CopySurface {
                address: u64::from(register(r, base + 32)) << 32
                    | u64::from(register(r, base + 36)),
                width: register(r, base + 24),
                height: register(r, base + 28),
                depth: register(r, base + 12),
                pitch: register(r, base + 20) as i32,
                linear: register(r, base + 4) & 1 != 0,
                gob_y: 1 << ((register(r, base + 8) >> 4) & 15),
                gob_z: 1 << ((register(r, base + 8) >> 8) & 15),
                gob: self.architecture.gob_arrangement(),
                x: 0,
                y: 0,
                bytes_per_pixel: 1,
            },
        }
    }
    fn blit(&self) -> TwodBlit {
        let r = &self.registers;
        let fixed =
            |low, high| ((register(r, high) as i32 as i64) << 32) | i64::from(register(r, low));
        let dx = fixed(0x8c0, 0x8c4);
        let dy = fixed(0x8c8, 0x8cc);
        let mut x = fixed(0x8d0, 0x8d4);
        let mut y = fixed(0x8d8, 0x8dc);
        if register(r, 0x88c) & 1 != 0 {
            x = x.wrapping_sub((dx >> 33) << 32);
            y = y.wrapping_sub((dy >> 33) << 32);
        }
        let sx = (x >> 32) as i32;
        let sy = (y >> 32) as i32;
        let width = register(r, 0x8b8);
        let height = register(r, 0x8bc);
        let ex = sx.wrapping_add(
            (dx.wrapping_mul(i64::from(width))
                .wrapping_add(i64::from(u32::MAX))
                >> 32) as i32,
        );
        let ey = sy.wrapping_add(
            (dy.wrapping_mul(i64::from(height))
                .wrapping_add(i64::from(u32::MAX))
                >> 32) as i32,
        );
        let tx = register(r, 0x8b0) as i32;
        let ty = register(r, 0x8b4) as i32;
        TwodBlit {
            source: self.surface(0x230),
            destination: self.surface(0x200),
            source_region: [sx, sy, ex, ey],
            destination_region: [
                tx,
                ty,
                tx.wrapping_add(width as i32),
                ty.wrapping_add(height as i32),
            ],
            linear_filter: register(r, 0x88c) & 0x10 != 0,
        }
    }
}
