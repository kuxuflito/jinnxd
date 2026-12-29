//! Switch 2 DMA Copy B (`0xc7b5`) methods and launches, decoded with the
//! field layout of NVIDIA's `clc7b5.h`.
//!
//! Every launch field is checked before the launch has an effect. Pitch
//! copies without remapping run as buffer copies, whose ends must use
//! pitch-kind mappings; remapped and block-linear copies go to a cached
//! texture when the DMA engine's texture copy applies, else are staged
//! through guest memory, and take each end's layout from the launch,
//! whatever its mapping kind. Block-linear addressing is the existing GOB layout of
//! `jinnxd_texture::SurfaceLayout`.

use super::{
    ComponentRemap, CopySurface, DmaCopy, TransferError, TransferRelease, TransferSink, allocate,
    gpu_address, rectangle, register,
};
use crate::report_semaphore::Structure;
use crate::semaphore::{Reduction, Signedness};
use crate::{GpuArchitecture, MappingKind, RegisterState};

const NOP: u32 = 0x100;
const SET_SEMAPHORE_A: u32 = 0x240;
const SET_SEMAPHORE_B: u32 = 0x244;
const SET_SEMAPHORE_PAYLOAD: u32 = 0x248;
const SET_SEMAPHORE_PAYLOAD_UPPER: u32 = 0x24c;
const SET_RENDER_ENABLE_A: u32 = 0x254;
const SET_RENDER_ENABLE_B: u32 = 0x258;
const SET_RENDER_ENABLE_C: u32 = 0x25c;
const SET_SRC_PHYS_MODE: u32 = 0x260;
const SET_DST_PHYS_MODE: u32 = 0x264;
const LAUNCH_DMA: u32 = 0x300;
const OFFSET_IN_UPPER: u32 = 0x400;
const OFFSET_IN_LOWER: u32 = 0x404;
const OFFSET_OUT_UPPER: u32 = 0x408;
const OFFSET_OUT_LOWER: u32 = 0x40c;
const PITCH_IN: u32 = 0x410;
const PITCH_OUT: u32 = 0x414;
const LINE_LENGTH_IN: u32 = 0x418;
const LINE_COUNT: u32 = 0x41c;
const SET_REMAP_CONST_A: u32 = 0x700;
const SET_REMAP_COMPONENTS: u32 = 0x708;
const SET_DST_BLOCK_SIZE: u32 = 0x70c;
const SET_DST_LAYER: u32 = 0x71c;
const SET_DST_ORIGIN: u32 = 0x720;
const SET_SRC_BLOCK_SIZE: u32 = 0x728;
const SET_SRC_LAYER: u32 = 0x738;
const SET_SRC_ORIGIN: u32 = 0x73c;
const SRC_ORIGIN_X: u32 = 0x744;
const DST_ORIGIN_X: u32 = 0x74c;
const DST_ORIGIN_Y: u32 = 0x750;

/// `SET_RENDER_ENABLE_C` mode that copies unconditionally.
const RENDER_ENABLE_TRUE: u32 = 1;

/// `LAUNCH_DMA` fields.
const DATA_TRANSFER_TYPE: u32 = 3;
const DATA_TRANSFER_NONE: u32 = 0;
const DATA_TRANSFER_PIPELINED: u32 = 1;
const DATA_TRANSFER_NON_PIPELINED: u32 = 2;
const FLUSH_ENABLE: u32 = 1 << 2;
const SEMAPHORE_TYPE_SHIFT: u32 = 3;
const SEMAPHORE_TYPE: u32 = 3 << SEMAPHORE_TYPE_SHIFT;
const SEMAPHORE_NONE: u32 = 0;
const SEMAPHORE_ONE_WORD: u32 = 1;
const SEMAPHORE_FOUR_WORD: u32 = 2;
const SRC_MEMORY_LAYOUT_PITCH: u32 = 1 << 7;
const DST_MEMORY_LAYOUT_PITCH: u32 = 1 << 8;
const MULTI_LINE_ENABLE: u32 = 1 << 9;
const REMAP_ENABLE: u32 = 1 << 10;
const SEMAPHORE_REDUCTION_SHIFT: u32 = 14;
const SEMAPHORE_REDUCTION: u32 = 0xf << SEMAPHORE_REDUCTION_SHIFT;
const SEMAPHORE_REDUCTION_UNSIGNED: u32 = 1 << 18;
const SEMAPHORE_REDUCTION_ENABLE: u32 = 1 << 19;
const FLUSH_TYPE_GL: u32 = 1 << 25;
const DISABLE_PLC: u32 = 1 << 26;
const SEMAPHORE_PAYLOAD_TWO_WORD: u32 = 1 << 27;
/// Fields a launch may set. The others select interrupts, disabled
/// read-modify-write, physical addresses, protected memory or reserved bits.
/// Flushes need no action: every copy's writes are visible to later reads
/// through guest memory or the caches' modified-range tracking. Pipelined
/// and non-pipelined transfers run in method order. PLC compression does not
/// apply to the pitch-kind memory copies use.
const LAUNCH_FIELDS: u32 = DATA_TRANSFER_TYPE
    | FLUSH_ENABLE
    | SEMAPHORE_TYPE
    | SRC_MEMORY_LAYOUT_PITCH
    | DST_MEMORY_LAYOUT_PITCH
    | MULTI_LINE_ENABLE
    | REMAP_ENABLE
    | SEMAPHORE_REDUCTION
    | SEMAPHORE_REDUCTION_UNSIGNED
    | SEMAPHORE_REDUCTION_ENABLE
    | FLUSH_TYPE_GL
    | DISABLE_PLC
    | SEMAPHORE_PAYLOAD_TWO_WORD;

/// `SET_*_BLOCK_SIZE` fields: width (3:0), height (7:4), depth (11:8) and
/// GOB height (15:12).
const BLOCK_SIZE_FIELDS: u32 = 0xffff;
const BLOCK_WIDTH_ONE_GOB: u32 = 0;
const BLOCK_THIRTYTWO_GOBS: u32 = 5;
const GOB_HEIGHT_FERMI_8: u32 = 1;

/// Remap selections: source components 0 to 3, then constant A (4),
/// constant B (5) and no write (6).
const REMAP_FROM_CONSTANT_A: u32 = 4;
const REMAP_NO_WRITE: u32 = 6;

/// Admits a method write before it is stored. Launch fields are checked when
/// the launch is decoded.
pub(super) fn admit(offset: u32, value: u32) -> Result<(), TransferError> {
    match offset {
        // The physical modes only apply to physical addresses, which launches
        // reject; render enable addresses only apply to conditional modes.
        NOP
        | SET_SEMAPHORE_B
        | SET_SEMAPHORE_PAYLOAD
        | SET_SEMAPHORE_PAYLOAD_UPPER
        | SET_RENDER_ENABLE_A
        | SET_RENDER_ENABLE_B
        | SET_SRC_PHYS_MODE
        | SET_DST_PHYS_MODE
        | LAUNCH_DMA
        | OFFSET_IN_LOWER
        | OFFSET_OUT_LOWER
        | PITCH_IN
        | PITCH_OUT
        | LINE_LENGTH_IN
        | LINE_COUNT
        | SET_REMAP_CONST_A..=SET_REMAP_COMPONENTS
        | SET_DST_BLOCK_SIZE..=SET_DST_LAYER
        | SET_SRC_BLOCK_SIZE..=SET_SRC_LAYER
        | SET_DST_ORIGIN
        | SET_SRC_ORIGIN
        | SRC_ORIGIN_X..=DST_ORIGIN_Y => Ok(()),
        SET_SEMAPHORE_A | OFFSET_IN_UPPER | OFFSET_OUT_UPPER
            if value <= super::AMPERE_ADDRESS_UPPER_MASK =>
        {
            Ok(())
        }
        SET_RENDER_ENABLE_C if value == RENDER_ENABLE_TRUE => Ok(()),
        // Among others: performance monitor triggers, monitored fences and
        // conditional copies.
        _ => Err(TransferError::UnsupportedMethod { offset, value }),
    }
}

/// The 32-bit origin registers a packed `SET_SRC_ORIGIN` or
/// `SET_DST_ORIGIN` write sets, with their values: X from bits 15:0 and Y
/// from bits 31:16. The class does not define how the packed and 32-bit
/// origins relate; the reference implementations read only the packed ones,
/// so a packed write sets the origin the launch reads.
pub(super) fn packed_origin(offset: u32, value: u32) -> Option<[(u32, u32); 2]> {
    let x = match offset {
        SET_SRC_ORIGIN => SRC_ORIGIN_X,
        SET_DST_ORIGIN => DST_ORIGIN_X,
        _ => return None,
    };
    Some([(x, value & 0xffff), (x + Side::ORIGIN_Y, value >> 16)])
}

/// A decoded `LAUNCH_DMA`.
pub(super) struct Launch {
    copy: Option<Transfer>,
    release: Option<TransferRelease>,
}
enum Transfer {
    /// Pitch lines copied without remapping, each one buffer range.
    Lines(Lines),
    /// A remapped or block-linear copy, into a cached texture or staged
    /// through guest memory.
    Staged(DmaCopy),
}
struct Lines {
    source: u64,
    destination: u64,
    length: u64,
    count: u32,
    source_pitch: i32,
    destination_pitch: i32,
}

/// One end of a copy and the registers that describe it.
struct Side {
    address: u32,
    pitch: u32,
    block_size: u32,
    origin_x: u32,
    pitch_layout: u32,
}
const SOURCE: Side = Side {
    address: OFFSET_IN_UPPER,
    pitch: PITCH_IN,
    block_size: SET_SRC_BLOCK_SIZE,
    origin_x: SRC_ORIGIN_X,
    pitch_layout: SRC_MEMORY_LAYOUT_PITCH,
};
const DESTINATION: Side = Side {
    address: OFFSET_OUT_UPPER,
    pitch: PITCH_OUT,
    block_size: SET_DST_BLOCK_SIZE,
    origin_x: DST_ORIGIN_X,
    pitch_layout: DST_MEMORY_LAYOUT_PITCH,
};
impl Side {
    /// Width, height, depth and layer follow the block size register.
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 8;
    const DEPTH: u32 = 12;
    const LAYER: u32 = 16;
    /// The Y origin follows the X origin.
    const ORIGIN_Y: u32 = 4;

    fn surface(
        &self,
        r: &RegisterState,
        launch: u32,
        bytes_per_pixel: u32,
    ) -> Result<CopySurface, TransferError> {
        let mut surface = CopySurface {
            address: gpu_address(r, self.address, GpuArchitecture::Ampere),
            width: register(r, self.block_size + Self::WIDTH),
            height: register(r, self.block_size + Self::HEIGHT),
            depth: register(r, self.block_size + Self::DEPTH),
            pitch: register(r, self.pitch) as i32,
            linear: true,
            gob_y: 1,
            gob_z: 1,
            gob: GpuArchitecture::Ampere.gob_arrangement(),
            x: 0,
            y: 0,
            bytes_per_pixel,
        };
        if launch & self.pitch_layout != 0 {
            return Ok(surface);
        }
        let block = register(r, self.block_size);
        let (width, height, depth, gob_height) = (
            block & 15,
            (block >> 4) & 15,
            (block >> 8) & 15,
            block >> 12,
        );
        if block & !BLOCK_SIZE_FIELDS != 0
            || width != BLOCK_WIDTH_ONE_GOB
            || height > BLOCK_THIRTYTWO_GOBS
            || depth > BLOCK_THIRTYTWO_GOBS
            || gob_height != GOB_HEIGHT_FERMI_8
        {
            return Err(TransferError::UnsupportedMethod {
                offset: self.block_size,
                value: block,
            });
        }
        // The layout addresses the first depth slice only.
        if register(r, self.block_size + Self::LAYER) != 0 {
            return Err(TransferError::Unsupported("block-linear copy layer"));
        }
        // Pixels of other sizes cross the GOB's sixteen-byte segments; how
        // the engine addresses their bytes is not established.
        if !bytes_per_pixel.is_power_of_two() {
            return Err(TransferError::Unsupported("block-linear copy pixel size"));
        }
        surface.linear = false;
        surface.gob_y = 1 << height;
        surface.gob_z = 1 << depth;
        surface.x = register(r, self.origin_x);
        surface.y = register(r, self.origin_x + Self::ORIGIN_Y);
        Ok(surface)
    }
}

impl Launch {
    pub(super) fn decode(
        r: &RegisterState,
        value: u32,
        remap: ComponentRemap,
    ) -> Result<Self, TransferError> {
        let unsupported = TransferError::UnsupportedMethod {
            offset: LAUNCH_DMA,
            value,
        };
        if value & !LAUNCH_FIELDS != 0 {
            return Err(unsupported);
        }
        let copy = match value & DATA_TRANSFER_TYPE {
            DATA_TRANSFER_NONE => None,
            DATA_TRANSFER_PIPELINED | DATA_TRANSFER_NON_PIPELINED => Self::copy(r, value, remap)?,
            _ => return Err(unsupported),
        };
        Ok(Self {
            copy,
            release: Self::release(r, value)?,
        })
    }

    fn copy(
        r: &RegisterState,
        value: u32,
        remap: ComponentRemap,
    ) -> Result<Option<Transfer>, TransferError> {
        let pitch = SRC_MEMORY_LAYOUT_PITCH | DST_MEMORY_LAYOUT_PITCH;
        let multi_line = value & MULTI_LINE_ENABLE != 0;
        // A single line has no geometry to address block-linear memory with.
        if !multi_line && value & pitch != pitch {
            return Err(TransferError::UnsupportedMethod {
                offset: LAUNCH_DMA,
                value,
            });
        }
        let remap = (value & REMAP_ENABLE != 0)
            .then(|| check_remap(remap))
            .transpose()?;
        let length = register(r, LINE_LENGTH_IN);
        let count = if multi_line {
            register(r, LINE_COUNT)
        } else {
            1
        };
        if length == 0 || count == 0 {
            return Ok(None);
        }
        let Some(remap) = remap else {
            if value & pitch == pitch {
                return Ok(Some(Transfer::Lines(Lines {
                    source: gpu_address(r, OFFSET_IN_UPPER, GpuArchitecture::Ampere),
                    destination: gpu_address(r, OFFSET_OUT_UPPER, GpuArchitecture::Ampere),
                    length: u64::from(length),
                    count,
                    source_pitch: register(r, PITCH_IN) as i32,
                    destination_pitch: register(r, PITCH_OUT) as i32,
                })));
            }
            // Without remapping, X counts bytes.
            return Ok(Some(Transfer::Staged(DmaCopy {
                source: SOURCE.surface(r, value, 1)?,
                destination: DESTINATION.surface(r, value, 1)?,
                width: length,
                height: count,
                remap: None,
            })));
        };
        let size = remap.component_size;
        Ok(Some(Transfer::Staged(DmaCopy {
            source: SOURCE.surface(r, value, size * remap.source_components)?,
            destination: DESTINATION.surface(r, value, size * remap.destination_components)?,
            width: length,
            height: count,
            remap: Some(remap),
        })))
    }

    fn release(r: &RegisterState, value: u32) -> Result<Option<TransferRelease>, TransferError> {
        let reduces = value & SEMAPHORE_REDUCTION_ENABLE != 0;
        let two_words = value & SEMAPHORE_PAYLOAD_TWO_WORD != 0;
        // A reduction updates one value; a four-word release also writes a
        // timestamp, and the order of the two is not defined.
        let structure = match (value & SEMAPHORE_TYPE) >> SEMAPHORE_TYPE_SHIFT {
            SEMAPHORE_NONE if !reduces => return Ok(None),
            SEMAPHORE_ONE_WORD if two_words => Structure::TwoWords,
            SEMAPHORE_ONE_WORD => Structure::OneWord,
            SEMAPHORE_FOUR_WORD if !reduces => Structure::FourWords,
            // Conditional interrupt releases, and reductions without a
            // one-word release.
            _ => {
                return Err(TransferError::UnsupportedMethod {
                    offset: LAUNCH_DMA,
                    value,
                });
            }
        };
        let reduction = if reduces {
            Some(reduction(value)?)
        } else {
            None
        };
        let address = gpu_address(r, SET_SEMAPHORE_A, GpuArchitecture::Ampere);
        // Semaphores are aligned to their size, as the Host requires.
        if !address.is_multiple_of(structure.bytes() as u64) {
            return Err(TransferError::Unsupported("unaligned copy semaphore"));
        }
        let mut payload = u64::from(register(r, SET_SEMAPHORE_PAYLOAD));
        if two_words {
            payload |= u64::from(register(r, SET_SEMAPHORE_PAYLOAD_UPPER)) << 32;
        }
        let release = TransferRelease {
            address,
            payload,
            structure,
            reduction,
        };
        // The memory system performs no 64-bit increment or decrement and no
        // signed 64-bit addition.
        release
            .semaphore_release()
            .map_err(|_| TransferError::UnsupportedMethod {
                offset: LAUNCH_DMA,
                value,
            })?;
        Ok(Some(release))
    }
}

/// The integer reductions. The float reductions (FADD, FMIN, FMAX) and the
/// invalid encodings fail: their rounding and NaN handling are not defined.
/// The Host enumeration, which the copy class reuses.
fn reduction(value: u32) -> Result<(Reduction, Signedness), TransferError> {
    let field = (value & SEMAPHORE_REDUCTION) >> SEMAPHORE_REDUCTION_SHIFT;
    let reduction =
        Reduction::ALL
            .get(field as usize)
            .copied()
            .ok_or(TransferError::UnsupportedMethod {
                offset: LAUNCH_DMA,
                value,
            })?;
    let signedness = if value & SEMAPHORE_REDUCTION_UNSIGNED == 0 {
        Signedness::Signed
    } else {
        Signedness::Unsigned
    };
    Ok((reduction, signedness))
}

/// Checks that each destination component selects an existing source
/// component, a constant or no write. Encoding 7 is undefined. The rectangle
/// copier moves whole source pixels for an identity mapping, so one between
/// pixels of different sizes fails.
fn check_remap(remap: ComponentRemap) -> Result<ComponentRemap, TransferError> {
    let defined = remap.mapping[..remap.destination_components as usize]
        .iter()
        .all(|&mapping| match mapping {
            0..REMAP_FROM_CONSTANT_A => mapping < remap.source_components,
            _ => mapping <= REMAP_NO_WRITE,
        });
    let resized_identity =
        remap.identity() && remap.source_components != remap.destination_components;
    if !defined || resized_identity {
        return Err(TransferError::Unsupported("copy remap component"));
    }
    Ok(remap)
}

/// Whether any destination component reads the source.
fn reads_source(remap: &ComponentRemap) -> bool {
    remap.mapping[..remap.destination_components as usize]
        .iter()
        .any(|&mapping| mapping < REMAP_FROM_CONSTANT_A)
}

/// Runs a decoded launch: its copy, then its release.
pub(super) fn run<S: TransferSink>(launch: Launch, sink: &mut S) -> Result<(), S::Error> {
    match &launch.copy {
        None => {}
        Some(Transfer::Lines(lines)) => copy_lines(lines, sink)?,
        Some(Transfer::Staged(copy)) => copy_staged(copy, sink)?,
    }
    if let Some(release) = launch.release {
        sink.semaphore(release)?;
    }
    Ok(())
}

/// Copies pitch lines as buffer ranges: one range when the lines are back
/// to back at both ends, else one per line.
fn copy_lines<S: TransferSink>(lines: &Lines, sink: &mut S) -> Result<(), S::Error> {
    sink.prepare_dma()?;
    let length = lines.length as i64;
    let packed =
        i64::from(lines.source_pitch) == length && i64::from(lines.destination_pitch) == length;
    if lines.count == 1 || packed {
        let size = lines.length * u64::from(lines.count);
        return copy_range(sink, lines.source, lines.destination, size);
    }
    for line in 0..i64::from(lines.count) {
        let offset = |pitch: i32| (line * i64::from(pitch)) as u64;
        copy_range(
            sink,
            lines.source.wrapping_add(offset(lines.source_pitch)),
            lines
                .destination
                .wrapping_add(offset(lines.destination_pitch)),
            lines.length,
        )?;
    }
    Ok(())
}

fn copy_range<S: TransferSink>(
    sink: &mut S,
    source: u64,
    destination: u64,
    size: u64,
) -> Result<(), S::Error> {
    // The renderer copies a range whose size fits its signed 32-bit size.
    if size > i32::MAX as u64 {
        return Err(TransferError::HostLimit.into());
    }
    sink.copy_buffer(source, destination, size as usize, Some(MappingKind::PITCH))
}

/// Copies a rectangle into the cached texture that holds the destination
/// when the DMA engine's texture copy applies, else through staged guest
/// memory. The staged destination is read tracked, so bytes the copy does
/// not write keep their latest value.
fn copy_staged<S: TransferSink>(copy: &DmaCopy, sink: &mut S) -> Result<(), S::Error> {
    let source_addressing = copy.source.addressing()?;
    let source_span = copy
        .source
        .range(&source_addressing, copy.width, copy.height)?;
    let destination_addressing = copy.destination.addressing()?;
    let destination_span =
        copy.destination
            .range(&destination_addressing, copy.width, copy.height)?;
    let source_address = copy.source.address.wrapping_add(source_span.start as u64);
    let destination_address = copy
        .destination
        .address
        .wrapping_add(destination_span.start as u64);
    // A remap of constants alone leaves the source unread.
    let source_read = copy.remap.as_ref().is_none_or(reads_source);
    let source_size = if source_read { source_span.size } else { 0 };
    sink.prepare_dma()?;
    if sink.dma_texture(copy)? {
        return Ok(());
    }
    let mut source = allocate(source_size)?;
    let mut destination = allocate(destination_span.size)?;
    if source_read {
        sink.read(source_address, &mut source)?;
    }
    sink.read(destination_address, &mut destination)?;
    rectangle::copy(
        copy,
        &source,
        &mut destination,
        &rectangle::StagedSurface::new(&copy.source, source_addressing, source_span),
        &rectangle::StagedSurface::new(&copy.destination, destination_addressing, destination_span),
    )?;
    sink.write(destination_address, &destination, false)
}
