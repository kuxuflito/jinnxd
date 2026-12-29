//! Switch 2 admission of the inline-to-memory (`0xa140`) and 2D (`0x902d`)
//! classes, with the field layouts of NVIDIA's `cla140.h` and `cl902d.h`.
//!
//! Both engines store their registers and act on their launch methods only.
//! A method whose effect they would leave out fails here instead. Switch 1
//! keeps storing every method.

use super::{AMPERE_ADDRESS_UPPER_MASK, TransferError, register};
use crate::RegisterState;
use crate::threed_registers::render_enable_override;

/// Render enable mode that renders unconditionally.
const RENDER_ENABLE_TRUE: u32 = 1;

/// Block size heights and depths up to 32 GOBs (log2 5).
const BLOCK_THIRTYTWO_GOBS: u32 = 5;

fn unsupported(offset: u32, value: u32) -> TransferError {
    TransferError::UnsupportedMethod { offset, value }
}

const INLINE_NO_OPERATION: u32 = 0x100;
const INLINE_SET_NOTIFY_A: u32 = 0x104;
const INLINE_SET_NOTIFY_B: u32 = 0x108;
const INLINE_SET_GLOBAL_RENDER_ENABLE_A: u32 = 0x130;
const INLINE_SET_GLOBAL_RENDER_ENABLE_B: u32 = 0x134;
const INLINE_SET_GLOBAL_RENDER_ENABLE_C: u32 = 0x138;
const INLINE_LINE_LENGTH_IN: u32 = 0x180;
const INLINE_OFFSET_OUT_UPPER: u32 = 0x188;
const INLINE_SET_DST_BLOCK_SIZE: u32 = 0x194;
const INLINE_SET_DST_LAYER: u32 = 0x1a4;
const INLINE_SET_DST_ORIGIN_SAMPLES_Y: u32 = 0x1ac;
const INLINE_LAUNCH_DMA: u32 = 0x1b0;
const INLINE_LOAD_INLINE_DATA: u32 = 0x1b4;
const INLINE_SET_I2M_SEMAPHORE_A: u32 = 0x1dc;
const INLINE_SET_I2M_SEMAPHORE_C: u32 = 0x1e4;
const INLINE_SET_I2M_SPARE_NOOP00: u32 = 0x1f0;
const INLINE_SET_I2M_SPARE_NOOP03: u32 = 0x1fc;
const INLINE_SET_RENDER_ENABLE_A: u32 = 0x1550;
const INLINE_SET_RENDER_ENABLE_B: u32 = 0x1554;
const INLINE_SET_RENDER_ENABLE_C: u32 = 0x1558;
const INLINE_SET_RENDER_ENABLE_OVERRIDE: u32 = 0x1944;
const INLINE_SET_MME_SHADOW_SCRATCH: u32 = 0x3400;
const INLINE_SET_MME_SHADOW_SCRATCH_END: u32 = 0x37fc;

/// `LAUNCH_DMA` fields: pitch destination (bit 0), the reduction format
/// (3:2) and operation (15:13), which apply only to an enabled reduction,
/// the completion type (5:4), `SYSMEMBAR_DISABLE` (bit 6) and the semaphore
/// structure size (bit 12), which applies only to a release.
const INLINE_LAUNCH_FIELDS: u32 = 1 | 0xc | 0x30 | (1 << 6) | (1 << 12) | (0x7 << 13);
const INLINE_COMPLETION_TYPE_SHIFT: u32 = 4;
const INLINE_COMPLETION_TYPE: u32 = 3 << INLINE_COMPLETION_TYPE_SHIFT;
/// Completion types without a release: flush disabled and flush only. A
/// flush needs no action, because the engine writes guest memory directly.
const INLINE_COMPLETION_FLUSH_ONLY: u32 = 1;
const INLINE_DST_MEMORY_LAYOUT_PITCH: u32 = 1;
/// `SET_DST_BLOCK_SIZE` width (3:0), height (7:4) and depth (11:8).
const INLINE_BLOCK_SIZE_FIELDS: u32 = 0xfff;

/// Admits an inline-to-memory class method before it is stored. Launch
/// fields are checked when the launch is decoded.
pub(super) fn admit_inline(offset: u32, value: u32) -> Result<(), TransferError> {
    match offset {
        // Notify addresses only apply to `NOTIFY`, render enable addresses
        // and semaphore registers only to modes and completions that fail.
        INLINE_NO_OPERATION
        | INLINE_SET_NOTIFY_A
        | INLINE_SET_NOTIFY_B
        | INLINE_SET_GLOBAL_RENDER_ENABLE_A
        | INLINE_SET_GLOBAL_RENDER_ENABLE_B
        | INLINE_LINE_LENGTH_IN..=INLINE_SET_DST_ORIGIN_SAMPLES_Y
        | INLINE_LAUNCH_DMA
        | INLINE_LOAD_INLINE_DATA
        | INLINE_SET_I2M_SEMAPHORE_A..=INLINE_SET_I2M_SEMAPHORE_C
        | INLINE_SET_I2M_SPARE_NOOP00..=INLINE_SET_I2M_SPARE_NOOP03
        | INLINE_SET_RENDER_ENABLE_A
        | INLINE_SET_RENDER_ENABLE_B
        | INLINE_SET_MME_SHADOW_SCRATCH..=INLINE_SET_MME_SHADOW_SCRATCH_END => Ok(()),
        INLINE_SET_GLOBAL_RENDER_ENABLE_C | INLINE_SET_RENDER_ENABLE_C
            if value == RENDER_ENABLE_TRUE =>
        {
            Ok(())
        }
        INLINE_SET_RENDER_ENABLE_OVERRIDE
            if render_enable_override::renders_unconditioned(value) =>
        {
            Ok(())
        }
        // Among others: notifies, waits for idle, performance monitor and
        // instrumentation methods, and Falcon methods.
        _ => Err(unsupported(offset, value)),
    }
}

/// Checks a launch and the registers it uses. Releases, reductions and
/// interrupts fail. A block-linear destination addresses its first layer.
pub(super) fn admit_inline_launch(r: &RegisterState, value: u32) -> Result<(), TransferError> {
    let completion = (value & INLINE_COMPLETION_TYPE) >> INLINE_COMPLETION_TYPE_SHIFT;
    if value & !INLINE_LAUNCH_FIELDS != 0 || completion > INLINE_COMPLETION_FLUSH_ONLY {
        return Err(unsupported(INLINE_LAUNCH_DMA, value));
    }
    let upper = register(r, INLINE_OFFSET_OUT_UPPER);
    if upper > AMPERE_ADDRESS_UPPER_MASK {
        return Err(unsupported(INLINE_OFFSET_OUT_UPPER, upper));
    }
    if value & INLINE_DST_MEMORY_LAYOUT_PITCH != 0 {
        return Ok(());
    }
    let block = register(r, INLINE_SET_DST_BLOCK_SIZE);
    if block & !INLINE_BLOCK_SIZE_FIELDS != 0
        || block & 15 != 0
        || (block >> 4) & 15 > BLOCK_THIRTYTWO_GOBS
        || block >> 8 > BLOCK_THIRTYTWO_GOBS
    {
        return Err(unsupported(INLINE_SET_DST_BLOCK_SIZE, block));
    }
    let layer = register(r, INLINE_SET_DST_LAYER);
    if layer != 0 {
        return Err(unsupported(INLINE_SET_DST_LAYER, layer));
    }
    Ok(())
}

const TWOD_NO_OPERATION: u32 = 0x100;
const TWOD_SET_NOTIFY_A: u32 = 0x104;
const TWOD_SET_NOTIFY_B: u32 = 0x108;
const TWOD_SET_GLOBAL_RENDER_ENABLE_A: u32 = 0x130;
const TWOD_SET_GLOBAL_RENDER_ENABLE_B: u32 = 0x134;
const TWOD_SET_GLOBAL_RENDER_ENABLE_C: u32 = 0x138;
/// Destination registers from 0x200 and source registers from 0x230, each
/// at the same offsets from its base.
const TWOD_DST: u32 = 0x200;
const TWOD_SRC: u32 = 0x230;
const TWOD_FORMAT: u32 = 0;
const TWOD_MEMORY_LAYOUT: u32 = 4;
const TWOD_BLOCK_SIZE: u32 = 8;
const TWOD_DEPTH: u32 = 0xc;
/// The destination's `SET_DST_LAYER`; the source has no layer.
const TWOD_DST_LAYER: u32 = 0x210;
const TWOD_PITCH: u32 = 0x14;
const TWOD_WIDTH: u32 = 0x18;
const TWOD_HEIGHT: u32 = 0x1c;
const TWOD_OFFSET_UPPER: u32 = 0x20;
const TWOD_OFFSET_LOWER: u32 = 0x24;
const TWOD_SURFACES_END: u32 = TWOD_SRC + TWOD_OFFSET_LOWER;
const TWOD_FLUSH_AND_INVALIDATE_ROP_MINI_CACHE: u32 = 0x228;
const TWOD_SET_SPARE_NOOP06: u32 = 0x22c;
const TWOD_INVALIDATE_TEXTURE_DATA_CACHE: u32 = 0x240;
const TWOD_SET_PIXELS_FROM_MEMORY_SECTOR_PROMOTION: u32 = 0x258;
const TWOD_SET_SPARE_NOOP12: u32 = 0x25c;
const TWOD_SET_NUM_PROCESSING_CLUSTERS: u32 = 0x260;
const TWOD_SET_RENDER_ENABLE_A: u32 = 0x264;
const TWOD_SET_RENDER_ENABLE_B: u32 = 0x268;
const TWOD_SET_RENDER_ENABLE_C: u32 = 0x26c;
const TWOD_SET_SPARE_NOOP08: u32 = 0x270;
const TWOD_SET_SPARE_NOOP07: u32 = 0x27c;
const TWOD_SET_CLIP_X0: u32 = 0x280;
const TWOD_SET_CLIP_HEIGHT: u32 = 0x28c;
const TWOD_SET_CLIP_ENABLE: u32 = 0x290;
const TWOD_SET_COLOR_KEY_FORMAT: u32 = 0x294;
const TWOD_SET_COLOR_KEY: u32 = 0x298;
const TWOD_SET_COLOR_KEY_ENABLE: u32 = 0x29c;
const TWOD_SET_ROP: u32 = 0x2a0;
const TWOD_SET_BETA4: u32 = 0x2a8;
const TWOD_SET_OPERATION: u32 = 0x2ac;
const TWOD_SET_PATTERN_OFFSET: u32 = 0x2b0;
const TWOD_SET_PATTERN_SELECT: u32 = 0x2b4;
const TWOD_SET_DST_COLOR_RENDER_TO_ZETA_SURFACE: u32 = 0x2b8;
/// `SET_DST_COLOR_RENDER_TO_ZETA_SURFACE.V`, the method's one field.
const RENDER_TO_ZETA_SURFACE_TRUE: u32 = 1;
const TWOD_SET_SPARE_NOOP04: u32 = 0x2bc;
const TWOD_SET_SPARE_NOOP02: u32 = 0x2d0;
const TWOD_SET_COMPRESSION: u32 = 0x2d4;
/// `SET_COMPRESSION.ENABLE`, the method's one field.
const COMPRESSION_ENABLE: u32 = 1;
const TWOD_SET_SPARE_NOOP09: u32 = 0x2d8;
const TWOD_SET_RENDER_ENABLE_OVERRIDE: u32 = 0x2dc;
const TWOD_SET_PIXELS_FROM_MEMORY_DIRECTION: u32 = 0x2e0;
const TWOD_SET_SPARE_NOOP10: u32 = 0x2e4;
const TWOD_SET_MONOCHROME_PATTERN_COLOR_FORMAT: u32 = 0x2e8;
const TWOD_SET_MONOCHROME_PATTERN1: u32 = 0x2fc;
const TWOD_SET_RENDER_SOLID_PRIM_COLOR0: u32 = 0x540;
const TWOD_SET_RENDER_SOLID_PRIM_COLOR3: u32 = 0x54c;
const TWOD_RENDER_SOLID_PRIM_MODE: u32 = 0x580;
const TWOD_SET_RENDER_SOLID_LINE_TIE_BREAK_BITS: u32 = 0x58c;
const TWOD_SET_PIXELS_FROM_CPU_DATA_TYPE: u32 = 0x800;
const TWOD_SET_PIXELS_FROM_CPU_MONO_OPACITY: u32 = 0x81c;
const TWOD_SET_PIXELS_FROM_CPU_SRC_WIDTH: u32 = 0x838;
const TWOD_SET_PIXELS_FROM_CPU_DST_Y0_INT: u32 = 0x85c;
const TWOD_SET_BIG_ENDIAN_CONTROL: u32 = 0x870;
const TWOD_SET_PIXELS_FROM_MEMORY_BLOCK_SHAPE: u32 = 0x880;
const TWOD_SET_PIXELS_FROM_MEMORY_CORRAL_SIZE: u32 = 0x884;
const TWOD_SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP: u32 = 0x888;
const TWOD_SET_PIXELS_FROM_MEMORY_SAMPLE_MODE: u32 = 0x88c;
const TWOD_SET_PIXELS_FROM_MEMORY_DST_X0: u32 = 0x8b0;
const TWOD_PIXELS_FROM_MEMORY_SRC_Y0_INT: u32 = 0x8dc;

/// `SET_OPERATION` value the blit performs: a plain source copy.
const TWOD_OPERATION_SRCCOPY: u32 = 3;
/// `SET_PIXELS_FROM_MEMORY_SAMPLE_MODE` origin (bit 0) and filter (bit 4).
const TWOD_SAMPLE_MODE_FIELDS: u32 = 0x11;
/// `SET_*_MEMORY_LAYOUT` values: block-linear (0) or pitch (1).
const TWOD_MEMORY_LAYOUT_PITCH: u32 = 1;
/// `SET_*_BLOCK_SIZE` height (6:4) and depth (10:8).
const TWOD_BLOCK_SIZE_FIELDS: u32 = 0x770;

/// Admits a 2D class method before it is stored. The blit uses the surface,
/// region and sample registers; the other accepted registers are performance
/// hints, cache maintenance the tracked caches make redundant, or state that
/// only methods failing here would use.
pub(super) fn admit_twod(offset: u32, value: u32) -> Result<(), TransferError> {
    match offset {
        TWOD_NO_OPERATION
        | TWOD_SET_NOTIFY_A
        | TWOD_SET_NOTIFY_B
        | TWOD_SET_GLOBAL_RENDER_ENABLE_A
        | TWOD_SET_GLOBAL_RENDER_ENABLE_B
        | TWOD_FLUSH_AND_INVALIDATE_ROP_MINI_CACHE
        | TWOD_SET_SPARE_NOOP06
        | TWOD_INVALIDATE_TEXTURE_DATA_CACHE
        | TWOD_SET_PIXELS_FROM_MEMORY_SECTOR_PROMOTION
        | TWOD_SET_SPARE_NOOP12
        | TWOD_SET_NUM_PROCESSING_CLUSTERS
        | TWOD_SET_RENDER_ENABLE_A
        | TWOD_SET_RENDER_ENABLE_B
        | TWOD_SET_SPARE_NOOP08..=TWOD_SET_SPARE_NOOP07
        | TWOD_SET_CLIP_X0..=TWOD_SET_CLIP_HEIGHT
        | TWOD_SET_COLOR_KEY_FORMAT
        | TWOD_SET_COLOR_KEY
        | TWOD_SET_ROP..=TWOD_SET_BETA4
        | TWOD_SET_PATTERN_OFFSET
        | TWOD_SET_PATTERN_SELECT
        | TWOD_SET_SPARE_NOOP04..=TWOD_SET_SPARE_NOOP02
        | TWOD_SET_SPARE_NOOP09
        | TWOD_SET_PIXELS_FROM_MEMORY_DIRECTION
        | TWOD_SET_SPARE_NOOP10
        | TWOD_SET_MONOCHROME_PATTERN_COLOR_FORMAT..=TWOD_SET_MONOCHROME_PATTERN1
        | TWOD_SET_RENDER_SOLID_PRIM_COLOR0..=TWOD_SET_RENDER_SOLID_PRIM_COLOR3
        | TWOD_RENDER_SOLID_PRIM_MODE..=TWOD_SET_RENDER_SOLID_LINE_TIE_BREAK_BITS
        | TWOD_SET_PIXELS_FROM_CPU_DATA_TYPE..=TWOD_SET_PIXELS_FROM_CPU_MONO_OPACITY
        | TWOD_SET_PIXELS_FROM_CPU_SRC_WIDTH..=TWOD_SET_PIXELS_FROM_CPU_DST_Y0_INT
        | TWOD_SET_BIG_ENDIAN_CONTROL
        | TWOD_SET_PIXELS_FROM_MEMORY_BLOCK_SHAPE
        | TWOD_SET_PIXELS_FROM_MEMORY_CORRAL_SIZE
        | TWOD_SET_PIXELS_FROM_MEMORY_DST_X0..=TWOD_PIXELS_FROM_MEMORY_SRC_Y0_INT => Ok(()),
        TWOD_SET_GLOBAL_RENDER_ENABLE_C | TWOD_SET_RENDER_ENABLE_C
            if value == RENDER_ENABLE_TRUE =>
        {
            Ok(())
        }
        TWOD_SET_RENDER_ENABLE_OVERRIDE if render_enable_override::renders_unconditioned(value) => {
            Ok(())
        }
        TWOD_SET_OPERATION if value == TWOD_OPERATION_SRCCOPY => Ok(()),
        TWOD_SET_PIXELS_FROM_MEMORY_SAMPLE_MODE if value & !TWOD_SAMPLE_MODE_FIELDS == 0 => Ok(()),
        // Compression permits lossless destination storage. jinnxd keeps the
        // same pixels in uncompressed guest backing, so the enable bit needs
        // no action.
        TWOD_SET_COMPRESSION if value <= COMPRESSION_ENABLE => Ok(()),
        // A depth destination takes the bits of the destination color format.
        // jinnxd reads depth surfaces everywhere with the color block-linear
        // layout and stores them uncompressed, so the color bits read back as
        // the depth surface's values; the console's depth layout and
        // compression do not apply. The 3D class admits only 0 for its
        // render-to-depth method: a color render target over a depth surface
        // goes through the render target path, which is unverified for it.
        TWOD_SET_DST_COLOR_RENDER_TO_ZETA_SURFACE if value <= RENDER_TO_ZETA_SURFACE_TRUE => Ok(()),
        // Clipping, color keys and overlap-safe blits change the result; the
        // blit has none.
        TWOD_SET_CLIP_ENABLE
        | TWOD_SET_COLOR_KEY_ENABLE
        | TWOD_SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP
        | TWOD_DST_LAYER
            if value == 0 =>
        {
            Ok(())
        }
        TWOD_DST..=TWOD_SURFACES_END => admit_twod_surface(offset, value),
        // Among others: notifies, waits for idle, macro uploads and macro
        // memory methods, solid primitive and CPU pixel data, performance
        // monitor and Falcon methods.
        _ => Err(unsupported(offset, value)),
    }
}

/// Admits a destination or source surface register.
fn admit_twod_surface(offset: u32, value: u32) -> Result<(), TransferError> {
    let base = if offset >= TWOD_SRC {
        TWOD_SRC
    } else {
        TWOD_DST
    };
    let admitted = match offset - base {
        TWOD_FORMAT | TWOD_DEPTH | TWOD_PITCH | TWOD_WIDTH | TWOD_HEIGHT | TWOD_OFFSET_LOWER => {
            true
        }
        TWOD_MEMORY_LAYOUT => value <= TWOD_MEMORY_LAYOUT_PITCH,
        TWOD_BLOCK_SIZE => {
            value & !TWOD_BLOCK_SIZE_FIELDS == 0
                && (value >> 4) & 7 <= BLOCK_THIRTYTWO_GOBS
                && value >> 8 <= BLOCK_THIRTYTWO_GOBS
        }
        TWOD_OFFSET_UPPER => value <= AMPERE_ADDRESS_UPPER_MASK,
        _ => false,
    };
    if !admitted {
        return Err(unsupported(offset, value));
    }
    Ok(())
}
