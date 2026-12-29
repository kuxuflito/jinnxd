//! Ampere texture header storage fields, from NVIDIA's C797 texture header
//! definitions (`clc797tex.h`). Against the Maxwell header they add address
//! bit 48, a 17-bit width, height bit 16, depth bit 14 and pitch bit 21, and
//! name the low bits of a block-linear address word as reserved and GOB depth
//! offset fields.
use super::{Storage, TextureDescriptorError};
use crate::TextureTarget;

/// `HEADER_VERSION` values (word 2, bits 21 to 23).
const ONE_D_BUFFER: u32 = 0;
const PITCH_COLOR_KEY: u32 = 1;
const PITCH: u32 = 2;
const BLOCKLINEAR: u32 = 3;
const BLOCKLINEAR_COLOR_KEY: u32 = 4;

/// Address bits below the first that each header version stores.
const PITCH_ADDRESS_SHIFT: u32 = 5;
const BLOCKLINEAR_ADDRESS_SHIFT: u32 = 9;

/// `TEXTURE_TYPE` value of a buffer texture.
const TYPE_ONE_D_BUFFER: u8 = 6;

fn header_version(words: &[u32; 8]) -> u32 {
    (words[2] >> 21) & 7
}

fn unsupported(field: &'static str, value: u32) -> TextureDescriptorError {
    TextureDescriptorError::Unsupported { field, value }
}

/// The texture's first byte: address bits 31 to 0 in word 1, of which a
/// header stores only those above its storage alignment, and bits 48 to 32
/// in word 2.
pub(super) fn gpu_address(words: &[u32; 8]) -> u64 {
    let low_bits = match header_version(words) {
        ONE_D_BUFFER => 0,
        PITCH | PITCH_COLOR_KEY => PITCH_ADDRESS_SHIFT,
        _ => BLOCKLINEAR_ADDRESS_SHIFT,
    };
    let low = words[1] & !((1u32 << low_bits) - 1);
    u64::from(low) | (u64::from(words[2] & 0x1_ffff) << 32)
}

/// The storage fields of an Ampere header, rejecting color-key headers,
/// multi-GOB block widths, 3D GOBs, GOB depth offsets, the HTEX texture types
/// and the virtual-coverage sample modes, none of which jinnxd implements.
pub(super) fn storage(words: &[u32; 8]) -> Result<Storage, TextureDescriptorError> {
    let w = words;
    let version = header_version(w);
    let encoded_target = ((w[4] >> 23) & 15) as u8;
    let samples = samples((w[7] >> 8) & 15)?;
    let multisample = samples != (1, 1);
    let (target, one_dimensional) = target(encoded_target, multisample)?;
    if (version == ONE_D_BUFFER) != (target == TextureTarget::TextureBuffer) {
        return Err(unsupported(
            "texture type for its header",
            encoded_target.into(),
        ));
    }
    let height = if one_dimensional {
        1
    } else {
        ((w[5] & 0xffff) | (((w[4] >> 18) & 1) << 16)) as i32 + 1
    };
    let layers = (w[5] >> 16) & 0x3fff;
    let base = Storage {
        gpu_address: gpu_address(w),
        width: (w[4] & 0x1_ffff) as i32 + 1,
        height,
        depth_or_layers: layers as i32 + 1,
        stride: 0,
        is_linear: false,
        samples,
        target,
    };
    match version {
        ONE_D_BUFFER => {
            let last = ((w[3] & 0xffff) << 16) | (w[4] & 0xffff);
            let width = i32::try_from(last)
                .ok()
                .and_then(|last| last.checked_add(1))
                .ok_or(unsupported("buffer width", last))?;
            Ok(Storage { width, ..base })
        }
        PITCH => Ok(Storage {
            stride: ((w[3] & 0xffff) << 5) | (((w[4] >> 17) & 1) << 21),
            is_linear: true,
            ..base
        }),
        BLOCKLINEAR => {
            let gobs_per_block_width = w[3] & 7;
            if gobs_per_block_width != 0 {
                return Err(unsupported("GOBs per block width", gobs_per_block_width));
            }
            if w[3] & (1 << 13) != 0 {
                return Err(unsupported("3D GOB", 1));
            }
            let gob_depth_offset = (w[1] >> 5) & 3;
            if gob_depth_offset != 0 {
                return Err(unsupported("GOB depth offset", gob_depth_offset));
            }
            Ok(Storage {
                depth_or_layers: (layers | (((w[4] >> 17) & 1) << 14)) as i32 + 1,
                ..base
            })
        }
        PITCH_COLOR_KEY | BLOCKLINEAR_COLOR_KEY => Err(unsupported("color key header", version)),
        _ => Err(unsupported("header version", version)),
    }
}

/// `MULTI_SAMPLE_COUNT` as samples in X and Y.
fn samples(mode: u32) -> Result<(u32, u32), TextureDescriptorError> {
    sample_grid(mode).ok_or(unsupported("multisample count", mode))
}

/// An Ampere sample mode, as the texture header's `MULTI_SAMPLE_COUNT` and
/// the 3D class's `SET_ANTI_ALIAS` encode it, as samples in X and Y. Modes 8
/// to 11 are virtual coverage modes, which have no grid here.
pub(crate) fn sample_grid(mode: u32) -> Option<(u32, u32)> {
    match mode {
        0 => Some((1, 1)),
        1 | 5 => Some((2, 1)),
        2 => Some((2, 2)),
        3 | 4 => Some((4, 2)),
        6 => Some((4, 4)),
        _ => None,
    }
}

/// `TEXTURE_TYPE` as a cache target and whether it is one-dimensional, which
/// the cache keeps as a 2D texture of height one.
fn target(encoded: u8, multisample: bool) -> Result<(TextureTarget, bool), TextureDescriptorError> {
    use TextureTarget::*;
    let decoded = match (encoded, multisample) {
        (1, true) => (Texture2DMultisample, false),
        (5, true) => (Texture2DMultisampleArray, false),
        (_, true) => return Err(unsupported("multisample texture type", encoded.into())),
        (0, false) => (Texture2D, true),
        (1 | 7, false) => (Texture2D, false),
        (2, false) => (Texture3D, false),
        (3, false) => (Cubemap, false),
        (4, false) => (Texture2DArray, true),
        (5, false) => (Texture2DArray, false),
        (TYPE_ONE_D_BUFFER, false) => (TextureBuffer, false),
        (8, false) => (CubemapArray, false),
        _ => return Err(unsupported("texture type", encoded.into())),
    };
    Ok(decoded)
}
