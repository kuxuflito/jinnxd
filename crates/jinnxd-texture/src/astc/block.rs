//! Decoding of one 128-bit ASTC block.
//!
//! Only LDR content decodes, and the results match the recorded reference
//! decoder where it differs from the ASTC specification:
//!
//! - Rejected blocks decode to transparent black (zero) rather than the
//!   specification's error colour. Rejected are reserved block modes, void-extent
//!   blocks whose two reserved bits are not one, HDR void-extent blocks, weight
//!   grids larger than the footprint, four partitions with two planes, HDR
//!   endpoint modes, endpoint ranges whose trit or quint carries no bits,
//!   32 endpoint values in trit or quint encoding, and weights of 128 or more bits.
//! - Other illegal encodings decode anyway: more than 64 weights, weights outside
//!   24..=96 bits, more than 18 endpoint values, endpoint ranges below 0..=5
//!   (down to all-zero endpoints when no bits remain), and void-extent blocks with
//!   invalid extent coordinates. With negative endpoint space the plane and mode
//!   selector bits are read directly after the partition header.
//! - Interpolated 16-bit values convert to eight bits by rounding
//!   `value * 255 / 65536` instead of taking the high byte; void-extent colours
//!   take the high byte.
//! - sRGB formats decode like UNORM: endpoints expand from eight to sixteen bits
//!   by replication, not by appending 0x80.
//! - Single-bit weight blocks with two planes and more than 100 weights
//!   overrun the reference decoder's weight list, so the recording has no
//!   defined result for them. They decode here like other blocks.

use super::ise::{self, BitReader, Encoding};

/// Texels of the largest footprint.
pub(super) const MAX_TEXELS: usize = 144;

/// Weight values decoded for the largest grids that reach weight decoding:
/// 120 single-bit weights, or 79 trit-encoded weights decoded as 80.
const MAX_WEIGHT_VALUES: usize = 128;

/// Endpoint colour channels in ARGB order. Dual-plane selector `n` names
/// channel `(n + 1) & 3`.
type Endpoint = [i32; 4];

struct WeightGrid {
    width: usize,
    height: usize,
    encoding: Encoding,
    dual_plane: bool,
}

enum BlockMode {
    VoidExtentLdr,
    Grid(WeightGrid),
}

/// Decodes `block` into `texels` as RGBA8, `block_width` texels per row.
/// Returns false for rejected blocks, leaving `texels` zeroed.
pub(super) fn decode(
    block: u128,
    block_width: usize,
    block_height: usize,
    texels: &mut [[u8; 4]; MAX_TEXELS],
) -> bool {
    *texels = [[0; 4]; MAX_TEXELS];
    let texel_count = block_width * block_height;
    let mut reader = BitReader(block);
    let Some(mode) = block_mode(&mut reader) else {
        return false;
    };
    let grid = match mode {
        BlockMode::VoidExtentLdr => {
            // Bits 12-63 hold the ignored extent coordinates.
            let color = (block >> 64) as u64;
            let rgba = [0, 16, 32, 48].map(|shift| (color >> (shift + 8)) as u8);
            texels[..texel_count].fill(rgba);
            return true;
        }
        BlockMode::Grid(grid) => grid,
    };
    if grid.width > block_width || grid.height > block_height {
        return false;
    }
    let partitions = reader.read(2) as usize + 1;
    if partitions == 4 && grid.dual_plane {
        return false;
    }

    let mut modes = [0u32; 4];
    let (partition_index, base_mode_field) = if partitions == 1 {
        modes[0] = reader.read(4);
        (0, 0)
    } else {
        (reader.read(10), reader.read(6))
    };
    let header_bits = if partitions == 1 { 17 } else { 29 };
    let base_mode = base_mode_field & 3;
    let weight_count = grid.width * grid.height * if grid.dual_plane { 2 } else { 1 };
    let weight_bits = grid.encoding.bit_length(weight_count as u32) as i32;
    let extra_mode_bits = match (base_mode, partitions) {
        (0, _) | (_, 1) => 0,
        (_, 2) => 2,
        (_, 3) => 5,
        _ => 8,
    };
    let plane_selector_bits = if grid.dual_plane { 2 } else { 0 };
    let color_bits = 128 - header_bits - weight_bits - extra_mode_bits - plane_selector_bits;
    let mut color_reader = BitReader(reader.read_wide(color_bits.max(0) as u32));
    let plane_selector = reader.read(plane_selector_bits as u32);

    if base_mode != 0 {
        let extra = reader.read(extra_mode_bits as u32);
        let mut selectors = ((extra << 6) | base_mode_field) >> 2;
        let classes = selectors;
        selectors >>= partitions;
        for (i, mode) in modes[..partitions].iter_mut().enumerate() {
            let class = base_mode - 1 + ((classes >> i) & 1);
            *mode = class << 2 | ((selectors >> (2 * i)) & 3);
        }
    } else if partitions > 1 {
        modes[..partitions].fill(base_mode_field >> 2);
    }

    let mut values = [0i32; 32];
    if !decode_color_values(
        &mut color_reader,
        &modes[..partitions],
        color_bits,
        &mut values,
    ) {
        return false;
    }
    let mut endpoints = [[[0; 4]; 2]; 4];
    let mut position = 0;
    for (endpoint, &mode) in endpoints.iter_mut().zip(&modes[..partitions]) {
        let Some(pair) = compute_endpoints(&mut values[position..], mode) else {
            return false;
        };
        *endpoint = pair;
        position += (mode as usize >> 2) * 2 + 2;
    }

    // Weights are stored bit-reversed from the top of the block.
    if weight_bits >= 128 {
        return false;
    }
    let mut weight_reader = BitReader(block.reverse_bits() & ((1 << weight_bits) - 1));
    let mut weight_values = [ise::Value::default(); MAX_WEIGHT_VALUES];
    ise::decode(
        &mut weight_reader,
        grid.encoding,
        weight_count,
        &mut weight_values,
    );
    let Some(weights) = infill_weights(&grid, &weight_values, block_width, block_height) else {
        return false;
    };

    let small_block = texel_count < 32;
    for y in 0..block_height {
        for x in 0..block_width {
            let partition = select_partition(partition_index, x, y, partitions, small_block);
            let [start, end] = endpoints[partition];
            let mut argb = [0u8; 4];
            for channel in 0..4 {
                let c0 = start[channel] * 257;
                let c1 = end[channel] * 257;
                let plane =
                    (grid.dual_plane && (plane_selector + 1) & 3 == channel as u32) as usize;
                let weight = weights[plane][y * block_width + x];
                let value = (c0 * (64 - weight) + c1 * weight + 32) / 64;
                // Equals `(255.0 * (value / 65536.0) + 0.5) as i32` in f64; every
                // intermediate is exact in a double.
                argb[channel] = ((255 * value + 32768) >> 16) as u8;
            }
            let [a, r, g, b] = argb;
            texels[y * block_width + x] = [r, g, b, a];
        }
    }
    true
}

/// Parses the 11-bit block mode, and for void-extent blocks the following
/// reserved bit. None for rejected blocks.
fn block_mode(reader: &mut BitReader) -> Option<BlockMode> {
    let mode = reader.read(11);
    if mode & 0x1ff == 0x1fc {
        // The HDR flag is bit 9; bits 10 and 11 must be one.
        if mode & 0x400 == 0 || reader.read(1) == 0 || mode & 0x200 != 0 {
            return None;
        }
        return Some(BlockMode::VoidExtentLdr);
    }
    if mode & 0xf == 0 || (mode & 3 == 0 && mode & 0x1c0 == 0x1c0) {
        return None;
    }
    let field = |shift: u32, bits: u32| ((mode >> shift) & ((1 << bits) - 1)) as usize;
    let (a, b) = (field(5, 2), field(7, 2));
    let (layout, range) = if mode & 3 != 0 {
        let layout = match (mode & 8 != 0, mode & 4 != 0, mode & 0x100 != 0) {
            (false, false, _) => 0,
            (false, true, _) => 1,
            (true, false, _) => 2,
            (true, true, false) => 3,
            (true, true, true) => 4,
        };
        (layout, field(4, 1) | field(0, 2) << 1)
    } else {
        let layout = match (mode & 0x100 != 0, mode & 0x80 != 0, mode & 0x20 != 0) {
            (false, false, _) => 5,
            (false, true, _) => 6,
            (true, true, false) => 7,
            (true, true, true) => 8,
            (true, false, _) => 9,
        };
        (layout, field(4, 1) | field(2, 2) << 1)
    };
    let (width, height) = match layout {
        0 => (b + 4, a + 2),
        1 => (b + 8, a + 2),
        2 => (a + 2, b + 8),
        3 => (a + 2, (b & 1) + 6),
        4 => ((b & 1) + 2, a + 2),
        5 => (12, a + 2),
        6 => (a + 2, 12),
        7 => (6, 10),
        8 => (10, 6),
        _ => (a + 6, field(9, 2) + 6),
    };
    let high_precision = layout != 9 && mode & 0x200 != 0;
    let max_weight = if high_precision {
        [9, 11, 15, 19, 23, 31][range - 2]
    } else {
        [1, 2, 3, 4, 5, 7][range - 2]
    };
    Some(BlockMode::Grid(WeightGrid {
        width,
        height,
        encoding: Encoding::for_range(max_weight),
        dual_plane: layout != 9 && mode & 0x400 != 0,
    }))
}

/// Replicates the low `bits` of `value` to `target` bits.
fn replicate(value: u32, bits: u32, target: u32) -> i32 {
    if bits == 0 {
        return 0;
    }
    let value = value & ((1 << bits) - 1);
    let mut result = 0;
    let mut length = 0;
    while length < target {
        let take = bits.min(target - length);
        result = result << take | value >> (bits - take);
        length += take;
    }
    result as i32
}

/// Decodes and unquantizes the endpoint values of all partitions to 0..=255,
/// using the largest range whose encoding fits `bits`. False if the selected
/// range or the number of decoded values is rejected.
fn decode_color_values(
    reader: &mut BitReader,
    modes: &[u32],
    bits: i32,
    output: &mut [i32; 32],
) -> bool {
    let count: u32 = modes.iter().map(|mode| ((mode >> 2) + 1) * 2).sum();
    let mut range = 255;
    while range > 0 && Encoding::for_range(range).bit_length(count) as i32 > bits {
        range -= 1;
    }
    let encoding = Encoding::for_range(range);
    let decoded = encoding.decoded_count(count as usize);
    if decoded > output.len() {
        return false;
    }
    let mut values = [ise::Value::default(); 32];
    ise::decode(reader, encoding, count as usize, &mut values);
    for (value, out) in values[..decoded].iter().zip(output.iter_mut()) {
        let n = encoding.bits();
        let a = if value.bits & 1 != 0 { 0x1ff } else { 0 };
        let (c, b) = match encoding {
            Encoding::Bits(_) => {
                *out = replicate(value.bits, n, 8);
                continue;
            }
            Encoding::Trit(_) => {
                let v = value.bits >> 1;
                match n {
                    1 => (204, 0),
                    2 => (93, (v & 1) * 0b1_0001_0110),
                    3 => (44, (v & 3) << 7 | (v & 3) << 2 | (v & 3)),
                    4 => (22, (v & 7) << 6 | (v & 7)),
                    5 => (11, (v & 0xf) << 5 | (v & 0xf) >> 2),
                    6 => (5, (v & 0x1f) << 4 | (v & 0x1f) >> 4),
                    _ => return false,
                }
            }
            Encoding::Quint(_) => {
                let v = value.bits >> 1;
                match n {
                    1 => (113, 0),
                    2 => (54, (v & 1) * 0b1_0000_1100),
                    3 => (26, (v & 3) << 7 | (v & 3) << 1 | (v & 3) >> 1),
                    4 => (13, (v & 7) << 6 | (v & 7) >> 1),
                    5 => (6, (v & 0xf) << 5 | (v & 0xf) >> 3),
                    _ => return false,
                }
            }
        };
        let t = (value.digit * c + b) ^ a;
        *out = ((a & 0x80) | (t >> 2)) as i32;
    }
    true
}

/// Moves the top bit of `offset` into `base` and leaves `offset` as a signed
/// six-bit value (ASTC specification C.2.14).
fn bit_transfer_signed(offset: &mut i32, base: &mut i32) {
    *base >>= 1;
    *base |= *offset & 0x80;
    *offset >>= 1;
    *offset &= 0x3f;
    if *offset & 0x20 != 0 {
        *offset -= 0x40;
    }
}

fn blue_contract(a: i32, r: i32, g: i32, b: i32) -> Endpoint {
    [a, (r + b) >> 1, (g + b) >> 1, b]
}

fn clamp(endpoint: Endpoint) -> Endpoint {
    endpoint.map(|c| c.clamp(0, 255))
}

/// The endpoint pair of one LDR mode. None for HDR modes.
fn compute_endpoints(v: &mut [i32], mode: u32) -> Option<[Endpoint; 2]> {
    let pair = match mode {
        0 => [[0xff, v[0], v[0], v[0]], [0xff, v[1], v[1], v[1]]],
        1 => {
            let l0 = (v[0] >> 2) | (v[1] & 0xc0);
            let l1 = (l0 + (v[1] & 0x3f)).min(0xff);
            [[0xff, l0, l0, l0], [0xff, l1, l1, l1]]
        }
        4 => [[v[2], v[0], v[0], v[0]], [v[3], v[1], v[1], v[1]]],
        5 => {
            let [v0, v1, v2, v3] = &mut v[..4] else {
                unreachable!()
            };
            bit_transfer_signed(v1, v0);
            bit_transfer_signed(v3, v2);
            let (l, a) = (*v0 + *v1, *v2 + *v3);
            [clamp([*v2, *v0, *v0, *v0]), clamp([a, l, l, l])]
        }
        6 => [
            [
                0xff,
                (v[0] * v[3]) >> 8,
                (v[1] * v[3]) >> 8,
                (v[2] * v[3]) >> 8,
            ],
            [0xff, v[0], v[1], v[2]],
        ],
        8 | 12 => {
            let (a0, a1) = if mode == 8 {
                (0xff, 0xff)
            } else {
                (v[6], v[7])
            };
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                [[a0, v[0], v[2], v[4]], [a1, v[1], v[3], v[5]]]
            } else {
                [
                    blue_contract(a1, v[1], v[3], v[5]),
                    blue_contract(a0, v[0], v[2], v[4]),
                ]
            }
        }
        9 | 13 => {
            let pairs = if mode == 9 { 3 } else { 4 };
            for i in 0..pairs {
                let [low, high] = &mut v[2 * i..2 * i + 2] else {
                    unreachable!()
                };
                bit_transfer_signed(high, low);
            }
            let (a0, a1) = if mode == 9 {
                (0xff, 0xff)
            } else {
                (v[6], v[6] + v[7])
            };
            let pair = if v[1] + v[3] + v[5] >= 0 {
                [
                    [a0, v[0], v[2], v[4]],
                    [a1, v[0] + v[1], v[2] + v[3], v[4] + v[5]],
                ]
            } else {
                [
                    blue_contract(a1, v[0] + v[1], v[2] + v[3], v[4] + v[5]),
                    blue_contract(a0, v[0], v[2], v[4]),
                ]
            };
            pair.map(clamp)
        }
        10 => [
            [
                v[4],
                (v[0] * v[3]) >> 8,
                (v[1] * v[3]) >> 8,
                (v[2] * v[3]) >> 8,
            ],
            [v[5], v[0], v[1], v[2]],
        ],
        _ => return None,
    };
    Some(pair)
}

/// Unquantizes one weight to 0..=64. None for rejected encodings.
fn unquantize_weight(value: ise::Value, encoding: Encoding) -> Option<i32> {
    let n = encoding.bits();
    let a = if value.bits & 1 != 0 { 0x7f } else { 0 };
    let v = value.bits >> 1;
    let (c, b) = match (encoding, n) {
        (Encoding::Bits(_), _) => (0, 0),
        (Encoding::Trit(_), 0) => (0, 0),
        (Encoding::Trit(_), 1) => (50, 0),
        (Encoding::Trit(_), 2) => (23, (v & 1) * 0b100_0101),
        (Encoding::Trit(_), 3) => (11, (v & 3) << 5 | (v & 3)),
        (Encoding::Quint(_), 0) => (0, 0),
        (Encoding::Quint(_), 1) => (28, 0),
        (Encoding::Quint(_), 2) => (13, (v & 1) * 0b100_0010),
        _ => return None,
    };
    let result = match (encoding, n) {
        (Encoding::Bits(_), _) => replicate(value.bits, n, 6),
        (Encoding::Trit(_), 0) => [0, 32, 63][value.digit as usize],
        (Encoding::Quint(_), 0) => [0, 16, 32, 47, 63][value.digit as usize],
        _ => {
            let t = (value.digit * c + b) ^ a;
            ((a & 0x20) | (t >> 2)) as i32
        }
    };
    Some(if result > 32 { result + 1 } else { result })
}

/// Unquantizes the grid weights and interpolates them to every texel of each
/// plane (ASTC specification C.2.18).
fn infill_weights(
    grid: &WeightGrid,
    values: &[ise::Value],
    block_width: usize,
    block_height: usize,
) -> Option<[[i32; MAX_TEXELS]; 2]> {
    let grid_size = grid.width * grid.height;
    let planes = if grid.dual_plane { 2 } else { 1 };
    let mut unquantized = [[0i32; MAX_TEXELS]; 2];
    for i in 0..grid_size {
        for plane in 0..planes {
            unquantized[plane][i] = unquantize_weight(values[i * planes + plane], grid.encoding)?;
        }
    }
    let ds = ((1024 + block_width / 2) / (block_width - 1)) as i32;
    let dt = ((1024 + block_height / 2) / (block_height - 1)) as i32;
    let (width, height) = (grid.width as i32, grid.height as i32);
    let mut weights = [[0i32; MAX_TEXELS]; 2];
    for plane in 0..planes {
        let source = &unquantized[plane];
        let at = |i: i32| source[i as usize];
        for t in 0..block_height {
            for s in 0..block_width {
                let gs = (ds * s as i32 * (width - 1) + 32) >> 6;
                let gt = (dt * t as i32 * (height - 1) + 32) >> 6;
                let (js, fs) = (gs >> 4, gs & 0xf);
                let (jt, ft) = (gt >> 4, gt & 0xf);
                let w11 = (fs * ft + 8) >> 4;
                let v0 = js + jt * width;
                let size = width * height;
                let mut weight = 8;
                if v0 < size {
                    weight += at(v0) * (16 - fs - ft + w11);
                    if v0 + 1 < size {
                        weight += at(v0 + 1) * (fs - w11);
                    }
                }
                if v0 + width < size {
                    weight += at(v0 + width) * (ft - w11);
                    if v0 + width + 1 < size {
                        weight += at(v0 + width + 1) * w11;
                    }
                }
                weights[plane][t * block_width + s] = weight >> 4;
            }
        }
    }
    Some(weights)
}

/// Partition of texel (x, y) from the partition hash (ASTC specification C.2.21).
fn select_partition(seed: u32, x: usize, y: usize, partitions: usize, small_block: bool) -> usize {
    if partitions == 1 {
        return 0;
    }
    let (x, y) = if small_block {
        (x as u32 * 2, y as u32 * 2)
    } else {
        (x as u32, y as u32)
    };
    let seed = seed + (partitions as u32 - 1) * 1024;
    let hash = hash52(seed);
    let mut s = [
        hash,
        hash >> 4,
        hash >> 8,
        hash >> 12,
        hash >> 16,
        hash >> 20,
        hash >> 24,
        hash >> 28,
    ]
    .map(|n| (n & 0xf) * (n & 0xf));
    let (sh1, sh2) = if seed & 1 != 0 {
        (
            if seed & 2 != 0 { 4 } else { 5 },
            if partitions == 3 { 6 } else { 5 },
        )
    } else {
        (
            if partitions == 3 { 6 } else { 5 },
            if seed & 2 != 0 { 4 } else { 5 },
        )
    };
    for (i, value) in s.iter_mut().enumerate() {
        *value >>= if i % 2 == 0 { sh1 } else { sh2 };
    }
    let mix = |a: u32, b: u32, offset: u32| (a * x + b * y + (hash >> offset)) & 0x3f;
    let a = mix(s[0], s[1], 14);
    let b = mix(s[2], s[3], 10);
    let mut c = mix(s[4], s[5], 6);
    let mut d = mix(s[6], s[7], 2);
    if partitions < 4 {
        d = 0;
    }
    if partitions < 3 {
        c = 0;
    }
    if a >= b && a >= c && a >= d {
        0
    } else if b >= c && b >= d {
        1
    } else if c >= d {
        2
    } else {
        3
    }
}

fn hash52(mut v: u32) -> u32 {
    v ^= v >> 15;
    v = v.wrapping_sub(v << 17);
    v = v.wrapping_add(v << 7);
    v = v.wrapping_add(v << 4);
    v ^= v >> 5;
    v = v.wrapping_add(v << 16);
    v ^= v >> 7;
    v ^= v >> 3;
    v ^= v << 6;
    v ^= v >> 17;
    v
}
