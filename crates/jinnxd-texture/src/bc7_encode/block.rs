//! A fast BC7 block encoder.
//!
//! The mode comes from the block's colour range and its alpha channel; modes 1
//! and 7 try eight common partitions. Endpoints are the texels with the
//! smallest and largest projection onto the range, so results are heuristic,
//! not optimal.
//!
//! Selection works on packed 16-bit values: per-texel errors saturate at
//! 65535 and ties pick the lowest palette index. In full 4x4 blocks the
//! largest projection of a subset whose texels all project to zero comes from
//! the first texel of its half-block, even when that texel belongs to the
//! other subset. Edge blocks use mixed texel numbering: the colour range of a
//! subset and the partition error index the partition with the tile's row
//! stride instead of four. These details are kept so the encoder's choices
//! match the recorded encoder's; any valid BC7 block decodes correctly, so
//! they affect quality, not correctness.

use crate::bcn::{ANCHORS, PARTITIONS};

const MIN_VARIANCE_FOR_MODE_CHANGE: i32 = 160;
const FREQUENT_PARTITIONS: [usize; 8] = [0, 13, 2, 1, 15, 14, 10, 23];
const ALPHA: u32 = 0xff00_0000;
const ONE_SUBSET: [u8; 16] = [0; 16];

struct ModeInfo {
    subsets: usize,
    partition_bits: u32,
    p_bits: usize,
    rotation_bits: u32,
    index_mode_bits: u32,
    color_index_bits: u32,
    alpha_index_bits: u32,
    color_depth: u32,
    alpha_depth: u32,
}

const fn mode(fields: [u32; 9]) -> ModeInfo {
    let [
        subsets,
        partition_bits,
        p_bits,
        rotation_bits,
        index_mode_bits,
    ] = [fields[0], fields[1], fields[2], fields[3], fields[4]];
    ModeInfo {
        subsets: subsets as usize,
        partition_bits,
        p_bits: p_bits as usize,
        rotation_bits,
        index_mode_bits,
        color_index_bits: fields[5],
        alpha_index_bits: fields[6],
        color_depth: fields[7],
        alpha_depth: fields[8],
    }
}

const MODES: [ModeInfo; 8] = [
    mode([3, 4, 6, 0, 0, 3, 0, 4, 0]),
    mode([2, 6, 2, 0, 0, 3, 0, 6, 0]),
    mode([3, 6, 0, 0, 0, 2, 0, 5, 0]),
    mode([2, 6, 4, 0, 0, 2, 0, 7, 0]),
    mode([1, 0, 0, 2, 1, 2, 3, 5, 6]),
    mode([1, 0, 0, 2, 0, 2, 2, 7, 8]),
    mode([1, 0, 2, 0, 0, 4, 0, 7, 7]),
    mode([2, 6, 4, 0, 0, 2, 0, 5, 5]),
];

const WEIGHTS: [&[i32]; 3] = [
    &[0, 21, 43, 64],
    &[0, 9, 18, 27, 37, 46, 55, 64],
    &[0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64],
];

/// Component quantization tables for 4 to 8 bits, without and with a p-bit
/// (entries 256..512 have p-bit 1).
static QUANTIZE: [[u8; 256]; 5] = quantization_table(false);
static QUANTIZE_P_BIT: [[u8; 512]; 5] = quantization_table(true);

const fn quantization_table<const N: usize>(p_bit: bool) -> [[u8; N]; 5] {
    let mut table = [[0; N]; 5];
    let mut bits = 4;
    while bits <= 8 {
        let mut i = 0;
        while i < N {
            let p = if p_bit { (i >> 8) as i32 } else { -1 };
            table[bits - 4][i] = quantize_for_table(i as u8, bits as i32, p);
            i += 1;
        }
        bits += 1;
    }
    table
}

/// Nearest code for `component` among the codes next to its truncation.
/// With eight bits and a p-bit, the fill shift is -1, which a 32-bit shift
/// masks to 31; those entries are never used.
const fn quantize_for_table(component: u8, bits: i32, p_bit: i32) -> u8 {
    let component = component as i32;
    let shift = 8 - bits;
    let mut fill = component >> bits;
    if p_bit >= 0 {
        fill >>= 1;
        fill |= p_bit.wrapping_shl((shift - 1) as u32);
    }
    let q1 = component >> shift;
    let q2 = if q1 > 0 { q1 - 1 } else { 0 };
    let q3 = if q1 + 1 < (1 << bits) - 1 {
        q1 + 1
    } else {
        (1 << bits) - 1
    };
    let delta1 = ((q1 << shift) | fill)
        .wrapping_sub(component)
        .wrapping_abs();
    let delta2 = component.wrapping_sub((q2 << shift) | fill);
    let delta3 = ((q3 << shift) | fill).wrapping_sub(component);
    let q = if delta1 < delta2 && delta1 < delta3 {
        q1
    } else if delta2 < delta3 {
        q2
    } else {
        q3
    };
    q as u8
}

fn quantize_component(component: u8, bits: u32, p_bit: i32) -> u8 {
    let table = bits as usize - 4;
    if p_bit >= 0 {
        QUANTIZE_P_BIT[table][usize::from(component) | (p_bit as usize) << 8]
    } else {
        QUANTIZE[table][usize::from(component)]
    }
}

fn unquantize_component(code: u8, bits: u32, p_bit: i32) -> u8 {
    let shift = 8 - bits;
    let mut value = i32::from(code) << shift;
    if p_bit >= 0 {
        value |= value >> (bits + 1);
        value |= p_bit.wrapping_shl(shift.wrapping_sub(1));
    } else {
        value |= value >> bits;
    }
    value as u8
}

/// Quantizes and expands `color` back to eight bits per component. Without
/// alpha bits, the alpha channel passes through.
fn quantize(color: u32, color_bits: u32, alpha_bits: u32, p_bit: i32) -> u32 {
    let [r, g, b, a] = color.to_le_bytes();
    let channel =
        |c: u8, bits: u32| unquantize_component(quantize_component(c, bits, p_bit), bits, p_bit);
    let alpha = if alpha_bits == 0 {
        a
    } else {
        channel(a, alpha_bits)
    };
    u32::from_le_bytes([
        channel(r, color_bits),
        channel(g, color_bits),
        channel(b, color_bits),
        alpha,
    ])
}

/// The p-bit heuristic: set when at least two components round up past the
/// quantization step. A zero alpha channel keeps p-bit 0, and a full one
/// takes p-bit 1, the only p-bit that decodes it to 255, so opaque texels
/// stay opaque.
fn p_bit(color: u32, color_depth: u32, alpha_depth: u32) -> i32 {
    let mut mask = 0x80_8080u32 >> color_depth;
    if alpha_depth != 0 {
        match color >> 24 {
            0 => return 0,
            255 => return 1,
            _ => {}
        }
        mask |= 0x8000_0000 >> alpha_depth;
    }
    let rounded = (color & 0x7f7f_7f7f).wrapping_add(mask >> 1);
    i32::from((rounded & mask).count_ones() >= 2)
}

fn channels(color: u32) -> [i32; 4] {
    color.to_le_bytes().map(i32::from)
}

fn dot(a: [i32; 4], b: [i32; 4]) -> i32 {
    (0..4).fold(0i32, |sum, c| sum.wrapping_add(a[c].wrapping_mul(b[c])))
}

fn difference(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    std::array::from_fn(|c| a[c].wrapping_sub(b[c]))
}

/// Squared distance clamped to 16 bits, as the packed 16-bit comparisons see
/// it.
fn saturated_error(color: u32, palette: [i32; 4]) -> i32 {
    let delta = difference(channels(color), palette);
    dot(delta, delta).clamp(0, 0xffff)
}

/// First minimum of `errors`, as PHMINPOSUW selects it.
fn first_minimum(errors: impl Iterator<Item = i32>) -> (i32, usize) {
    errors
        .enumerate()
        .fold((i32::MAX, 0), |best, (index, error)| {
            if error < best.0 { (error, index) } else { best }
        })
}

/// Interpolated palette entry `index`: `(c0 * (64 - w) + c1 * w + 32) >> 6`.
fn palette(c0: u32, c1: u32, weights: &[i32]) -> impl Iterator<Item = [i32; 4]> {
    let (c0, c1) = (channels(c0), channels(c1));
    weights
        .iter()
        .map(move |&w| std::array::from_fn(|c| (c0[c] * (64 - w) + c1[c] * w + 32) >> 6))
}

/// Visible texels of one block, row-major with a row stride of `width`.
pub(super) struct Tile {
    pub texels: [u32; 16],
    pub width: usize,
    pub height: usize,
}

impl Tile {
    fn texels(&self) -> &[u32] {
        &self.texels[..self.width * self.height]
    }

    fn is_full(&self) -> bool {
        self.width == 4 && self.height == 4
    }

    /// Tile index and four-wide block position of each visible texel.
    fn positions(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| y * 4 + x))
            .enumerate()
    }
}

/// Per-component minimum and maximum of each subset. Texel `i` of the tile
/// takes its subset from partition entry `i`, which in edge blocks is not the
/// texel's block position.
fn subset_ranges(partition: &[u8; 16], tile: &Tile, subsets: usize) -> ([u32; 2], [u32; 2]) {
    let mut min = [[0xff; 4]; 2];
    let mut max = [[0; 4]; 2];
    for (i, &texel) in tile.texels().iter().enumerate() {
        let subset = if subsets == 1 {
            0
        } else {
            usize::from(partition[i])
        };
        for (c, value) in texel.to_le_bytes().into_iter().enumerate() {
            min[subset][c] = min[subset][c].min(value);
            max[subset][c] = max[subset][c].max(value);
        }
    }
    (min.map(u32::from_le_bytes), max.map(u32::from_le_bytes))
}

/// Projection direction of a subset's range, scaled to sum to 64.
fn range_direction(min: u32, max: u32) -> ([i32; 4], i32) {
    let direction = difference(channels(max), channels(min));
    let sum = direction.iter().fold(0i32, |sum, &c| sum.wrapping_add(c));
    (direction, sum)
}

/// Sets the endpoints of every subset to its texels with the smallest and
/// largest projection onto the subset's colour range, in the `write_mask`
/// components.
fn select_endpoints(
    partition: &[u8; 16],
    tile: &Tile,
    subsets: usize,
    min: [u32; 2],
    max: [u32; 2],
    endpoints: &mut [[u32; 2]; 2],
    write_mask: u32,
) {
    for subset in 0..subsets {
        let (direction, sum) = range_direction(min[subset], max[subset]);
        let (low, high) = if tile.is_full() {
            let direction = if sum != 0 {
                direction.map(|c| c.wrapping_shl(6).wrapping_div(sum))
            } else {
                direction
            };
            packed_extremes(partition, tile, subset, direction)
        } else {
            let direction = direction.map(|c| {
                if sum == 0 {
                    0
                } else {
                    c.wrapping_shl(6).wrapping_div(sum)
                }
            });
            scalar_extremes(partition, tile, subset, direction)
        };
        for (endpoint, color) in endpoints.iter_mut().zip([low, high]) {
            endpoint[subset] = endpoint[subset] & !write_mask | color & write_mask;
        }
    }
}

/// The SSE4.1 search over a full block: 16-bit projections with saturating
/// pair sums, the minimum and maximum found per half-block, ties to the first
/// texel, and the first half preferred unless the second is strictly better.
fn packed_extremes(
    partition: &[u8; 16],
    tile: &Tile,
    subset: usize,
    direction: [i32; 4],
) -> (u32, u32) {
    let weights = direction.map(|c| (c.clamp(0, 0xffff) as u16 as i16).clamp(0, 255) as u8 as i8);
    let projection = |texel: u32| {
        let [r, g, b, a] = texel.to_le_bytes().map(i32::from);
        let w = weights.map(i32::from);
        let pair = |x: i32, y: i32| (x + y).clamp(i16::MIN.into(), i16::MAX.into()) as i16;
        pair(r * w[0], g * w[1]).wrapping_add(pair(b * w[2], a * w[3])) as u16
    };
    let lanes = |invert: bool| -> [i32; 16] {
        std::array::from_fn(|i| {
            if usize::from(partition[i]) != subset {
                0xffff
            } else if invert {
                i32::from(!projection(tile.texels[i]))
            } else {
                i32::from(projection(tile.texels[i]))
            }
        })
    };
    let extreme = |lanes: [i32; 16]| {
        let (first, first_index) = first_minimum(lanes[..8].iter().copied());
        let (second, second_index) = first_minimum(lanes[8..].iter().copied());
        if second < first {
            tile.texels[second_index + 8]
        } else {
            tile.texels[first_index]
        }
    };
    (extreme(lanes(false)), extreme(lanes(true)))
}

/// The scalar search used for edge blocks: first strict minimum and maximum
/// of the 32-bit projections; an empty subset yields zero.
fn scalar_extremes(
    partition: &[u8; 16],
    tile: &Tile,
    subset: usize,
    direction: [i32; 4],
) -> (u32, u32) {
    let (mut min, mut max) = ((i32::MAX, 0), (i32::MIN, 0));
    for (i, position) in tile.positions() {
        if usize::from(partition[position]) != subset {
            continue;
        }
        let distance = dot(channels(tile.texels[i]), direction);
        if min.0 > distance {
            min = (distance, tile.texels[i]);
        }
        if max.0 < distance {
            max = (distance, tile.texels[i]);
        }
    }
    (min.1, max.1)
}

/// Error estimate used to pick a two-subset partition: endpoints in 6-bit
/// colour with a p-bit, an eight-entry palette, and an early exit once a
/// subset's running total reaches `max_error`.
fn partition_error(tile: &Tile, partition_index: usize, max_error: i32) -> i32 {
    let partition = &PARTITIONS[partition_index];
    let (min, max) = subset_ranges(partition, tile, 2);
    let mut endpoints = [[0; 2]; 2];
    select_endpoints(partition, tile, 2, min, max, &mut endpoints, u32::MAX);
    let mut error = 0i32;
    for subset in 0..2 {
        let [c0, c1] = endpoints.map(|e| quantize(e[subset], 6, 0, p_bit(e[subset], 6, 0)));
        // A packed palette pairs the weights the other way round; only the
        // smallest error is used, so the entry order does not matter.
        let mut entries = [[0; 4]; 8];
        for (entry, value) in entries.iter_mut().zip(palette(c0, c1, WEIGHTS[1])) {
            *entry = value;
        }
        for (i, &texel) in tile.texels().iter().enumerate() {
            if usize::from(partition[i]) == subset {
                let (best, _) = first_minimum(entries.iter().map(|&p| saturated_error(texel, p)));
                error = error.wrapping_add(best);
            }
        }
        if error >= max_error {
            return i32::MAX;
        }
    }
    error
}

/// Chooses palette indices for every visible texel and returns the summed
/// error. `alpha_mask` components are forced to 255 in texels and palette.
#[expect(
    clippy::too_many_arguments,
    reason = "index selection needs the tile, endpoints, p-bits, index width and alpha mask"
)]
fn select_indices(
    tile: &Tile,
    partition: &[u8; 16],
    info: &ModeInfo,
    endpoints: &[[u32; 2]; 2],
    p_bits: &[i32],
    index_bits: u32,
    alpha_mask: u32,
    indices: &mut [u8; 16],
) -> i32 {
    let palette_mask = alpha_mask | if info.alpha_depth == 0 { ALPHA } else { 0 };
    let mut error = 0i32;
    for (subset, &first) in endpoints[0].iter().enumerate().take(info.subsets) {
        let [p0, p1] = endpoint_p_bits(info, p_bits, subset);
        let c0 = quantize(first, info.color_depth, info.alpha_depth, p0) | palette_mask;
        let c1 =
            quantize(endpoints[1][subset], info.color_depth, info.alpha_depth, p1) | palette_mask;
        let mut entries = [[0; 4]; 16];
        let weights = WEIGHTS[index_bits as usize - 2];
        for (entry, value) in entries.iter_mut().zip(palette(c0, c1, weights)) {
            *entry = value;
        }
        let entries = &entries[..weights.len()];
        for (i, position) in tile.positions() {
            if usize::from(partition[position]) != subset {
                continue;
            }
            let texel = tile.texels[i] | alpha_mask;
            let (best, index) = first_minimum(entries.iter().map(|&p| saturated_error(texel, p)));
            indices[position] = index as u8;
            error = error.wrapping_add(best);
        }
    }
    error
}

/// P-bits of a subset's two endpoints; -1 when the mode has none.
fn endpoint_p_bits(info: &ModeInfo, p_bits: &[i32], subset: usize) -> [i32; 2] {
    if info.p_bits == info.subsets {
        [p_bits[subset]; 2]
    } else if info.p_bits != 0 {
        [p_bits[subset * 2], p_bits[subset * 2 + 1]]
    } else {
        [-1; 2]
    }
}

struct BitWriter {
    low: u64,
    high: u64,
    offset: u32,
}

impl BitWriter {
    /// Appends `value` without masking it to `bits`: a wider value also sets
    /// the bits after the field.
    fn put(&mut self, value: u64, bits: u32) {
        if self.offset >= 64 {
            self.high |= value << (self.offset - 64);
        } else {
            self.low |= value << self.offset;
            if self.offset + bits > 64 {
                self.high |= value >> (64 - self.offset);
            }
        }
        self.offset += bits;
    }
}

/// The endpoints of each subset of `tile` in `info`'s mode: the colour
/// channels' first, then, when the mode has `separate_alpha` indices, the
/// alpha channel's, each through its `alpha_mask` half.
fn mode_endpoints(
    partition: &[u8; 16],
    tile: &Tile,
    info: &ModeInfo,
    alpha_mask: u32,
    separate_alpha: bool,
) -> [[u32; 2]; 2] {
    let (min, max) = subset_ranges(partition, tile, info.subsets);
    let mut endpoints = [[0; 2]; 2];
    for write_mask in [!alpha_mask, alpha_mask]
        .into_iter()
        .take(1 + usize::from(separate_alpha))
    {
        let inverse = !write_mask;
        let (min, max) = (min.map(|c| c | inverse), max.map(|c| c | inverse));
        select_endpoints(
            partition,
            tile,
            info.subsets,
            min,
            max,
            &mut endpoints,
            write_mask,
        );
    }
    endpoints
}

/// The p-bits of `endpoints` in `info`'s mode, the first `info.p_bits` of them.
fn mode_p_bits(info: &ModeInfo, endpoints: &[[u32; 2]; 2]) -> [i32; 4] {
    let mut p_bits = [0i32; 4];
    for (i, p) in p_bits.iter_mut().enumerate().take(info.p_bits) {
        let color = if info.p_bits == info.subsets {
            endpoints[0][i]
        } else {
            endpoints[i & 1][i >> 1]
        };
        *p = p_bit(color, info.color_depth, info.alpha_depth);
    }
    p_bits
}

/// Encodes `tile` with one mode, partition and index mode at rotation 0, and
/// returns the block and its summed palette error.
fn encode(mode: usize, partition_index: usize, index_mode: u32, tile: &Tile) -> ([u8; 16], i32) {
    let info = &MODES[mode];
    let partition = if info.subsets == 1 {
        &ONE_SUBSET
    } else {
        &PARTITIONS[partition_index]
    };
    let anchors = [
        0,
        if info.subsets == 1 {
            0
        } else {
            ANCHORS[partition_index] as usize
        },
    ];
    let separate_alpha = info.alpha_index_bits != 0;
    let mut alpha_mask = if separate_alpha { ALPHA } else { 0 };
    if index_mode != 0 {
        alpha_mask = !alpha_mask;
    }

    let endpoints = mode_endpoints(partition, tile, info, alpha_mask, separate_alpha);
    let p_bits = mode_p_bits(info, &endpoints);
    let p_bits = &p_bits[..info.p_bits];

    let mut color_indices = [0u8; 16];
    let mut alpha_indices = [0u8; 16];
    let mut error = select_indices(
        tile,
        partition,
        info,
        &endpoints,
        p_bits,
        info.color_index_bits,
        alpha_mask,
        &mut color_indices,
    );
    if separate_alpha {
        error = error.wrapping_add(select_indices(
            tile,
            partition,
            info,
            &endpoints,
            p_bits,
            info.alpha_index_bits,
            !alpha_mask,
            &mut alpha_indices,
        ));
    }

    let color_count = 1u8 << info.color_index_bits;
    let alpha_count = 1u8 << info.alpha_index_bits;
    let color_swap = anchors.map(|anchor| color_indices[anchor] >= color_count >> 1);
    let alpha_swap = alpha_indices[0] >= alpha_count >> 1;

    let mut block = BitWriter {
        low: 0,
        high: 0,
        offset: 0,
    };
    block.put(1 << mode, mode as u32 + 1);
    block.put(partition_index as u64, info.partition_bits);
    block.put(0, info.rotation_bits);
    block.put(index_mode.into(), info.index_mode_bits);

    let mut put_endpoints = |component: usize, bits: u32, swap: &dyn Fn(usize) -> bool| {
        for (subset, &first) in endpoints[0].iter().enumerate().take(info.subsets) {
            let [p0, p1] = endpoint_p_bits(info, p_bits, subset);
            let values = [first, endpoints[1][subset]].map(|c| c.to_le_bytes()[component]);
            let codes = [
                quantize_component(values[0], bits, p0),
                quantize_component(values[1], bits, p1),
            ];
            let order = if swap(subset) { [1, 0] } else { [0, 1] };
            for e in order {
                block.put(codes[e].into(), bits);
            }
        }
    };
    let color_endpoint_swap = |subset: usize| {
        if index_mode == 0 {
            color_swap[subset]
        } else {
            alpha_swap
        }
    };
    for component in 0..3 {
        put_endpoints(component, info.color_depth, &color_endpoint_swap);
    }
    if info.alpha_depth != 0 {
        let alpha_endpoint_swap = |subset: usize| {
            if separate_alpha && index_mode == 0 {
                alpha_swap
            } else {
                color_swap[subset]
            }
        };
        put_endpoints(3, info.alpha_depth, &alpha_endpoint_swap);
    }
    for &p in p_bits {
        block.put(p as u64, 1);
    }

    for (i, &index) in color_indices.iter().enumerate() {
        let subset = usize::from(partition[i]);
        let index = if color_swap[subset] {
            index ^ (color_count - 1)
        } else {
            index
        };
        let bits = info.color_index_bits - u32::from(i == anchors[subset]);
        block.put(index.into(), bits);
    }
    if separate_alpha {
        for (i, &index) in alpha_indices.iter().enumerate() {
            let index = if alpha_swap {
                index ^ (alpha_count - 1)
            } else {
                index
            };
            block.put(index.into(), info.alpha_index_bits - u32::from(i == 0));
        }
    }

    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&block.low.to_le_bytes());
    bytes[8..].copy_from_slice(&block.high.to_le_bytes());
    (bytes, error)
}

/// The modes an opaque narrow block of at most [`FEW_COLORS`] colours tries,
/// in order; all keep its alpha channel at 255. Their endpoints are each
/// subset's range bounds, quantized: mode 3 has no alpha channel, and its
/// p-bits reach every value whose components share a parity; mode 5 has a
/// separate 8-bit alpha channel, whose values reach both 0 and 255; mode 6,
/// whose full alpha value takes p-bit 1, reaches only odd values. Mode 3
/// takes the first partition, without a search.
const FEW_COLOR_MODES: [usize; 3] = [3, 5, 6];
/// The colours up to which an opaque narrow block tries [`FEW_COLOR_MODES`]:
/// a block of at most four colours is where a palette of four entries a
/// subset, as modes 3 and 5 have, can match the error of mode 6. A block of
/// more colours takes mode 6 alone, whose 16 entries interpolate between them.
const FEW_COLORS: usize = 4;

/// Encodes one block with the fast mode selection: a block of one colour
/// through [`super::solid`], otherwise the mode from the block's colour range
/// and alpha channel, and for an opaque narrow block of few colours the first
/// of [`FEW_COLOR_MODES`] with the smallest error, where a block without error
/// ends the search.
pub(super) fn encode_block(tile: &Tile) -> [u8; 16] {
    let ([min, _], [max, _]) = subset_ranges(&ONE_SUBSET, tile, 1);
    if min == max {
        return super::solid::encode(min);
    }
    let (min_alpha, max_alpha) = (min >> 24, max >> 24);
    let delta = difference(channels(max), channels(min));
    let variance = dot(delta, delta);
    let wide = variance > MIN_VARIANCE_FOR_MODE_CHANGE;
    let opaque = min_alpha == 255 && max_alpha == 255;
    let mut index_mode = 0;
    let mode = if opaque {
        if wide { 1 } else { 6 }
    } else if min_alpha == max_alpha {
        if wide { 7 } else { 6 }
    } else if wide {
        index_mode = u32::from(distinct_values(tile, !ALPHA) > distinct_values(tile, ALPHA));
        4
    } else {
        5
    };
    let single = [mode];
    let modes = if opaque && !wide && has_few_colors(tile) {
        &FEW_COLOR_MODES[..]
    } else {
        &single[..]
    };

    let mut best = ([0; 16], i32::MAX);
    for &mode in modes {
        let partition = if mode == 1 || mode == 7 {
            frequent_partition(tile)
        } else {
            0
        };
        let candidate = encode(mode, partition, index_mode, tile);
        if candidate.1 < best.1 {
            best = candidate;
        }
        if best.1 == 0 {
            break;
        }
    }
    best.0
}

/// Whether the tile has at most [`FEW_COLORS`] distinct colours; it stops at
/// the first colour past them.
fn has_few_colors(tile: &Tile) -> bool {
    let mut colors = [0u32; FEW_COLORS];
    let mut count = 0;
    for &texel in tile.texels() {
        let color = texel & !ALPHA;
        if !colors[..count].contains(&color) {
            if count == FEW_COLORS {
                return false;
            }
            colors[count] = color;
            count += 1;
        }
    }
    true
}

/// The number of distinct values of `texel & mask` over the tile.
fn distinct_values(tile: &Tile, mask: u32) -> usize {
    let texels = tile.texels();
    (0..texels.len())
        .filter(|&i| {
            !texels[..i]
                .iter()
                .any(|&seen| seen & mask == texels[i] & mask)
        })
        .count()
}

/// The frequent partition of the smallest partition error.
fn frequent_partition(tile: &Tile) -> usize {
    let mut partition = 0;
    let mut lowest = i32::MAX;
    for p in FREQUENT_PARTITIONS {
        let error = partition_error(tile, p, lowest);
        if error < lowest {
            lowest = error;
            partition = p;
        }
    }
    partition
}
