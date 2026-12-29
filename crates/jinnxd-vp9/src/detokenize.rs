//! Coefficient token decoding and dequantization.

use crate::common::MacroBlockD;
use crate::constants::{
    CAT1_MIN_VAL, CAT2_MIN_VAL, CAT3_MIN_VAL, CAT4_MIN_VAL, CAT5_MIN_VAL, CAT6_MIN_VAL, PIVOT_NODE,
};
use crate::decode_frame::{FrameState, Tile};
use crate::decoder::{Res, at};
use crate::luts::{
    CAT1_PROB, CAT2_PROB, CAT3_PROB, CAT4_PROB, CAT5_PROB, CAT6_PROB, PARETO8_FULL, ScanOrder,
    band_translate,
};
use crate::mode_info::ModeInfo;

const EOB_CONTEXT_NODE: usize = 0;
const ZERO_CONTEXT_NODE: usize = 1;
const ONE_CONTEXT_NODE: usize = 2;

/// Token context from the two previously decoded neighbors of scan position `c`.
fn coef_context(neighbors: &[i16], token_cache: &[u8; 1024], c: usize) -> usize {
    (1 + token_cache[neighbors[2 * c] as usize] as usize
        + token_cache[neighbors[2 * c + 1] as usize] as usize)
        >> 1
}

/// Decodes the tokens of one transform block into `dqcoeff` and returns the
/// end of block (one past the last decoded position).
#[expect(
    clippy::too_many_arguments,
    reason = "the tile reader and frame probabilities have separate borrows; the remaining inputs describe coefficient decoding"
)]
fn decode_coefs(
    tile: &mut Tile,
    fs: &FrameState,
    plane_type: usize,
    tx_size: u8,
    dq: [i16; 2],
    mut ctx: usize,
    sc: &ScanOrder,
    is_inter: bool,
) -> Res<i32> {
    let max_eob = 16usize << (tx_size << 1);
    let reference = is_inter as usize;
    let probs = &fs.fc.coef_probs[tx_size as usize][plane_type][reference];
    // Tokens and ends of block are not counted, so the coefficient counts
    // returned to the guest stay 0 and its backward adaptation sees no
    // tokens. This follows the recorded decodes; counting into the frame
    // counts changes guest-visible data and waits for a console comparison of
    // the counter buffer.
    //
    // A position's context reads its two neighbors, which precede it in scan
    // order, so they hold this block's tokens and the cache needs no clearing.
    let token_cache = &mut tile.token_cache;
    let bands = band_translate(tx_size);
    let dq_shift = (tx_size == 3) as u32;
    let mut dqv = dq[0] as i32;
    let (scan, neighbors) = (sc.scan, sc.neighbors);

    let r = &mut tile.reader;
    let (mut value, mut count, mut range) = (r.value, r.count, r.range);
    macro_rules! read {
        ($prob:expr) => {
            r.read_bool($prob, &mut value, &mut count, &mut range)
        };
    }
    macro_rules! coeff {
        ($probs:expr, $n:expr) => {
            r.read_coeff(&$probs, $n, &mut value, &mut count, &mut range)
        };
    }
    let mut c = 0;
    while c < max_eob {
        let mut band = bands[c] as usize;
        let mut prob = probs[band][ctx];
        if read!(prob[EOB_CONTEXT_NODE]) == 0 {
            break;
        }

        while read!(prob[ZERO_CONTEXT_NODE]) == 0 {
            dqv = dq[1] as i32;
            token_cache[scan[c] as usize] = 0;
            c += 1;
            if c >= max_eob {
                // Zero tokens up to the end, without an end-of-block token.
                (r.value, r.count, r.range) = (value, count, range);
                return Ok(c as i32);
            }
            ctx = coef_context(neighbors, token_cache, c);
            band = bands[c] as usize;
            prob = probs[band][ctx];
        }

        let v;
        if read!(prob[ONE_CONTEXT_NODE]) != 0 {
            // A guest pivot probability of 0 has no table row and is a fault.
            let p = at(&PARETO8_FULL, (prob[PIVOT_NODE] as i32) - 1)?;
            if read!(p[0]) != 0 {
                let val;
                if read!(p[3]) != 0 {
                    token_cache[scan[c] as usize] = 5;
                    if read!(p[5]) != 0 {
                        if read!(p[7]) != 0 {
                            val = CAT6_MIN_VAL + coeff!(CAT6_PROB, 14);
                        } else {
                            val = CAT5_MIN_VAL + coeff!(CAT5_PROB, 5);
                        }
                    } else if read!(p[6]) != 0 {
                        val = CAT4_MIN_VAL + coeff!(CAT4_PROB, 4);
                    } else {
                        val = CAT3_MIN_VAL + coeff!(CAT3_PROB, 3);
                    }
                } else {
                    token_cache[scan[c] as usize] = 4;
                    if read!(p[4]) != 0 {
                        val = CAT2_MIN_VAL + coeff!(CAT2_PROB, 2);
                    } else {
                        val = CAT1_MIN_VAL + coeff!(CAT1_PROB, 1);
                    }
                }
                v = ((val as i64 * dqv as i64) >> dq_shift) as i32;
            } else if read!(p[1]) != 0 {
                token_cache[scan[c] as usize] = 3;
                v = ((3 + read!(p[2])) * dqv) >> dq_shift;
            } else {
                token_cache[scan[c] as usize] = 2;
                v = (2 * dqv) >> dq_shift;
            }
        } else {
            token_cache[scan[c] as usize] = 1;
            v = dqv >> dq_shift;
        }

        let negative = read!(128) != 0;
        tile.dqcoeff[scan[c] as usize] = if negative { -v } else { v };
        c += 1;
        ctx = coef_context(neighbors, token_cache, c);
        dqv = dq[1] as i32;
    }

    (r.value, r.count, r.range) = (value, count, range);
    Ok(c as i32)
}

/// How many context entries of a transform block lie beyond the frame edge, in
/// bits of the packed context word.
fn ctx_shift(max: u32, position: i32, blocks: u32) -> usize {
    if max != 0 && blocks + position as u32 > max {
        ((blocks - (max - position as u32)) * 8) as usize
    } else {
        0
    }
}

/// Decodes one transform block's tokens and updates the above and left
/// nonzero contexts. Returns the end of block.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame and tile are separate borrows; the scan, mode and coordinates identify one transform block"
)]
pub(crate) fn decode_block_tokens(
    fs: &mut FrameState,
    tile: &mut Tile,
    plane: usize,
    sc: &ScanOrder,
    x: i32,
    y: i32,
    tx_size: u8,
    mi: &ModeInfo,
) -> Res<i32> {
    let xd: &MacroBlockD = &tile.xd;
    let pd = xd.plane[plane];
    let dequant = pd.seg_dequant[mi.segment_id as usize];
    let above = pd.above_context + x as usize;
    let left = pd.left_context + y as usize;
    let entries = 1usize << tx_size;
    let (shift_a, shift_l) = if tx_size == 0 {
        (0, 0)
    } else {
        (
            ctx_shift(xd.max_blocks_wide, x, entries as u32),
            ctx_shift(xd.max_blocks_high, y, entries as u32),
        )
    };
    let ctx = fs.cm.above_context[above..][..entries]
        .iter()
        .any(|&v| v != 0) as usize
        + xd.left_context[plane][left..][..entries]
            .iter()
            .any(|&v| v != 0) as usize;

    let eob = decode_coefs(
        tile,
        fs,
        (plane > 0) as usize,
        tx_size,
        dequant,
        ctx,
        sc,
        mi.is_inter_block(),
    )?;

    // Little-endian words of ones, shifted right: entries beyond the frame
    // edge are cleared.
    let set = |shift: usize, k: usize| (eob > 0 && k < entries - shift / 8) as i8;
    for k in 0..entries {
        fs.cm.above_context[above + k] = set(shift_a, k);
        tile.xd.left_context[plane][left + k] = set(shift_l, k);
    }
    Ok(eob)
}
