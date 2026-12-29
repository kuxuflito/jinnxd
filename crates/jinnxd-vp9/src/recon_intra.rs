//! Intra prediction edges of a transform block (8-bit).

use crate::common::MacroBlockD;
use crate::decode_frame::FrameState;
use crate::decoder::{Res, at};
use crate::dsp::intra_pred::{IntraPredictor, predict};
use crate::tx::TxType;
use crate::types::PredictionMode;

/// Transform type per intra mode.
pub(crate) const INTRA_MODE_TO_TX_TYPE: [TxType; 10] = [
    TxType::DctDct,   // DC
    TxType::AdstDct,  // V
    TxType::DctAdst,  // H
    TxType::DctDct,   // D45
    TxType::AdstAdst, // D135
    TxType::AdstDct,  // D117
    TxType::DctAdst,  // D153
    TxType::DctAdst,  // D207
    TxType::AdstDct,  // D63
    TxType::AdstAdst, // TM
];

const NEED_LEFT: u8 = 1 << 1;
const NEED_ABOVE: u8 = 1 << 2;
const NEED_ABOVE_RIGHT: u8 = 1 << 3;

/// Edges each intra mode reads.
const EXTEND_MODES: [u8; 10] = [
    NEED_ABOVE | NEED_LEFT, // DC
    NEED_ABOVE,             // V
    NEED_LEFT,              // H
    NEED_ABOVE_RIGHT,       // D45
    NEED_LEFT | NEED_ABOVE, // D135
    NEED_LEFT | NEED_ABOVE, // D117
    NEED_LEFT | NEED_ABOVE, // D153
    NEED_LEFT,              // D207
    NEED_ABOVE_RIGHT,       // D63
    NEED_LEFT | NEED_ABOVE, // TM
];

/// Predicts the transform block at (`aoff`, `loff`) 4x4 units of a plane
/// block whose width is `1 << bwl_in` 4x4 units.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame and block state are separate borrows; the rest locate one transform block"
)]
pub(crate) fn predict_intra_block(
    fs: &mut FrameState,
    xd: &MacroBlockD,
    bwl_in: i32,
    tx_size: u8,
    mode: PredictionMode,
    aoff: i32,
    loff: i32,
    plane: usize,
) -> Res<()> {
    let bw = 1 << bwl_in;
    let txw = 1 << tx_size;
    let have_top = loff != 0 || xd.above_mi.is_some();
    let have_left = aoff != 0 || xd.left_mi.is_some();
    let have_right = aoff + txw < bw;
    let extend = at(&EXTEND_MODES, mode as usize)?;

    let pd = &xd.plane[plane];
    let stride = pd.dst.stride as usize;
    let dst = pd.dst.offset + 4 * loff as usize * stride + 4 * aoff as usize;
    let bs = 4usize << tx_size;
    let (frame_width, frame_height) = fs.cur_size[plane];
    let x0 = (-xd.mb_to_left_edge >> (3 + pd.subsampling_x)) + 4 * aoff;
    let y0 = (-xd.mb_to_top_edge >> (3 + pd.subsampling_y)) + 4 * loff;
    let frame = &fs.cur;
    let pixel = |offset: usize| frame.get(offset);

    let mut left = [0u8; 32];
    // `above[16]` is the first pixel of the row above, `above[15]` the corner.
    let mut above = [0u8; 64 + 16];
    const ROW: usize = 16;
    // The 4x4 fast path reads the corner and the eight samples above directly
    // from the frame.
    let mut in_place = false;

    if extend & NEED_LEFT != 0 {
        if have_left {
            let rows = if xd.mb_to_bottom_edge < 0 && y0 + bs as i32 > frame_height {
                (frame_height - y0) as isize
            } else {
                bs as isize
            };
            // Rows past the frame repeat its last row, which lies above the
            // block when the block starts below the frame.
            let (top, count) = if rows > 0 {
                (0, rows as usize)
            } else {
                (rows - 1, 1)
            };
            let start = (dst as isize + top * stride as isize - 1) as usize;
            frame.column(start, stride, &mut left[..count]);
            let last = left[count - 1];
            left[count..bs].fill(last);
        } else {
            left[..bs].fill(129);
        }
    }

    let above_ref = dst - stride;
    if extend & NEED_ABOVE != 0 {
        if have_top {
            if xd.mb_to_right_edge < 0 {
                if x0 + bs as i32 <= frame_width {
                    above[ROW..ROW + bs].copy_from_slice(frame.row(above_ref, bs));
                } else if x0 <= frame_width {
                    let r = (frame_width - x0) as usize;
                    above[ROW..ROW + r].copy_from_slice(frame.row(above_ref, r));
                    let last = above[ROW + r - 1];
                    above[ROW + r..ROW + bs].fill(last);
                }
            } else if bs == 4 && have_right && have_left {
                in_place = true;
            } else {
                above[ROW..ROW + bs].copy_from_slice(frame.row(above_ref, bs));
            }
            above[ROW - 1] = if have_left { pixel(above_ref - 1) } else { 129 };
        } else {
            above[ROW..ROW + bs].fill(127);
            above[ROW - 1] = 127;
        }
    }

    if extend & NEED_ABOVE_RIGHT != 0 {
        if have_top {
            if xd.mb_to_right_edge < 0 {
                if x0 + 2 * bs as i32 <= frame_width {
                    if have_right && bs == 4 {
                        above[ROW..ROW + 2 * bs].copy_from_slice(frame.row(above_ref, 2 * bs));
                    } else {
                        above[ROW..ROW + bs].copy_from_slice(frame.row(above_ref, bs));
                        let last = above[ROW + bs - 1];
                        above[ROW + bs..ROW + 2 * bs].fill(last);
                    }
                } else if x0 + bs as i32 <= frame_width {
                    let r = (frame_width - x0) as usize;
                    if have_right && bs == 4 {
                        above[ROW..ROW + r].copy_from_slice(frame.row(above_ref, r));
                        let last = above[ROW + r - 1];
                        above[ROW + r..ROW + 2 * bs].fill(last);
                    } else {
                        above[ROW..ROW + bs].copy_from_slice(frame.row(above_ref, bs));
                        let last = above[ROW + bs - 1];
                        above[ROW + bs..ROW + 2 * bs].fill(last);
                    }
                } else if x0 <= frame_width {
                    let r = (frame_width - x0) as usize;
                    above[ROW..ROW + r].copy_from_slice(frame.row(above_ref, r));
                    let last = above[ROW + r - 1];
                    above[ROW + r..ROW + 2 * bs].fill(last);
                }
            } else if bs == 4 && have_right && have_left {
                in_place = true;
            } else {
                above[ROW..ROW + bs].copy_from_slice(frame.row(above_ref, bs));
                if bs == 4 && have_right {
                    above[ROW + bs..ROW + 2 * bs].copy_from_slice(frame.row(above_ref + bs, bs));
                } else {
                    let last = above[ROW + bs - 1];
                    above[ROW + bs..ROW + 2 * bs].fill(last);
                }
            }
            above[ROW - 1] = if have_left { pixel(above_ref - 1) } else { 129 };
        } else {
            above[ROW..ROW + 2 * bs].fill(127);
            above[ROW - 1] = 127;
        }
    }

    let mut frame_above = [0u8; 9];
    let above_edge: &[u8] = if in_place {
        frame_above.copy_from_slice(frame.row(above_ref - 1, 9));
        &frame_above
    } else {
        &above[ROW - 1..]
    };

    use IntraPredictor::*;
    let predictor = match mode {
        PredictionMode::DcPred => match (have_left, have_top) {
            (false, false) => Dc128,
            (false, true) => DcTop,
            (true, false) => DcLeft,
            (true, true) => Dc,
        },
        PredictionMode::VPred => V,
        PredictionMode::HPred => H,
        PredictionMode::D45Pred => D45,
        PredictionMode::D135Pred => D135,
        PredictionMode::D117Pred => D117,
        PredictionMode::D153Pred => D153,
        PredictionMode::D207Pred => D207,
        PredictionMode::D63Pred => D63,
        _ => Tm,
    };
    let mut out = fs
        .cur
        .block_mut(dst, stride, bs, bs)
        .expect("intra block inside the frame");
    predict(predictor, bs, &mut out, above_edge, &left);
    Ok(())
}
