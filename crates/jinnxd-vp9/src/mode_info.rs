//! Per-block mode information, and the modes and vectors of sub-8x8 blocks.

use crate::constants::INTRA_FRAME;
use crate::luts::UV_TXSIZE_LOOKUP;
use crate::mv::Mv;
use crate::types::{BlockSize, PredictionMode};

/// Mode and motion vectors of one 4x4 sub-block of a block smaller than 8x8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BModeInfo {
    pub mode: PredictionMode,
    pub(crate) mv: [Mv; 2],
}

/// Decoded parameters of one block, shared by every mode-info unit it covers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ModeInfo {
    pub(crate) sb_type: BlockSize,
    pub mode: PredictionMode,
    /// Transform size index (`TxSize`).
    pub(crate) tx_size: u8,
    pub skip: i8,
    pub(crate) segment_id: i8,
    /// Valid only when the segmentation map is temporally predicted.
    pub(crate) seg_id_predicted: i8,
    /// Intra blocks only.
    pub(crate) uv_mode: PredictionMode,
    /// Inter blocks only.
    pub(crate) interp_filter: u8,
    /// Reference frames; `INTRA_FRAME` or `NONE_FRAME` when unused.
    pub(crate) ref_frame: [i8; 2],
    pub(crate) mv: [Mv; 2],
    pub(crate) bmi: [BModeInfo; 4],
}

/// Sub-blocks searched for a neighbor's vector, by sub-block index and
/// whether the search column is nonzero.
const IDX_N_COLUMN_TO_SUBBLOCK: [[usize; 2]; 4] = [[1, 2], [1, 3], [3, 2], [3, 3]];

/// Average of four quarter-pel components, rounded away from zero.
fn round_mv_comp_q4(value: i32) -> i32 {
    (if value < 0 { value - 2 } else { value + 2 }) / 4
}

/// Average of two components, rounded away from zero.
fn round_mv_comp_q2(value: i32) -> i32 {
    (if value < 0 { value - 1 } else { value + 1 }) / 2
}

impl ModeInfo {
    /// Luma mode of sub-block `block`, or the block mode for 8x8 and larger.
    pub(crate) fn y_mode(&self, block: usize) -> PredictionMode {
        if self.sb_type < BlockSize::Block8x8 {
            self.bmi[block].mode
        } else {
            self.mode
        }
    }

    /// Chroma transform size index for a plane subsampled by `ss_x`, `ss_y`.
    pub(crate) fn uv_tx_size(&self, ss_x: usize, ss_y: usize) -> u8 {
        UV_TXSIZE_LOOKUP[self.sb_type as usize][self.tx_size as usize][ss_x][ss_y]
    }

    pub(crate) fn is_inter_block(&self) -> bool {
        self.ref_frame[0] > INTRA_FRAME
    }

    pub(crate) fn has_second_ref(&self) -> bool {
        self.ref_frame[1] > INTRA_FRAME
    }

    /// Vector `which` of the sub-block next to the searching block when this
    /// block is smaller than 8x8 and `block` is nonnegative, else the block vector.
    pub(crate) fn sub_block_mv(&self, which: usize, search_col: i32, block: i32) -> Mv {
        if block >= 0 && self.sb_type < BlockSize::Block8x8 {
            let sub = IDX_N_COLUMN_TO_SUBBLOCK[block as usize][(search_col == 0) as usize];
            self.bmi[sub].mv[which]
        } else {
            self.mv[which]
        }
    }

    /// Chroma vector `idx` of a 4x4 chroma block covering all four sub-blocks.
    pub(crate) fn mv_pred_q4(&self, idx: usize) -> Mv {
        let sum = |f: fn(&Mv) -> i16| self.bmi.iter().map(|b| f(&b.mv[idx]) as i32).sum::<i32>();
        Mv::new(
            round_mv_comp_q4(sum(|m| m.row)) as i16,
            round_mv_comp_q4(sum(|m| m.col)) as i16,
        )
    }

    /// Chroma vector `idx` of a chroma block covering sub-blocks `block0` and `block1`.
    pub(crate) fn mv_pred_q2(&self, idx: usize, block0: usize, block1: usize) -> Mv {
        let (a, b) = (self.bmi[block0].mv[idx], self.bmi[block1].mv[idx]);
        Mv::new(
            round_mv_comp_q2(a.row as i32 + b.row as i32) as i16,
            round_mv_comp_q2(a.col as i32 + b.col as i32) as i16,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_block_vectors_follow_the_search_column() {
        let mut mi = ModeInfo {
            sb_type: BlockSize::Block4x8,
            ..Default::default()
        };
        for (i, b) in mi.bmi.iter_mut().enumerate() {
            b.mv[1] = Mv::new(i as i16, 0);
        }
        mi.mv[1] = Mv::new(9, 9);
        assert_eq!(mi.sub_block_mv(1, 0, 2).row, 2);
        assert_eq!(mi.sub_block_mv(1, -1, 2).row, 3);
        assert_eq!(mi.sub_block_mv(1, 0, -1), Mv::new(9, 9));
        mi.sb_type = BlockSize::Block8x8;
        assert_eq!(mi.sub_block_mv(1, 0, 2), Mv::new(9, 9));
    }
}
