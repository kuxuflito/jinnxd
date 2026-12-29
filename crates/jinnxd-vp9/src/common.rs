//! Frame and block decoding state: the frame (`Vp9Common`), the block being
//! decoded (`MacroBlockD`) and its planes, the reference buffers and the loop
//! filter state.
//!
//! The frame owns its buffers and blocks refer to them by index: `MiGrid`
//! entries index `mip`, plane contexts are offsets into `above_context` and the
//! block's `left_context`.

use crate::constants::{
    MAX_MB_PLANE, MAX_SEGMENTS, MI_BLOCK_SIZE, MI_SIZE, MI_SIZE_LOG2, NUM_PING_PONG_BUFFERS,
    REFS_PER_FRAME, SWITCHABLE_FILTERS,
};
use crate::luts::MAX_TX_SIZE_LOOKUP;
use crate::mode_info::ModeInfo;
use crate::mv::{Mv, MvRef};
use crate::quant::{ac_quant, dc_quant};
use crate::scale::ScaleFactors;
use crate::segmentation::Segmentation;
use crate::tile::{TileInfo, mi_cols_aligned_to_sb};
use crate::types::{CodecErr, FrameType, InternalError};
use crate::video::{Vp9Mv, Vp9MvRef};
use crate::worker::{self, Buffer};

/// Loop filter thresholds of one filter level, replicated across 16 lanes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoopFilterThresh {
    pub(crate) mblim: [u8; 16],
    pub(crate) lim: [u8; 16],
    pub(crate) hev_thr: [u8; 16],
}

/// Thresholds per filter level and the filter level per segment, reference
/// frame and mode delta class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopFilterInfoN {
    pub(crate) lfthr: [LoopFilterThresh; 64],
    pub(crate) lvl: [[[u8; 2]; 4]; MAX_SEGMENTS],
}

impl Default for LoopFilterInfoN {
    fn default() -> Self {
        Self {
            lfthr: [LoopFilterThresh::default(); 64],
            lvl: Default::default(),
        }
    }
}

/// Edge masks of the 8x8 blocks of one 64x64 region, one bit per block and
/// one array entry per transform size: `left_*` filter the left edge,
/// `above_*` the top edge and `int_4x4_*` the inner 4x4 edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopFilterMask {
    pub(crate) left_y: [u64; 4],
    pub(crate) above_y: [u64; 4],
    pub(crate) int_4x4_y: u64,
    pub(crate) left_uv: [u16; 4],
    pub(crate) above_uv: [u16; 4],
    pub(crate) int_4x4_uv: u16,
    /// Filter level per 8x8 block.
    pub(crate) lfl_y: [u8; 64],
}

impl Default for LoopFilterMask {
    fn default() -> Self {
        Self {
            left_y: [0; 4],
            above_y: [0; 4],
            int_4x4_y: 0,
            left_uv: [0; 4],
            above_uv: [0; 4],
            int_4x4_uv: 0,
            lfl_y: [0; 64],
        }
    }
}

/// Loop filter parameters of a frame and its edge masks.
#[derive(Debug, Default)]
pub(crate) struct LoopFilter<'a> {
    pub(crate) filter_level: i32,
    last_filt_level: i32,
    pub(crate) sharpness_level: i32,
    pub(crate) last_sharpness_level: i32,
    pub(crate) mode_ref_delta_enabled: bool,
    mode_ref_delta_update: bool,
    /// Level deltas for intra, last, golden and altref.
    pub(crate) ref_deltas: [i8; 4],
    last_ref_deltas: [i8; 4],
    /// Level deltas for zero and nonzero motion vectors.
    pub(crate) mode_deltas: [i8; 2],
    last_mode_deltas: [i8; 2],
    /// One mask per 64x64 region, `lfm_stride` per region row.
    pub(crate) lfm: Buffer<'a, LoopFilterMask>,
    pub(crate) lfm_stride: i32,
}

/// A plane region: offset of its origin in a surface allocation and its stride.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Buf2D {
    pub offset: usize,
    pub stride: i32,
}

/// One active reference: its frame buffer slot and scaling to the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RefBuffer {
    idx: i32,
    pub sf: ScaleFactors,
}

/// Per-plane block state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MacroBlockDPlane {
    pub(crate) subsampling_x: i32,
    pub(crate) subsampling_y: i32,
    pub dst: Buf2D,
    /// Offset of the block's first entry in the frame's above context.
    pub(crate) above_context: usize,
    /// Offset of the block's first entry in the block's left context row.
    pub(crate) left_context: usize,
    pub(crate) seg_dequant: [[i16; 2]; MAX_SEGMENTS],
    /// Width and height in 4x4 units, and their log2.
    pub(crate) n4_w: u16,
    pub(crate) n4_h: u16,
    pub(crate) n4_wl: u8,
    pub(crate) n4_hl: u8,
}

/// State of the block being decoded within a tile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MacroBlockD {
    pub plane: [MacroBlockDPlane; MAX_MB_PLANE],
    pub(crate) bmode_blocks_wl: u8,
    pub(crate) bmode_blocks_hl: u8,
    pub(crate) tile: TileInfo,
    pub(crate) mi_stride: i32,
    /// Index of the block's first unit in the mode-info grid.
    pub(crate) mi: usize,
    /// `mip` indices of the left and above blocks, when available for prediction.
    pub(crate) left_mi: Option<usize>,
    pub(crate) above_mi: Option<usize>,
    pub(crate) max_blocks_wide: u32,
    pub(crate) max_blocks_high: u32,
    /// Distance from the frame edges in 1/8 pel; negative toward left and top.
    pub(crate) mb_to_left_edge: i32,
    pub(crate) mb_to_right_edge: i32,
    pub(crate) mb_to_top_edge: i32,
    pub(crate) mb_to_bottom_edge: i32,
    /// Frame `above_context` offset of each plane's tile context row.
    pub(crate) above_context: [usize; MAX_MB_PLANE],
    pub(crate) left_context: [[i8; 16]; MAX_MB_PLANE],
    pub(crate) left_seg_context: [i8; 8],
    pub(crate) lossless: bool,
    pub(crate) corrupted: bool,
}

impl MacroBlockD {
    fn above<'a>(&self, mip: &'a Buffer<'_, ModeInfo>) -> Option<&'a ModeInfo> {
        self.above_mi.map(|i| &mip[i])
    }

    fn left<'a>(&self, mip: &'a Buffer<'_, ModeInfo>) -> Option<&'a ModeInfo> {
        self.left_mi.map(|i| &mip[i])
    }

    pub(crate) fn pred_context_seg_id(&self, mip: &Buffer<'_, ModeInfo>) -> usize {
        let sip = |m: Option<&ModeInfo>| m.map_or(0, |m| m.seg_id_predicted as i32);
        (sip(self.above(mip)) + sip(self.left(mip))) as usize
    }

    pub(crate) fn skip_context(&self, mip: &Buffer<'_, ModeInfo>) -> usize {
        let skip = |m: Option<&ModeInfo>| m.map_or(0, |m| m.skip as i32);
        (skip(self.above(mip)) + skip(self.left(mip))) as usize
    }

    /// Interpolation filter context: the neighbors' common filter, the one
    /// available filter, or `SWITCHABLE_FILTERS` when they differ.
    pub(crate) fn pred_context_switchable_interp(&self, mip: &Buffer<'_, ModeInfo>) -> usize {
        let filter = |m: Option<&ModeInfo>| m.map_or(SWITCHABLE_FILTERS, |m| m.interp_filter);
        let (left, above) = (filter(self.left(mip)), filter(self.above(mip)));
        let context = if left == above {
            left
        } else if left == SWITCHABLE_FILTERS {
            above
        } else if above == SWITCHABLE_FILTERS {
            left
        } else {
            SWITCHABLE_FILTERS
        };
        context as usize
    }

    /// 0: no intra neighbor; 1: one of two neighbors intra; 2: the only
    /// neighbor intra; 3: both neighbors intra.
    pub(crate) fn intra_inter_context(&self, mip: &Buffer<'_, ModeInfo>) -> usize {
        match (self.above(mip), self.left(mip)) {
            (Some(above), Some(left)) => match (!above.is_inter_block(), !left.is_inter_block()) {
                (true, true) => 3,
                (false, false) => 0,
                _ => 1,
            },
            (Some(edge), None) | (None, Some(edge)) => 2 * !edge.is_inter_block() as usize,
            (None, None) => 0,
        }
    }

    /// Transform size context of `current`, the block's own mode info.
    pub(crate) fn tx_size_context(&self, mip: &Buffer<'_, ModeInfo>, current: &ModeInfo) -> usize {
        let max_tx_size = MAX_TX_SIZE_LOOKUP[current.sb_type as usize] as i32;
        let size = |m: Option<&ModeInfo>| match m {
            Some(m) if m.skip == 0 => m.tx_size as i32,
            _ => max_tx_size,
        };
        let (above_mi, left_mi) = (self.above(mip), self.left(mip));
        let mut above = size(above_mi);
        let mut left = size(left_mi);
        if left_mi.is_none() {
            left = above;
        }
        if above_mi.is_none() {
            above = left;
        }
        (above + left > max_tx_size) as usize
    }

    pub(crate) fn setup_block_planes(&mut self, ss_x: i32, ss_y: i32) {
        for (i, plane) in self.plane.iter_mut().enumerate() {
            plane.subsampling_x = if i != 0 { ss_x } else { 0 };
            plane.subsampling_y = if i != 0 { ss_y } else { 0 };
        }
    }

    /// Points each plane's contexts at the block at `mi_row`, `mi_col`.
    pub(crate) fn set_skip_context(&mut self, mi_row: i32, mi_col: i32) {
        let above_idx = (mi_col * 2) as usize;
        let left_idx = ((mi_row * 2) & 15) as usize;
        for (plane, &above_context) in self.plane.iter_mut().zip(&self.above_context) {
            plane.above_context = above_context + (above_idx >> plane.subsampling_x);
            plane.left_context = left_idx >> plane.subsampling_y;
        }
    }

    /// Sets the edge distances and the neighbors available for prediction:
    /// the above unit unless on the first row, the left unit unless on the
    /// tile's first column. `grid` is the frame's mode-info grid.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block position and size and the frame size in mode-info units are independent values"
    )]
    pub(crate) fn set_mi_row_col(
        &mut self,
        grid: &Buffer<'_, Option<usize>>,
        mi_row: i32,
        bh: i32,
        mi_col: i32,
        bw: i32,
        mi_rows: i32,
        mi_cols: i32,
    ) {
        self.mb_to_top_edge = -(mi_row * MI_SIZE * 8);
        self.mb_to_bottom_edge = (mi_rows - bh - mi_row) * MI_SIZE * 8;
        self.mb_to_left_edge = -(mi_col * MI_SIZE * 8);
        self.mb_to_right_edge = (mi_cols - bw - mi_col) * MI_SIZE * 8;
        self.above_mi = if mi_row != 0 {
            grid[self.mi - self.mi_stride as usize]
        } else {
            None
        };
        self.left_mi = if mi_col > self.tile.mi_col_start {
            grid[self.mi - 1]
        } else {
            None
        };
    }

    /// Clears the planes' contexts for a skipped block.
    pub(crate) fn reset_skip_context(&mut self, above_context: &mut Buffer<'_, i8>) {
        for (plane, left) in self.plane.iter().zip(&mut self.left_context) {
            above_context[plane.above_context..][..plane.n4_w as usize].fill(0);
            left[plane.left_context..][..plane.n4_h as usize].fill(0);
        }
    }

    /// Clamps a reference vector to the block's reachable area.
    pub(crate) fn clamp_mv_ref(&self, mv: &mut Mv) {
        mv.clamp_ref(
            self.mb_to_left_edge,
            self.mb_to_right_edge,
            self.mb_to_top_edge,
            self.mb_to_bottom_edge,
        );
    }
}

/// Frame state shared by all tiles. The guest's probabilities and the counts
/// stay in the caller's `Vp9PictureInfo`; surfaces are passed alongside.
#[derive(Debug, Default)]
pub(crate) struct Vp9Common<'a> {
    pub width: i32,
    pub height: i32,
    pub(crate) subsampling_x: i32,
    pub(crate) subsampling_y: i32,
    pub(crate) use_prev_frame_mvs: bool,
    pub(crate) prev_frame_mvs: Buffer<'a, MvRef>,
    pub(crate) cur_frame_mvs: Buffer<'a, MvRef>,
    pub(crate) frame_refs: [RefBuffer; REFS_PER_FRAME],
    pub(crate) frame_type: FrameType,
    /// The frame uses only intra modes without being a key frame.
    pub(crate) intra_only: bool,
    pub(crate) allow_high_precision_mv: bool,
    // Sizes in 16-pixel macroblocks and 8-pixel mode-info units.
    pub(crate) mbs: i32,
    pub(crate) mb_rows: i32,
    pub(crate) mi_rows: i32,
    pub(crate) mb_cols: i32,
    pub(crate) mi_cols: i32,
    pub(crate) mi_stride: i32,
    pub(crate) base_qindex: i32,
    pub(crate) y_dc_delta_q: i32,
    pub(crate) uv_dc_delta_q: i32,
    pub(crate) uv_ac_delta_q: i32,
    /// DC and AC factors per segment.
    pub(crate) y_dequant: [[i16; 2]; MAX_SEGMENTS],
    pub(crate) uv_dequant: [[i16; 2]; MAX_SEGMENTS],
    /// Mode info with one extra row above and column left of the visible
    /// units; the visible origin is `mi_offset()`.
    pub(crate) mip: Buffer<'a, ModeInfo>,
    /// Per unit, the `mip` index of the block covering it.
    pub(crate) mi_grid_base: Buffer<'a, Option<usize>>,
    pub(crate) seg_map_array: [Buffer<'a, u8>; NUM_PING_PONG_BUFFERS],
    pub(crate) seg_map_idx: usize,
    pub(crate) prev_seg_map_idx: usize,
    pub(crate) interp_filter: u8,
    pub(crate) lf_info: LoopFilterInfoN,
    pub(crate) ref_frame_sign_bias: [i8; 4],
    pub(crate) lf: LoopFilter<'a>,
    pub(crate) seg: Segmentation,
    pub(crate) comp_fixed_ref: i8,
    pub(crate) comp_var_ref: [i8; 2],
    pub(crate) log2_tile_cols: i32,
    pub(crate) log2_tile_rows: i32,
    pub(crate) skip_loop_filter: i32,
    pub(crate) above_seg_context: Buffer<'a, i8>,
    /// Two entries per 8-pixel column per plane, plane after plane.
    pub(crate) above_context: Buffer<'a, i8>,
}

impl<'a> Vp9Common<'a> {
    /// Copy only frame parameters; mutable storage is installed from
    /// disjoint borrowed tile ranges below.
    fn worker_config<'s>(&self) -> Vp9Common<'s> {
        Vp9Common {
            width: self.width,
            height: self.height,
            subsampling_x: self.subsampling_x,
            subsampling_y: self.subsampling_y,
            use_prev_frame_mvs: self.use_prev_frame_mvs,
            frame_refs: self.frame_refs,
            frame_type: self.frame_type,
            intra_only: self.intra_only,
            allow_high_precision_mv: self.allow_high_precision_mv,
            mbs: self.mbs,
            mb_rows: self.mb_rows,
            mi_rows: self.mi_rows,
            mb_cols: self.mb_cols,
            mi_cols: self.mi_cols,
            mi_stride: self.mi_stride,
            base_qindex: self.base_qindex,
            y_dc_delta_q: self.y_dc_delta_q,
            uv_dc_delta_q: self.uv_dc_delta_q,
            uv_ac_delta_q: self.uv_ac_delta_q,
            y_dequant: self.y_dequant,
            uv_dequant: self.uv_dequant,
            seg_map_idx: self.seg_map_idx,
            prev_seg_map_idx: self.prev_seg_map_idx,
            interp_filter: self.interp_filter,
            lf_info: self.lf_info,
            ref_frame_sign_bias: self.ref_frame_sign_bias,
            seg: self.seg,
            comp_fixed_ref: self.comp_fixed_ref,
            comp_var_ref: self.comp_var_ref,
            log2_tile_cols: self.log2_tile_cols,
            log2_tile_rows: self.log2_tile_rows,
            skip_loop_filter: self.skip_loop_filter,
            lf: LoopFilter {
                filter_level: self.lf.filter_level,
                last_filt_level: self.lf.last_filt_level,
                sharpness_level: self.lf.sharpness_level,
                last_sharpness_level: self.lf.last_sharpness_level,
                mode_ref_delta_enabled: self.lf.mode_ref_delta_enabled,
                mode_ref_delta_update: self.lf.mode_ref_delta_update,
                ref_deltas: self.lf.ref_deltas,
                last_ref_deltas: self.lf.last_ref_deltas,
                mode_deltas: self.lf.mode_deltas,
                last_mode_deltas: self.lf.last_mode_deltas,
                lfm_stride: self.lf.lfm_stride,
                lfm: Buffer::default(),
            },
            ..Default::default()
        }
    }

    pub(crate) fn tile_views<'s>(
        &'s mut self,
        columns: &[Vec<(usize, usize)>],
    ) -> Vec<Vp9Common<'s>> {
        let mut views: Vec<_> = columns.iter().map(|_| self.worker_config()).collect();
        let rows = self.mi_rows as usize;
        let cols = self.mi_cols as usize;
        let stride = self.mi_stride as usize;
        let offset = self.mi_offset();
        let aligned = mi_cols_aligned_to_sb(self.mi_cols) as usize;
        let grid_ranges: Vec<_> = columns
            .iter()
            .map(|ranges| {
                ranges
                    .iter()
                    .flat_map(|&(start, end)| {
                        (0..rows)
                            .map(move |y| offset + y * stride + start..offset + y * stride + end)
                    })
                    .collect()
            })
            .collect();
        let unit_ranges: Vec<_> = columns
            .iter()
            .map(|ranges| {
                ranges
                    .iter()
                    .flat_map(|&(start, end)| {
                        (0..rows).map(move |y| y * cols + start..y * cols + end)
                    })
                    .collect()
            })
            .collect();
        let masks_stride = self.lf.lfm_stride as usize;
        let masks_rows = rows.div_ceil(8);
        let mask_ranges: Vec<_> = columns
            .iter()
            .map(|ranges| {
                ranges
                    .iter()
                    .flat_map(|&(start, end)| {
                        (0..masks_rows).map(move |y| {
                            y * masks_stride + start / 8..y * masks_stride + end.div_ceil(8)
                        })
                    })
                    .collect()
            })
            .collect();
        let above_ranges: Vec<_> = columns
            .iter()
            .map(|ranges| {
                ranges
                    .iter()
                    .flat_map(|&(start, end)| {
                        (0..3).map(move |plane| {
                            let ss = usize::from(plane != 0);
                            let end = if end == cols { aligned } else { end };
                            plane * 2 * aligned + ((2 * start) >> ss)
                                ..plane * 2 * aligned + ((2 * end) >> ss)
                        })
                    })
                    .collect()
            })
            .collect();
        let seg_ranges: Vec<_> = columns
            .iter()
            .map(|ranges| {
                ranges
                    .iter()
                    .map(|&(start, end)| start..if end == cols { aligned } else { end })
                    .collect()
            })
            .collect();
        macro_rules! distribute {
            ($field:ident, $ranges:expr, $stride:expr) => {
                for (view, buffer) in views.iter_mut().zip(worker::split_rows(
                    self.$field.as_mut_slice(),
                    $ranges,
                    $stride,
                )) {
                    view.$field = buffer;
                }
            };
        }
        distribute!(mip, &grid_ranges, stride);
        distribute!(mi_grid_base, &grid_ranges, stride);
        distribute!(cur_frame_mvs, &unit_ranges, cols);
        distribute!(above_context, &above_ranges, 2 * aligned);
        distribute!(above_seg_context, &seg_ranges, aligned);
        for (view, buffer) in views.iter_mut().zip(worker::split_rows(
            self.lf.lfm.as_mut_slice(),
            &mask_ranges,
            masks_stride,
        )) {
            view.lf.lfm = buffer;
        }
        let (first, second) = self.seg_map_array.split_at_mut(1);
        let (current, previous) = if self.seg_map_idx == 0 {
            (&mut first[0], &second[0])
        } else {
            (&mut second[0], &first[0])
        };
        for (view, buffer) in views.iter_mut().zip(worker::split_rows(
            current.as_mut_slice(),
            &unit_ranges,
            cols,
        )) {
            view.seg_map_array[self.seg_map_idx] = buffer;
            view.seg_map_array[self.prev_seg_map_idx] = Buffer::shared(previous.as_slice());
            view.prev_frame_mvs = Buffer::shared(self.prev_frame_mvs.as_slice());
        }
        views
    }

    pub(crate) fn frame_is_intra_only(&self) -> bool {
        self.frame_type == FrameType::Key || self.intra_only
    }

    /// Index of the first visible unit in `mip` and `mi_grid_base`.
    pub(crate) fn mi_offset(&self) -> usize {
        self.mi_stride as usize + 1
    }

    pub(crate) fn current_frame_seg_map(&self) -> &Buffer<'a, u8> {
        &self.seg_map_array[self.seg_map_idx]
    }

    pub(crate) fn current_frame_seg_map_mut(&mut self) -> &mut Buffer<'a, u8> {
        &mut self.seg_map_array[self.seg_map_idx]
    }

    pub(crate) fn last_frame_seg_map(&self) -> &Buffer<'a, u8> {
        &self.seg_map_array[self.prev_seg_map_idx]
    }

    pub(crate) fn last_frame_seg_map_mut(&mut self) -> &mut Buffer<'a, u8> {
        &mut self.seg_map_array[self.prev_seg_map_idx]
    }

    fn set_mb_mi(&mut self, width: i32, height: i32) {
        let align = |v: i32| (v + (1 << MI_SIZE_LOG2) - 1) & !((1 << MI_SIZE_LOG2) - 1);
        self.mi_cols = align(width) >> MI_SIZE_LOG2;
        self.mi_rows = align(height) >> MI_SIZE_LOG2;
        self.mi_stride = self.mi_cols + MI_BLOCK_SIZE;
        self.mb_cols = (self.mi_cols + 1) >> 1;
        self.mb_rows = (self.mi_rows + 1) >> 1;
        self.mbs = self.mb_rows * self.mb_cols;
    }

    /// Allocates zeroed per-frame buffers for a `width` x `height` frame.
    pub(crate) fn alloc_context_buffers(&mut self, width: i32, height: i32) {
        self.set_mb_mi(width, height);
        let mi_size = (self.mi_stride * (self.mi_rows + MI_BLOCK_SIZE)) as usize;
        self.mip = vec![ModeInfo::default(); mi_size].into();
        self.mi_grid_base = vec![None; mi_size].into();

        let units = (self.mi_rows * self.mi_cols) as usize;
        if units != 0 {
            self.seg_map_array = [vec![0; units].into(), vec![0; units].into()];
            self.seg_map_idx = 0;
            self.prev_seg_map_idx = 1;
        }

        if self.mi_cols != 0 {
            let aligned = mi_cols_aligned_to_sb(self.mi_cols) as usize;
            self.above_context = vec![0; 2 * aligned * MAX_MB_PLANE].into();
            self.above_seg_context = vec![0; aligned].into();
        }

        // One mask per 64x64 region, rounded up.
        self.lf.lfm_stride = (self.mi_cols + MI_BLOCK_SIZE - 1) >> 3;
        let lfm_rows = (self.mi_rows + MI_BLOCK_SIZE - 1) >> 3;
        self.lf.lfm =
            vec![LoopFilterMask::default(); (lfm_rows * self.lf.lfm_stride) as usize].into();

        self.cur_frame_mvs = vec![MvRef::default(); units].into();
        if self.use_prev_frame_mvs {
            self.prev_frame_mvs = vec![MvRef::default(); units].into();
        }
    }

    /// Clears the grid, including its border row, and the previous segment map.
    pub(crate) fn init_context_buffers(&mut self) {
        let grid_len = (self.mi_stride * (self.mi_rows + 1)) as usize;
        self.mi_grid_base[..grid_len].fill(None);
        self.last_frame_seg_map_mut().fill(0);
    }

    /// Dequantization factors per segment; only segment 0 when segmentation is off.
    pub(crate) fn setup_segmentation_dequant(&mut self) {
        let segments = if self.seg.enabled { MAX_SEGMENTS } else { 1 };
        for i in 0..segments {
            let qindex = if self.seg.enabled {
                self.seg.qindex(i, self.base_qindex)
            } else {
                self.base_qindex
            };
            self.y_dequant[i] = [dc_quant(qindex, self.y_dc_delta_q), ac_quant(qindex, 0)];
            self.uv_dequant[i] = [
                dc_quant(qindex, self.uv_dc_delta_q),
                ac_quant(qindex, self.uv_ac_delta_q),
            ];
        }
    }

    /// Loads the previous frame's colocated vectors supplied by the guest.
    pub(crate) fn set_mvs(&mut self, mvs: &[Vp9MvRef]) -> Result<(), InternalError> {
        if mvs.len() > self.prev_frame_mvs.len() {
            return Err(InternalError {
                code: CodecErr::InvalidParam,
                message: "motion vector buffer too large",
            });
        }
        for (dst, src) in self.prev_frame_mvs.iter_mut().zip(mvs) {
            dst.mv = src.mvs.map(|m| Mv::new(m.row, m.col));
            dst.ref_frame = src.ref_frames.map(|r| r as i8);
        }
        Ok(())
    }

    /// Stores this frame's colocated vectors for the guest; zeros for intra-only frames.
    pub(crate) fn get_mvs(&self, mvs: &mut [Vp9MvRef]) -> Result<(), InternalError> {
        if self.frame_is_intra_only() {
            mvs.fill(Vp9MvRef::default());
            return Ok(());
        }
        if mvs.len() > self.cur_frame_mvs.len() {
            return Err(InternalError {
                code: CodecErr::InvalidParam,
                message: "motion vector buffer too large",
            });
        }
        for (dst, src) in mvs.iter_mut().zip(self.cur_frame_mvs.iter()) {
            dst.mvs = src.mv.map(|m| Vp9Mv {
                row: m.row,
                col: m.col,
            });
            dst.ref_frames = src.ref_frame.map(i32::from);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{ints, records};

    #[test]
    fn segment_dequantization_matches_the_recording() {
        for record in records("dequant").filter(|record| record["bit_depth"] == 8) {
            let id = record["id"].as_str().unwrap();
            let (deltas, mask, data) = (
                ints(&record["deltas"]),
                ints(&record["feature_mask"]),
                ints(&record["feature_data"]),
            );
            let mut cm = Vp9Common {
                base_qindex: record["base_qindex"].as_i64().unwrap() as i32,
                y_dc_delta_q: deltas[0] as i32,
                uv_dc_delta_q: deltas[1] as i32,
                uv_ac_delta_q: deltas[2] as i32,
                ..Default::default()
            };
            cm.seg.enabled = record["enabled"].as_bool().unwrap();
            cm.seg.abs_delta = record["abs_delta"].as_i64().unwrap() as u8;
            for i in 0..MAX_SEGMENTS {
                cm.seg.feature_mask[i] = mask[i] as u32;
                for j in 0..4 {
                    cm.seg.feature_data[i][j] = data[i * 4 + j] as i16;
                }
            }
            cm.setup_segmentation_dequant();
            let flat = |d: &[[i16; 2]; 8]| {
                d.as_flattened()
                    .iter()
                    .map(|&v| v as i64)
                    .collect::<Vec<_>>()
            };
            assert_eq!(flat(&cm.y_dequant), ints(&record["y"]), "{id}");
            assert_eq!(flat(&cm.uv_dequant), ints(&record["uv"]), "{id}");
        }
    }

    #[test]
    fn colocated_vectors_round_trip_and_clear_for_intra_frames() {
        let mut cm = Vp9Common {
            use_prev_frame_mvs: true,
            frame_type: FrameType::Inter,
            ..Default::default()
        };
        cm.alloc_context_buffers(16, 8);
        let input = [Vp9MvRef {
            mvs: [Vp9Mv { row: -3, col: 7 }, Vp9Mv { row: 1, col: 2 }],
            ref_frames: [1, -1],
        }; 2];
        cm.set_mvs(&input).unwrap();
        cm.cur_frame_mvs
            .copy_from_slice(cm.prev_frame_mvs.as_slice());
        let mut output = [Vp9MvRef::default(); 2];
        cm.get_mvs(&mut output).unwrap();
        assert_eq!(output, input);
        assert!(cm.set_mvs(&[Vp9MvRef::default(); 3]).is_err());
        cm.intra_only = true;
        cm.get_mvs(&mut output).unwrap();
        assert_eq!(output, [Vp9MvRef::default(); 2]);
    }
}
