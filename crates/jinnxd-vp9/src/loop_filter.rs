//! Frame loop filter: filter levels, per-superblock edge masks and their
//! application, for 8-bit 4:2:0 frames.
//!
//! When tile decoding uses several workers, superblock rows are filtered on
//! them as a wavefront: a superblock waits until the row above has filtered a
//! width-dependent number of superblocks past it. The result equals filtering
//! in raster order. Kernel access stays inside validated rectangles.

use crate::common::{LoopFilterMask, LoopFilterThresh, Vp9Common};
use crate::constants::{MAX_SEGMENTS, MI_BLOCK_SIZE, SEGMENT_ABSDATA};
use crate::decode_frame::FrameState;
use crate::decoder::{Res, Stop, at};
use crate::dsp::loop_filter::{Direction, EdgeFilter, Thresholds};
mod pixels;
use crate::luts::UV_TXSIZE_LOOKUP;
use crate::mode_info::ModeInfo;
use crate::types::SegLvlFeature;
use pixels::FilterBytes;
use std::sync::{
    Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};

const MAX_LOOP_FILTER: i32 = 63;
const MAX_MODE_LF_DELTAS: usize = 2;

// Transform size indices.
const TX_4X4: usize = 0;
const TX_8X8: usize = 1;
const TX_16X16: usize = 2;
const TX_32X32: usize = 3;

/// Edges to filter in a 64x64 region for each transform size, one bit per
/// 8x8 block (low bit leftmost): left edges, then top edges.
const LEFT_64X64_TXFORM_MASK: [u64; 4] = [
    0xffffffffffffffff,
    0xffffffffffffffff,
    0x5555555555555555,
    0x1111111111111111,
];
const ABOVE_64X64_TXFORM_MASK: [u64; 4] = [
    0xffffffffffffffff,
    0xffffffffffffffff,
    0x00ff00ff00ff00ff,
    0x000000ff000000ff,
];
/// Left and top edges of each block size, and the 8x8 blocks it covers.
const LEFT_PREDICTION_MASK: [u64; 13] = [
    0x1,
    0x1,
    0x1,
    0x1,
    0x101,
    0x1,
    0x101,
    0x1010101,
    0x101,
    0x1010101,
    0x0101010101010101,
    0x1010101,
    0x0101010101010101,
];
const ABOVE_PREDICTION_MASK: [u64; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x3, 0x3, 0x3, 0xf, 0xf, 0xf, 0xff, 0xff,
];
const SIZE_MASK: [u64; 13] = [
    0x1,
    0x1,
    0x1,
    0x1,
    0x101,
    0x3,
    0x303,
    0x3030303,
    0xf0f,
    0xf0f0f0f,
    0x0f0f0f0f0f0f0f0f,
    0xffffffff,
    0xffffffffffffffff,
];
// The same for the 4x4 grid of 8x8 chroma blocks.
const LEFT_64X64_TXFORM_MASK_UV: [u16; 4] = [0xffff, 0xffff, 0x5555, 0x1111];
const ABOVE_64X64_TXFORM_MASK_UV: [u16; 4] = [0xffff, 0xffff, 0x0f0f, 0x000f];
const LEFT_PREDICTION_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x11, 0x1, 0x11, 0x1111, 0x11, 0x1111,
];
const ABOVE_PREDICTION_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x3, 0x3, 0x3, 0xf, 0xf,
];
const SIZE_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x11, 0x3, 0x33, 0x3333, 0xff, 0xffff,
];

/// Filter level delta class per prediction mode: intra modes and ZEROMV use 0.
const MODE_LF_LUT: [usize; 14] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1];

/// 8x8 blocks of a superblock that start a 16x16 area, where chroma masks
/// are built.
const FIRST_BLOCK_IN_16X16: [[bool; 8]; 8] = {
    let even = [true, false, true, false, true, false, true, false];
    let odd = [false; 8];
    [even, odd, even, odd, even, odd, even, odd]
};

fn lfm_index(cm: &Vp9Common, mi_row: i32, mi_col: i32) -> usize {
    ((mi_col >> 3) + (mi_row >> 3) * cm.lf.lfm_stride) as usize
}

pub(crate) fn reset_lfm(cm: &mut Vp9Common) {
    if cm.lf.filter_level != 0 {
        cm.lf.lfm.fill(LoopFilterMask::default());
    }
}

/// Computes the inside and edge limits of every filter level for `sharpness`.
/// The high edge variance thresholds are never set and stay 0. This follows
/// the recorded frames and stays until a filtered frame is compared with the
/// console.
fn update_sharpness(lfthr: &mut [LoopFilterThresh; 64], sharpness: i32) {
    for (level, thresh) in lfthr.iter_mut().enumerate() {
        let level = level as i32;
        let mut inside = level >> ((sharpness > 0) as i32 + (sharpness > 4) as i32);
        if sharpness > 0 && inside > 9 - sharpness {
            inside = 9 - sharpness;
        }
        inside = inside.max(1);
        thresh.lim = [inside as u8; 16];
        thresh.mblim = [(2 * (level + 2) + inside) as u8; 16];
    }
}

/// Filter levels per segment, reference and mode class. The thresholds are
/// only computed when the sharpness differs from the previous call's, which
/// starts at 0 for each frame, so a frame with sharpness 0 filters with zero
/// thresholds and nearly all filtering is disabled. This follows the recorded
/// frames and stays until a filtered frame is compared with the console.
pub(crate) fn frame_init(cm: &mut Vp9Common, default_level: i32) {
    let scale = 1i32.wrapping_shl((default_level >> 5) as u32);
    if cm.lf.last_sharpness_level != cm.lf.sharpness_level {
        update_sharpness(&mut cm.lf_info.lfthr, cm.lf.sharpness_level);
        cm.lf.last_sharpness_level = cm.lf.sharpness_level;
    }
    let lf = &cm.lf;
    let intra_delta = lf.ref_deltas[0] as i32;
    for segment in 0..MAX_SEGMENTS {
        let mut level = default_level;
        if cm.seg.is_feature_active(segment, SegLvlFeature::AltLf) {
            let data = cm.seg.feature_data(segment, SegLvlFeature::AltLf) as i32;
            let value = if cm.seg.abs_delta == SEGMENT_ABSDATA {
                data
            } else {
                default_level.wrapping_add(data)
            };
            level = value.clamp(0, MAX_LOOP_FILTER);
        }
        let levels = &mut cm.lf_info.lvl[segment];
        if !lf.mode_ref_delta_enabled {
            *levels = [[level as u8; 2]; 4];
        } else {
            let intra = level.wrapping_add(intra_delta.wrapping_mul(scale));
            levels[0][0] = intra.clamp(0, MAX_LOOP_FILTER) as u8;
            for (reference, levels) in levels.iter_mut().enumerate().skip(1) {
                for (mode, level_out) in levels.iter_mut().enumerate().take(MAX_MODE_LF_DELTAS) {
                    let inter = level
                        .wrapping_add((lf.ref_deltas[reference] as i32).wrapping_mul(scale))
                        .wrapping_add((lf.mode_deltas[mode] as i32).wrapping_mul(scale));
                    *level_out = inter.clamp(0, MAX_LOOP_FILTER) as u8;
                }
            }
        }
    }
}

/// Records the block's filter level and edges in its superblock's masks.
pub(crate) fn build_mask(
    cm: &mut Vp9Common,
    mi: &ModeInfo,
    mi_row: i32,
    mi_col: i32,
    bw: i32,
    bh: i32,
) -> Res<()> {
    let block_size = mi.sb_type as usize;
    let tx_y = mi.tx_size as usize;
    let levels = at(&cm.lf_info.lvl[mi.segment_id as usize], mi.ref_frame[0])?;
    let filter_level = levels[MODE_LF_LUT[mi.mode as usize]];
    let tx_uv = UV_TXSIZE_LOOKUP[block_size][tx_y][1][1] as usize;
    let index = lfm_index(cm, mi_row, mi_col);
    let lfm = &mut cm.lf.lfm[index];
    let row_in_sb = (mi_row & 7) as usize;
    let col_in_sb = (mi_col & 7) as usize;
    let shift_y = col_in_sb + (row_in_sb << 3);
    let shift_uv = (col_in_sb >> 1) + ((row_in_sb >> 1) << 2);
    let build_uv = FIRST_BLOCK_IN_16X16[row_in_sb][col_in_sb];

    if filter_level == 0 {
        return Ok(());
    }

    let mut start = shift_y;
    for _ in 0..bh {
        lfm.lfl_y[start..][..bw as usize].fill(filter_level);
        start += 8;
    }

    lfm.above_y[tx_y] |= ABOVE_PREDICTION_MASK[block_size] << shift_y;
    lfm.left_y[tx_y] |= LEFT_PREDICTION_MASK[block_size] << shift_y;
    if build_uv {
        lfm.above_uv[tx_uv] |= ABOVE_PREDICTION_MASK_UV[block_size] << shift_uv;
        lfm.left_uv[tx_uv] |= LEFT_PREDICTION_MASK_UV[block_size] << shift_uv;
    }

    // Skipped inter blocks have no inner edges.
    if mi.skip != 0 && mi.is_inter_block() {
        return Ok(());
    }

    lfm.above_y[tx_y] |= (SIZE_MASK[block_size] & ABOVE_64X64_TXFORM_MASK[tx_y]) << shift_y;
    lfm.left_y[tx_y] |= (SIZE_MASK[block_size] & LEFT_64X64_TXFORM_MASK[tx_y]) << shift_y;
    if build_uv {
        lfm.above_uv[tx_uv] |=
            (SIZE_MASK_UV[block_size] & ABOVE_64X64_TXFORM_MASK_UV[tx_uv]) << shift_uv;
        lfm.left_uv[tx_uv] |=
            (SIZE_MASK_UV[block_size] & LEFT_64X64_TXFORM_MASK_UV[tx_uv]) << shift_uv;
    }
    if tx_y == TX_4X4 {
        lfm.int_4x4_y |= SIZE_MASK[block_size] << shift_y;
    }
    if build_uv && tx_uv == TX_4X4 {
        lfm.int_4x4_uv |= SIZE_MASK_UV[block_size] << shift_uv;
    }
    Ok(())
}

/// Merges 32x32 into 16x16 edges, forces 8-tap filtering on 32x32 borders,
/// and removes edges outside the frame.
fn adjust_mask(cm: &Vp9Common, mi_row: i32, mi_col: i32, lfm: &mut LoopFilterMask) {
    const LEFT_BORDER: u64 = 0x1111111111111111;
    const ABOVE_BORDER: u64 = 0x000000ff000000ff;
    const LEFT_BORDER_UV: u16 = 0x1111;
    const ABOVE_BORDER_UV: u16 = 0x000f;

    lfm.left_y[TX_16X16] |= lfm.left_y[TX_32X32];
    lfm.above_y[TX_16X16] |= lfm.above_y[TX_32X32];
    lfm.left_uv[TX_16X16] |= lfm.left_uv[TX_32X32];
    lfm.above_uv[TX_16X16] |= lfm.above_uv[TX_32X32];

    lfm.left_y[TX_8X8] |= lfm.left_y[TX_4X4] & LEFT_BORDER;
    lfm.left_y[TX_4X4] &= !LEFT_BORDER;
    lfm.above_y[TX_8X8] |= lfm.above_y[TX_4X4] & ABOVE_BORDER;
    lfm.above_y[TX_4X4] &= !ABOVE_BORDER;
    lfm.left_uv[TX_8X8] |= lfm.left_uv[TX_4X4] & LEFT_BORDER_UV;
    lfm.left_uv[TX_4X4] &= !LEFT_BORDER_UV;
    lfm.above_uv[TX_8X8] |= lfm.above_uv[TX_4X4] & ABOVE_BORDER_UV;
    lfm.above_uv[TX_4X4] &= !ABOVE_BORDER_UV;

    if mi_row + MI_BLOCK_SIZE > cm.mi_rows {
        let rows = cm.mi_rows - mi_row;
        let mask_y = (1u64 << (rows << 3)) - 1;
        let mask_uv = ((1u32 << (((rows + 1) >> 1) << 2)) - 1) as u16;
        for i in 0..TX_32X32 {
            lfm.left_y[i] &= mask_y;
            lfm.above_y[i] &= mask_y;
            lfm.left_uv[i] &= mask_uv;
            lfm.above_uv[i] &= mask_uv;
        }
        lfm.int_4x4_y &= mask_y;
        lfm.int_4x4_uv &= mask_uv;

        // No wide filter on the last chroma row.
        if rows == 1 {
            lfm.above_uv[TX_8X8] |= lfm.above_uv[TX_16X16];
            lfm.above_uv[TX_16X16] = 0;
        }
        if rows == 5 {
            lfm.above_uv[TX_8X8] |= lfm.above_uv[TX_16X16] & 0xff00;
            lfm.above_uv[TX_16X16] &= !(lfm.above_uv[TX_16X16] & 0xff00);
        }
    }

    if mi_col + MI_BLOCK_SIZE > cm.mi_cols {
        let columns = cm.mi_cols - mi_col;
        let mask_y = ((1u64 << columns) - 1).wrapping_mul(0x0101010101010101);
        let mask_uv = ((1u32 << ((columns + 1) >> 1)) - 1).wrapping_mul(0x1111) as u16;
        // Inner edges of the last chroma column are not filtered either.
        let mask_uv_int = ((1u32 << (columns >> 1)) - 1).wrapping_mul(0x1111) as u16;
        for i in 0..TX_32X32 {
            lfm.left_y[i] &= mask_y;
            lfm.above_y[i] &= mask_y;
            lfm.left_uv[i] &= mask_uv;
            lfm.above_uv[i] &= mask_uv;
        }
        lfm.int_4x4_y &= mask_y;
        lfm.int_4x4_uv &= mask_uv_int;

        if columns == 1 {
            lfm.left_uv[TX_8X8] |= lfm.left_uv[TX_16X16];
            lfm.left_uv[TX_16X16] = 0;
        }
        if columns == 5 {
            lfm.left_uv[TX_8X8] |= lfm.left_uv[TX_16X16] & 0xcccc;
            lfm.left_uv[TX_16X16] &= !(lfm.left_uv[TX_16X16] & 0xcccc);
        }
    }

    // The frame's left edge is not filtered.
    if mi_col == 0 {
        for i in 0..TX_32X32 {
            lfm.left_y[i] &= 0xfefefefefefefefe;
            lfm.left_uv[i] &= 0xeeee;
        }
    }
}

/// Filters the frame superblock by superblock in raster order. When tile
/// decoding would use worker threads, superblock rows are filtered on them as
/// a wavefront instead.
pub(crate) fn filter_frame(fs: &mut FrameState, max_threads: i32) -> Res<()> {
    if fs.cm.lf.filter_level == 0 {
        return Ok(());
    }
    let tile_cols = 1i32.wrapping_shl(fs.cm.log2_tile_cols as u32);
    let tile_rows = 1i32.wrapping_shl(fs.cm.log2_tile_rows as u32);
    let sb_rows = (fs.cm.mi_rows + 7) / 8;
    let workers = max_threads.min(tile_cols).min(sb_rows);
    let parallel = max_threads > 1
        && tile_rows == 1
        && tile_cols > 1
        && workers > 1
        && fs
            .worker_pool
            .is_some_and(|pool| pool.current_num_threads() >= workers as usize)
        && filter_geometry_is_disjoint(fs);
    // Mask adjustment has no pixel or cross-superblock dependency. Finish
    // it before sharing the immutable frame parameters with filter workers.
    for mi_row in (0..fs.cm.mi_rows).step_by(8) {
        for mi_col in (0..fs.cm.mi_cols).step_by(8) {
            let index = lfm_index(&fs.cm, mi_row, mi_col);
            let mut mask = fs.cm.lf.lfm[index];
            adjust_mask(&fs.cm, mi_row, mi_col, &mut mask);
            fs.cm.lf.lfm[index] = mask;
        }
    }
    let pool = fs.worker_pool;
    let cm = &fs.cm;
    let origins = fs.cur_origin;
    let strides = fs.cur_stride;
    if !parallel {
        let mut pixels = FilterPixels::Serial(fs.cur.as_mut_slice());
        for mi_row in (0..cm.mi_rows).step_by(8) {
            for mi_col in (0..cm.mi_cols).step_by(8) {
                filter_superblock(cm, origins, strides, mi_row, mi_col, &mut pixels)?;
            }
        }
        return Ok(());
    }
    let shared = FilterBytes::new(fs.cur.as_mut_slice());
    let sync = FilterSync::new(cm.width, sb_rows as usize);
    let sb_cols = (cm.mi_cols + 7) / 8;
    let mut results: Vec<Option<Res<()>>> = (0..workers).map(|_| None).collect();
    pool.expect("parallel filter has a dedicated worker pool")
        .scope(|scope| {
            // Cancel before scope's implicit joins if scheduling the borrowed
            // tasks unwinds. Each result slot has one exclusive task borrower.
            let mut scheduling_guard = AbortFilter {
                sync: &sync,
                complete: false,
            };
            for (worker, result) in results.iter_mut().enumerate() {
                let shared = &shared;
                let sync = &sync;
                scope.spawn(move |_| {
                    *result = Some(
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut abort_guard = AbortFilter {
                                sync,
                                complete: false,
                            };
                            let mut scratch = [0u8; 16 * 16];
                            for mi_row in
                                (worker as i32 * 8..cm.mi_rows).step_by(workers as usize * 8)
                            {
                                let row = mi_row / 8;
                                for mi_col in (0..cm.mi_cols).step_by(8) {
                                    let col = mi_col / 8;
                                    sync.wait(row, col)?;
                                    let mut pixels = FilterPixels::Wavefront {
                                        shared,
                                        scratch: &mut scratch,
                                        bounds: block_bounds(cm, origins, strides, mi_row, mi_col),
                                    };
                                    filter_superblock(
                                        cm,
                                        origins,
                                        strides,
                                        mi_row,
                                        mi_col,
                                        &mut pixels,
                                    )?;
                                    sync.publish(row, col, sb_cols);
                                }
                            }
                            abort_guard.complete = true;
                            Ok(())
                        }))
                        .unwrap_or(Err(Stop::Fault("panic inside a loop filter worker thread"))),
                    );
                });
            }
            scheduling_guard.complete = true;
        });
    for result in results {
        result.expect("filter task published its result before scope joined")?;
    }
    Ok(())
}

fn filter_superblock(
    cm: &Vp9Common,
    origins: [usize; 3],
    strides: [usize; 3],
    mi_row: i32,
    mi_col: i32,
    pixels: &mut FilterPixels,
) -> Res<()> {
    let mask = &cm.lf.lfm[lfm_index(cm, mi_row, mi_col)];
    for plane in 0..3 {
        let ss = usize::from(plane != 0);
        let origin = origins[plane]
            + ((mi_row as usize * 8) >> ss) * strides[plane]
            + ((mi_col as usize * 8) >> ss);
        let plane = Plane {
            origin,
            stride: strides[plane],
        };
        let rows = cm.mi_rows - mi_row;
        if ss == 0 {
            filter_block_plane_y(pixels, plane, mi_row, rows, mask, &cm.lf_info.lfthr)?;
        } else {
            filter_block_plane_uv(pixels, plane, mi_row, rows, mask, &cm.lf_info.lfthr)?;
        }
    }
    Ok(())
}

/// Masked kernels cover complete 8-pixel MI rows/columns, rather than the
/// unused remainder of the terminal superblock. Chroma rounds a half MI up
/// to its 8-pixel lane width, using at most four pixels of its border.
fn filter_geometry_is_disjoint(fs: &FrameState) -> bool {
    if fs.cm.mi_rows <= 0 || fs.cm.mi_cols <= 0 {
        return false;
    }
    let mut plane_start = 0;
    for plane in 0..3 {
        let ss = usize::from(plane != 0);
        let stride = fs.cur_stride[plane];
        let origin = fs.cur_origin[plane];
        let geometry = (|| {
            let width = (fs.cm.mi_cols as usize).div_ceil(1 << ss).checked_mul(8)?;
            let height = (fs.cm.mi_rows as usize).div_ceil(1 << ss).checked_mul(8)?;
            let end = if plane < 2 {
                // Surface stores 16-pixel borders around each chroma plane.
                fs.cur_origin[plane + 1]
                    .checked_sub(fs.cur_stride[plane + 1].checked_mul(16)?.checked_add(16)?)?
            } else {
                fs.cur.len()
            };
            let halo_start = origin.checked_sub(stride.checked_mul(8)?.checked_add(8)?)?;
            let last = origin
                .checked_add((height - 1).checked_mul(stride)?)?
                .checked_add(width)?;
            Some((width, halo_start, last, end))
        })();
        let Some((width, halo_start, last, end)) = geometry else {
            return false;
        };
        if stride == 0
            || origin % stride < 8
            || width > stride - origin % stride
            || halo_start < plane_start
            || last > end
            || end < plane_start
            || end > fs.cur.len()
        {
            return false;
        }
        plane_start = end;
    }
    true
}

struct FilterSync {
    rows: Vec<(Mutex<i32>, Condvar)>,
    range: i32,
    aborted: AtomicBool,
}
impl FilterSync {
    fn new(width: i32, rows: usize) -> Self {
        let range = if width < 640 {
            1
        } else if width <= 1280 {
            2
        } else if width <= 4096 {
            4
        } else {
            8
        };
        Self {
            rows: (0..rows)
                .map(|_| (Mutex::new(-1), Condvar::new()))
                .collect(),
            range,
            aborted: AtomicBool::new(false),
        }
    }
    fn wait(&self, row: i32, col: i32) -> Res<()> {
        if row != 0 && col & (self.range - 1) == 0 {
            let (progress, wake) = &self.rows[row as usize - 1];
            let mut progress = progress.lock().unwrap_or_else(|poison| poison.into_inner());
            while col > *progress - self.range && !self.aborted.load(Ordering::Acquire) {
                progress = wake
                    .wait(progress)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        }
        if self.aborted.load(Ordering::Acquire) {
            Err(Stop::Fault("loop filter worker cancelled"))
        } else {
            Ok(())
        }
    }
    fn publish(&self, row: i32, col: i32, cols: i32) {
        if col < cols - 1 && col % self.range != 0 {
            return;
        }
        let (progress, wake) = &self.rows[row as usize];
        *progress.lock().unwrap_or_else(|poison| poison.into_inner()) = if col == cols - 1 {
            cols + self.range
        } else {
            col
        };
        wake.notify_all();
    }
    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        for (progress, wake) in &self.rows {
            // Taking the same mutex as wait closes the lost-wakeup window.
            let _guard = progress.lock().unwrap_or_else(|poison| poison.into_inner());
            wake.notify_all();
        }
    }
}
struct AbortFilter<'a> {
    sync: &'a FilterSync,
    complete: bool,
}
impl Drop for AbortFilter<'_> {
    fn drop(&mut self) {
        if !self.complete {
            self.sync.abort();
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BlockBounds {
    origin: usize,
    stride: usize,
    columns: usize,
    rows: usize,
}
impl BlockBounds {
    fn contains(&self, start: usize, pitch: usize, columns: usize, rows: usize) -> bool {
        if pitch != self.stride || pitch == 0 {
            return false;
        }
        (|| {
            let first = self
                .origin
                .checked_sub(8usize.checked_mul(pitch)?.checked_add(8)?)?;
            let last = self
                .origin
                .checked_add((self.rows - 1).checked_mul(pitch)?)?
                .checked_add(self.columns - 1)?;
            let access_last = start
                .checked_add((rows - 1).checked_mul(pitch)?)?
                .checked_add(columns - 1)?;
            Some(
                start >= first
                    && access_last <= last
                    && start % pitch >= (self.origin % pitch).checked_sub(8)?
                    && (start % pitch).checked_add(columns)?
                        <= (self.origin % pitch).checked_add(self.columns)?,
            )
        })()
        .unwrap_or(false)
    }
}
fn block_bounds(
    cm: &Vp9Common,
    origins: [usize; 3],
    strides: [usize; 3],
    mi_row: i32,
    mi_col: i32,
) -> [BlockBounds; 3] {
    std::array::from_fn(|plane| {
        let ss = usize::from(plane != 0);
        let size = 64 >> ss;
        let columns = (cm.mi_cols as usize).div_ceil(1 << ss) * 8 - ((mi_col as usize * 8) >> ss);
        let rows = (cm.mi_rows as usize).div_ceil(1 << ss) * 8 - ((mi_row as usize * 8) >> ss);
        BlockBounds {
            origin: origins[plane]
                + ((mi_row as usize * 8) >> ss) * strides[plane]
                + ((mi_col as usize * 8) >> ss),
            stride: strides[plane],
            columns: columns.min(size),
            rows: rows.min(size),
        }
    })
}

enum FilterPixels<'a> {
    Serial(&'a mut [u8]),
    Wavefront {
        shared: &'a FilterBytes<'a>,
        scratch: &'a mut [u8; 256],
        bounds: [BlockBounds; 3],
    },
}
impl FilterPixels<'_> {
    fn edge(&mut self, origin: usize, pitch: usize, filter: EdgeFilter) {
        match self {
            Self::Serial(pixels) => filter.apply(pixels, origin, pitch),
            Self::Wavefront {
                shared,
                scratch,
                bounds,
            } => {
                let radius = filter.reach();
                let written = filter.changed();
                let lanes = filter.lines();
                let horizontal = filter.direction() == Direction::Horizontal;
                let (start, columns, rows) = if horizontal {
                    (origin - radius * pitch, lanes, radius * 2)
                } else {
                    (origin - radius, radius * 2, lanes)
                };
                assert!(
                    bounds
                        .iter()
                        .any(|bound| bound.contains(start, pitch, columns, rows))
                );
                assert!(
                    start
                        .checked_add((rows - 1).checked_mul(pitch).unwrap())
                        .and_then(|last| last.checked_add(columns))
                        .is_some_and(|end| end <= shared.len())
                );
                // SAFETY: each worker processes its row left to right. At a
                // sync boundary, the preceding row is at least sync.range
                // superblocks ahead; until the next boundary it remains at
                // least one ahead. Thus that row has finished this column and
                // its right neighbour before these top/left halo reads. Its
                // next column cannot overlap this rectangle. Rows two apart
                // are disjoint; the following row obeys the same dependency.
                // The token covers gathering through narrow scatter, and the
                // progress mutex publishes pixel writes before a row advances.
                // The vector kernel reads this rectangle and writes the
                // samples scatter would, so the same lease covers it.
                let filtered = unsafe {
                    filter.apply_vector(shared.as_mut_ptr(), shared.len(), origin, pitch)
                };
                if filtered {
                    return;
                }
                // SAFETY: as above.
                unsafe {
                    shared.gather(start, pitch, columns, rows, &mut scratch[..columns * rows]);
                }
                let edge = if horizontal { radius * columns } else { radius };
                filter.apply(&mut scratch[..columns * rows], edge, columns);
                let (destination, offset, write_columns, write_rows) = if horizontal {
                    (
                        origin - written * pitch,
                        (radius - written) * columns,
                        columns,
                        written * 2,
                    )
                } else {
                    (origin - written, radius - written, written * 2, rows)
                };
                // SAFETY: only p1..q1, p2..q2 or p6..q6 can be modified.
                // Rewriting the read halo would race with the next row.
                unsafe {
                    shared.scatter(
                        destination,
                        pitch,
                        write_columns,
                        write_rows,
                        &scratch[offset..],
                        columns,
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Plane {
    origin: usize,
    stride: usize,
}

fn thresholds(lfthr: &[LoopFilterThresh; 64], level: u8) -> Res<Thresholds> {
    let t = at(lfthr, level)?;
    Ok(Thresholds {
        blimit: t.mblim[0],
        limit: t.lim[0],
        thresh: t.hev_thr[0],
    })
}

/// Edge masks of one filtering pass.
#[derive(Clone, Copy)]
struct Masks {
    m16: u32,
    m8: u32,
    m4: u32,
    m4_int: u32,
}

impl Masks {
    fn shift(&mut self, n: u32) {
        self.m16 >>= n;
        self.m8 >>= n;
        self.m4 >>= n;
        self.m4_int >>= n;
    }
}

/// Filters the vertical edges of two rows of 8x8 blocks. `lfl` holds the
/// first row's levels and, `forward` entries later, the second row's.
fn filter_selectively_vert_row2(
    s: &mut FilterPixels,
    mut origin: usize,
    pitch: usize,
    subsampled: bool,
    mut m: Masks,
    lfthr: &[LoopFilterThresh; 64],
    lfl: &[u8],
) -> Res<()> {
    let cutoff = if subsampled { 0xff } else { 0xffff };
    let forward = if subsampled { 4 } else { 8 };
    let dual = 1u32 | (1 << forward);
    let mut lfl_index = 0;
    let mut mask = (m.m16 | m.m8 | m.m4 | m.m4_int) & cutoff;
    while mask != 0 {
        if mask & dual != 0 {
            let t = [
                thresholds(lfthr, lfl[lfl_index])?,
                thresholds(lfthr, lfl[lfl_index + forward])?,
            ];
            let ss = [origin, origin + 8 * pitch];
            let one = |bits: u32| (bits & 1 == 0) as usize;

            if m.m16 & dual != 0 {
                if m.m16 & dual == dual {
                    s.edge(
                        ss[0],
                        pitch,
                        EdgeFilter::dual(Direction::Vertical, 16, t[0], t[0]),
                    );
                } else {
                    let i = one(m.m16);
                    s.edge(
                        ss[i],
                        pitch,
                        EdgeFilter::single(Direction::Vertical, 16, t[i]),
                    );
                }
            }
            if m.m8 & dual != 0 {
                if m.m8 & dual == dual {
                    s.edge(
                        ss[0],
                        pitch,
                        EdgeFilter::dual(Direction::Vertical, 8, t[0], t[1]),
                    );
                } else {
                    let i = one(m.m8);
                    s.edge(
                        ss[i],
                        pitch,
                        EdgeFilter::single(Direction::Vertical, 8, t[i]),
                    );
                }
            }
            if m.m4 & dual != 0 {
                if m.m4 & dual == dual {
                    s.edge(
                        ss[0],
                        pitch,
                        EdgeFilter::dual(Direction::Vertical, 4, t[0], t[1]),
                    );
                } else {
                    let i = one(m.m4);
                    s.edge(
                        ss[i],
                        pitch,
                        EdgeFilter::single(Direction::Vertical, 4, t[i]),
                    );
                }
            }
            if m.m4_int & dual != 0 {
                if m.m4_int & dual == dual {
                    s.edge(
                        ss[0] + 4,
                        pitch,
                        EdgeFilter::dual(Direction::Vertical, 4, t[0], t[1]),
                    );
                } else {
                    let i = one(m.m4_int);
                    s.edge(
                        ss[i] + 4,
                        pitch,
                        EdgeFilter::single(Direction::Vertical, 4, t[i]),
                    );
                }
            }
        }
        origin += 8;
        lfl_index += 1;
        m.shift(1);
        mask = (mask & !dual) >> 1;
    }
    Ok(())
}

/// Filters the horizontal edges of one row of 8x8 blocks.
fn filter_selectively_horiz(
    s: &mut FilterPixels,
    mut origin: usize,
    pitch: usize,
    mut m: Masks,
    lfthr: &[LoopFilterThresh; 64],
    lfl: &[u8],
) -> Res<()> {
    let mut lfl_index = 0;
    let mut mask = m.m16 | m.m8 | m.m4 | m.m4_int;
    while mask != 0 {
        let mut count = 1;
        if mask & 1 != 0 {
            let t = thresholds(lfthr, lfl[lfl_index])?;
            let inner = origin + 4 * pitch;
            if m.m16 & 1 != 0 {
                if m.m16 & 3 == 3 {
                    s.edge(
                        origin,
                        pitch,
                        EdgeFilter::dual(Direction::Horizontal, 16, t, t),
                    );
                    count = 2;
                } else {
                    s.edge(
                        origin,
                        pitch,
                        EdgeFilter::single(Direction::Horizontal, 16, t),
                    );
                }
            } else if m.m8 & 1 != 0 || m.m4 & 1 != 0 {
                let eight = m.m8 & 1 != 0;
                let pair = if eight { m.m8 & 3 == 3 } else { m.m4 & 3 == 3 };
                if pair {
                    let next = thresholds(lfthr, lfl[lfl_index + 1])?;
                    if eight {
                        s.edge(
                            origin,
                            pitch,
                            EdgeFilter::dual(Direction::Horizontal, 8, t, next),
                        );
                    } else {
                        s.edge(
                            origin,
                            pitch,
                            EdgeFilter::dual(Direction::Horizontal, 4, t, next),
                        );
                    }
                    if m.m4_int & 3 == 3 {
                        s.edge(
                            inner,
                            pitch,
                            EdgeFilter::dual(Direction::Horizontal, 4, t, next),
                        );
                    } else if m.m4_int & 1 != 0 {
                        s.edge(
                            inner,
                            pitch,
                            EdgeFilter::single(Direction::Horizontal, 4, t),
                        );
                    } else if m.m4_int & 2 != 0 {
                        s.edge(
                            inner + 8,
                            pitch,
                            EdgeFilter::single(Direction::Horizontal, 4, next),
                        );
                    }
                    count = 2;
                } else {
                    if eight {
                        s.edge(
                            origin,
                            pitch,
                            EdgeFilter::single(Direction::Horizontal, 8, t),
                        );
                    } else {
                        s.edge(
                            origin,
                            pitch,
                            EdgeFilter::single(Direction::Horizontal, 4, t),
                        );
                    }
                    if m.m4_int & 1 != 0 {
                        s.edge(
                            inner,
                            pitch,
                            EdgeFilter::single(Direction::Horizontal, 4, t),
                        );
                    }
                }
            } else {
                s.edge(
                    inner,
                    pitch,
                    EdgeFilter::single(Direction::Horizontal, 4, t),
                );
            }
        }
        origin += 8 * count;
        lfl_index += count;
        m.shift(count as u32);
        mask >>= count;
    }
    Ok(())
}

/// Filters the luma plane of one superblock.
fn filter_block_plane_y(
    s: &mut FilterPixels,
    plane: Plane,
    mi_row: i32,
    rows: i32,
    lfm: &LoopFilterMask,
    lfthr: &[LoopFilterThresh; 64],
) -> Res<()> {
    let pitch = plane.stride;
    let mut left = [
        lfm.left_y[TX_16X16],
        lfm.left_y[TX_8X8],
        lfm.left_y[TX_4X4],
        lfm.int_4x4_y,
    ];
    let mut origin = plane.origin;
    for r in (0..MI_BLOCK_SIZE).step_by(2).take_while(|&r| r < rows) {
        let m = Masks {
            m16: left[0] as u32,
            m8: left[1] as u32,
            m4: left[2] as u32,
            m4_int: left[3] as u32,
        };
        filter_selectively_vert_row2(
            s,
            origin,
            pitch,
            false,
            m,
            lfthr,
            &lfm.lfl_y[(r << 3) as usize..],
        )?;
        origin += 16 * pitch;
        left = left.map(|v| v >> 16);
    }

    let mut above = [
        lfm.above_y[TX_16X16],
        lfm.above_y[TX_8X8],
        lfm.above_y[TX_4X4],
        lfm.int_4x4_y,
    ];
    let mut origin = plane.origin;
    for r in (0..MI_BLOCK_SIZE).take_while(|&r| r < rows) {
        let first_row = mi_row + r == 0;
        let edge = |v: u64| if first_row { 0 } else { (v & 0xff) as u32 };
        let m = Masks {
            m16: edge(above[0]),
            m8: edge(above[1]),
            m4: edge(above[2]),
            m4_int: (above[3] & 0xff) as u32,
        };
        filter_selectively_horiz(s, origin, pitch, m, lfthr, &lfm.lfl_y[(r << 3) as usize..])?;
        origin += 8 * pitch;
        above = above.map(|v| v >> 8);
    }
    Ok(())
}

/// Filters a 4:2:0 chroma plane of one superblock.
fn filter_block_plane_uv(
    s: &mut FilterPixels,
    plane: Plane,
    mi_row: i32,
    rows: i32,
    lfm: &LoopFilterMask,
    lfthr: &[LoopFilterThresh; 64],
) -> Res<()> {
    let pitch = plane.stride;
    // Chroma levels: the level of each 16x16 luma area's first block.
    let mut lfl_uv = [0u8; 16];
    let mut left = [
        lfm.left_uv[TX_16X16],
        lfm.left_uv[TX_8X8],
        lfm.left_uv[TX_4X4],
        lfm.int_4x4_uv,
    ];
    let mut origin = plane.origin;
    for r in (0..MI_BLOCK_SIZE).step_by(4).take_while(|&r| r < rows) {
        let r = r as usize;
        for c in 0..4 {
            lfl_uv[(r << 1) + c] = lfm.lfl_y[(r << 3) + (c << 1)];
            lfl_uv[((r + 2) << 1) + c] = lfm.lfl_y[((r + 2) << 3) + (c << 1)];
        }
        let m = Masks {
            m16: left[0] as u32,
            m8: left[1] as u32,
            m4: left[2] as u32,
            m4_int: left[3] as u32,
        };
        filter_selectively_vert_row2(s, origin, pitch, true, m, lfthr, &lfl_uv[r << 1..])?;
        origin += 16 * pitch;
        left = left.map(|v| v >> 8);
    }

    let mut above = [
        lfm.above_uv[TX_16X16],
        lfm.above_uv[TX_8X8],
        lfm.above_uv[TX_4X4],
        lfm.int_4x4_uv,
    ];
    let mut origin = plane.origin;
    for r in (0..MI_BLOCK_SIZE).step_by(2).take_while(|&r| r < rows) {
        let skip_border_4x4 = r == rows - 1;
        let first_row = mi_row + r == 0;
        let edge = |v: u16| if first_row { 0 } else { (v & 0xf) as u32 };
        let m = Masks {
            m16: edge(above[0]),
            m8: edge(above[1]),
            m4: edge(above[2]),
            m4_int: if skip_border_4x4 {
                0
            } else {
                (above[3] & 0xf) as u32
            },
        };
        filter_selectively_horiz(s, origin, pitch, m, lfthr, &lfl_uv[(r << 1) as usize..])?;
        origin += 8 * pitch;
        above = above.map(|v| v >> 4);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decoder::Reference, surface::Surface, video::Vp9EntropyProbs};

    fn filter_surface(
        surface: &mut Surface,
        threads: i32,
        zero_level: bool,
        pool: Option<&rayon::ThreadPool>,
    ) -> Res<()> {
        let mut cm = Vp9Common {
            width: surface.width,
            height: surface.height,
            log2_tile_cols: 2,
            ..Default::default()
        };
        cm.alloc_context_buffers(surface.width, surface.height);
        cm.lf.filter_level = if zero_level { 0 } else { 28 };
        cm.lf.sharpness_level = 1;
        frame_init(&mut cm, 28);
        for mask in cm.lf.lfm.iter_mut() {
            mask.lfl_y.fill(28);
            for row in 0..8 {
                for col in 0..8 {
                    let bit = 1 << (row * 8 + col);
                    mask.left_y[(row + col) % 3] |= bit;
                    mask.above_y[(row + col + 1) % 3] |= bit;
                }
            }
            for row in 0..4 {
                for col in 0..4 {
                    let bit = 1 << (row * 4 + col);
                    mask.left_uv[(row + col) % 3] |= bit;
                    mask.above_uv[(row + col + 1) % 3] |= bit;
                }
            }
            mask.int_4x4_y = u64::MAX;
            mask.int_4x4_uv = u16::MAX;
        }
        let probs = Vp9EntropyProbs::default();
        let reference = Surface::new(surface.width, surface.height);
        let mut fs = FrameState::new(
            cm,
            &probs,
            surface,
            [Reference::Surface(&reference); 3],
            pool,
            crate::dsp::Simd::detect(),
        );
        filter_frame(&mut fs, threads)
    }

    #[test]
    fn masked_tail_rows_run_workers_and_match_serial_pixels() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for (width, height) in [(1280, 720), (1273, 713)] {
            let mut serial = Surface::new(width, height);
            for (i, value) in serial.raw_mut().0.iter_mut().enumerate() {
                *value = 100 + ((i % 32) / 8 + (i / 32) % 8) as u8;
            }
            let source = serial.clone();
            let mut parallel = source.clone();
            filter_surface(&mut serial, 1, false, None).unwrap();
            filter_surface(&mut parallel, 4, false, Some(&pool)).unwrap();
            assert!(
                serial.raw().0 != source.raw().0,
                "filters must change samples"
            );
            assert!(
                serial.raw().0 == parallel.raw().0,
                "{width}x{height}: serial/worker pixels differ"
            );
        }
    }

    #[test]
    fn zero_filter_level_returns_without_workers_or_pixel_writes() {
        let mut surface = Surface::new(128, 128);
        surface.raw_mut().0.fill(103);
        let original = surface.clone();
        filter_surface(&mut surface, 4, true, None).unwrap();
        assert!(surface == original);
    }

    #[test]
    fn synchronization_ranges_follow_frame_width_boundaries() {
        for (width, range) in [
            (639, 1),
            (640, 2),
            (1280, 2),
            (1281, 4),
            (4096, 4),
            (4097, 8),
        ] {
            assert_eq!(FilterSync::new(width, 2).range, range);
        }
    }
}
