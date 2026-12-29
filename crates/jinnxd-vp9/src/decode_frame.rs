//! Tile, partition and block decoding with reconstruction: tile data and
//! per-tile state, intra and inter prediction, and residual reconstruction.

use crate::common::{MacroBlockD, Vp9Common};
use crate::constants::{
    INTERP_EXTEND, MAX_MB_PLANE, MI_BLOCK_SIZE, MI_MASK, MI_SIZE, PARTITION_PLOFFSET,
    REFS_PER_FRAME, SUBPEL_BITS, SUBPEL_MASK, SUBPEL_SHIFTS,
};
use crate::decode_mv;
use crate::decoder::{Reference, Res, Stop, at, internal};
use crate::detokenize::decode_block_tokens;
use crate::dsp::Simd;
use crate::dsp::block::BlockMut;
use crate::dsp::convolve::{
    ConvolveParams, FILTER_KERNELS, SubpelKernel, convolve, convolve_in_place,
};
use crate::dsp::reader::Reader;
use crate::frame_pixels::{FramePixels, PlaneLayout};
use crate::idct::{inverse_transform_add, iwht4x4_add};
use crate::loop_filter;
use crate::luts::{
    DEFAULT_SCAN_ORDERS, PARTITION_CONTEXT_LOOKUP, PARTITION_TREE, SCAN_ORDERS, SS_SIZE_LOOKUP,
    SUBSIZE_LOOKUP,
};
use crate::mode_info::ModeInfo;
use crate::mv::{Mv, Mv32};
use crate::recon_intra::{INTRA_MODE_TO_TX_TYPE, predict_intra_block};
use crate::scale::ScaleFactors;
use crate::surface::Surface;
use crate::tile::mi_cols_aligned_to_sb;
use crate::tx::{TxSize, TxType};
use crate::types::{BlockSize, CodecErr, PartitionType};
use crate::video::{Vp9BackwardUpdates, Vp9EntropyProbs};

/// Frame-wide decoding state: the frame, the guest's probabilities,
/// the output surface and the references.
pub(crate) struct FrameState<'a> {
    pub(crate) cm: Vp9Common<'a>,
    pub(crate) worker_pool: Option<&'a rayon::ThreadPool>,
    pub(crate) fc: &'a Vp9EntropyProbs,
    /// The guest's transform and reference modes, as given: values outside the
    /// defined modes are not rejected up front.
    pub(crate) tx_mode: i32,
    pub(crate) reference_mode: i32,
    pub(crate) lossless: bool,
    /// The output surface's allocation, plane origins, strides and visible
    /// plane sizes.
    pub(crate) cur: FramePixels<'a>,
    pub(crate) cur_origin: [usize; 3],
    pub(crate) cur_stride: [usize; 3],
    pub(crate) cur_size: [(i32, i32); 3],
    pub refs: [Reference<'a>; REFS_PER_FRAME],
    /// Border extension buffer for predictions reaching outside a reference.
    mc_buf: Vec<u8>,
    pub(crate) simd: Simd,
}

struct TileWorkerResult {
    /// Whether the worker decoded every tile of its list.
    result: Res<bool>,
    counts: Vp9BackwardUpdates,
}
impl TileWorkerResult {
    fn panic() -> Self {
        Self {
            result: Err(Stop::Fault("panic inside a tile worker thread")),
            counts: Vp9BackwardUpdates::default(),
        }
    }
}

/// Bytes in the border extension buffer, sized for 160 x 160 16-bit samples.
const MC_BUF_SIZE: usize = 80 * 2 * 80 * 2 * 2;

impl<'a> FrameState<'a> {
    pub(crate) fn new(
        cm: Vp9Common<'a>,
        fc: &'a Vp9EntropyProbs,
        current: &'a mut Surface,
        refs: [Reference<'a>; REFS_PER_FRAME],
        worker_pool: Option<&'a rayon::ThreadPool>,
        simd: Simd,
    ) -> Self {
        let (y_stride, uv_stride) = (current.stride as usize, current.uv_stride as usize);
        let sizes = [
            (current.width, current.height),
            (current.uv_width, current.uv_height),
            (current.uv_width, current.uv_height),
        ];
        let (cur, cur_origin) = current.raw_mut();
        Self {
            cm,
            worker_pool,
            fc,
            tx_mode: 0,
            reference_mode: 0,
            lossless: false,
            cur: FramePixels::Whole(cur),
            cur_origin,
            cur_stride: [y_stride, uv_stride, uv_stride],
            cur_size: sizes,
            refs,
            mc_buf: vec![0; MC_BUF_SIZE],
            simd,
        }
    }
}

/// Per-tile decoding state.
pub(crate) struct Tile<'a> {
    pub reader: Reader<'a>,
    pub(crate) xd: MacroBlockD,
    /// Dequantized coefficients of the current transform block, shared by the
    /// planes; reconstruction clears what it used.
    pub(crate) dqcoeff: [i32; 32 * 32],
    /// Per coefficient position of the current transform block, the token
    /// class its neighbors' contexts read.
    pub(crate) token_cache: [u8; 32 * 32],
}

/// One tile's compressed data: its offset and size in the frame data, and
/// its column.
#[derive(Clone, Copy, Debug, Default)]
struct TileBuffer {
    offset: usize,
    size: i32,
    col: i32,
}

/// The VP9 limits on tile rows and columns; a guest tile count beyond them is
/// a fault.
const MAX_TILE_ROWS: i32 = 4;
const MAX_TILE_COLS: i32 = 64;

/// Splits off the next tile: all remaining data for the last tile, otherwise a
/// big-endian 32-bit size and that many bytes. `remaining` is the data from
/// `*offset` to the end.
fn get_tile_buffer(is_last: bool, data: &[u8], offset: &mut usize, col: i32) -> Res<TileBuffer> {
    let remaining = (data.len() - *offset) as i64;
    let size = if !is_last {
        if remaining < 4 {
            return internal(
                CodecErr::CorruptFrame,
                "Truncated packet or corrupt tile length",
            );
        }
        let size = i32::from_be_bytes(data[*offset..*offset + 4].try_into().unwrap());
        *offset += 4;
        if size as i64 > remaining - 4 {
            return internal(
                CodecErr::CorruptFrame,
                "Truncated packet or corrupt tile size",
            );
        }
        if size < 0 {
            // A negative size would point before the tile data; it is a fault.
            return Err(Stop::Fault("negative tile size"));
        }
        size
    } else {
        remaining as i32
    };
    let buffer = TileBuffer {
        offset: *offset,
        size,
        col,
    };
    *offset += size as usize;
    Ok(buffer)
}

/// The bool decoder over one tile. An empty tile or a set marker bit is a
/// corrupt bitstream.
fn setup_token_decoder(data: &[u8], buffer: TileBuffer) -> Res<Reader<'_>> {
    if buffer.size == 0 {
        return internal(
            CodecErr::CorruptFrame,
            "Truncated packet or corrupt tile length",
        );
    }
    let (reader, marker) = Reader::new(&data[buffer.offset..][..buffer.size as usize]);
    if marker {
        return internal(CodecErr::MemError, "Failed to allocate bool decoder 1");
    }
    Ok(reader)
}

/// The block state every tile starts from.
fn new_xd(fs: &FrameState) -> MacroBlockD {
    let mut xd = MacroBlockD {
        lossless: fs.lossless,
        ..Default::default()
    };
    xd.setup_block_planes(1, 1);
    xd
}

/// Points the block's plane contexts at the frame's above contexts and sets the
/// segment dequantizers and mode-info stride.
fn init_macroblockd(cm: &Vp9Common, xd: &mut MacroBlockD) {
    let aligned = mi_cols_aligned_to_sb(cm.mi_cols) as usize;
    for i in 0..MAX_MB_PLANE {
        xd.above_context[i] = i * 2 * aligned;
        xd.plane[i].seg_dequant = if i == 0 { cm.y_dequant } else { cm.uv_dequant };
    }
    xd.mi_stride = cm.mi_stride;
}

fn clear_frame_contexts(cm: &mut Vp9Common) {
    cm.above_context.fill(0);
    cm.above_seg_context.fill(0);
    loop_filter::reset_lfm(cm);
}

/// Decodes all tiles and returns whether every tile was decoded. With one
/// tile row, several tile columns and a thread limit above 1 the tile columns
/// are split into worker lists (`decode_tiles_mt`), where a corrupt tile stops
/// only its list; otherwise the tiles are decoded in order and a corrupt tile
/// ends the frame with an error.
pub(crate) fn decode_tiles(
    fs: &mut FrameState,
    data: &[u8],
    max_threads: i32,
    counts: &mut Vp9BackwardUpdates,
) -> Res<bool> {
    let tile_cols = 1i32.wrapping_shl(fs.cm.log2_tile_cols as u32);
    let tile_rows = 1i32.wrapping_shl(fs.cm.log2_tile_rows as u32);
    if max_threads > 1 && tile_rows == 1 && tile_cols > 1 {
        decode_tiles_mt(fs, data, max_threads, tile_cols, counts)
    } else {
        decode_tiles_st(fs, data, max_threads, tile_cols, tile_rows, counts).map(|()| true)
    }
}

fn decode_tiles_st(
    fs: &mut FrameState,
    data: &[u8],
    max_threads: i32,
    tile_cols: i32,
    tile_rows: i32,
    counts: &mut Vp9BackwardUpdates,
) -> Res<()> {
    clear_frame_contexts(&mut fs.cm);

    let mut buffers = Vec::new();
    let mut offset = 0;
    for r in 0..tile_rows {
        if r >= MAX_TILE_ROWS {
            return Err(Stop::Fault("more than 4 tile rows"));
        }
        for c in 0..tile_cols {
            if c >= MAX_TILE_COLS {
                return Err(Stop::Fault("more than 64 tile columns"));
            }
            let is_last = r == tile_rows - 1 && c == tile_cols - 1;
            buffers.push(get_tile_buffer(is_last, data, &mut offset, c)?);
        }
    }

    let template = new_xd(fs);
    let mut tiles = Vec::with_capacity(buffers.len());
    for (index, &buffer) in buffers.iter().enumerate() {
        let (row, col) = (index as i32 / tile_cols, index as i32 % tile_cols);
        let mut xd = template.clone();
        xd.tile.set_row(row, fs.cm.mi_rows, fs.cm.log2_tile_rows);
        xd.tile.set_col(col, fs.cm.mi_cols, fs.cm.log2_tile_cols);
        let reader = setup_token_decoder(data, buffer)?;
        init_macroblockd(&fs.cm, &mut xd);
        tiles.push(Tile {
            reader,
            xd,
            dqcoeff: [0; 32 * 32],
            token_cache: [0; 32 * 32],
        });
    }

    for tile_row in 0..tile_rows {
        let mut rows = crate::tile::TileInfo::default();
        rows.set_row(tile_row, fs.cm.mi_rows, fs.cm.log2_tile_rows);
        for mi_row in (rows.mi_row_start..rows.mi_row_end).step_by(MI_BLOCK_SIZE as usize) {
            for tile_col in 0..tile_cols {
                let tile = &mut tiles[(tile_row * tile_cols + tile_col) as usize];
                decode_sb_row(fs, tile, mi_row, counts)?;
                if tile.xd.corrupted {
                    return internal(CodecErr::CorruptFrame, "Failed to decode tile data");
                }
            }
        }
    }

    // The last tile's index must lie inside the `tiles + threads` worker
    // records; only a wrapped guest tile count puts it outside.
    let workers = if max_threads > 1 { max_threads } else { 0 };
    let records = tile_cols.wrapping_mul(tile_rows).wrapping_add(workers);
    let last = tile_cols.wrapping_mul(tile_rows).wrapping_sub(1);
    if last < 0 || last >= records {
        return Err(Stop::Fault("last tile index outside the worker records"));
    }
    Ok(())
}

/// Decodes one superblock row of a tile.
fn decode_sb_row(
    fs: &mut FrameState,
    tile: &mut Tile,
    mi_row: i32,
    counts: &mut Vp9BackwardUpdates,
) -> Res<()> {
    tile.xd.left_context = Default::default();
    tile.xd.left_seg_context = Default::default();
    let (col_start, col_end) = (tile.xd.tile.mi_col_start, tile.xd.tile.mi_col_end);
    for mi_col in (col_start..col_end).step_by(MI_BLOCK_SIZE as usize) {
        decode_partition(fs, tile, counts, mi_row, mi_col, BlockSize::Block64x64, 4)?;
    }
    Ok(())
}

/// Decodes the tile columns in one list per worker, largest tiles first. The
/// lists decide which tiles a corrupt tile stops, so they are kept when they
/// run one after another: for a live output alias, which cannot run
/// concurrently because prediction may read any output pixel, and for
/// malformed geometry, which stays on the checked serial path.
fn decode_tiles_mt(
    fs: &mut FrameState,
    data: &[u8],
    max_threads: i32,
    tile_cols: i32,
    counts: &mut Vp9BackwardUpdates,
) -> Res<bool> {
    let num_workers = max_threads.min(tile_cols);
    clear_frame_contexts(&mut fs.cm);

    let mut buffers = Vec::new();
    let mut offset = 0;
    for c in 0..tile_cols {
        if c >= MAX_TILE_COLS {
            return Err(Stop::Fault("more than 64 tile columns"));
        }
        buffers.push(get_tile_buffer(c == tile_cols - 1, data, &mut offset, c)?);
    }

    // Largest tiles first, then spread over the workers.
    introspective_sort(&mut buffers, |a, b| {
        (a.size < b.size) as i32 - (a.size > b.size) as i32
    });
    let n = buffers.len();
    if num_workers == tile_cols {
        buffers.rotate_left(1);
    } else {
        let (mut start, mut end) = (0, n as i32 - 2);
        while start < end {
            buffers.swap(start as usize, end as usize);
            start += 2;
            end -= 2;
        }
    }

    let template = new_xd(fs);
    let base = tile_cols / num_workers;
    let remain = tile_cols % num_workers;
    let mut buf_start = 0;
    let mut lists = Vec::with_capacity(num_workers as usize);
    for worker in 0..num_workers {
        let count = base + (remain + worker) / num_workers;
        lists.push(&buffers[buf_start as usize..(buf_start + count) as usize]);
        buf_start += count;
    }

    let Some(columns) = disjoint_tile_columns(fs, &lists) else {
        let mut completed = Vec::with_capacity(lists.len());
        let mut every_tile = true;
        for tiles in lists {
            let mut worker_counts = Vp9BackwardUpdates::default();
            every_tile &= std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decode_tile_col(fs, data, &template, tiles, &mut worker_counts)
                    .map_err(worker_error)
            }))
            .unwrap_or(Err(Stop::Fault("panic inside a tile worker thread")))?;
            completed.push(worker_counts);
        }
        for worker_counts in completed {
            accumulate_counts(counts, &worker_counts);
        }
        return Ok(every_tile);
    };
    let cur_origin = fs.cur_origin;
    let cur_stride = fs.cur_stride;
    let cur_size = fs.cur_size;
    let fc = fs.fc;
    let refs = fs.refs;
    let tx_mode = fs.tx_mode;
    let reference_mode = fs.reference_mode;
    let lossless = fs.lossless;
    let simd = fs.simd;
    let layouts = std::array::from_fn(|plane| {
        let shift = u32::from(plane != 0);
        PlaneLayout {
            origin: fs.cur_origin[plane],
            stride: fs.cur_stride[plane],
            rows: (fs.cm.mi_rows as usize).div_ceil(4) * (32 >> shift),
            shift,
        }
    });
    let mi_cols = fs.cm.mi_cols as usize;
    let common = fs.cm.tile_views(&columns);
    let pixels: Vec<_> =
        FramePixels::split_tiles(fs.cur.as_mut_slice(), layouts, mi_cols, &columns).collect();
    let pool = fs
        .worker_pool
        .expect("selected tile MT has a dedicated pool");
    let mut results: Vec<Option<TileWorkerResult>> = (0..lists.len()).map(|_| None).collect();
    pool.scope(|scope| {
        for (((cm, cur), tiles), slot) in
            common.into_iter().zip(pixels).zip(lists).zip(&mut results)
        {
            let template = &template;
            scope.spawn(move |_| {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut worker = FrameState {
                        cm,
                        worker_pool: Some(pool),
                        fc,
                        tx_mode,
                        reference_mode,
                        lossless,
                        cur,
                        cur_origin,
                        cur_stride,
                        cur_size,
                        refs,
                        mc_buf: vec![0; MC_BUF_SIZE],
                        simd,
                    };
                    let mut counts = Vp9BackwardUpdates::default();
                    let result = decode_tile_col(&mut worker, data, template, tiles, &mut counts)
                        .map_err(worker_error);
                    TileWorkerResult { result, counts }
                }));
                *slot = Some(outcome.unwrap_or_else(|_| TileWorkerResult::panic()));
            });
        }
    });
    let results: Vec<_> = results
        .into_iter()
        .map(|result| result.expect("joined tile worker publishes its result"))
        .collect();
    // A fault in any worker is a fault of the frame and no counts are added. A
    // corrupt tile only stops its worker's list, whose completed counts are
    // still added.
    let mut every_tile = true;
    for worker in &results {
        every_tile &= worker.result.clone()?;
    }
    for worker in results {
        accumulate_counts(counts, &worker.counts);
    }

    Ok(every_tile)
}

fn worker_error(stop: Stop) -> Stop {
    match stop {
        Stop::Internal(_) => Stop::Fault("decode error inside a tile worker thread"),
        fault => fault,
    }
}

/// Heuristic minimum of four full 64x64 luma blocks per selected list,
/// intended to amortize scoped scheduling and region setup.
/// Smaller frames keep the worker lists and their error handling but run them
/// inline.
pub(crate) fn tile_parallel_admitted(mi_rows: i32, mi_cols: i32, workers: i32) -> bool {
    let estimate = || {
        let rows = usize::try_from(mi_rows).ok()?.checked_mul(8)?;
        let cols = usize::try_from(mi_cols).ok()?.checked_mul(8)?;
        let workers = usize::try_from(workers).ok()?;
        if workers <= 1 {
            return None;
        }
        Some(rows.checked_mul(cols)? >= (4usize * 64 * 64).checked_mul(workers)?)
    };
    estimate().unwrap_or(false)
}

/// Only nonempty, ordered superblock-aligned tile boundaries establish
/// exclusive ownership. At a frame edge with at most four MI units left,
/// partition decoding excludes a full 64-pixel block in that direction.
/// Terminal prediction writes therefore round up to 32 pixels, at most 24
/// beyond the eight-pixel-aligned visible extent.
fn disjoint_tile_columns(
    fs: &FrameState,
    lists: &[&[TileBuffer]],
) -> Option<Vec<Vec<(usize, usize)>>> {
    if !tile_parallel_admitted(fs.cm.mi_rows, fs.cm.mi_cols, lists.len() as i32) {
        return None;
    }
    // An intra-only frame reads no reference pixels, so a reference that is
    // the output itself does not cross tile columns.
    let predicts_from_output = !fs.cm.frame_is_intra_only()
        && fs
            .refs
            .iter()
            .any(|reference| matches!(reference, Reference::Current));
    if predicts_from_output
        || fs.cm.mi_rows <= 0
        || fs.cm.mi_cols <= 0
        || fs.cm.log2_tile_cols < 0
        || fs.cm.log2_tile_cols > 6
    {
        return None;
    }
    let tile_cols = 1usize << fs.cm.log2_tile_cols;
    let mut bounds = Vec::with_capacity(tile_cols);
    let mut previous = 0;
    for col in 0..tile_cols {
        let mut info = crate::tile::TileInfo::default();
        info.set_col(col as i32, fs.cm.mi_cols, fs.cm.log2_tile_cols);
        let start = usize::try_from(info.mi_col_start).ok()?;
        let end = usize::try_from(info.mi_col_end).ok()?;
        if start != previous
            || end <= start
            || start % 8 != 0
            || (col + 1 != tile_cols && end % 8 != 0)
        {
            return None;
        }
        bounds.push((start, end));
        previous = end;
    }
    if previous != fs.cm.mi_cols as usize {
        return None;
    }
    for plane in 0..3 {
        let ss = usize::from(plane != 0);
        let width = (fs.cm.mi_cols as usize).div_ceil(4) * (32 >> ss);
        let height = (fs.cm.mi_rows as usize).div_ceil(4) * (32 >> ss);
        let origin = fs.cur_origin[plane];
        let stride = fs.cur_stride[plane];
        let plane_end = if plane < 2 {
            fs.cur_origin[plane + 1].checked_sub(16 * fs.cur_stride[plane + 1] + 16)?
        } else {
            fs.cur.len()
        };
        if width > stride - origin % stride
            || origin
                .checked_add((height - 1).checked_mul(stride)?)?
                .checked_add(width)?
                > plane_end
        {
            return None;
        }
    }
    Some(
        lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|buffer| bounds[buffer.col as usize])
                    .collect()
            })
            .collect(),
    )
}

trait AddCounts {
    fn add_counts(&mut self, source: &Self);
}
impl AddCounts for u32 {
    fn add_counts(&mut self, source: &Self) {
        *self = self.wrapping_add(*source);
    }
}
impl<T: AddCounts, const N: usize> AddCounts for [T; N] {
    fn add_counts(&mut self, source: &Self) {
        for (dst, src) in self.iter_mut().zip(source) {
            dst.add_counts(src);
        }
    }
}
fn accumulate_counts(dst: &mut Vp9BackwardUpdates, src: &Vp9BackwardUpdates) {
    macro_rules! add { ($($field:ident),* $(,)?) => { $(dst.$field.add_counts(&src.$field);)* }; }
    add!(
        y_mode,
        uv_mode,
        partition,
        coef,
        eob_branch,
        switchable_interp,
        inter_mode,
        intra_inter,
        comp_inter,
        single_ref,
        comp_ref,
        tx32x32,
        tx16x16,
        tx8x8,
        skip,
        joints,
        sign,
        classes,
        class0,
        bits,
        class0_fp,
        fp,
        class0_hp,
        hp
    );
}

/// Decodes one worker's list of tile columns; a corrupt tile stops the list.
/// Returns whether every tile of the list was decoded.
fn decode_tile_col(
    fs: &mut FrameState,
    data: &[u8],
    template: &MacroBlockD,
    buffers: &[TileBuffer],
    counts: &mut Vp9BackwardUpdates,
) -> Res<bool> {
    let mut xd = template.clone();
    for &buffer in buffers {
        xd.tile.set_row(0, fs.cm.mi_rows, fs.cm.log2_tile_rows);
        xd.tile
            .set_col(buffer.col, fs.cm.mi_cols, fs.cm.log2_tile_cols);
        let reader = setup_token_decoder(data, buffer)?;
        init_macroblockd(&fs.cm, &mut xd);
        let mut tile = Tile {
            reader,
            xd,
            dqcoeff: [0; 32 * 32],
            token_cache: [0; 32 * 32],
        };
        let (row_start, row_end) = (tile.xd.tile.mi_row_start, tile.xd.tile.mi_row_end);
        for mi_row in (row_start..row_end).step_by(MI_BLOCK_SIZE as usize) {
            decode_sb_row(fs, &mut tile, mi_row, counts)?;
        }
        xd = tile.xd;
        if xd.corrupted {
            break;
        }
    }
    Ok(!xd.corrupted)
}

/// An introspective sort: quicksort with median-of-three pivots, heapsort past
/// the depth limit and insertion sort for short ranges. It is not stable, and
/// its order of equal tile sizes decides which tiles a corrupt worker skips;
/// the recorded decodes follow this order.
fn introspective_sort<T: Copy>(keys: &mut [T], compare: impl Fn(&T, &T) -> i32 + Copy) {
    if keys.len() > 1 {
        let depth = 2 * (keys.len().ilog2() as i32 + 1);
        intro_sort(keys, depth, compare);
    }
}

fn intro_sort<T: Copy>(keys: &mut [T], mut depth: i32, compare: impl Fn(&T, &T) -> i32 + Copy) {
    let mut size = keys.len();
    while size > 1 {
        if size <= 16 {
            match size {
                2 => swap_if_greater(keys, compare, 0, 1),
                3 => {
                    swap_if_greater(keys, compare, 0, 1);
                    swap_if_greater(keys, compare, 0, 2);
                    swap_if_greater(keys, compare, 1, 2);
                }
                _ => insertion_sort(&mut keys[..size], compare),
            }
            return;
        }
        if depth == 0 {
            heap_sort(&mut keys[..size], compare);
            return;
        }
        depth -= 1;
        let pivot = pick_pivot_and_partition(&mut keys[..size], compare);
        intro_sort(&mut keys[pivot + 1..size], depth, compare);
        size = pivot;
    }
}

fn swap_if_greater<T: Copy>(keys: &mut [T], compare: impl Fn(&T, &T) -> i32, i: usize, j: usize) {
    if compare(&keys[i], &keys[j]) > 0 {
        keys.swap(i, j);
    }
}

fn pick_pivot_and_partition<T: Copy>(
    keys: &mut [T],
    compare: impl Fn(&T, &T) -> i32 + Copy,
) -> usize {
    let hi = keys.len() - 1;
    let middle = hi >> 1;
    swap_if_greater(keys, compare, 0, middle);
    swap_if_greater(keys, compare, 0, hi);
    swap_if_greater(keys, compare, middle, hi);
    let pivot = keys[middle];
    keys.swap(middle, hi - 1);
    let (mut left, mut right) = (0, hi - 1);
    while left < right {
        left += 1;
        while compare(&keys[left], &pivot) < 0 {
            left += 1;
        }
        right -= 1;
        while compare(&pivot, &keys[right]) < 0 {
            right -= 1;
        }
        if left >= right {
            break;
        }
        keys.swap(left, right);
    }
    if left != hi - 1 {
        keys.swap(left, hi - 1);
    }
    left
}

fn heap_sort<T: Copy>(keys: &mut [T], compare: impl Fn(&T, &T) -> i32 + Copy) {
    let n = keys.len();
    for i in (1..=n >> 1).rev() {
        down_heap(keys, i, n, compare);
    }
    for i in (2..=n).rev() {
        keys.swap(0, i - 1);
        down_heap(keys, 1, i - 1, compare);
    }
}

fn down_heap<T: Copy>(keys: &mut [T], mut i: usize, n: usize, compare: impl Fn(&T, &T) -> i32) {
    let d = keys[i - 1];
    while i <= n >> 1 {
        let mut child = 2 * i;
        if child < n && compare(&keys[child - 1], &keys[child]) < 0 {
            child += 1;
        }
        if compare(&d, &keys[child - 1]) >= 0 {
            break;
        }
        keys[i - 1] = keys[child - 1];
        i = child;
    }
    keys[i - 1] = d;
}

fn insertion_sort<T: Copy>(keys: &mut [T], compare: impl Fn(&T, &T) -> i32) {
    for i in 0..keys.len() - 1 {
        let t = keys[i + 1];
        let mut j = i as isize;
        while j >= 0 && compare(&t, &keys[j as usize]) < 0 {
            keys[j as usize + 1] = keys[j as usize];
            j -= 1;
        }
        keys[(j + 1) as usize] = t;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the frame, tile and counts are separate borrows; the rest locate one block"
)]
fn read_partition(
    fs: &FrameState,
    tile: &mut Tile,
    counts: &mut Vp9BackwardUpdates,
    mi_row: i32,
    mi_col: i32,
    has_rows: bool,
    has_cols: bool,
    bsl: i32,
) -> PartitionType {
    let above = (fs.cm.above_seg_context[mi_col as usize] >> bsl) & 1;
    let left = (tile.xd.left_seg_context[(mi_row & MI_MASK) as usize] >> bsl) & 1;
    let ctx = (left * 2 + above) as usize + bsl as usize * PARTITION_PLOFFSET;
    let probs = if fs.cm.frame_is_intra_only() {
        &fs.fc.kf_partition_prob[ctx]
    } else {
        &fs.fc.partition_prob[ctx]
    };
    let r = &mut tile.reader;
    let p = match (has_rows, has_cols) {
        (true, true) => PartitionType::from_index(r.read_tree(&PARTITION_TREE, probs) as usize)
            .unwrap_or_default(),
        (false, true) if r.read(probs[1]) != 0 => PartitionType::Split,
        (false, true) => PartitionType::Horz,
        (true, false) if r.read(probs[2]) != 0 => PartitionType::Split,
        (true, false) => PartitionType::Vert,
        (false, false) => PartitionType::Split,
    };
    crate::mv::inc(&mut counts.partition[ctx][p as usize]);
    p
}

fn decode_partition(
    fs: &mut FrameState,
    tile: &mut Tile,
    counts: &mut Vp9BackwardUpdates,
    mi_row: i32,
    mi_col: i32,
    bsize: BlockSize,
    n4x4_l2: i32,
) -> Res<()> {
    let n8x8_l2 = n4x4_l2 - 1;
    let num_8x8_wh = 1 << n8x8_l2;
    let hbs = num_8x8_wh >> 1;
    let has_rows = mi_row + hbs < fs.cm.mi_rows;
    let has_cols = mi_col + hbs < fs.cm.mi_cols;
    if mi_row >= fs.cm.mi_rows || mi_col >= fs.cm.mi_cols {
        return Ok(());
    }

    let partition = read_partition(
        fs, tile, counts, mi_row, mi_col, has_rows, has_cols, n8x8_l2,
    );
    let subsize = SUBSIZE_LOOKUP[partition as usize][bsize as usize];
    if hbs == 0 {
        tile.xd.bmode_blocks_wl = 1 >> (partition as u8 & PartitionType::Vert as u8 != 0) as u8;
        tile.xd.bmode_blocks_hl = 1 >> (partition as u8 & PartitionType::Horz as u8 != 0) as u8;
        decode_block(fs, tile, counts, mi_row, mi_col, subsize, 1, 1)?;
    } else {
        match partition {
            PartitionType::None => {
                decode_block(fs, tile, counts, mi_row, mi_col, subsize, n4x4_l2, n4x4_l2)?
            }
            PartitionType::Horz => {
                decode_block(fs, tile, counts, mi_row, mi_col, subsize, n4x4_l2, n8x8_l2)?;
                if has_rows {
                    decode_block(
                        fs,
                        tile,
                        counts,
                        mi_row + hbs,
                        mi_col,
                        subsize,
                        n4x4_l2,
                        n8x8_l2,
                    )?;
                }
            }
            PartitionType::Vert => {
                decode_block(fs, tile, counts, mi_row, mi_col, subsize, n8x8_l2, n4x4_l2)?;
                if has_cols {
                    decode_block(
                        fs,
                        tile,
                        counts,
                        mi_row,
                        mi_col + hbs,
                        subsize,
                        n8x8_l2,
                        n4x4_l2,
                    )?;
                }
            }
            PartitionType::Split => {
                for (dr, dc) in [(0, 0), (0, hbs), (hbs, 0), (hbs, hbs)] {
                    decode_partition(fs, tile, counts, mi_row + dr, mi_col + dc, subsize, n8x8_l2)?;
                }
            }
        }
    }

    if bsize >= BlockSize::Block8x8
        && (bsize == BlockSize::Block8x8 || partition != PartitionType::Split)
    {
        let context = PARTITION_CONTEXT_LOOKUP[subsize as usize];
        let width = num_8x8_wh as usize;
        fs.cm.above_seg_context[mi_col as usize..][..width].fill(context.above);
        tile.xd.left_seg_context[(mi_row & MI_MASK) as usize..][..width].fill(context.left);
    }
    Ok(())
}

/// Points the block state at the block and registers it in the mode-info
/// grid. Returns the block's `mip` index.
#[expect(
    clippy::too_many_arguments,
    reason = "the block's position, size and mode-info extents are computed by the caller"
)]
fn set_offsets(
    fs: &mut FrameState,
    xd: &mut MacroBlockD,
    bsize: BlockSize,
    mi_row: i32,
    mi_col: i32,
    bw: i32,
    bh: i32,
    x_mis: i32,
    y_mis: i32,
    bwl: i32,
    bhl: i32,
) -> usize {
    let cm = &mut fs.cm;
    let index = cm.mi_offset() + (mi_row * cm.mi_stride + mi_col) as usize;
    xd.mi = index;
    cm.mip[index].sb_type = bsize;
    for y in 0..y_mis {
        cm.mi_grid_base[index + (y * cm.mi_stride) as usize..][..x_mis as usize].fill(Some(index));
    }

    for plane in &mut xd.plane {
        plane.n4_w = ((bw << 1) >> plane.subsampling_x) as u16;
        plane.n4_h = ((bh << 1) >> plane.subsampling_y) as u16;
        plane.n4_wl = (bwl - plane.subsampling_x) as u8;
        plane.n4_hl = (bhl - plane.subsampling_y) as u8;
    }
    xd.set_skip_context(mi_row, mi_col);
    xd.set_mi_row_col(
        &cm.mi_grid_base,
        mi_row,
        bh,
        mi_col,
        bw,
        cm.mi_rows,
        cm.mi_cols,
    );

    for (i, plane) in xd.plane.iter_mut().enumerate() {
        let x = ((MI_SIZE * mi_col) >> plane.subsampling_x) as usize;
        let y = ((MI_SIZE * mi_row) >> plane.subsampling_y) as usize;
        plane.dst.offset = fs.cur_origin[i] + y * fs.cur_stride[i] + x;
        plane.dst.stride = fs.cur_stride[i] as i32;
    }
    index
}

/// Transform blocks of a plane that lie in the frame: the block size in 4x4
/// units, cut at the frame's right and bottom edges. Also stores the cut for
/// the token contexts.
fn max_blocks(xd: &mut MacroBlockD, plane: usize) -> (i32, i32) {
    let pd = xd.plane[plane];
    let wide = pd.n4_w as i32
        + if xd.mb_to_right_edge >= 0 {
            0
        } else {
            xd.mb_to_right_edge >> (5 + pd.subsampling_x)
        };
    let high = pd.n4_h as i32
        + if xd.mb_to_bottom_edge >= 0 {
            0
        } else {
            xd.mb_to_bottom_edge >> (5 + pd.subsampling_y)
        };
    xd.max_blocks_wide = if xd.mb_to_right_edge >= 0 {
        0
    } else {
        wide as u32
    };
    xd.max_blocks_high = if xd.mb_to_bottom_edge >= 0 {
        0
    } else {
        high as u32
    };
    (wide, high)
}

fn plane_tx_size(mi: &ModeInfo, xd: &MacroBlockD, plane: usize) -> u8 {
    if plane == 0 {
        mi.tx_size
    } else {
        let pd = &xd.plane[plane];
        mi.uv_tx_size(pd.subsampling_x as usize, pd.subsampling_y as usize)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the frame, tile and counts are separate borrows; the rest locate one block"
)]
fn decode_block(
    fs: &mut FrameState,
    tile: &mut Tile,
    counts: &mut Vp9BackwardUpdates,
    mi_row: i32,
    mi_col: i32,
    bsize: BlockSize,
    bwl: i32,
    bhl: i32,
) -> Res<()> {
    let less8x8 = bsize < BlockSize::Block8x8;
    let bw = 1 << (bwl - 1);
    let bh = 1 << (bhl - 1);
    let x_mis = bw.min(fs.cm.mi_cols - mi_col);
    let y_mis = bh.min(fs.cm.mi_rows - mi_row);

    let index = set_offsets(
        fs,
        &mut tile.xd,
        bsize,
        mi_row,
        mi_col,
        bw,
        bh,
        x_mis,
        y_mis,
        bwl,
        bhl,
    );

    if bsize >= BlockSize::Block8x8
        && (fs.cm.subsampling_x != 0 || fs.cm.subsampling_y != 0)
        && SS_SIZE_LOOKUP[bsize as usize][fs.cm.subsampling_x as usize]
            [fs.cm.subsampling_y as usize]
            == BlockSize::Invalid
    {
        return internal(CodecErr::CorruptFrame, "Invalid block size.");
    }

    decode_mv::read_mode_info(fs, tile, counts, mi_row, mi_col, x_mis, y_mis)?;
    let mut mi = fs.cm.mip[index];

    if mi.skip != 0 {
        tile.xd.reset_skip_context(&mut fs.cm.above_context);
    }

    if !mi.is_inter_block() {
        for plane in 0..MAX_MB_PLANE {
            let tx_size = plane_tx_size(&mi, &tile.xd, plane);
            let step = 1 << tx_size;
            let (wide, high) = max_blocks(&mut tile.xd, plane);
            for row in (0..high).step_by(step) {
                for col in (0..wide).step_by(step) {
                    predict_and_reconstruct_intra_block(fs, tile, &mi, plane, row, col, tx_size)?;
                }
            }
        }
    } else {
        dec_build_inter_predictors_sb(fs, &mut tile.xd, &mi, mi_row, mi_col)?;
        if mi.skip == 0 {
            let mut eob_total = 0;
            for plane in 0..MAX_MB_PLANE {
                let tx_size = plane_tx_size(&mi, &tile.xd, plane);
                let step = 1 << tx_size;
                let (wide, high) = max_blocks(&mut tile.xd, plane);
                for row in (0..high).step_by(step) {
                    for col in (0..wide).step_by(step) {
                        eob_total +=
                            reconstruct_inter_block(fs, tile, &mi, plane, row, col, tx_size)?;
                    }
                }
            }
            if !less8x8 && eob_total == 0 {
                // Skips the loop filter on the block's inner edges.
                mi.skip = 1;
                fs.cm.mip[index].skip = 1;
            }
        }
    }

    tile.xd.corrupted |= tile.reader.has_error();

    if fs.cm.lf.filter_level != 0 {
        loop_filter::build_mask(&mut fs.cm, &mi, mi_row, mi_col, bw, bh)?;
    }
    Ok(())
}

/// Offset of the transform block at (`col`, `row`) 4x4 units in a plane.
fn block_offset(xd: &MacroBlockD, plane: usize, row: i32, col: i32) -> usize {
    let pd = &xd.plane[plane];
    pd.dst.offset + 4 * row as usize * pd.dst.stride as usize + 4 * col as usize
}

fn predict_and_reconstruct_intra_block(
    fs: &mut FrameState,
    tile: &mut Tile,
    mi: &ModeInfo,
    plane: usize,
    row: i32,
    col: i32,
    tx_size: u8,
) -> Res<()> {
    let mut mode = if plane == 0 { mi.mode } else { mi.uv_mode };
    if mi.sb_type < BlockSize::Block8x8 && plane == 0 {
        mode = mi.bmi[((row << 1) + col) as usize].mode;
    }
    let n4_wl = tile.xd.plane[plane].n4_wl as i32;
    predict_intra_block(fs, &tile.xd, n4_wl, tx_size, mode, col, row, plane)?;

    if mi.skip == 0 {
        let simple = plane != 0 || tile.xd.lossless;
        let tx_type = if simple {
            TxType::DctDct
        } else {
            at(&INTRA_MODE_TO_TX_TYPE, mode as usize)?
        };
        let scan = if simple {
            &DEFAULT_SCAN_ORDERS[tx_size as usize]
        } else {
            &SCAN_ORDERS[tx_size as usize][tx_type as usize]
        };
        let eob = decode_block_tokens(fs, tile, plane, scan, col, row, tx_size, mi)?;
        if eob > 0 {
            let offset = block_offset(&tile.xd, plane, row, col);
            inverse_transform(
                fs,
                tile,
                plane,
                tx_type,
                tx_size,
                offset,
                eob as usize,
                true,
            );
        }
    }
    Ok(())
}

fn reconstruct_inter_block(
    fs: &mut FrameState,
    tile: &mut Tile,
    mi: &ModeInfo,
    plane: usize,
    row: i32,
    col: i32,
    tx_size: u8,
) -> Res<i32> {
    let scan = &DEFAULT_SCAN_ORDERS[tx_size as usize];
    let eob = decode_block_tokens(fs, tile, plane, scan, col, row, tx_size, mi)?;
    if eob > 0 {
        let offset = block_offset(&tile.xd, plane, row, col);
        inverse_transform(
            fs,
            tile,
            plane,
            TxType::DctDct,
            tx_size,
            offset,
            eob as usize,
            false,
        );
    }
    Ok(eob)
}

/// Adds the residual and clears the coefficients the block used.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame and tile are separate borrows; the rest describe one transform block"
)]
fn inverse_transform(
    fs: &mut FrameState,
    tile: &mut Tile,
    plane: usize,
    tx_type: TxType,
    tx_size: u8,
    offset: usize,
    eob: usize,
    intra: bool,
) {
    let stride = tile.xd.plane[plane].dst.stride as usize;
    let size = TxSize::ALL[tx_size as usize];
    let width = 4usize << tx_size;
    let mut dst = fs
        .cur
        .block_mut(offset, stride, width, width)
        .expect("transform block inside the frame");
    if tile.xd.lossless {
        iwht4x4_add(&tile.dqcoeff, &mut dst, eob);
    } else {
        inverse_transform_add(fs.simd, tx_type, size, &tile.dqcoeff, &mut dst, eob);
    }

    let clear = if eob == 1 {
        1
    } else if (!intra || tx_type == TxType::DctDct) && size <= TxSize::Tx16x16 && eob <= 10 {
        4 * (4 << tx_size)
    } else if size == TxSize::Tx32x32 && eob <= 34 {
        256
    } else {
        16 << (tx_size << 1)
    };
    tile.dqcoeff[..clear].fill(0);
}

/// Predicts every plane of an inter block from one or two references.
fn dec_build_inter_predictors_sb(
    fs: &mut FrameState,
    xd: &mut MacroBlockD,
    mi: &ModeInfo,
    mi_row: i32,
    mi_col: i32,
) -> Res<()> {
    let mi_x = mi_col * MI_SIZE;
    let mi_y = mi_row * MI_SIZE;
    let kernel = &FILTER_KERNELS[at(&[0, 1, 2, 3], mi.interp_filter)? as usize];
    let is_compound = mi.has_second_ref();

    for refr in 0..1 + is_compound as usize {
        let frame = mi.ref_frame[refr];
        let index = (frame as i32 - 1)
            .try_into()
            .ok()
            .filter(|&i: &usize| i < REFS_PER_FRAME);
        let Some(index) = index else {
            return Err(Stop::Fault("reference frame outside the three references"));
        };
        let sf = fs.cm.frame_refs[index].sf;
        if !sf.is_valid_scale() {
            return internal(
                CodecErr::UnsupBitstream,
                "Reference frame has invalid dimensions",
            );
        }
        let is_scaled = sf.is_scaled();
        let reference = fs.refs[index];

        for plane in 0..MAX_MB_PLANE {
            let pd = xd.plane[plane];
            let (n4w, n4h) = (pd.n4_w as i32, pd.n4_h as i32);
            let (bw, bh) = (4 * n4w, 4 * n4h);
            let block = Prediction {
                plane,
                bw,
                bh,
                mi_x,
                mi_y,
                kernel,
                sf,
                is_scaled,
                avg: refr != 0,
            };
            if mi.sb_type < BlockSize::Block8x8 {
                let mut i = 0;
                for y in 0..n4h {
                    for x in 0..n4w {
                        let mv = average_split_mvs(&pd, mi, refr, i);
                        i += 1;
                        dec_build_inter_predictors(
                            fs,
                            xd,
                            reference,
                            &block,
                            4 * x,
                            4 * y,
                            4,
                            4,
                            mv,
                        )?;
                    }
                }
            } else {
                dec_build_inter_predictors(fs, xd, reference, &block, 0, 0, bw, bh, mi.mv[refr])?;
            }
        }
    }
    Ok(())
}

/// Chroma vectors of sub-8x8 blocks average the covered luma vectors.
fn average_split_mvs(
    pd: &crate::common::MacroBlockDPlane,
    mi: &ModeInfo,
    refr: usize,
    block: usize,
) -> Mv {
    match ((pd.subsampling_x > 0) as u8) << 1 | (pd.subsampling_y > 0) as u8 {
        0 => mi.bmi[block].mv[refr],
        1 => mi.mv_pred_q2(refr, block, block + 2),
        2 => mi.mv_pred_q2(refr, block, block + 1),
        _ => mi.mv_pred_q4(refr),
    }
}

/// The parts of a block prediction shared by its sub-blocks.
struct Prediction<'k> {
    plane: usize,
    bw: i32,
    bh: i32,
    mi_x: i32,
    mi_y: i32,
    kernel: &'k SubpelKernel,
    sf: ScaleFactors,
    is_scaled: bool,
    avg: bool,
}

/// Clamps a vector so the prediction stays within 16 pixels plus the filter
/// extension beyond the frame, in 1/16 pel of the plane. The scaled vector is
/// truncated to 16 bits, so a doubled luma vector can wrap.
fn clamp_mv_to_umv_border_sb(
    xd: &MacroBlockD,
    mv: Mv,
    bw: i32,
    bh: i32,
    ss_x: i32,
    ss_y: i32,
) -> Mv {
    let spel_left = (INTERP_EXTEND + bw) << SUBPEL_BITS;
    let spel_right = spel_left - SUBPEL_SHIFTS;
    let spel_top = (INTERP_EXTEND + bh) << SUBPEL_BITS;
    let spel_bottom = spel_top - SUBPEL_SHIFTS;
    let mut clamped = Mv::new(
        (mv.row as i32 * (1 << (1 - ss_y))) as i16,
        (mv.col as i32 * (1 << (1 - ss_x))) as i16,
    );
    clamped.clamp(
        xd.mb_to_left_edge * (1 << (1 - ss_x)) - spel_left,
        xd.mb_to_right_edge * (1 << (1 - ss_x)) + spel_right,
        xd.mb_to_top_edge * (1 << (1 - ss_y)) - spel_top,
        xd.mb_to_bottom_edge * (1 << (1 - ss_y)) + spel_bottom,
    );
    clamped
}

/// Predicts the `w` x `h` block at (`x`, `y`) of a plane block, extending the
/// reference's edges into the border buffer when the prediction reads outside
/// the reference.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame and block state are separate borrows; the rest locate one prediction"
)]
fn dec_build_inter_predictors(
    fs: &mut FrameState,
    xd: &MacroBlockD,
    reference: Reference<'_>,
    block: &Prediction,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    mv: Mv,
) -> Res<()> {
    let plane = block.plane;
    let pd = &xd.plane[plane];
    let sf = &block.sf;
    let dst_stride = pd.dst.stride as usize;
    let dst = pd.dst.offset + y as usize * dst_stride + x as usize;

    let (frame_width, frame_height, ref_stride, ref_data, ref_origin) = match reference {
        Reference::Surface(surface) => {
            let (width, height, stride) = if plane == 0 {
                (surface.width, surface.height, surface.stride as usize)
            } else {
                (
                    surface.uv_width,
                    surface.uv_height,
                    surface.uv_stride as usize,
                )
            };
            let (data, origins) = surface.raw();
            (width, height, stride, data, origins[plane] as i64)
        }
        Reference::Current => {
            let (width, height) = fs.cur_size[plane];
            (
                width,
                height,
                fs.cur_stride[plane],
                fs.cur.as_slice(),
                fs.cur_origin[plane] as i64,
            )
        }
    };

    let (scaled_mv, xs, ys, mut x0, mut y0, mut x0_16, mut y0_16) = if block.is_scaled {
        let mv_q4 = clamp_mv_to_umv_border_sb(
            xd,
            mv,
            block.bw,
            block.bh,
            pd.subsampling_x,
            pd.subsampling_y,
        );
        // Block position in the frame, then in the reference.
        let x_start = -xd.mb_to_left_edge >> (3 + pd.subsampling_x);
        let y_start = -xd.mb_to_top_edge >> (3 + pd.subsampling_y);
        (
            sf.scale_mv(mv_q4, block.mi_x + x, block.mi_y + y),
            sf.x_step_q4,
            sf.y_step_q4,
            sf.scale_value_x(x_start + x),
            sf.scale_value_y(y_start + y),
            sf.scale_value_x((x_start + x) << SUBPEL_BITS),
            sf.scale_value_y((y_start + y) << SUBPEL_BITS),
        )
    } else {
        let x0 = (-xd.mb_to_left_edge >> (3 + pd.subsampling_x)) + x;
        let y0 = (-xd.mb_to_top_edge >> (3 + pd.subsampling_y)) + y;
        let scaled_mv = Mv32 {
            row: mv.row as i32 * (1 << (1 - pd.subsampling_y)),
            col: mv.col as i32 * (1 << (1 - pd.subsampling_x)),
        };
        (
            scaled_mv,
            16,
            16,
            x0,
            y0,
            x0 << SUBPEL_BITS,
            y0 << SUBPEL_BITS,
        )
    };
    let subpel_x = scaled_mv.col & SUBPEL_MASK;
    let subpel_y = scaled_mv.row & SUBPEL_MASK;
    x0 += scaled_mv.col >> SUBPEL_BITS;
    y0 += scaled_mv.row >> SUBPEL_BITS;
    x0_16 += scaled_mv.col;
    y0_16 += scaled_mv.row;

    // The block's reference position, before any filter extension.
    let src = ref_origin + y0 as i64 * ref_stride as i64 + x0 as i64;
    let predict = Predict {
        subpel_x,
        subpel_y,
        sf,
        w,
        h,
        avg: block.avg,
        kernel: block.kernel,
        xs,
        ys,
        simd: fs.simd,
    };

    if block.is_scaled
        || scaled_mv.col != 0
        || scaled_mv.row != 0
        || frame_width & 7 != 0
        || frame_height & 7 != 0
    {
        let mut y1 = ((y0_16 + (h - 1) * ys) >> SUBPEL_BITS) + 1;
        let mut x1 = ((x0_16 + (w - 1) * xs) >> SUBPEL_BITS) + 1;
        let (mut x_pad, mut y_pad) = (0, 0);
        if subpel_x != 0 || sf.x_step_q4 != SUBPEL_SHIFTS {
            x0 -= INTERP_EXTEND - 1;
            x1 += INTERP_EXTEND;
            x_pad = 1;
        }
        if subpel_y != 0 || sf.y_step_q4 != SUBPEL_SHIFTS {
            y0 -= INTERP_EXTEND - 1;
            y1 += INTERP_EXTEND;
            y_pad = 1;
        }

        if x0 < 0
            || x0 > frame_width - 1
            || x1 < 0
            || x1 > frame_width - 1
            || y0 < 0
            || y0 > frame_height - 1
            || y1 < 0
            || y1 > frame_height - 1
        {
            let b_w = x1 - x0 + 1;
            let b_h = y1 - y0 + 1;
            if b_w as i64 * b_h as i64 > fs.mc_buf.len() as i64 {
                return Err(Stop::Fault("prediction block exceeds the border buffer"));
            }
            build_mc_border(
                ref_data,
                ref_origin,
                ref_stride as i64,
                &mut fs.mc_buf,
                b_w,
                x0,
                y0,
                b_h,
                frame_width,
                frame_height,
            );
            let border_offset = (y_pad * 3 * b_w + x_pad * 3) as i64;
            let mut out = fs
                .cur
                .block_mut(dst, dst_stride, w as usize, h as usize)
                .ok_or(Stop::Fault("prediction outside the surface"))?;
            return inter_predictor(&fs.mc_buf, border_offset, b_w as usize, &mut out, &predict);
        }
    }

    match reference {
        Reference::Current => inter_predictor_in_place(
            fs.cur.as_mut_slice(),
            src,
            ref_stride,
            dst,
            dst_stride,
            &predict,
        ),
        Reference::Surface(surface) => {
            let mut out = fs
                .cur
                .block_mut(dst, dst_stride, w as usize, h as usize)
                .ok_or(Stop::Fault("prediction outside the surface"))?;
            inter_predictor(surface.raw().0, src, ref_stride, &mut out, &predict)
        }
    }
}

/// Copies the `b_w` x `b_h` reference area at (`x`, `y`) of a `w` x `h`
/// plane into `dst`, repeating the plane's edge pixels outside it.
#[expect(
    clippy::too_many_arguments,
    reason = "the reference area and the plane bounds are independent values"
)]
fn build_mc_border(
    src: &[u8],
    origin: i64,
    stride: i64,
    dst: &mut [u8],
    b_w: i32,
    x: i32,
    mut y: i32,
    b_h: i32,
    w: i32,
    h: i32,
) {
    let mut row = origin;
    if y >= h {
        row += (h - 1) as i64 * stride;
    } else if y > 0 {
        row += y as i64 * stride;
    }
    let mut out = 0;
    for _ in 0..b_h {
        let left = if x < 0 { -x } else { 0 }.min(b_w);
        let right = if x + b_w > w { x + b_w - w } else { 0 }.min(b_w);
        let copy = b_w - left - right;
        let line = &mut dst[out..out + b_w as usize];
        let (left, copy) = (left as usize, copy as usize);
        let at = |i: i64| src[(row + i) as usize];
        line[..left].fill(at(0));
        for (i, v) in line[left..left + copy].iter_mut().enumerate() {
            *v = at((x as i64) + (left + i) as i64);
        }
        line[left + copy..].fill(at((w - 1) as i64));
        out += b_w as usize;
        y += 1;
        if y > 0 && y < h {
            row += stride;
        }
    }
}

/// Subpixel position, scaling and averaging of one prediction.
struct Predict<'a> {
    subpel_x: i32,
    subpel_y: i32,
    sf: &'a ScaleFactors,
    w: i32,
    h: i32,
    avg: bool,
    kernel: &'a SubpelKernel,
    xs: i32,
    ys: i32,
    simd: Simd,
}

/// Whether the prediction filters horizontally and vertically.
fn select_convolve(p: &Predict) -> (bool, bool) {
    let (horiz, vert) = (p.subpel_x != 0, p.subpel_y != 0);
    if p.sf.x_step_q4 == 16 {
        if p.sf.y_step_q4 == 16 {
            (horiz, vert)
        } else {
            (horiz, true)
        }
    } else if p.sf.y_step_q4 == 16 {
        (true, vert)
    } else {
        (true, true)
    }
}

/// Runs the prediction from `src[src_origin]` into the block `dst`, after
/// checking that every sample the kernel reads is inside `src`.
fn inter_predictor(
    src: &[u8],
    src_origin: i64,
    src_stride: usize,
    dst: &mut BlockMut,
    p: &Predict,
) -> Res<()> {
    let params = prediction_params(src.len(), src_origin, src_stride, p)?;
    convolve(
        p.simd,
        src,
        src_origin as usize,
        src_stride,
        dst,
        &params,
        select_convolve(p),
        p.avg,
    );
    Ok(())
}

fn inter_predictor_in_place(
    data: &mut [u8],
    src_origin: i64,
    src_stride: usize,
    dst_origin: usize,
    dst_stride: usize,
    p: &Predict,
) -> Res<()> {
    let dst_end = dst_origin as i64 + (p.h as i64 - 1) * dst_stride as i64 + p.w as i64;
    if dst_end > data.len() as i64 {
        return Err(Stop::Fault("prediction outside the surface"));
    }
    let params = prediction_params(data.len(), src_origin, src_stride, p)?;
    convolve_in_place(
        p.simd,
        data,
        src_origin as usize,
        src_stride,
        dst_origin,
        dst_stride,
        &params,
        select_convolve(p),
        p.avg,
    );
    Ok(())
}

fn prediction_params<'a>(
    src_len: usize,
    src_origin: i64,
    src_stride: usize,
    p: &Predict<'a>,
) -> Res<ConvolveParams<'a>> {
    let (horiz, vert) = select_convolve(p);
    let (w, h) = (p.w as i64, p.h as i64);
    let span = |filtered: bool, q4: i32, step: i32, n: i64| {
        if filtered {
            (-3, ((q4 as i64 + (n - 1) * step as i64) >> SUBPEL_BITS) + 4)
        } else {
            (0, n - 1)
        }
    };
    let (left, right) = span(horiz, p.subpel_x, p.xs, w);
    let (top, bottom) = span(vert, p.subpel_y, p.ys, h);
    let stride = src_stride as i64;
    let first = src_origin + top * stride + left;
    let last = src_origin + bottom * stride + right;
    if first < 0 || last >= src_len as i64 {
        return Err(Stop::Fault("prediction outside the surface"));
    }
    Ok(ConvolveParams {
        kernel: p.kernel,
        x0_q4: p.subpel_x as usize,
        x_step_q4: p.xs as usize,
        y0_q4: p.subpel_y as usize,
        y_step_q4: p.ys as usize,
        w: p.w as usize,
        h: p.h as usize,
    })
}

#[cfg(test)]
mod worker_tests {
    #[test]
    fn tile_parallel_admission_bounds_checked_work_per_list() {
        assert!(super::tile_parallel_admitted(32, 32, 4));
        assert!(!super::tile_parallel_admitted(31, 32, 4));
        assert!(super::tile_parallel_admitted(16, 32, 2));
        assert!(!super::tile_parallel_admitted(16, 31, 2));
        assert!(!super::tile_parallel_admitted(-1, 32, 4));
        assert!(!super::tile_parallel_admitted(32, 32, 0));
        assert!(!super::tile_parallel_admitted(i32::MAX, i32::MAX, 4));
    }

    use super::*;

    #[test]
    fn worker_count_reduction_wraps_existing_guest_counts() {
        let mut guest = Vp9BackwardUpdates::default();
        guest.partition[2][3] = u32::MAX;
        guest.coef[3][1][1][5][5][3] = u32::MAX - 1;
        guest.hp[1][1] = 19;
        let mut worker = Vp9BackwardUpdates::default();
        worker.partition[2][3] = 4;
        worker.coef[3][1][1][5][5][3] = 3;
        worker.hp[0][0] = 7;
        accumulate_counts(&mut guest, &worker);
        assert_eq!(guest.partition[2][3], 3);
        assert_eq!(guest.coef[3][1][1][5][5][3], 1);
        assert_eq!(guest.hp[0][0], 7);
        assert_eq!(guest.hp[1][1], 19);
    }
}
