//! The NVDEC-facing frame decoder.
//!
//! The guest parses the frame header and supplies the probabilities; the
//! decoder fills `Vp9Common` from the picture information, decodes the tiles
//! into the output surface, filters it and returns the backward-adaptation
//! counts and the colocated motion vectors. Between frames it keeps the
//! previous segmentation map.

use std::fmt;

use crate::common::Vp9Common;
use crate::constants::{
    BILINEAR, EIGHT_TAP, EIGHT_TAP_SHARP, EIGHT_TAP_SMOOTH, REFS_PER_FRAME, SWITCHABLE,
};
use crate::decode_frame::{self, FrameState};
use crate::dsp::Simd;
use crate::loop_filter;
use crate::scale::ScaleFactors;
use crate::surface::Surface;
use crate::types::{CodecErr, FrameType, InternalError};
use crate::video::{Vp9MvRef, Vp9PictureInfo};

/// A decode stopped by a guest value outside the decoder's tables or limits,
/// or by a failure inside a tile worker; a corrupt bitstream returns
/// `Ok(false)` instead. The frame, counts and vectors are then unspecified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    pub reason: &'static str,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}

impl std::error::Error for DecodeError {}

/// Fills a decode's output with its pixels from before the frame; see
/// [`Decoder::decode_with_references`].
pub(crate) type OutputLoader<'a, E> = dyn FnMut(&mut Surface) -> Result<(), E> + 'a;

/// Why [`Decoder::decode_with_references`] fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError<E> {
    /// The decode stops; see [`DecodeError`].
    Decode(DecodeError),
    /// The output's loader fails with its own error.
    Load(E),
}

impl<E: fmt::Display> fmt::Display for FrameError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(error) => error.fmt(f),
            Self::Load(error) => write!(f, "output surface load fails: {error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FrameError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(_) => None,
            Self::Load(error) => Some(error),
        }
    }
}

/// Why decoding stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// A corrupt bitstream; tile decoding turns it into `Ok(false)`.
    Internal(InternalError),
    /// Any other failure; it becomes a [`DecodeError`].
    Fault(&'static str),
}

pub(crate) type Res<T> = Result<T, Stop>;

pub(crate) fn internal<T>(code: CodecErr, message: &'static str) -> Res<T> {
    Err(Stop::Internal(InternalError { code, message }))
}

/// `table[index]` for a guest-controlled index; an index outside the table is a
/// fault.
pub(crate) fn at<T: Copy, I: TryInto<usize>>(table: &[T], index: I) -> Res<T> {
    index
        .try_into()
        .ok()
        .and_then(|i| table.get(i).copied())
        .ok_or(Stop::Fault("guest value indexes outside a table"))
}

/// Interpolation filter per frame header literal.
const LITERAL_TO_FILTER: [u8; 4] = [EIGHT_TAP_SMOOTH, EIGHT_TAP, EIGHT_TAP_SHARP, BILINEAR];

/// Bytes of one tile worker record. A frame whose `tiles + threads` records
/// would exceed `i32::MAX` bytes is a fault; only guest tile counts far beyond
/// the VP9 limits reach it.
const TILE_WORKER_DATA_SIZE: i64 = 18_312;

/// A cached reference frame, including the output itself when cache slots alias.
#[derive(Clone, Copy, Debug)]
pub enum Reference<'a> {
    Surface(&'a Surface),
    /// Prediction reads the output's current pixels as decoding proceeds.
    Current,
}

/// The inputs of one frame decode besides its picture info and output.
#[derive(Clone, Copy)]
struct Frame<'a> {
    refs: [Reference<'a>; REFS_PER_FRAME],
    bitstream: &'a [u8],
    mvs_in: &'a [Vp9MvRef],
    max_threads: i32,
}

/// What a decode of the tiles and the loop filter left in the output.
#[derive(Clone, Copy, PartialEq)]
enum Pixels {
    /// Every tile decoded: every pixel of the output is written.
    Complete,
    /// A tile worker stopped its list at a corrupt tile; the frame is still
    /// reported as decoded, and its skipped tiles keep their earlier pixels.
    Partial,
    /// A corrupt tile ended the frame before the loop filter.
    Corrupt,
}

/// Whether a partial decode stores its segmentation map and vectors, or
/// leaves them for the decode that follows the output's load.
#[derive(Clone, Copy, PartialEq)]
enum OnPartial {
    Store,
    Redecode,
}

/// Decodes the frames of one NVDEC VP9 stream.
#[derive(Debug)]
pub struct Decoder {
    last_segment_map: Vec<u8>,
    last_segment_map_mi_rows: i32,
    last_segment_map_mi_cols: i32,
    worker_pool: Option<rayon::ThreadPool>,
    simd: Simd,
}

fn host_thread_limit(logical_processors: usize) -> i32 {
    (logical_processors / 2).min(4) as i32
}

impl Clone for Decoder {
    fn clone(&self) -> Self {
        // Blocking filter wavefront tasks need a dedicated pool per active
        // decoder. A clone starts its own pool when it first selects MT.
        Self {
            last_segment_map: self.last_segment_map.clone(),
            last_segment_map_mi_rows: self.last_segment_map_mi_rows,
            last_segment_map_mi_cols: self.last_segment_map_mi_cols,
            worker_pool: None,
            simd: self.simd,
        }
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder whose tile thread limit is half the host's logical processors,
    /// at most 4, read on each decode.
    pub fn new() -> Self {
        Self {
            last_segment_map: Vec::new(),
            last_segment_map_mi_rows: 0,
            last_segment_map_mi_cols: 0,
            worker_pool: None,
            simd: Simd::detect(),
        }
    }

    fn prepare_worker_pool(
        &mut self,
        max_threads: i32,
        tile_cols: i32,
        tile_rows: i32,
        cm: &Vp9Common,
    ) -> Res<()> {
        if max_threads <= 1 || tile_rows != 1 || !(2..=64).contains(&tile_cols) {
            return Ok(());
        }
        let workers = max_threads.min(tile_cols) as usize;
        let tile_work =
            decode_frame::tile_parallel_admitted(cm.mi_rows, cm.mi_cols, workers as i32);
        let filter_work = cm.lf.filter_level != 0 && cm.mi_rows > 8;
        if !tile_work && !filter_work {
            return Ok(());
        }
        if self
            .worker_pool
            .as_ref()
            .is_none_or(|pool| pool.current_num_threads() < workers)
        {
            self.worker_pool = Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .thread_name(|worker| format!("vp9-{worker}"))
                    .build()
                    .map_err(|_| Stop::Fault("VP9 worker pool creation fails"))?,
            );
        }
        Ok(())
    }

    /// Decodes one frame into `current`, whose size is the frame size.
    ///
    /// `refs` are the last, golden and altref frames; `Reference::Current`
    /// has the output's size and reads its live pixels, including earlier
    /// predictions. `info.entropy` holds the guest's probabilities; the symbol
    /// counts are added to `info.backward_update_counts`. `mvs_in` are the
    /// previous frame's colocated vectors (empty unless
    /// `info.use_prev_in_find_mv_refs`), and `mvs_out` receives this frame's,
    /// one per 8x8 unit.
    ///
    /// `load`, when given, fills `current` with the pixels it held before this
    /// frame, which the caller has not loaded yet. A frame whose tiles all
    /// decode writes every pixel of `current` before reading it, so `load` is
    /// called only for an inter frame that predicts from `Reference::Current`
    /// (before decoding) or for a frame that does not decode completely (then
    /// the frame is decoded again over the loaded pixels). Either way the
    /// result equals a decode into a loaded surface. A failing `load` ends the
    /// decode with [`FrameError::Load`] and leaves `mvs_out` untouched. Before
    /// decoding, it also leaves the decoder's state unchanged; after an
    /// incomplete decode, the stored segmentation map is as a corrupt frame
    /// leaves it: sized and, where the frame resets it, cleared for this
    /// frame, but not updated from it.
    ///
    /// Returns `Ok(true)` for a decoded frame and `Ok(false)` for a corrupt
    /// bitstream: `current` and the counts hold what was decoded so far,
    /// `mvs_out` and the stored segmentation map are untouched. With a single
    /// tile row, several tile columns and a thread limit above 1, the tile
    /// columns are split into one list per worker: a corrupt tile then stops
    /// only its list and the frame still returns `Ok(true)`, while tile setup
    /// errors return [`DecodeError`]. The lists depend on the thread limit,
    /// not on scheduling. Both paths follow the recorded decodes; which one
    /// matches the hardware for corrupt streams is unknown.
    #[expect(
        clippy::too_many_arguments,
        reason = "one frame decode takes its picture info, output, references, bitstream, both vector buffers and the output's loader"
    )]
    pub fn decode_with_references<E>(
        &mut self,
        info: &mut Vp9PictureInfo,
        current: &mut Surface,
        refs: [Reference<'_>; REFS_PER_FRAME],
        bitstream: &[u8],
        mvs_in: &[Vp9MvRef],
        mvs_out: &mut [Vp9MvRef],
        load: Option<&mut OutputLoader<'_, E>>,
    ) -> Result<bool, FrameError<E>> {
        let logical = std::thread::available_parallelism().map_or(1, usize::from);
        let frame = Frame {
            refs,
            bitstream,
            mvs_in,
            max_threads: host_thread_limit(logical),
        };
        self.run(info, current, &frame, mvs_out, load)
    }

    /// Decodes the frame, loading `current` and decoding again when the
    /// first decode leaves pixels unwritten (see `decode_with_references`),
    /// then stores the segmentation map and the colocated vectors.
    fn run<E>(
        &mut self,
        info: &mut Vp9PictureInfo,
        current: &mut Surface,
        frame: &Frame<'_>,
        mvs_out: &mut [Vp9MvRef],
        load: Option<&mut OutputLoader<'_, E>>,
    ) -> Result<bool, FrameError<E>> {
        let counts = info.backward_update_counts;
        // Key and intra-only frames read no reference pixels.
        let reads_current = !(info.is_key_frame || info.intra_only)
            && frame
                .refs
                .iter()
                .any(|reference| matches!(reference, Reference::Current));
        let mut load = load;
        if reads_current && let Some(load) = load.take() {
            load(current).map_err(FrameError::Load)?;
        }
        let on_partial = if load.is_some() {
            OnPartial::Redecode
        } else {
            OnPartial::Store
        };
        let mut pixels = self.decode_pixels(info, current, frame, mvs_out, on_partial);
        if let Some(load) = load
            && !matches!(pixels, Ok(Pixels::Complete))
        {
            load(current).map_err(FrameError::Load)?;
            info.backward_update_counts = counts;
            pixels = self.decode_pixels(info, current, frame, mvs_out, OnPartial::Store);
        }
        match pixels {
            Ok(pixels) => Ok(pixels != Pixels::Corrupt),
            Err(Stop::Fault(reason)) => Err(FrameError::Decode(DecodeError { reason })),
            Err(Stop::Internal(error)) => Err(FrameError::Decode(DecodeError {
                reason: error.message,
            })),
        }
    }

    /// Decodes the tiles and filters the frame into `current`; for a decoded
    /// frame, writes `mvs_out` and then stores the segmentation map, so a
    /// vector fault leaves the stored map as a corrupt frame does.
    fn decode_pixels(
        &mut self,
        info: &mut Vp9PictureInfo,
        current: &mut Surface,
        frame: &Frame<'_>,
        mvs_out: &mut [Vp9MvRef],
        on_partial: OnPartial,
    ) -> Res<Pixels> {
        let Frame {
            refs,
            bitstream,
            mvs_in,
            max_threads,
        } = *frame;
        if bitstream.len() > i32::MAX as usize {
            return Err(Stop::Fault("bitstream longer than i32::MAX bytes"));
        }
        let mut interp_filter = info.interp_filter as u8;
        if interp_filter != SWITCHABLE {
            interp_filter = at(&LITERAL_TO_FILTER, interp_filter)?;
        }

        let mut cm = Vp9Common {
            frame_type: if info.is_key_frame {
                FrameType::Key
            } else {
                FrameType::Inter
            },
            intra_only: info.intra_only,
            width: current.width,
            height: current.height,
            subsampling_x: 1,
            subsampling_y: 1,
            use_prev_frame_mvs: info.use_prev_in_find_mv_refs,
            ref_frame_sign_bias: info.ref_frame_sign_bias,
            base_qindex: info.base_q_index,
            y_dc_delta_q: info.y_dc_delta_q,
            uv_ac_delta_q: info.uv_ac_delta_q,
            uv_dc_delta_q: info.uv_dc_delta_q,
            allow_high_precision_mv: info.allow_high_precision_mv,
            interp_filter,
            comp_fixed_ref: info.comp_fixed_ref,
            comp_var_ref: info.comp_var_ref,
            log2_tile_cols: info.log2_tile_cols,
            log2_tile_rows: info.log2_tile_rows,
            ..Default::default()
        };
        cm.seg.enabled = info.segment_enabled;
        cm.seg.update_map = info.segment_map_update;
        cm.seg.temporal_update = info.segment_map_temporal_update;
        cm.seg.abs_delta = info.segment_abs_delta as u8;
        cm.seg.feature_mask = info.segment_feature_enable;
        cm.seg.feature_data = info.segment_feature_data;
        cm.lf.filter_level = info.loop_filter_level;
        cm.lf.sharpness_level = info.loop_filter_sharpness_level;
        cm.lf.mode_ref_delta_enabled = info.mode_ref_delta_enabled;
        cm.lf.ref_deltas = info.ref_deltas;
        cm.lf.mode_deltas = info.mode_deltas;

        // The worker records are sized up front (see `TILE_WORKER_DATA_SIZE`).
        let tile_cols = 1i32.wrapping_shl(info.log2_tile_cols as u32);
        let tile_rows = 1i32.wrapping_shl(info.log2_tile_rows as u32);
        let workers = if max_threads > 1 { max_threads } else { 0 };
        let worker_records = tile_cols.wrapping_mul(tile_rows).wrapping_add(workers);
        if worker_records < 0 || worker_records as i64 * TILE_WORKER_DATA_SIZE > i32::MAX as i64 {
            return Err(Stop::Fault("tile worker allocation fails"));
        }

        cm.alloc_context_buffers(current.width, current.height);
        cm.init_context_buffers();
        self.load_segment_map(&mut cm, info);
        cm.setup_segmentation_dequant();
        setup_scale_factors(&mut cm, current, refs)?;
        cm.set_mvs(mvs_in)
            .map_err(|_| Stop::Fault("colocated vector input larger than the frame"))?;

        if cm.lf.filter_level != 0 && cm.skip_loop_filter == 0 {
            let level = cm.lf.filter_level;
            loop_filter::frame_init(&mut cm, level);
        }

        self.prepare_worker_pool(max_threads, tile_cols, tile_rows, &cm)?;
        let (tx_mode, reference_mode, lossless) =
            (info.transform_mode, info.reference_mode, info.lossless);
        let mut fs = FrameState::new(
            cm,
            &info.entropy,
            current,
            refs,
            self.worker_pool.as_ref(),
            self.simd,
        );
        fs.tx_mode = tx_mode;
        fs.reference_mode = reference_mode;
        fs.lossless = lossless;
        let counts = &mut info.backward_update_counts;

        let decoded = decode_frame::decode_tiles(&mut fs, bitstream, max_threads, counts).and_then(
            |every_tile| loop_filter::filter_frame(&mut fs, max_threads).map(|()| every_tile),
        );
        let pixels = match decoded {
            Ok(true) => Pixels::Complete,
            Ok(false) => Pixels::Partial,
            Err(Stop::Internal(_)) => return Ok(Pixels::Corrupt),
            Err(fault) => return Err(fault),
        };
        if pixels == Pixels::Partial && on_partial == OnPartial::Redecode {
            return Ok(pixels);
        }
        let cm = fs.cm;
        cm.get_mvs(mvs_out)
            .map_err(|_| Stop::Fault("colocated vector output larger than the frame"))?;
        Self::save_segment_map(
            &mut self.last_segment_map,
            &mut self.last_segment_map_mi_rows,
            &mut self.last_segment_map_mi_cols,
            &cm,
        );
        Ok(pixels)
    }

    fn load_segment_map(&mut self, cm: &mut Vp9Common, info: &Vp9PictureInfo) {
        let length = (cm.mi_rows * cm.mi_cols) as usize;
        if length == 0 {
            return;
        }
        let reset = info.is_key_frame
            || info.intra_only
            || self.last_segment_map_mi_rows != cm.mi_rows
            || self.last_segment_map_mi_cols != cm.mi_cols;
        if self.last_segment_map.len() != length {
            self.last_segment_map = vec![0; length];
        } else if reset {
            self.last_segment_map.fill(0);
        }
        self.last_segment_map_mi_rows = cm.mi_rows;
        self.last_segment_map_mi_cols = cm.mi_cols;
        cm.last_frame_seg_map_mut()
            .copy_from_slice(&self.last_segment_map);
    }

    fn save_segment_map(map: &mut Vec<u8>, rows: &mut i32, cols: &mut i32, cm: &Vp9Common) {
        let length = (cm.mi_rows * cm.mi_cols) as usize;
        if !cm.seg.enabled || length == 0 {
            return;
        }
        if map.len() != length {
            *map = vec![0; length];
        }
        map.copy_from_slice(&cm.current_frame_seg_map()[..length]);
        *rows = cm.mi_rows;
        *cols = cm.mi_cols;
    }
}

/// Scale factors from each reference to the frame. A zero-sized frame with a
/// zero-sized reference passes the size check and is a fault here instead of
/// dividing by zero.
fn setup_scale_factors(
    cm: &mut Vp9Common,
    current: &Surface,
    refs: [Reference<'_>; REFS_PER_FRAME],
) -> Res<()> {
    for (reference, source) in cm.frame_refs.iter_mut().zip(refs) {
        let surface = match source {
            Reference::Surface(surface) => surface,
            Reference::Current => current,
        };
        let (w, h) = (surface.width, surface.height);
        if ScaleFactors::valid_ref_frame_size(w, h, cm.width, cm.height)
            && (cm.width == 0 || cm.height == 0)
        {
            return Err(Stop::Fault("division by a zero frame size"));
        }
        reference.sf.setup_for_frame(w, h, cm.width, cm.height);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{Vp9BackwardUpdates, Vp9EntropyProbs, Vp9Mv};
    use serde_json::Value;

    const FIXTURE: &str = include_str!("../../../tests/fixtures/vp9-frame.jsonl");

    /// The recording's input generator: SplitMix64 values, and bulk bytes taken
    /// eight per value, least significant first.
    struct Inputs {
        state: u64,
        bytes: u64,
        left: u32,
    }

    impl Inputs {
        fn next(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn byte(&mut self) -> u8 {
            if self.left == 0 {
                self.bytes = self.next();
                self.left = 8;
            }
            let value = self.bytes as u8;
            self.bytes >>= 8;
            self.left -= 1;
            value
        }

        fn surface(&mut self, width: i32, height: i32) -> Surface {
            let mut surface = Surface::new(width, height);
            for value in surface.raw_mut().0 {
                *value = self.byte();
            }
            surface
        }
    }

    /// Visits the bytes or words of nested arrays in memory order.
    trait Flat<T> {
        fn visit(&mut self, f: &mut dyn FnMut(&mut T));
    }

    macro_rules! flat_array {
        ($($inner:ty),*) => {$(
            impl<T, const N: usize> Flat<T> for [$inner; N] where $inner: Flat<T> {
                fn visit(&mut self, f: &mut dyn FnMut(&mut T)) {
                    self.iter_mut().for_each(|x| x.visit(f));
                }
            }
        )*};
    }

    // Arrays of scalars and of nested arrays up to the depth of the counts.
    impl<const N: usize> Flat<u8> for [u8; N] {
        fn visit(&mut self, f: &mut dyn FnMut(&mut u8)) {
            self.iter_mut().for_each(f);
        }
    }
    impl<const N: usize> Flat<u32> for [u32; N] {
        fn visit(&mut self, f: &mut dyn FnMut(&mut u32)) {
            self.iter_mut().for_each(f);
        }
    }
    flat_array!([u8; 1], [u8; 2], [u8; 3], [u8; 9], [u8; 10]);
    flat_array!([[u8; 9]; 10], [[u8; 3]; 2], [[u8; 3]; 6], [[[u8; 3]; 6]; 6]);
    flat_array!([[[[u8; 3]; 6]; 6]; 2], [[[[[u8; 3]; 6]; 6]; 2]; 2]);
    flat_array!([u32; 2], [u32; 3], [u32; 4], [u32; 6], [u32; 10], [u32; 11]);
    flat_array!(
        [[u32; 2]; 2],
        [[u32; 2]; 10],
        [[u32; 4]; 2],
        [[u32; 4]; 6],
        [[u32; 6]; 6]
    );
    flat_array!(
        [[[u32; 4]; 6]; 6],
        [[[u32; 6]; 6]; 2],
        [[[[u32; 4]; 6]; 6]; 2]
    );
    flat_array!([[[[u32; 6]; 6]; 2]; 2], [[[[[u32; 4]; 6]; 6]; 2]; 2]);

    fn fill_probs(probs: &mut Vp9EntropyProbs, mut next: impl FnMut() -> u8) {
        let mut f = |v: &mut u8| *v = next();
        let p = probs;
        p.kf_y_mode_prob.visit(&mut f);
        p.seg_tree_prob.visit(&mut f);
        p.seg_pred_prob.visit(&mut f);
        p.kf_uv_mode_prob.visit(&mut f);
        p.y_mode_prob.visit(&mut f);
        p.uv_mode_prob.visit(&mut f);
        p.kf_partition_prob.visit(&mut f);
        p.partition_prob.visit(&mut f);
        p.coef_probs.visit(&mut f);
        p.switchable_interp_prob.visit(&mut f);
        p.inter_mode_prob.visit(&mut f);
        p.intra_inter_prob.visit(&mut f);
        p.comp_inter_prob.visit(&mut f);
        p.single_ref_prob.visit(&mut f);
        p.comp_ref_prob.visit(&mut f);
        p.tx32x32_prob.visit(&mut f);
        p.tx16x16_prob.visit(&mut f);
        p.tx8x8_prob.visit(&mut f);
        p.skip_prob.visit(&mut f);
        p.joints.visit(&mut f);
        p.sign.visit(&mut f);
        p.classes.visit(&mut f);
        p.class0.visit(&mut f);
        p.bits.visit(&mut f);
        p.class0_fp.visit(&mut f);
        p.fp.visit(&mut f);
        p.class0_hp.visit(&mut f);
        p.hp.visit(&mut f);
    }

    fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for b in bytes {
            hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        format!("{hash:016x}")
    }

    fn words(field: &mut dyn Flat<u32>) -> String {
        let mut bytes = Vec::new();
        field.visit(&mut |w| bytes.extend(w.to_le_bytes()));
        fnv(bytes)
    }

    fn count_digests(c: &mut Vp9BackwardUpdates) -> Vec<String> {
        vec![
            words(&mut c.y_mode),
            words(&mut c.uv_mode),
            words(&mut c.partition),
            words(&mut c.coef),
            words(&mut c.eob_branch),
            words(&mut c.switchable_interp),
            words(&mut c.inter_mode),
            words(&mut c.intra_inter),
            words(&mut c.comp_inter),
            words(&mut c.single_ref),
            words(&mut c.comp_ref),
            words(&mut c.tx32x32),
            words(&mut c.tx16x16),
            words(&mut c.tx8x8),
            words(&mut c.skip),
            words(&mut c.joints),
            words(&mut c.sign),
            words(&mut c.classes),
            words(&mut c.class0),
            words(&mut c.bits),
            words(&mut c.class0_fp),
            words(&mut c.fp),
            words(&mut c.class0_hp),
            words(&mut c.hp),
        ]
    }

    fn int(v: &Value, key: &str) -> i32 {
        v[key].as_i64().unwrap_or_else(|| panic!("{key}")) as i32
    }

    fn flag(v: &Value, key: &str) -> bool {
        v[key].as_bool().unwrap()
    }

    fn ints<const N: usize, T: Copy + Default>(v: &Value, key: &str, cast: fn(i64) -> T) -> [T; N] {
        let mut out = [T::default(); N];
        for (o, x) in out.iter_mut().zip(v[key].as_array().unwrap()) {
            *o = cast(x.as_i64().unwrap());
        }
        out
    }

    fn picture_info(f: &Value) -> Vp9PictureInfo {
        let data: [i16; 32] = ints(f, "seg_data", |x| x as i16);
        let mut feature_data = [[0i16; 4]; 8];
        for (i, v) in data.iter().enumerate() {
            feature_data[i / 4][i % 4] = *v;
        }
        Vp9PictureInfo {
            is_key_frame: flag(f, "key"),
            intra_only: flag(f, "intra_only"),
            ref_frame_sign_bias: ints(f, "sign_bias", |x| x as i8),
            loop_filter_level: int(f, "lf_level"),
            loop_filter_sharpness_level: int(f, "sharpness"),
            base_q_index: int(f, "q"),
            y_dc_delta_q: int(f, "y_dc"),
            uv_dc_delta_q: int(f, "uv_dc"),
            uv_ac_delta_q: int(f, "uv_ac"),
            lossless: flag(f, "lossless"),
            transform_mode: int(f, "tx_mode"),
            allow_high_precision_mv: flag(f, "hp"),
            interp_filter: int(f, "interp"),
            reference_mode: int(f, "ref_mode"),
            comp_fixed_ref: int(f, "comp_fixed") as i8,
            comp_var_ref: ints(f, "comp_var", |x| x as i8),
            log2_tile_cols: int(f, "log2_cols"),
            log2_tile_rows: int(f, "log2_rows"),
            segment_enabled: flag(f, "seg"),
            segment_map_update: flag(f, "seg_update"),
            segment_map_temporal_update: flag(f, "seg_temporal"),
            segment_abs_delta: int(f, "seg_abs"),
            segment_feature_enable: ints(f, "seg_enable", |x| x as u32),
            segment_feature_data: feature_data,
            mode_ref_delta_enabled: flag(f, "mode_ref_delta"),
            use_prev_in_find_mv_refs: flag(f, "use_prev"),
            ref_deltas: ints(f, "ref_deltas", |x| x as i8),
            mode_deltas: ints(f, "mode_deltas", |x| x as i8),
            ..Default::default()
        }
    }

    /// How a replayed frame receives its output's earlier pixels.
    #[derive(Clone, Copy, PartialEq)]
    enum Prior {
        /// In the surface before the decode.
        Loaded,
        /// Visible pixels scrambled; the decoder's loader restores them.
        Unloaded,
    }

    /// Visits the visible rows of each plane of `surface`.
    fn visible_rows(surface: &mut Surface, mut visit: impl FnMut(&mut [u8])) {
        let visible = [
            (surface.width, surface.height, surface.stride),
            (surface.uv_width, surface.uv_height, surface.uv_stride),
            (surface.uv_width, surface.uv_height, surface.uv_stride),
        ];
        for (plane, (width, height, stride)) in surface.planes_mut().into_iter().zip(visible) {
            for row in plane.chunks_mut(stride as usize).take(height as usize) {
                visit(&mut row[..width as usize]);
            }
        }
    }

    /// Decodes one recorded frame and compares it with the recorded result.
    /// Returns false when the decode is a fault, which ends the sequence.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replay passes one recorded frame's decoder, inputs, expected result and sequence state"
    )]
    fn check_frame(
        id: &str,
        decoder: &mut Decoder,
        max_threads: i32,
        f: &Value,
        expected: &Value,
        outputs: &mut Vec<Surface>,
        last_mvs: &mut Vec<Vp9MvRef>,
        prior: Prior,
    ) -> bool {
        let mut inputs = Inputs {
            state: f["seed"].as_u64().unwrap(),
            bytes: 0,
            left: 0,
        };
        let (width, height) = (int(f, "width"), int(f, "height"));
        let units = (((width + 7) >> 3) * ((height + 7) >> 3)) as usize;
        let mut info = picture_info(f);

        let prob_min = int(f, "prob_min") as u64;
        fill_probs(&mut info.entropy, || {
            (prob_min + inputs.next() % (256 - prob_min)) as u8
        });

        if let Some(value) = f["partition_prob"].as_u64() {
            info.entropy.partition_prob = [[value as u8; 3]; 16];
            info.entropy.kf_partition_prob = [[value as u8; 3]; 16];
        }
        if let Some(value) = f["inter_mode_prob"].as_u64() {
            info.entropy.inter_mode_prob = [[value as u8; 3]; 7];
        }
        if flag(f, "coef_pivot_zero") {
            let mut index = 0;
            info.entropy.coef_probs.visit(&mut |p| {
                if index % 3 == 2 {
                    *p = 0;
                }
                index += 1;
            });
        }

        let mvs = &f["mvs_in"];
        let mvs_in = match mvs["kind"].as_str().unwrap() {
            "random" => {
                let range = int(mvs, "range") as i64;
                let refs_max = int(mvs, "refs_max") as u64;
                let mut list = vec![Vp9MvRef::default(); units + int(mvs, "extra") as usize];
                for entry in &mut list {
                    for mv in &mut entry.mvs {
                        let mut component =
                            || ((inputs.next() % (2 * range as u64 + 1)) as i64 - range) as i16;
                        *mv = Vp9Mv {
                            row: component(),
                            col: component(),
                        };
                    }
                    for frame in &mut entry.ref_frames {
                        *frame = (inputs.next() % (refs_max + 2)) as i32 - 1;
                    }
                }
                list
            }
            "constant" => {
                let mv = Vp9Mv {
                    row: int(mvs, "row") as i16,
                    col: int(mvs, "col") as i16,
                };
                let entry = Vp9MvRef {
                    mvs: [mv; 2],
                    ref_frames: ints(mvs, "refs", |x| x as i32),
                };
                vec![entry; units + int(mvs, "extra") as usize]
            }
            "prev" => last_mvs.clone(),
            _ => Vec::new(),
        };

        let mut bitstream = Vec::new();
        let (marker_clear, marker_set) = (flag(f, "marker_clear"), flag(f, "marker_set"));
        for tile in f["tiles"].as_array().unwrap() {
            if let Some(size) = tile[0].as_i64() {
                bitstream.extend((size as u32).to_be_bytes());
            }
            for i in 0..tile[1].as_u64().unwrap() {
                let b = inputs.byte();
                bitstream.push(match i {
                    0 if marker_clear => b & 0x7F,
                    0 if marker_set => b | 0x80,
                    _ => b,
                });
            }
        }

        let mut fresh = Vec::new();
        let mut sources = Vec::new();
        for reference in f["refs"].as_array().unwrap() {
            match reference["prev"].as_u64() {
                Some(k) => sources.push(Some(k as usize)),
                None => {
                    fresh.push(inputs.surface(int(reference, "w"), int(reference, "h")));
                    sources.push(None);
                }
            }
        }
        let mut fresh_iter = fresh.iter();
        let refs: Vec<&Surface> = sources
            .iter()
            .map(|s| match s {
                Some(k) => &outputs[*k],
                None => fresh_iter.next().unwrap(),
            })
            .collect();

        let mut output = inputs.surface(width, height);
        if let Some(fill) = f["surface_fill"].as_u64() {
            output.raw_mut().0.fill(fill as u8);
        }
        let refs: Vec<Reference<'_>> = refs
            .into_iter()
            .enumerate()
            .map(|(i, surface)| {
                if f["refs"][i]["current"].as_bool() == Some(true) {
                    Reference::Current
                } else {
                    Reference::Surface(surface)
                }
            })
            .collect();
        let out_len = (units as i64 + int(f, "mvs_out_extra") as i64).max(0) as usize;
        let marker = Vp9MvRef {
            mvs: [
                Vp9Mv {
                    row: 0x1111,
                    col: 0x2222,
                },
                Vp9Mv {
                    row: 0x3333,
                    col: 0x4444,
                },
            ],
            ref_frames: [7, 7],
        };
        let mut mvs_out = vec![marker; out_len];

        let frame = Frame {
            refs: [refs[0], refs[1], refs[2]],
            bitstream: &bitstream,
            mvs_in: &mvs_in,
            max_threads,
        };
        // NVDEC loads the visible pixels of each plane from the guest and
        // leaves the rest of the surface as the decode left it.
        let mut guest = Vec::new();
        visible_rows(&mut output, |row| guest.push(row.to_vec()));
        let mut load = |surface: &mut Surface| {
            let mut rows = guest.iter();
            visible_rows(surface, |row| row.copy_from_slice(rows.next().unwrap()));
            Ok::<(), ()>(())
        };
        if prior == Prior::Unloaded {
            visible_rows(&mut output, |row| {
                for pixel in row {
                    *pixel ^= 0x5a;
                }
            });
        }
        let result = decoder.run(
            &mut info,
            &mut output,
            &frame,
            &mut mvs_out,
            (prior == Prior::Unloaded).then_some(&mut load as &mut OutputLoader<'_, ()>),
        );
        let ret = expected["ret"].as_str().unwrap();
        let actual = match result {
            Ok(true) => "true",
            Ok(false) => "false",
            Err(_) => "fault",
        };
        assert_eq!(actual, ret.split(':').next().unwrap(), "{id}: {result:?}");
        if result.is_err() {
            return false;
        }

        let data = output.raw().0;
        let y_plane = (((height + 7) & !7) + 64) as usize * output.stride as usize;
        let uv_plane = (data.len() - y_plane) / 2;
        let planes = [
            &data[..y_plane],
            &data[y_plane..y_plane + uv_plane],
            &data[y_plane + uv_plane..],
        ];
        for (name, plane) in ["y", "u", "v"].iter().zip(planes) {
            assert_eq!(
                fnv(plane.iter().copied()),
                expected[name],
                "{id}: plane {name}"
            );
        }
        let mut mv_bytes = Vec::new();
        for entry in &mvs_out {
            for mv in entry.mvs {
                mv_bytes.extend(mv.row.to_le_bytes());
                mv_bytes.extend(mv.col.to_le_bytes());
            }
            for frame in entry.ref_frames {
                mv_bytes.extend(frame.to_le_bytes());
            }
        }
        assert_eq!(fnv(mv_bytes), expected["mvs"], "{id}: colocated vectors");
        let counts = count_digests(&mut info.backward_update_counts);
        for (index, (actual, expected)) in counts
            .iter()
            .zip(expected["counts"].as_array().unwrap())
            .enumerate()
        {
            assert_eq!(actual, expected, "{id}: count field {index}");
        }

        outputs.push(output);
        *last_mvs = mvs_out;
        true
    }

    #[test]
    fn output_aliases_match_the_recording() {
        for line in include_str!("../../../tests/fixtures/vp9-output-alias.jsonl").lines() {
            let record: Value = serde_json::from_str(line).unwrap();
            if record["kind"] == "probe" {
                continue;
            }
            let mut decoder = Decoder::new();
            assert!(check_frame(
                record["id"].as_str().unwrap(),
                &mut decoder,
                1,
                &record["frames"][0],
                &record["results"][0],
                &mut Vec::new(),
                &mut Vec::new(),
                Prior::Loaded,
            ));
        }
    }

    #[test]
    fn frames_match_the_recording() {
        replay_frames(Prior::Loaded);
    }

    /// A decode into an output whose earlier pixels are not loaded matches
    /// the recording, whether the frame overwrites every pixel or the loader
    /// must supply the pixels a corrupt or faulting frame leaves.
    #[test]
    fn unloaded_outputs_decode_as_the_recording() {
        replay_frames(Prior::Unloaded);
    }

    fn replay_frames(prior: Prior) {
        let mut frames = 0;
        for line in FIXTURE.lines() {
            let record: Value = serde_json::from_str(line).unwrap();
            if record["kind"] == "probe" {
                assert_eq!(record["tile_worker_data_size"], TILE_WORKER_DATA_SIZE);
                continue;
            }
            let id = record["id"].as_str().unwrap();
            let mut decoder = Decoder::new();
            let (mut outputs, mut last_mvs) = (Vec::new(), Vec::new());
            let results = record["results"].as_array().unwrap();
            for (f, expected) in record["frames"].as_array().unwrap().iter().zip(results) {
                frames += 1;
                if !check_frame(
                    id,
                    &mut decoder,
                    int(&record, "max_threads"),
                    f,
                    expected,
                    &mut outputs,
                    &mut last_mvs,
                    prior,
                ) {
                    break;
                }
            }
        }
        assert!(frames > 100, "{frames} frames");
    }
}
