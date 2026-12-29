//! The guest's NVDEC VP9 structures and their conversions to and from the
//! decoder's types. NVDEC reads the picture setup and the probability table
//! from device memory and writes the backward update counts back after a
//! decode.

use crate::video::{Vp9BackwardUpdates, Vp9EntropyProbs, Vp9PictureInfo};

/// Bits of [`GuestPictureInfo::flags`].
pub mod frame_flags {
    pub(crate) const IS_KEY_FRAME: u32 = 1 << 0;
    pub(crate) const LAST_FRAME_IS_KEY_FRAME: u32 = 1 << 1;
    pub(crate) const FRAME_SIZE_CHANGED: u32 = 1 << 2;
    pub(crate) const ERROR_RESILIENT_MODE: u32 = 1 << 3;
    pub(crate) const LAST_SHOW_FRAME: u32 = 1 << 4;
    pub(crate) const INTRA_ONLY: u32 = 1 << 5;
}

/// Size of one frame in the picture setup. The decoder uses only the width and
/// height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameSize {
    pub width: u16,
    pub height: u16,
    luma_pitch: u16,
    chroma_pitch: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GuestSegmentation {
    pub enabled: u8,
    update_map: u8,
    temporal_update: u8,
    abs_delta: u8,
    feature_mask: [u32; 8],
    feature_data: [[i16; 4]; 8],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GuestLoopFilter {
    mode_ref_delta_enabled: u8,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
}

/// The VP9 picture setup at `SetDrvPicSetupOffset`, without the words of
/// unknown purpose and padding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestPictureInfo {
    pub bitstream_size: u32,
    is_encrypted: u32,
    /// Not supported on the T210.
    block_layout: u32,
    work_buffer_size_shr8: u32,
    pub last_frame_size: FrameSize,
    pub golden_frame_size: FrameSize,
    pub alt_frame_size: FrameSize,
    pub current_frame_size: FrameSize,
    pub flags: u32,
    ref_frame_sign_bias: [i8; 4],
    first_level: u8,
    sharpness_level: u8,
    base_q_index: u8,
    y_dc_delta_q: u8,
    uv_ac_delta_q: u8,
    uv_dc_delta_q: u8,
    lossless: u8,
    tx_mode: u8,
    allow_high_precision_mv: u8,
    interp_filter: u8,
    reference_mode: u8,
    comp_fixed_ref: i8,
    comp_var_ref: [i8; 2],
    log2_tile_cols: u8,
    log2_tile_rows: u8,
    seg: GuestSegmentation,
    lf: GuestLoopFilter,
    /// Not supported on the T210.
    work_buffer_size_shr8_new: u32,
    /// Not supported on the T210.
    surface_params: u32,
}

/// Sequential little-endian reads over a guest structure.
struct Fields<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Fields<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0; N];
        out.copy_from_slice(&self.bytes[self.at..self.at + N]);
        self.at += N;
        out
    }

    fn skip(&mut self, count: usize) {
        self.at += count;
    }

    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }

    fn i8(&mut self) -> i8 {
        self.u8() as i8
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }

    fn i8s<const N: usize>(&mut self) -> [i8; N] {
        self.take::<N>().map(|b| b as i8)
    }

    fn frame_size(&mut self) -> FrameSize {
        FrameSize {
            width: self.u16(),
            height: self.u16(),
            luma_pitch: self.u16(),
            chroma_pitch: self.u16(),
        }
    }
}

impl GuestPictureInfo {
    /// Size of the picture setup in bytes.
    pub const SIZE: usize = 0x100;

    pub fn from_bytes(bytes: &[u8; Self::SIZE]) -> Self {
        let mut f = Fields { bytes, at: 0x30 };
        let bitstream_size = f.u32();
        let is_encrypted = f.u32();
        f.skip(8);
        let mut info = Self {
            bitstream_size,
            is_encrypted,
            block_layout: f.u32(),
            work_buffer_size_shr8: f.u32(),
            last_frame_size: f.frame_size(),
            golden_frame_size: f.frame_size(),
            alt_frame_size: f.frame_size(),
            current_frame_size: f.frame_size(),
            flags: f.u32(),
            ref_frame_sign_bias: f.i8s(),
            first_level: f.u8(),
            sharpness_level: f.u8(),
            base_q_index: f.u8(),
            y_dc_delta_q: f.u8(),
            uv_ac_delta_q: f.u8(),
            uv_dc_delta_q: f.u8(),
            lossless: f.u8(),
            tx_mode: f.u8(),
            allow_high_precision_mv: f.u8(),
            interp_filter: f.u8(),
            reference_mode: f.u8(),
            comp_fixed_ref: f.i8(),
            comp_var_ref: f.i8s(),
            log2_tile_cols: f.u8(),
            log2_tile_rows: f.u8(),
            ..Self::default()
        };
        info.seg.enabled = f.u8();
        info.seg.update_map = f.u8();
        info.seg.temporal_update = f.u8();
        info.seg.abs_delta = f.u8();
        for mask in &mut info.seg.feature_mask {
            *mask = f.u32();
        }
        for data in info.seg.feature_data.iter_mut().flatten() {
            *data = f.u16() as i16;
        }
        info.lf.mode_ref_delta_enabled = f.u8();
        info.lf.ref_deltas = f.i8s();
        info.lf.mode_deltas = f.i8s();
        f.skip(1);
        info.work_buffer_size_shr8_new = f.u32();
        info.surface_params = f.u32();
        debug_assert_eq!(f.at, 0xF4);
        info
    }

    fn flag(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    /// The decoder's header with default probabilities and zero counts. The
    /// delta quantizers are widened from unsigned bytes, so a guest delta of -1
    /// arrives as 255 and the quantizer lookup clamps toward the largest step.
    /// This follows the recorded conversions and stays until a console decode
    /// of a stream with negative delta quantizers shows whether NVDEC
    /// sign-extends them.
    pub fn convert(&self) -> Vp9PictureInfo {
        use frame_flags::*;
        Vp9PictureInfo {
            is_key_frame: self.flag(IS_KEY_FRAME),
            intra_only: self.flag(INTRA_ONLY),
            use_prev_in_find_mv_refs: !self.flag(IS_KEY_FRAME)
                && !self.flag(ERROR_RESILIENT_MODE)
                && !self.flag(FRAME_SIZE_CHANGED)
                && !self.flag(INTRA_ONLY)
                && self.flag(LAST_SHOW_FRAME)
                && !self.flag(LAST_FRAME_IS_KEY_FRAME),
            ref_frame_sign_bias: self.ref_frame_sign_bias,
            loop_filter_level: self.first_level.into(),
            loop_filter_sharpness_level: self.sharpness_level.into(),
            base_q_index: self.base_q_index.into(),
            y_dc_delta_q: self.y_dc_delta_q.into(),
            uv_dc_delta_q: self.uv_dc_delta_q.into(),
            uv_ac_delta_q: self.uv_ac_delta_q.into(),
            lossless: self.lossless != 0,
            transform_mode: self.tx_mode.into(),
            allow_high_precision_mv: self.allow_high_precision_mv != 0,
            interp_filter: self.interp_filter.into(),
            reference_mode: self.reference_mode.into(),
            comp_fixed_ref: self.comp_fixed_ref,
            comp_var_ref: self.comp_var_ref,
            log2_tile_cols: self.log2_tile_cols.into(),
            log2_tile_rows: self.log2_tile_rows.into(),
            segment_enabled: self.seg.enabled != 0,
            segment_map_update: self.seg.update_map != 0,
            segment_map_temporal_update: self.seg.temporal_update != 0,
            segment_abs_delta: self.seg.abs_delta.into(),
            segment_feature_enable: self.seg.feature_mask,
            segment_feature_data: self.seg.feature_data,
            mode_ref_delta_enabled: self.lf.mode_ref_delta_enabled != 0,
            ref_deltas: self.lf.ref_deltas,
            mode_deltas: self.lf.mode_deltas,
            ..Vp9PictureInfo::default()
        }
    }
}

/// Size of the guest probability table at `Vp9SetProbTabBufOffset`.
const ENTROPY_PROBS_SIZE: usize = 0xEA0;

/// Reads the guest probability table. The guest table stores the ninth
/// probability of the mode trees in separate arrays and pads several rows to
/// four entries; the padding is ignored.
pub fn entropy_probs_from_guest(bytes: &[u8; ENTROPY_PROBS_SIZE]) -> Vp9EntropyProbs {
    let mut f = Fields { bytes, at: 0 };
    let mut fc = Vp9EntropyProbs::default();

    for row in fc.kf_y_mode_prob.iter_mut().flatten() {
        row[..8].copy_from_slice(&f.take::<8>());
    }
    for row in fc.kf_y_mode_prob.iter_mut().flatten() {
        row[8] = f.u8();
    }
    f.skip(3);
    fc.seg_tree_prob = f.take();
    fc.seg_pred_prob = f.take();
    f.skip(15);
    for row in &mut fc.kf_uv_mode_prob {
        row[..8].copy_from_slice(&f.take::<8>());
    }
    for row in &mut fc.kf_uv_mode_prob {
        row[8] = f.u8();
    }
    f.skip(6);
    for row in &mut fc.inter_mode_prob {
        row.copy_from_slice(&f.take::<4>()[..3]);
    }
    fc.intra_inter_prob = f.take();
    for row in &mut fc.uv_mode_prob {
        row[..8].copy_from_slice(&f.take::<8>());
    }
    for row in &mut fc.tx8x8_prob {
        *row = f.take();
    }
    for row in &mut fc.tx16x16_prob {
        *row = f.take();
    }
    for row in &mut fc.tx32x32_prob {
        *row = f.take();
    }
    for row in &mut fc.y_mode_prob {
        row[8] = f.u8();
    }
    for row in &mut fc.y_mode_prob {
        row[..8].copy_from_slice(&f.take::<8>());
    }
    for row in &mut fc.kf_partition_prob {
        row.copy_from_slice(&f.take::<4>()[..3]);
    }
    for row in &mut fc.partition_prob {
        row.copy_from_slice(&f.take::<4>()[..3]);
    }
    for row in &mut fc.uv_mode_prob {
        row[8] = f.u8();
    }
    for row in &mut fc.switchable_interp_prob {
        *row = f.take();
    }
    fc.comp_inter_prob = f.take();
    fc.skip_prob.copy_from_slice(&f.take::<4>()[..3]);
    fc.joints = f.take();
    fc.sign = f.take();
    for row in &mut fc.class0 {
        *row = f.take();
    }
    for row in &mut fc.fp {
        *row = f.take();
    }
    fc.class0_hp = f.take();
    fc.hp = f.take();
    for row in &mut fc.classes {
        *row = f.take();
    }
    for row in fc.class0_fp.iter_mut().flatten() {
        *row = f.take();
    }
    for row in &mut fc.bits {
        *row = f.take();
    }
    for row in &mut fc.single_ref_prob {
        *row = f.take();
    }
    fc.comp_ref_prob = f.take();
    f.skip(17);
    for row in fc
        .coef_probs
        .iter_mut()
        .flatten()
        .flatten()
        .flatten()
        .flatten()
    {
        row.copy_from_slice(&f.take::<4>()[..3]);
    }
    debug_assert_eq!(f.at, ENTROPY_PROBS_SIZE);
    fc
}

/// Size of the guest count table, written at `Vp9SetCtxCounterBufOffset`.
const BACKWARD_UPDATES_SIZE: usize = 13264;

/// The guest layout of the decoder's counts. The inter mode counts become
/// three binary counts per context, summed with wrapping.
pub fn backward_updates_to_guest(counts: &Vp9BackwardUpdates) -> Vec<u8> {
    let mut out = Vec::with_capacity(BACKWARD_UPDATES_SIZE);
    let mut put = |values: &mut dyn Iterator<Item = u32>| {
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    };
    for m in &counts.inter_mode {
        put(&mut [
            m[2],
            m[0].wrapping_add(m[1]).wrapping_add(m[3]),
            m[0],
            m[1].wrapping_add(m[3]),
            m[1],
            m[3],
        ]
        .into_iter());
    }
    put(&mut counts.y_mode.iter().flatten().copied());
    put(&mut counts.uv_mode.iter().flatten().copied());
    put(&mut counts.partition.iter().flatten().copied());
    put(&mut counts.switchable_interp.iter().flatten().copied());
    put(&mut counts.intra_inter.iter().flatten().copied());
    put(&mut counts.comp_inter.iter().flatten().copied());
    put(&mut counts.single_ref.iter().flatten().flatten().copied());
    put(&mut counts.comp_ref.iter().flatten().copied());
    put(&mut counts.tx32x32.iter().flatten().copied());
    put(&mut counts.tx16x16.iter().flatten().copied());
    put(&mut counts.tx8x8.iter().flatten().copied());
    put(&mut counts.skip.iter().flatten().copied());
    put(&mut counts.joints.iter().copied());
    put(&mut counts.sign.iter().flatten().copied());
    put(&mut counts.classes.iter().flatten().copied());
    put(&mut counts.class0.iter().flatten().copied());
    put(&mut counts.bits.iter().flatten().flatten().copied());
    put(&mut counts.class0_fp.iter().flatten().flatten().copied());
    put(&mut counts.fp.iter().flatten().copied());
    put(&mut counts.class0_hp.iter().flatten().copied());
    put(&mut counts.hp.iter().flatten().copied());
    put(&mut counts
        .coef
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .flatten()
        .flatten()
        .copied());
    put(&mut counts
        .eob_branch
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .flatten()
        .copied());
    debug_assert_eq!(out.len(), BACKWARD_UPDATES_SIZE);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Records of `tests/fixtures/nvdec-data.jsonl`, recorded from a reference
    /// implementation.
    fn records(kind: &str) -> impl Iterator<Item = Value> + '_ {
        include_str!("../../../tests/fixtures/nvdec-data.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(move |record| record["kind"] == kind)
    }

    /// The recording's SplitMix64 fill: little-endian words, a short tail untouched.
    fn fill(bytes: &mut [u8], seed: u64) {
        let mut state = seed;
        for word in bytes.chunks_exact_mut(8) {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            word.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
    }

    fn fnv(bytes: &[u8]) -> String {
        let hash = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        format!("{hash:016x}")
    }

    /// Compares `(name, size, hash)` answers with consecutive slices of `bytes`.
    fn assert_fields(id: &str, expected: &Value, bytes: &[u8]) {
        let mut at = 0;
        for field in expected.as_array().unwrap() {
            let size = field[1].as_u64().unwrap() as usize;
            assert_eq!(fnv(&bytes[at..at + size]), field[2], "{id} {}", field[0]);
            at += size;
        }
        assert_eq!(at, bytes.len(), "{id}");
    }

    #[test]
    fn guest_sizes_match_the_recording() {
        let sizes = records("sizes").next().unwrap();
        assert_eq!(sizes["picture"], GuestPictureInfo::SIZE);
        assert_eq!(sizes["entropy"], ENTROPY_PROBS_SIZE);
        assert_eq!(sizes["counts"], BACKWARD_UPDATES_SIZE);
    }

    #[test]
    fn picture_info_matches_the_recording() {
        let mut use_prev = 0;
        for record in records("picture") {
            let mut bytes = [0; GuestPictureInfo::SIZE];
            fill(&mut bytes, record["seed"].as_u64().unwrap());
            bytes[0x68..0x6C]
                .copy_from_slice(&(record["flags"].as_u64().unwrap() as u32).to_le_bytes());
            let guest = GuestPictureInfo::from_bytes(&bytes);
            let i = guest.convert();
            let mut fields: Vec<i64> = vec![
                i.is_key_frame.into(),
                i.intra_only.into(),
                i.use_prev_in_find_mv_refs.into(),
            ];
            fields.extend(i.ref_frame_sign_bias.map(i64::from));
            fields.extend(
                [
                    i.loop_filter_level,
                    i.loop_filter_sharpness_level,
                    i.base_q_index,
                    i.y_dc_delta_q,
                    i.uv_dc_delta_q,
                    i.uv_ac_delta_q,
                    i.lossless.into(),
                    i.transform_mode,
                    i.allow_high_precision_mv.into(),
                    i.interp_filter,
                    i.reference_mode,
                    i.comp_fixed_ref.into(),
                    i.comp_var_ref[0].into(),
                    i.comp_var_ref[1].into(),
                    i.log2_tile_cols,
                    i.log2_tile_rows,
                    i.segment_enabled.into(),
                    i.segment_map_update.into(),
                    i.segment_map_temporal_update.into(),
                    i.segment_abs_delta,
                ]
                .map(i64::from),
            );
            fields.extend(i.segment_feature_enable.map(i64::from));
            fields.extend(
                i.segment_feature_data
                    .as_flattened()
                    .iter()
                    .map(|&v| i64::from(v)),
            );
            fields.push(i.mode_ref_delta_enabled.into());
            fields.extend(i.ref_deltas.map(i64::from));
            fields.extend(i.mode_deltas.map(i64::from));
            fields.push(guest.bitstream_size.into());
            for size in [
                guest.last_frame_size,
                guest.golden_frame_size,
                guest.alt_frame_size,
                guest.current_frame_size,
            ] {
                fields.extend([size.width, size.height].map(i64::from));
            }
            // The bit depth field of the surface parameters.
            fields.push(((guest.surface_params >> 1) & 0xf).into());
            let expected: Vec<i64> = record["fields"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(fields, expected, "{}", record["id"]);
            use_prev += usize::from(i.use_prev_in_find_mv_refs);
        }
        assert_eq!(use_prev, 1);
    }

    #[test]
    fn entropy_probs_match_the_recording() {
        for record in records("entropy") {
            let mut bytes = [0; ENTROPY_PROBS_SIZE];
            fill(&mut bytes, record["seed"].as_u64().unwrap());
            let fc = entropy_probs_from_guest(&bytes);
            // Vp9EntropyProbs holds only bytes, in the recorded field order.
            // SAFETY: `repr(C)` with `u8` arrays only, so no padding.
            let view = unsafe {
                std::slice::from_raw_parts(
                    (&raw const fc).cast::<u8>(),
                    size_of::<Vp9EntropyProbs>(),
                )
            };
            assert_fields(record["id"].as_str().unwrap(), &record["fields"], view);
        }
    }

    #[test]
    fn backward_updates_match_the_recording() {
        for record in records("counts") {
            let mut counts = Vp9BackwardUpdates::default();
            // SAFETY: `repr(C)` with `u32` arrays only, in the recorded field order;
            // every bit pattern is a valid count.
            let view = unsafe {
                std::slice::from_raw_parts_mut(
                    (&raw mut counts).cast::<u8>(),
                    size_of::<Vp9BackwardUpdates>(),
                )
            };
            fill(view, record["seed"].as_u64().unwrap());
            let guest = backward_updates_to_guest(&counts);
            assert_fields(record["id"].as_str().unwrap(), &record["fields"], &guest);
        }
    }
}
