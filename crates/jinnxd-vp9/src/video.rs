//! The decoder's request and result types. NVDEC converts the guest's layouts
//! to and from these.

/// Token probabilities of one transform size by plane type, reference type,
/// band and context.
type CoefProbs = [[[[[u8; 3]; 6]; 6]; 2]; 2];

/// Token counts of one transform size by plane type, reference type, band,
/// context and token (zero, one, two or more, end of block).
type CoefCounts = [[[[[u32; 4]; 6]; 6]; 2]; 2];

/// Probabilities for one frame, supplied by the guest. Each value is the
/// probability of a 0 bit in 1/256 units.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vp9EntropyProbs {
    pub(crate) kf_y_mode_prob: [[[u8; 9]; 10]; 10],
    pub(crate) seg_tree_prob: [u8; 7],
    pub(crate) seg_pred_prob: [u8; 3],
    pub(crate) kf_uv_mode_prob: [[u8; 9]; 10],
    pub(crate) y_mode_prob: [[u8; 9]; 4],
    pub(crate) uv_mode_prob: [[u8; 9]; 10],
    pub(crate) kf_partition_prob: [[u8; 3]; 16],
    pub(crate) partition_prob: [[u8; 3]; 16],
    /// By transform size.
    pub(crate) coef_probs: [CoefProbs; 4],
    pub(crate) switchable_interp_prob: [[u8; 2]; 4],
    pub(crate) inter_mode_prob: [[u8; 3]; 7],
    pub(crate) intra_inter_prob: [u8; 4],
    pub(crate) comp_inter_prob: [u8; 5],
    pub(crate) single_ref_prob: [[u8; 2]; 5],
    pub(crate) comp_ref_prob: [u8; 5],
    pub(crate) tx32x32_prob: [[u8; 3]; 2],
    pub(crate) tx16x16_prob: [[u8; 2]; 2],
    pub(crate) tx8x8_prob: [[u8; 1]; 2],
    pub(crate) skip_prob: [u8; 3],
    pub(crate) joints: [u8; 3],
    pub sign: [u8; 2],
    pub classes: [[u8; 10]; 2],
    pub(crate) class0: [[u8; 1]; 2],
    pub bits: [[u8; 10]; 2],
    pub(crate) class0_fp: [[[u8; 3]; 2]; 2],
    pub fp: [[u8; 3]; 2],
    pub(crate) class0_hp: [u8; 2],
    pub(crate) hp: [u8; 2],
}

/// Symbol counts the decoder returns for the guest's backward adaptation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vp9BackwardUpdates {
    pub(crate) y_mode: [[u32; 10]; 4],
    pub(crate) uv_mode: [[u32; 10]; 10],
    pub partition: [[u32; 4]; 16],
    /// By transform size.
    pub(crate) coef: [CoefCounts; 4],
    pub(crate) eob_branch: [[[[[u32; 6]; 6]; 2]; 2]; 4],
    pub(crate) switchable_interp: [[u32; 3]; 4],
    pub(crate) inter_mode: [[u32; 4]; 7],
    pub(crate) intra_inter: [[u32; 2]; 4],
    pub(crate) comp_inter: [[u32; 2]; 5],
    pub(crate) single_ref: [[[u32; 2]; 2]; 5],
    pub(crate) comp_ref: [[u32; 2]; 5],
    pub(crate) tx32x32: [[u32; 4]; 2],
    pub(crate) tx16x16: [[u32; 3]; 2],
    pub(crate) tx8x8: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub(crate) joints: [u32; 4],
    pub sign: [[u32; 2]; 2],
    pub classes: [[u32; 11]; 2],
    pub(crate) class0: [[u32; 2]; 2],
    pub bits: [[[u32; 2]; 10]; 2],
    pub(crate) class0_fp: [[[u32; 4]; 2]; 2],
    pub fp: [[u32; 4]; 2],
    pub(crate) class0_hp: [[u32; 2]; 2],
    pub(crate) hp: [[u32; 2]; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vp9Mv {
    pub row: i16,
    pub col: i16,
}

/// Colocated motion vectors of one mode-info unit, in NVDEC's layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vp9MvRef {
    pub mvs: [Vp9Mv; 2],
    pub ref_frames: [i32; 2],
}

/// The guest-parsed frame header. The decoder receives the three reference
/// surfaces alongside the output surface.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vp9PictureInfo {
    pub(crate) is_key_frame: bool,
    pub(crate) intra_only: bool,
    pub(crate) ref_frame_sign_bias: [i8; 4],
    pub(crate) loop_filter_level: i32,
    pub(crate) loop_filter_sharpness_level: i32,
    pub(crate) base_q_index: i32,
    pub(crate) y_dc_delta_q: i32,
    pub(crate) uv_dc_delta_q: i32,
    pub(crate) uv_ac_delta_q: i32,
    pub(crate) lossless: bool,
    pub(crate) transform_mode: i32,
    pub(crate) allow_high_precision_mv: bool,
    pub(crate) interp_filter: i32,
    pub(crate) reference_mode: i32,
    pub(crate) comp_fixed_ref: i8,
    pub(crate) comp_var_ref: [i8; 2],
    pub(crate) log2_tile_cols: i32,
    pub(crate) log2_tile_rows: i32,
    pub(crate) segment_enabled: bool,
    pub(crate) segment_map_update: bool,
    pub(crate) segment_map_temporal_update: bool,
    pub(crate) segment_abs_delta: i32,
    pub(crate) segment_feature_enable: [u32; 8],
    pub(crate) segment_feature_data: [[i16; 4]; 8],
    pub(crate) mode_ref_delta_enabled: bool,
    pub use_prev_in_find_mv_refs: bool,
    pub(crate) ref_deltas: [i8; 4],
    pub(crate) mode_deltas: [i8; 2],
    pub entropy: Vp9EntropyProbs,
    pub backward_update_counts: Vp9BackwardUpdates,
}
