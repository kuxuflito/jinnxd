//! Segment features.

use crate::constants::{MAX_Q, MAX_SEGMENTS, SEGMENT_ABSDATA};
use crate::types::SegLvlFeature;

/// Segmentation state of a frame, set from the guest's picture information.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub(crate) update_map: bool,
    /// `SEGMENT_ABSDATA` when feature data replaces the frame value instead of
    /// adjusting it.
    pub(crate) abs_delta: u8,
    pub(crate) temporal_update: bool,
    pub(crate) feature_data: [[i16; 4]; MAX_SEGMENTS],
    /// Enabled features per segment, one bit per `SegLvlFeature`.
    pub(crate) feature_mask: [u32; MAX_SEGMENTS],
}

impl Segmentation {
    pub(crate) fn is_feature_active(&self, segment_id: usize, feature: SegLvlFeature) -> bool {
        self.enabled && self.feature_mask[segment_id] & (1 << feature as u32) != 0
    }

    pub(crate) fn feature_data(&self, segment_id: usize, feature: SegLvlFeature) -> i16 {
        self.feature_data[segment_id][feature as usize]
    }

    /// Quantizer index of `segment_id`, clamped when the segment overrides it.
    pub(crate) fn qindex(&self, segment_id: usize, base_qindex: i32) -> i32 {
        if !self.is_feature_active(segment_id, SegLvlFeature::AltQ) {
            return base_qindex;
        }
        let data = self.feature_data(segment_id, SegLvlFeature::AltQ) as i32;
        let qindex = if self.abs_delta == SEGMENT_ABSDATA {
            data
        } else {
            base_qindex.wrapping_add(data)
        };
        qindex.clamp(0, MAX_Q)
    }
}
