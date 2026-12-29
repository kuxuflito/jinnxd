// @generated from tests/fixtures/vp9-base.jsonl; regenerate instead of editing.

use super::data::*;
use super::tests::Flatten;

/// Every generated table, flattened in the recording's element order, for the comparison
/// with the recording.
pub(super) fn flattened(name: &str) -> Option<Vec<i64>> {
    let mut values = Vec::new();
    match name {
        "SIZE_GROUP_LOOKUP" => SIZE_GROUP_LOOKUP.flatten(&mut values),
        "SUBSIZE_LOOKUP" => SUBSIZE_LOOKUP.flatten(&mut values),
        "MAX_TX_SIZE_LOOKUP" => MAX_TX_SIZE_LOOKUP.flatten(&mut values),
        "TX_MODE_TO_BIGGEST_TX_SIZE" => TX_MODE_TO_BIGGEST_TX_SIZE.flatten(&mut values),
        "SS_SIZE_LOOKUP" => SS_SIZE_LOOKUP.flatten(&mut values),
        "UV_TXSIZE_LOOKUP" => UV_TXSIZE_LOOKUP.flatten(&mut values),
        "PARTITION_CONTEXT_LOOKUP" => PARTITION_CONTEXT_LOOKUP.flatten(&mut values),
        "FILTER_KERNELS" => FILTER_KERNELS.flatten(&mut values),
        "COL_SCAN_16X16" => COL_SCAN_16X16.flatten(&mut values),
        "COL_SCAN_16X16_NEIGHBORS" => COL_SCAN_16X16_NEIGHBORS.flatten(&mut values),
        "COL_SCAN_4X4" => COL_SCAN_4X4.flatten(&mut values),
        "COL_SCAN_4X4_NEIGHBORS" => COL_SCAN_4X4_NEIGHBORS.flatten(&mut values),
        "COL_SCAN_8X8" => COL_SCAN_8X8.flatten(&mut values),
        "COL_SCAN_8X8_NEIGHBORS" => COL_SCAN_8X8_NEIGHBORS.flatten(&mut values),
        "DEFAULT_SCAN_16X16" => DEFAULT_SCAN_16X16.flatten(&mut values),
        "DEFAULT_SCAN_16X16_NEIGHBORS" => DEFAULT_SCAN_16X16_NEIGHBORS.flatten(&mut values),
        "DEFAULT_SCAN_32X32" => DEFAULT_SCAN_32X32.flatten(&mut values),
        "DEFAULT_SCAN_32X32_NEIGHBORS" => DEFAULT_SCAN_32X32_NEIGHBORS.flatten(&mut values),
        "DEFAULT_SCAN_4X4" => DEFAULT_SCAN_4X4.flatten(&mut values),
        "DEFAULT_SCAN_4X4_NEIGHBORS" => DEFAULT_SCAN_4X4_NEIGHBORS.flatten(&mut values),
        "DEFAULT_SCAN_8X8" => DEFAULT_SCAN_8X8.flatten(&mut values),
        "DEFAULT_SCAN_8X8_NEIGHBORS" => DEFAULT_SCAN_8X8_NEIGHBORS.flatten(&mut values),
        "ROW_SCAN_16X16" => ROW_SCAN_16X16.flatten(&mut values),
        "ROW_SCAN_16X16_NEIGHBORS" => ROW_SCAN_16X16_NEIGHBORS.flatten(&mut values),
        "ROW_SCAN_4X4" => ROW_SCAN_4X4.flatten(&mut values),
        "ROW_SCAN_4X4_NEIGHBORS" => ROW_SCAN_4X4_NEIGHBORS.flatten(&mut values),
        "ROW_SCAN_8X8" => ROW_SCAN_8X8.flatten(&mut values),
        "ROW_SCAN_8X8_NEIGHBORS" => ROW_SCAN_8X8_NEIGHBORS.flatten(&mut values),
        "MV_JOINT_TREE" => MV_JOINT_TREE.flatten(&mut values),
        "MV_CLASS_TREE" => MV_CLASS_TREE.flatten(&mut values),
        "MV_FP_TREE" => MV_FP_TREE.flatten(&mut values),
        "CAT1_PROB" => CAT1_PROB.flatten(&mut values),
        "CAT2_PROB" => CAT2_PROB.flatten(&mut values),
        "CAT3_PROB" => CAT3_PROB.flatten(&mut values),
        "CAT4_PROB" => CAT4_PROB.flatten(&mut values),
        "CAT5_PROB" => CAT5_PROB.flatten(&mut values),
        "CAT6_PROB" => CAT6_PROB.flatten(&mut values),
        "COEFBAND_TRANS_8X8_PLUS" => COEFBAND_TRANS_8X8_PLUS.flatten(&mut values),
        "COEFBAND_TRANS_4X4" => COEFBAND_TRANS_4X4.flatten(&mut values),
        "PARETO8_FULL" => PARETO8_FULL.flatten(&mut values),
        "INTRA_MODE_TREE" => INTRA_MODE_TREE.flatten(&mut values),
        "INTER_MODE_TREE" => INTER_MODE_TREE.flatten(&mut values),
        "PARTITION_TREE" => PARTITION_TREE.flatten(&mut values),
        "SWITCHABLE_INTERP_TREE" => SWITCHABLE_INTERP_TREE.flatten(&mut values),
        "SEGMENT_TREE" => SEGMENT_TREE.flatten(&mut values),
        "MODE2_COUNTER" => MODE2_COUNTER.flatten(&mut values),
        "COUNTER_TO_CONTEXT" => COUNTER_TO_CONTEXT.flatten(&mut values),
        "MV_REF_BLOCKS" => MV_REF_BLOCKS.flatten(&mut values),
        "NORM" => NORM.flatten(&mut values),
        "LOG_IN_BASE_2" => LOG_IN_BASE_2.flatten(&mut values),
        "DC_QLOOKUP" => DC_QLOOKUP.flatten(&mut values),
        "AC_QLOOKUP" => AC_QLOOKUP.flatten(&mut values),
        _ => return None,
    }
    Some(values)
}
