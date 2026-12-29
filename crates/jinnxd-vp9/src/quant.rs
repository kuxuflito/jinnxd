//! Quantizer lookup.

use crate::constants::MAX_Q;
use crate::luts::{AC_QLOOKUP, DC_QLOOKUP};

fn lookup(table: &[i16; 256], qindex: i32, delta: i32) -> i16 {
    table[qindex.wrapping_add(delta).clamp(0, MAX_Q) as usize]
}

/// DC dequantization factor for `qindex + delta`, clamped to the table.
pub(crate) fn dc_quant(qindex: i32, delta: i32) -> i16 {
    lookup(&DC_QLOOKUP, qindex, delta)
}

/// AC dequantization factor for `qindex + delta`, clamped to the table.
pub(crate) fn ac_quant(qindex: i32, delta: i32) -> i16 {
    lookup(&AC_QLOOKUP, qindex, delta)
}
