//! Rounded IEEE fusion with fresh arithmetic status.
use rustc_apfloat::{
    Float, Round,
    ieee::{Double, Single},
};

pub(super) fn numeric_with_status(
    double: bool,
    fpcr: u32,
    addend: u64,
    n: u64,
    m: u64,
) -> (u64, u32) {
    let round = match (fpcr >> 22) & 3 {
        0 => Round::NearestTiesToEven,
        1 => Round::TowardPositive,
        2 => Round::TowardNegative,
        _ => Round::TowardZero,
    };
    if double {
        let result = Double::from_bits(u128::from(n)).mul_add_r(
            Double::from_bits(u128::from(m)),
            Double::from_bits(u128::from(addend)),
            round,
        );
        (
            result.value.to_bits() as u64,
            u32::from(result.status.bits()),
        )
    } else {
        let result = Single::from_bits(u128::from(n)).mul_add_r(
            Single::from_bits(u128::from(m)),
            Single::from_bits(u128::from(addend)),
            round,
        );
        (
            result.value.to_bits() as u64,
            u32::from(result.status.bits()),
        )
    }
}
