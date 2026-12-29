//! Half-to-even rounding that stays inline on the x86-64 baseline, where the
//! standard method calls the C library for every sample.

/// `value` rounded to an integer, halves to even. The result equals
/// `f32::round_ties_even`, the sign of a zero included.
#[inline(always)]
pub(crate) fn round_half_even(value: f32) -> f32 {
    /// From here on every `f32` is an integer, and adding it to a smaller
    /// value rounds that value's fraction away in the default rounding mode.
    const INTEGERS: f32 = 8_388_608.0;
    let magnitude = value.abs();
    if magnitude < INTEGERS {
        ((magnitude + INTEGERS) - INTEGERS).copysign(value)
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample that differs in one bit is audible only as noise, so no other
    /// check finds a wrong tie, sign or range limit here.
    #[test]
    fn equals_the_standard_method_across_the_range() {
        let ties = (-9..9).map(|half| half as f32 * 0.5);
        let limits = [8_388_607.5, 8_388_608.0, 8_388_609.0, 1e30, f32::INFINITY];
        let spread = (0..=u32::MAX).step_by(65_521).map(f32::from_bits);
        for value in ties
            .chain(limits)
            .chain(spread)
            .chain([-0.0, 0.499_999_97, f32::MIN_POSITIVE])
            .filter(|value| !value.is_nan())
        {
            for value in [value, -value] {
                assert_eq!(
                    round_half_even(value).to_bits(),
                    value.round_ties_even().to_bits(),
                    "{value}"
                );
            }
        }
        assert!(round_half_even(f32::NAN).is_nan());
    }
}
