//! Bounded integer sequence encoding of ASTC endpoint and weight values.

/// Value encoding for a maximum value: plain bits, or bits combined with a
/// trit (base 3) or quint (base 5) digit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Encoding {
    Bits(u32),
    Trit(u32),
    Quint(u32),
}

/// One decoded value: its low bits and, for trits and quints, the digit.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Value {
    pub bits: u32,
    pub digit: u32,
}

/// Encodings for every maximum value up to 255. The endpoint range search
/// looks up one per candidate range for each block, so they are computed once.
const ENCODINGS: [Encoding; 256] = {
    let mut table = [Encoding::Bits(0); 256];
    let mut max_value = 0;
    while max_value < table.len() {
        table[max_value] = Encoding::compute(max_value as u32);
        max_value += 1;
    }
    table
};

impl Encoding {
    /// The largest encoding whose range does not exceed `0..=max_value`, for
    /// `max_value` up to 255. Zero selects zero-bit plain values.
    pub(super) fn for_range(max_value: u32) -> Self {
        ENCODINGS[max_value as usize]
    }

    const fn compute(mut max_value: u32) -> Self {
        while max_value > 0 {
            let count = max_value + 1;
            if count.is_power_of_two() {
                return Self::Bits(max_value.count_ones());
            }
            if count.is_multiple_of(3) && (count / 3).is_power_of_two() {
                return Self::Trit((count / 3 - 1).count_ones());
            }
            if count.is_multiple_of(5) && (count / 5).is_power_of_two() {
                return Self::Quint((count / 5 - 1).count_ones());
            }
            max_value -= 1;
        }
        Self::Bits(0)
    }

    pub(super) fn bits(self) -> u32 {
        match self {
            Self::Bits(n) | Self::Trit(n) | Self::Quint(n) => n,
        }
    }

    /// Encoded size of `count` values.
    pub(super) fn bit_length(self, count: u32) -> u32 {
        match self {
            Self::Bits(n) => n * count,
            Self::Trit(n) => n * count + (count * 8).div_ceil(5),
            Self::Quint(n) => n * count + (count * 7).div_ceil(3),
        }
    }

    /// Values decoded for `count` requested: whole groups of five trits or
    /// three quints.
    pub(super) fn decoded_count(self, count: usize) -> usize {
        match self {
            Self::Bits(_) => count,
            Self::Trit(_) => count.next_multiple_of(5),
            Self::Quint(_) => count.next_multiple_of(3),
        }
    }
}

/// Least significant bits first; reads past the end return zero.
pub(super) struct BitReader(pub u128);

impl BitReader {
    pub(super) fn read(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        let value = (self.0 & ((1 << count) - 1)) as u32;
        self.0 >>= count;
        value
    }

    /// Reads up to 127 bits.
    pub(super) fn read_wide(&mut self, count: u32) -> u128 {
        if count == 0 {
            return 0;
        }
        let value = self.0 & ((1 << count) - 1);
        self.0 >>= count;
        value
    }
}

/// Decodes `decoded_count(count)` values into `output`, which must hold them.
pub(super) fn decode(
    reader: &mut BitReader,
    encoding: Encoding,
    count: usize,
    output: &mut [Value],
) {
    let n = encoding.bits();
    let total = encoding.decoded_count(count);
    let mut i = 0;
    while i < total {
        match encoding {
            Encoding::Bits(_) => {
                output[i] = Value {
                    bits: reader.read(n),
                    digit: 0,
                };
                i += 1;
            }
            Encoding::Trit(_) => {
                // Two, two, one, two and one packed bits follow the five values.
                let mut bits = [0; 5];
                let mut packed = 0;
                for (j, (shift, width)) in [(0, 2), (2, 2), (4, 1), (5, 2), (7, 1)]
                    .into_iter()
                    .enumerate()
                {
                    bits[j] = reader.read(n);
                    packed |= reader.read(width) << shift;
                }
                for (j, digit) in trits(packed).into_iter().enumerate() {
                    output[i + j] = Value {
                        bits: bits[j],
                        digit,
                    };
                }
                i += 5;
            }
            Encoding::Quint(_) => {
                let mut bits = [0; 3];
                let mut packed = 0;
                for (j, (shift, width)) in [(0, 3), (3, 2), (5, 2)].into_iter().enumerate() {
                    bits[j] = reader.read(n);
                    packed |= reader.read(width) << shift;
                }
                for (j, digit) in quints(packed).into_iter().enumerate() {
                    output[i + j] = Value {
                        bits: bits[j],
                        digit,
                    };
                }
                i += 3;
            }
        }
    }
}

fn bit(value: u32, index: u32) -> u32 {
    (value >> index) & 1
}

/// Five trits from eight packed bits (ASTC specification C.2.12).
fn trits(t: u32) -> [u32; 5] {
    let (c, t4, t3);
    if (t >> 2) & 7 == 7 {
        c = (t >> 5) << 2 | (t & 3);
        (t4, t3) = (2, 2);
    } else {
        c = t & 0x1f;
        if (t >> 5) & 3 == 3 {
            (t4, t3) = (2, bit(t, 7));
        } else {
            (t4, t3) = (bit(t, 7), (t >> 5) & 3);
        }
    }
    let (t2, t1, t0);
    if c & 3 == 3 {
        (t2, t1) = (2, bit(c, 4));
        t0 = bit(c, 3) << 1 | (bit(c, 2) & !bit(c, 3) & 1);
    } else if (c >> 2) & 3 == 3 {
        (t2, t1, t0) = (2, 2, c & 3);
    } else {
        (t2, t1) = (bit(c, 4), (c >> 2) & 3);
        t0 = bit(c, 1) << 1 | (bit(c, 0) & !bit(c, 1) & 1);
    }
    [t0, t1, t2, t3, t4]
}

/// Three quints from seven packed bits (ASTC specification C.2.12).
fn quints(q: u32) -> [u32; 3] {
    if (q >> 1) & 3 == 3 && (q >> 5) & 3 == 0 {
        let q2 = bit(q, 0) << 2 | (bit(q, 4) & !bit(q, 0) & 1) << 1 | (bit(q, 3) & !bit(q, 0) & 1);
        return [4, 4, q2];
    }
    let (q2, c);
    if (q >> 1) & 3 == 3 {
        q2 = 4;
        c = ((q >> 3) & 3) << 3 | (!(q >> 5) & 3) << 1 | bit(q, 0);
    } else {
        q2 = (q >> 5) & 3;
        c = q & 0x1f;
    }
    let (q1, q0) = if c & 7 == 5 {
        (4, (c >> 3) & 3)
    } else {
        ((c >> 3) & 3, c & 7)
    };
    [q0, q1, q2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_packed_digit_group_decodes_to_valid_digits() {
        let mut seen = std::collections::HashSet::new();
        for packed in 0..256 {
            let digits = trits(packed);
            assert!(digits.iter().all(|&d| d < 3), "{packed}: {digits:?}");
            seen.insert(digits);
        }
        // Every combination of five trits has an encoding.
        assert_eq!(seen.len(), 243);
        let mut seen = std::collections::HashSet::new();
        for packed in 0..128 {
            let digits = quints(packed);
            assert!(digits.iter().all(|&d| d < 5), "{packed}: {digits:?}");
            seen.insert(digits);
        }
        assert_eq!(seen.len(), 125);
    }

    #[test]
    fn ranges_select_the_largest_fitting_encoding() {
        assert_eq!(Encoding::for_range(255), Encoding::Bits(8));
        assert_eq!(Encoding::for_range(191), Encoding::Trit(6));
        assert_eq!(Encoding::for_range(159), Encoding::Quint(5));
        assert_eq!(Encoding::for_range(200), Encoding::Trit(6));
        assert_eq!(Encoding::for_range(2), Encoding::Trit(0));
        assert_eq!(Encoding::for_range(4), Encoding::Quint(0));
        assert_eq!(Encoding::for_range(0), Encoding::Bits(0));
        assert_eq!(Encoding::Trit(2).bit_length(7), 14 + 12);
        assert_eq!(Encoding::Quint(1).bit_length(4), 4 + 10);
    }
}
