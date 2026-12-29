//! The FSE table description of ZBIC frames.
//!
//! A description is a header byte and up to 127 payload bytes. The header's low
//! seven bits give the payload length and its top bit is the low-probability
//! flag. The payload, read from its last byte towards the header, holds digits
//! in mixed radixes: the maximum symbol, the accuracy log, the final cumulative
//! count, then the cumulative counts in between by binary interpolation.

use crate::decoding::errors::FSETableError;
use alloc::vec::Vec;

/// Header bits that give the number of payload bytes.
const PAYLOAD_LENGTH_MASK: u8 = 0x7F;
/// Header bit set when symbols may have the "less than 1" probability.
const LOW_PROBABILITY_SHIFT: u8 = 7;
/// Refills stop once the state reaches this value, which keeps it below 2^48.
const REFILL_LIMIT: u64 = 1 << 40;
/// Radix of the digit that gives the maximum symbol minus one.
const MAX_SYMBOL_RADIX: u64 = 52;
/// Radix of the digit that gives the accuracy log minus `MIN_ACCURACY_LOG`.
const ACCURACY_LOG_RADIX: u64 = 8;
const MIN_ACCURACY_LOG: u8 = 5;
/// Cumulative intervals for the largest maximum symbol, 52: the smallest power
/// of two above it.
const MAX_INTERVALS: usize = 64;

/// A decoded description: the accuracy log and the bytes it occupies.
pub(crate) struct Description {
    pub accuracy_log: u8,
    pub length: usize,
}

/// Reads the description at the start of `source`, whose length is the space
/// available to it, into `probabilities` (one normalized count per symbol,
/// -1 for "less than 1"). The caller checks the accuracy log and the number
/// of symbols against its own limits.
pub(crate) fn read(
    source: &[u8],
    probabilities: &mut Vec<i32>,
) -> Result<Description, FSETableError> {
    let length = source
        .first()
        .map_or(1, |header| usize::from(header & PAYLOAD_LENGTH_MASK) + 1);
    // At least one byte of the available space must follow the description.
    if length >= source.len() {
        return Err(FSETableError::DescriptionDoesNotFit {
            length,
            available: source.len(),
        });
    }
    let low_probability = u64::from(source[0] >> LOW_PROBABILITY_SHIFT);

    let mut reader = DigitReader::new(&source[1..length]);
    let max_symbol = reader.digit(MAX_SYMBOL_RADIX) + 1;
    let accuracy_log = MIN_ACCURACY_LOG + reader.digit(ACCURACY_LOG_RADIX) as u8;
    // With the low-probability flag every symbol's cumulative step is one more
    // than its count, so the steps of the `max_symbol + 1` symbols add that much.
    let total = reader.digit(1 << accuracy_log) + 1 + low_probability * (max_symbol + 1);

    let symbols = max_symbol as usize + 1;
    let intervals = symbols.next_power_of_two();
    let mut cumulative = Cumulative {
        reader,
        values: [0; MAX_INTERVALS + 1],
    };
    cumulative.values[intervals] = total;
    cumulative.subdivide(0, intervals);
    // The final node decodes the value at 0, which the counts do not use; it
    // only consumes its digit.
    cumulative.interpolate(0, 0, 1);

    probabilities.clear();
    let mut previous = 0;
    let mut magnitude_sum = 0;
    for &value in &cumulative.values[1..=symbols] {
        let probability = (value - previous) as i32 - low_probability as i32;
        previous = value;
        magnitude_sum += probability.unsigned_abs();
        probabilities.push(probability);
    }
    let expected_sum = 1 << accuracy_log;
    if magnitude_sum != expected_sum {
        return Err(FSETableError::ProbabilityCounterMismatch {
            got: magnitude_sum,
            expected_sum,
            symbol_probabilities: probabilities.clone(),
        });
    }
    if !cumulative.reader.remaining.is_empty() {
        return Err(FSETableError::UnreadDescriptionBytes {
            unread: cumulative.reader.remaining.len(),
        });
    }
    Ok(Description {
        accuracy_log,
        length,
    })
}

/// Digits taken from a state that refills from the payload, last byte first.
/// Once the payload is spent, digits come from the remaining state alone.
struct DigitReader<'s> {
    remaining: &'s [u8],
    state: u64,
}

impl<'s> DigitReader<'s> {
    fn new(payload: &'s [u8]) -> Self {
        let mut reader = DigitReader {
            remaining: payload,
            state: 0,
        };
        reader.refill();
        reader
    }

    fn refill(&mut self) {
        while self.state < REFILL_LIMIT {
            let Some((&byte, rest)) = self.remaining.split_last() else {
                break;
            };
            self.state = self.state << 8 | u64::from(byte);
            self.remaining = rest;
        }
    }

    fn digit(&mut self, radix: u64) -> u64 {
        let digit = self.state % radix;
        self.state /= radix;
        self.refill();
        digit
    }
}

/// Cumulative counts decoded by binary interpolation: each value lies between
/// the already decoded values at the ends of its interval.
struct Cumulative<'s> {
    reader: DigitReader<'s>,
    values: [u64; MAX_INTERVALS + 1],
}

impl Cumulative<'_> {
    /// Decodes the interval from `low` to `high`: its middle, then the upper
    /// half, then the lower half.
    fn subdivide(&mut self, low: usize, high: usize) {
        if high - low < 2 {
            return;
        }
        let middle = (low + high) / 2;
        self.interpolate(middle, low, high);
        self.subdivide(middle, high);
        self.subdivide(low, middle);
    }

    /// Decodes the value at `middle`. When both ends are equal, every value
    /// between them equals them and no digit is taken.
    fn interpolate(&mut self, middle: usize, low: usize, high: usize) {
        let (low_value, high_value) = (self.values[low], self.values[high]);
        if low_value == high_value {
            self.values[low + 1..high].fill(low_value);
        } else {
            self.values[middle] = low_value + self.reader.digit(high_value - low_value + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use alloc::vec::Vec;

    /// Descriptions from the first block of a ZBIC-compressed NSO data segment:
    /// Huffman weights without and literal lengths with the low-probability flag.
    #[test]
    fn decodes_descriptions_with_and_without_low_probabilities() {
        let mut probabilities = Vec::new();

        let weights = [0x05, 0x66, 0x0E, 0x60, 0x42, 0x01, 0x00];
        let description = read(&weights, &mut probabilities).unwrap();
        assert_eq!((description.accuracy_log, description.length), (5, 6));
        assert_eq!(probabilities, [0, 17, 10, 1, 1, 0, 2, 1]);

        let literal_lengths = [
            0x89, 0x09, 0x4D, 0xEC, 0xD5, 0x4D, 0x6C, 0x1C, 0xD8, 0x13, 0x00,
        ];
        let description = read(&literal_lengths, &mut probabilities).unwrap();
        assert_eq!((description.accuracy_log, description.length), (9, 10));
        assert_eq!(probabilities, [10, 232, 214, 52, 3, 0, 0, 0, 0, 0, -1]);
    }
}
