//! Text rules of the IPSwitch parser and the cheat file reader, over UTF-16
//! code units: decoding, lines, white space, splitting at spaces and 32-bit
//! integer parsing. They follow the recorded reference
//! (`tests/fixtures/patches.jsonl`), so edge cases such as non-ASCII text, NUL
//! padding or overflowing numbers give the same patches.

/// Decodes a file: UTF-8 unless a UTF-8, UTF-16 or UTF-32 byte order mark says
/// otherwise, with U+FFFD for invalid input.
pub(crate) fn decode(data: &[u8]) -> Vec<u16> {
    match data {
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xFF, 0xFE, 0, 0, rest @ ..] => utf32(rest, u32::from_le_bytes),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).encode_utf16().collect(),
        [0, 0, 0xFE, 0xFF, rest @ ..] => utf32(rest, u32::from_be_bytes),
        _ => String::from_utf8_lossy(data).encode_utf16().collect(),
    }
}

fn utf16(data: &[u8], unit: fn([u8; 2]) -> u16) -> Vec<u16> {
    let chunks = data.chunks_exact(2);
    let partial = !chunks.remainder().is_empty();
    let units = chunks.map(|pair| unit([pair[0], pair[1]]));
    let mut text = String::new();
    text.extend(char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)));
    if partial {
        text.push(char::REPLACEMENT_CHARACTER);
    }
    text.encode_utf16().collect()
}

fn utf32(data: &[u8], unit: fn([u8; 4]) -> u32) -> Vec<u16> {
    let chunks = data.chunks_exact(4);
    let partial = !chunks.remainder().is_empty();
    let mut text: String = chunks
        .map(|bytes| {
            char::from_u32(unit([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .unwrap_or(char::REPLACEMENT_CHARACTER)
        })
        .collect();
    if partial {
        text.push(char::REPLACEMENT_CHARACTER);
    }
    text.encode_utf16().collect()
}

/// Lines of decoded text: lines end at `\r`, `\n` or `\r\n`,
/// and a final terminator does not start another line.
pub(crate) struct Lines {
    text: Vec<u16>,
    position: usize,
}

impl Lines {
    pub(crate) fn new(text: Vec<u16>) -> Self {
        Self { text, position: 0 }
    }
}

impl Iterator for Lines {
    type Item = Vec<u16>;

    fn next(&mut self) -> Option<Vec<u16>> {
        let rest = self
            .text
            .get(self.position..)
            .filter(|rest| !rest.is_empty())?;
        let end = rest
            .iter()
            .position(|&unit| unit == u16::from(b'\r') || unit == u16::from(b'\n'))
            .unwrap_or(rest.len());
        let line = rest[..end].to_vec();
        let terminator = match rest.get(end..) {
            Some([0x0D, 0x0A, ..]) => 2,
            Some([]) | None => 0,
            Some(_) => 1,
        };
        self.position += end + terminator;
        Some(line)
    }
}

/// Unicode white space; surrogates are not white space.
pub(crate) fn is_white_space(unit: u16) -> bool {
    char::from_u32(u32::from(unit)).is_some_and(char::is_whitespace)
}

/// Trims Unicode white space from both ends.
pub(crate) fn trim(text: &[u16]) -> &[u16] {
    trim_by(text, is_white_space)
}

pub(crate) fn trim_by(text: &[u16], trimmed: impl Fn(u16) -> bool) -> &[u16] {
    let start = text
        .iter()
        .position(|&unit| !trimmed(unit))
        .unwrap_or(text.len());
    let end = text
        .iter()
        .rposition(|&unit| !trimmed(unit))
        .map_or(start, |last| last + 1);
    &text[start..end]
}

pub(crate) fn trim_end_by(text: &[u16], trimmed: impl Fn(u16) -> bool) -> &[u16] {
    let end = text
        .iter()
        .rposition(|&unit| !trimmed(unit))
        .map_or(0, |last| last + 1);
    &text[..end]
}

/// Splits at spaces into at most `count` non-empty parts, the last holding the
/// rest of the text after skipping the separators in front of it.
pub(crate) fn split_spaces(text: &[u16], count: usize) -> Vec<&[u16]> {
    let separators: Vec<usize> = (0..text.len())
        .filter(|&i| text[i] == u16::from(b' '))
        .collect();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < separators.len() {
        let part = &text[start..separators[index]];
        if !part.is_empty() {
            parts.push(part);
        }
        start = separators[index] + 1;
        if parts.len() == count - 1 {
            index += 1;
            while index < separators.len() && separators[index] == start {
                start += 1;
                index += 1;
            }
            break;
        }
        index += 1;
    }
    if start < text.len() {
        parts.push(&text[start..]);
    }
    parts
}

/// White space accepted around numbers: space, and tab through carriage return.
fn is_number_white(unit: u16) -> bool {
    unit == 0x20 || (0x09..=0x0D).contains(&unit)
}

/// Splits the text after optional leading white space into its digits (as
/// values, while `digit` accepts them) and whether the rest is valid trailing
/// text: optional white space followed by any number of NUL characters.
fn number_body(text: &[u16], digit: impl Fn(u16) -> Option<u32>) -> Option<(Vec<u32>, bool)> {
    let start = text.iter().position(|&unit| !is_number_white(unit))?;
    let text = &text[start..];
    let digits: Vec<u32> = text.iter().map_while(|&unit| digit(unit)).collect();
    let rest = &text[digits.len()..];
    let rest = &rest[rest
        .iter()
        .position(|&unit| !is_number_white(unit))
        .unwrap_or(rest.len())..];
    Some((digits, rest.iter().all(|&unit| unit == 0)))
}

/// Hexadecimal digits with optional surrounding white space: up to eight
/// significant digits, read as a two's complement 32-bit value.
pub(crate) fn parse_hex_i32(text: &[u16]) -> Option<i32> {
    let (digits, valid_rest) =
        number_body(text, |unit| char::from_u32(u32::from(unit))?.to_digit(16))?;
    let significant = &digits[digits.iter().position(|&d| d != 0).unwrap_or(digits.len())..];
    if digits.is_empty() || !valid_rest || significant.len() > 8 {
        return None;
    }
    Some(significant.iter().fold(0u32, |value, &d| value << 4 | d) as i32)
}

/// A decimal 32-bit integer with an optional `+` or `-` sign and optional
/// surrounding white space.
pub(crate) fn parse_decimal_i32(text: &[u16]) -> Option<i32> {
    let start = text.iter().position(|&unit| !is_number_white(unit))?;
    let (negative, text) = match text[start] {
        unit if unit == u16::from(b'-') => (true, &text[start + 1..]),
        unit if unit == u16::from(b'+') => (false, &text[start + 1..]),
        _ => (false, &text[start..]),
    };
    // White space between the sign and the digits is not accepted.
    if text.first().is_some_and(|&unit| is_number_white(unit)) {
        return None;
    }
    let (digits, valid_rest) = number_body(text, |unit| match unit {
        0x30..=0x39 => Some(u32::from(unit - 0x30)),
        _ => None,
    })?;
    if digits.is_empty() || !valid_rest {
        return None;
    }
    let mut value: i64 = 0;
    for digit in digits {
        value = value * 10 + i64::from(digit);
        if value > 1 << 31 {
            return None;
        }
    }
    i32::try_from(if negative { -value } else { value }).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units(text: &str) -> Vec<u16> {
        text.encode_utf16().collect()
    }

    #[test]
    fn numbers_accept_padding_and_reject_overflow() {
        assert_eq!(parse_hex_i32(&units(" 0000000ffffffff\t\0\0")), Some(-1));
        assert_eq!(parse_hex_i32(&units("100000000")), None);
        assert_eq!(parse_hex_i32(&units("1\0 ")), None);
        assert_eq!(parse_decimal_i32(&units("-2147483648")), Some(i32::MIN));
        assert_eq!(parse_decimal_i32(&units("2147483648")), None);
        assert_eq!(parse_decimal_i32(&units("- 1")), None);
    }
}
