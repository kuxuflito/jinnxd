//! Text conversion tracks byte offsets and counts UTF-16 code units.
use super::{INVALID_UTF8, NgcError};
use unicode_general_category::{GeneralCategory as Category, get_general_category};
use unicode_normalization::UnicodeNormalization;
pub(super) fn lower(text: &str) -> String {
    text.chars()
        .map(|c| {
            let mut mapped = c.to_lowercase();
            let first = mapped.next().unwrap();
            if mapped.next().is_none() { first } else { c }
        })
        .collect()
}
pub(super) fn convert(input: &[u8]) -> Result<(Vec<u8>, Vec<usize>), NgcError> {
    let mut text = Vec::new();
    let mut delta = Vec::new();
    let mut index = 0;
    while index < input.len() {
        let mut length = utf8_width(input[index]);
        if input[index] == 0xef
            && index + 5 < input.len()
            && ((input[index + 1] == 0xbd && input[index + 2] >= 0xa6 && input[index + 2] < 0xe6)
                || (input[index + 1] == 0xbe
                    && input[index + 2] >= 0x80
                    && input[index + 2] < 0xa0))
            && input[index + 3] == 0xef
            && input[index + 4] == 0xbe
        {
            length = 6;
        }
        let converted = input
            .get(index..index + length)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .filter(|s| !s.contains('\u{fffd}'))
            .map(|s| lower(s).into_bytes());
        let converted = converted.unwrap_or_else(|| {
            length = 1;
            vec![input[index]]
        });
        let distribution = length / converted.len();
        for i in 0..converted.len() {
            delta.push(
                distribution
                    + if i == 0 {
                        length - distribution * converted.len()
                    } else {
                        0
                    },
            );
        }
        if text.len() + converted.len() > 0x800 {
            return Err(NgcError::native("SDK conversion buffer overflow"));
        }
        text.extend(converted);
        index += length;
    }
    // Matching includes the entire zero-filled conversion buffer.
    text.resize(0x800.max(text.len()), 0);
    delta.resize(text.len(), 0);
    Ok((text, delta))
}
pub(super) fn utf8_width(byte: u8) -> usize {
    if (0xc2..0xe0).contains(&byte) {
        2
    } else if byte & 0xf0 == 0xe0 {
        3
    } else if byte & 0xf8 == 0xf0 {
        4
    } else {
        1
    }
}
pub(super) fn utf8_limit(input: &[u8]) -> usize {
    let mut index = 0;
    for _ in 0..512 {
        if index >= input.len() {
            break;
        }
        let c = input[index];
        if c == 0 || (c & 0x80 != 0 && utf8_width(c) == 1) {
            return 0;
        }
        index += utf8_width(c);
    }
    index
}
pub(super) fn chars(bytes: &[u8]) -> usize {
    String::from_utf8_lossy(bytes).encode_utf16().count()
}
pub(super) fn premask(text: &mut [u8], start: usize, end: usize, mode: u32, count: usize) {
    if start >= end || end > text.len() {
        return;
    }
    let length = end - start;
    if length == 1 {
        text[start] = 0xc1;
    } else if length == 2 {
        if mode == 0 && chars(&text[start..end]) != 1 {
            text[start..end].fill(0xc1);
        } else if mode <= 1 {
            text[start..end].fill(0xc0);
        }
    } else {
        text[start] = 0;
        let mut at = start + 1;
        if length >= 255 {
            let fill_length = length / 255;
            text[at..at + fill_length].fill(255);
            // Leave one byte untouched before the remainder. The decoder
            // includes this byte when reading the marker length.
            at += fill_length + 1;
        }
        text[at] = (length % 255) as u8;
        at += 1;
        if mode == 1 {
            text[at] = 1;
            at += 1;
        } else if mode == 0 {
            let fill_length = count / 255;
            text[at..at + fill_length].fill(255);
            at += fill_length;
            text[at] = (count % 255) as u8;
            at += 1;
        }
        if at < end {
            text[at..end].fill(0xc1);
        }
    }
}
fn read_count(text: &[u8], at: &mut usize) -> usize {
    let mut sum = 0;
    while *at < text.len() {
        let value = text[*at];
        *at += 1;
        sum += value as usize;
        if value != 255 {
            break;
        }
    }
    sum
}
pub(super) fn compact(text: &mut Vec<u8>) -> Result<(), NgcError> {
    let length = render(text)?;
    text.truncate(length);
    Ok(())
}
pub(super) fn render(text: &mut [u8]) -> Result<usize, NgcError> {
    let mut index = 0;
    while index < text.len() {
        match text[index] {
            0xc1 => text[index] = b'*',
            0xc0 if text.get(index + 1) == Some(&0xc0) => {
                text[index] = b'*';
                index += 1;
                text[index] = 0;
            }
            0 if index + 1 < text.len() => {
                let mut at = index + 1;
                let length = read_count(text, &mut at);
                let count = read_count(text, &mut at);
                if length != 0 {
                    for i in 0..length {
                        let byte = text
                            .get_mut(index + i)
                            .ok_or_else(|| NgcError::native("SDK mask buffer overflow"))?;
                        *byte = if i < count { b'*' } else { 0 };
                    }
                    index += length - 1;
                }
            }
            _ => {}
        }
        index += 1;
    }
    let mut destination = 0;
    for source in 0..text.len() {
        if text[source] != 0 {
            text[destination] = text[source];
            destination += 1;
        }
    }
    text[destination..].fill(0);
    Ok(destination)
}
pub(super) fn update_delta(delta: &mut [usize], text: &[u8]) {
    let mut index = 0;
    while index < text.len() {
        if text[index] == 0 && index + 1 < text.len() {
            let mut at = index + 1;
            let length = read_count(text, &mut at);
            let count = read_count(text, &mut at);
            if length != 0 && index + length <= delta.len() {
                for i in 0..length {
                    delta[index + i] = usize::from(i < count);
                }
                index += length;
            }
        }
        index += 1;
    }
    let mut to = 0;
    for from in 0..delta.len() {
        if delta[from] != 0 {
            delta[to] = delta[from];
            to += 1;
        }
    }
    delta[to..].fill(0);
}
pub(super) fn filter_email(text: &mut [u8], mode: u32) -> i32 {
    let valid = |c: u8| c.is_ascii_alphanumeric() || b"-._".contains(&c);
    let mut step = 0;
    let mut start = 0;
    let mut count = 0;
    let mut index = 0;
    while index < text.len() {
        let mut c = text[index];
        match step {
            0 => {
                if c.is_ascii_alphanumeric() {
                    step = 1;
                    start = index;
                }
            }
            1 => {
                let mut found = false;
                while valid(c) {
                    found = true;
                    if index + 1 >= text.len() {
                        break;
                    }
                    index += 1;
                    c = text[index];
                }
                step = if found && c == b'@' { 2 } else { 0 };
            }
            2 => step = if c.is_ascii_alphanumeric() { 3 } else { 0 },
            3 => {
                let domain = index;
                while index + 1 < text.len() {
                    index += 1;
                    if !valid(text[index]) {
                        break;
                    }
                }
                let mut last = index.saturating_sub(1);
                let mut end = None;
                while start < last {
                    c = text[last];
                    if c.is_ascii_alphanumeric() {
                        if end.is_none() {
                            end = Some(last);
                        }
                    } else if end.is_some() {
                        break;
                    }
                    last -= 1;
                }
                step = 0;
                if domain < last && c == b'.' {
                    let end = end.unwrap() + 1;
                    premask(text, start, end, mode, end - start);
                    count += 1;
                } else {
                    index = domain - 1;
                }
            }
            _ => unreachable!(),
        }
        index += 1;
    }
    count
}
fn separators() -> &'static str {
    "\r\n\u{85}\u{2028}\u{2029}\t\u{b}\u{c} ｡､.,[!\"#$%&'()*+/:;<=>?\\@^_`{|}~-]\u{3000}。 、．，［！“”＃＄％＆‘’（）＊＋／：；＜＝＞？＠￥＾＿｀｛｜｝～－］"
}
pub(super) fn separator_at(text: &[u8], at: usize) -> usize {
    separators()
        .chars()
        .map(|c| {
            let mut b = [0; 4];
            c.encode_utf8(&mut b).as_bytes().to_vec()
        })
        .find(|s| text.get(at..at + s.len()) == Some(s.as_slice()))
        .map_or(0, |s| s.len())
}
pub(super) fn separator_before(text: &[u8], at: usize) -> bool {
    separators().chars().any(|c| {
        let mut b = [0; 4];
        let bytes = c.encode_utf8(&mut b).as_bytes();
        at >= bytes.len() && text.get(at - bytes.len()..at) == Some(bytes)
    })
}
pub(super) enum SeparatorMode {
    Literal,
    Unicode,
}
pub(super) fn strip(text: &[u8], mode: SeparatorMode) -> (Vec<u8>, Vec<usize>) {
    let mut result = Vec::new();
    let mut positions = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if let SeparatorMode::Unicode = mode {
            let length = utf8_width(text[i]).min(text.len() - i);
            if !separator_unicode(&text[i..i + length]) {
                result.push(text[i]);
                positions.extend(i..i + length);
            }
            i += length;
        } else {
            let length = separator_at(text, i);
            if length != 0 && i + length < text.len() {
                i += length;
            } else {
                result.push(text[i]);
                positions.push(i);
                i += 1;
            }
        }
    }
    (result, positions)
}
pub(super) fn separator_unicode(bytes: &[u8]) -> bool {
    let decoded = String::from_utf8_lossy(bytes);
    let Some(scalar) = decoded.chars().next() else {
        return false;
    };
    let code = scalar as u32;
    let first = if code > 0xffff {
        0xd800 + ((code - 0x10000) >> 10)
    } else {
        code
    };
    if matches!(
        first,
        0 | 0xd800 | 0xdb7f | 0xdb80 | 0xdbff | 0xdc00 | 0xdfff
    ) {
        return false;
    }
    if matches!(first,0x2e4|0x2ec|0x2ee|0x374|0x37a|0x559|0x640|0x6e5|0x6e6|0x7f4|0x7f5|0x7fa|0x1c78..=0x1c7c|0xa4f8..=0xa4fd|0xff70|0xff9a|0xff9b)
    {
        return true;
    }
    if code > 0xffff {
        // Compatibility symbols stay within words.
        return !matches!(
            code,
            0x1f110..=0x1f12e
                | 0x1f130..=0x1f14f
                | 0x1f190
                | 0x1f200..=0x1f202
                | 0x1f210..=0x1f23b
                | 0x1f240..=0x1f248
                | 0x1f250..=0x1f251
        );
    }
    matches!(
        get_general_category(scalar),
        Category::NonspacingMark
            | Category::SpacingMark
            | Category::EnclosingMark
            | Category::SpaceSeparator
            | Category::LineSeparator
            | Category::ParagraphSeparator
            | Category::Control
            | Category::Format
            | Category::Surrogate
            | Category::PrivateUse
            | Category::ConnectorPunctuation
            | Category::DashPunctuation
            | Category::OpenPunctuation
            | Category::ClosePunctuation
            | Category::InitialPunctuation
            | Category::FinalPunctuation
            | Category::OtherPunctuation
            | Category::MathSymbol
            | Category::CurrencySymbol
    )
}
pub(super) fn canonical(bytes: &[u8], flags: u32) -> Result<Vec<u8>, NgcError> {
    let bytes = &bytes[..bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len())];
    let text = std::str::from_utf8(bytes).map_err(|_| NgcError::Result(INVALID_UTF8))?;
    if text.chars().any(|c| c as u32 > 0xffff) {
        return Err(NgcError::Result(INVALID_UTF8));
    }
    let text = if flags & 1 != 0 {
        text.nfkc().collect::<String>()
    } else {
        text.to_owned()
    };
    let bytes = lower(&text).into_bytes();
    if bytes.len() > 2049 {
        return Err(NgcError::native("SDK canonical conversion buffer overflow"));
    }
    Ok(bytes)
}
#[cfg(test)]
mod separator_map_tests {
    use super::*;
    #[test]
    fn canonical_separator_map_keeps_uncopied_continuations() {
        let (compact, positions) = strip("é.bad".as_bytes(), SeparatorMode::Unicode);
        assert_eq!(compact, [0xc3, b'b', b'a', b'd']);
        assert_eq!(positions, [0, 1, 3, 4, 5]);
    }
}
#[cfg(test)]
mod marker_tests {
    use super::*;
    #[test]
    fn long_marker_keeps_gap_and_renderer_bounds_failure() {
        let mut bytes = vec![b'x'; 255];
        premask(&mut bytes, 0, 255, 0, 255);
        assert_eq!(&bytes[..6], &[0, 255, b'x', 0, 255, 0]);
        // The decoded marker has byte length 375, larger than this span.
        assert!(render(&mut bytes).is_err());
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;
    #[test]
    fn canonical_scratch_only_terminates_when_capacity_remains() {
        for length in [2048usize, 2049, 2050] {
            // NFKC expands each U+FDFA into 33 UTF-8 bytes; the scratch buffer holds 2049 bytes.
            let mut input = "\u{fdfa}".repeat(62);
            input.push_str(&"a".repeat(length - 2046));
            let result = canonical(input.as_bytes(), 1);
            if length <= 2049 {
                assert_eq!(result.unwrap().len(), length);
            } else {
                assert!(matches!(result, Err(NgcError::Host(_))));
            }
        }
    }
}
