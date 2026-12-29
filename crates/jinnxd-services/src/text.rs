//! BOM-aware text decoding for service text resources.
pub(crate) fn decode_text(bytes: &[u8]) -> String {
    let utf32 = bytes
        .strip_prefix(&[0xff, 0xfe, 0, 0])
        .map(|b| (b, true))
        .or_else(|| bytes.strip_prefix(&[0, 0, 0xfe, 0xff]).map(|b| (b, false)));
    if let Some((bytes, little_endian)) = utf32 {
        let mut chunks = bytes.chunks_exact(4);
        let mut text: String = chunks
            .by_ref()
            .map(|b| {
                let word: [u8; 4] = b.try_into().unwrap();
                let scalar = if little_endian {
                    u32::from_le_bytes(word)
                } else {
                    u32::from_be_bytes(word)
                };
                char::from_u32(scalar).unwrap_or('\u{fffd}')
            })
            .collect();
        if !chunks.remainder().is_empty() {
            text.push('\u{fffd}');
        }
        text
    } else if let Some(bytes) = bytes.strip_prefix(&[0xff, 0xfe]) {
        let mut text = String::from_utf16_lossy(
            &bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect::<Vec<_>>(),
        );
        if bytes.len() % 2 != 0 {
            text.push('\u{fffd}');
        }
        text
    } else if let Some(bytes) = bytes.strip_prefix(&[0xfe, 0xff]) {
        let mut text = String::from_utf16_lossy(
            &bytes
                .chunks_exact(2)
                .map(|b| u16::from_be_bytes([b[0], b[1]]))
                .collect::<Vec<_>>(),
        );
        if bytes.len() % 2 != 0 {
            text.push('\u{fffd}');
        }
        text
    } else {
        String::from_utf8_lossy(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes))
            .into_owned()
    }
}
/// Decodes ASCII, replacing bytes above 0x7f with '?'.
pub(crate) fn ascii(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| if b < 0x80 { char::from(b) } else { '?' })
        .collect()
}
/// Host line ending used in service reports.
pub(crate) const NEW_LINE: &str = if cfg!(windows) { "\r\n" } else { "\n" };
