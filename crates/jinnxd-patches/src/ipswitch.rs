//! IPSwitch text patches, `.pchtxt`.
//!
//! The parser works on UTF-16 code units, so non-ASCII text is truncated,
//! replaced and counted per code unit (see the `text` module).

use crate::text::{self, Lines};
use crate::{LOG_TARGET, PatchError, mem_patch::MemPatch};

const BID_HEADER: &str = "@nsobid-";

/// A `.pchtxt` file whose header has been read. The patch lines are parsed by
/// [`IpSwitchPatcher::add_patches`], after the caller has matched the build id.
pub struct IpSwitchPatcher {
    /// The lines after the header; `None` when the header is malformed.
    lines: Option<Lines>,
    build_id: Option<String>,
}

impl IpSwitchPatcher {
    /// Decodes the file and reads its `@nsobid-` header, logging an error when
    /// the header is missing or malformed.
    pub fn new(data: &[u8]) -> Self {
        let mut lines = Lines::new(text::decode(data));
        let bid_header: Vec<u16> = BID_HEADER.encode_utf16().collect();
        match lines.next() {
            Some(header) if header.starts_with(&bid_header) => {
                let build_id = text::trim_end_by(&header[bid_header.len()..], text::is_white_space);
                let build_id = text::trim_end_by(build_id, |unit| unit == u16::from(b'0'));
                Self {
                    build_id: Some(String::from_utf16_lossy(build_id)),
                    lines: Some(lines),
                }
            }
            _ => {
                log::error!(target: LOG_TARGET, ".ctor: IPSwitch:    Malformed PCHTXT file. Skipping...");
                Self {
                    lines: None,
                    build_id: None,
                }
            }
        }
    }

    /// The header's build id without trailing white space and zeros; `None` for a
    /// malformed header, which matches no executable.
    pub fn build_id(&self) -> Option<&str> {
        self.build_id.as_deref()
    }

    /// Parses the patch lines and adds the enabled patches to `patches`. On an
    /// error, `patches` is unchanged.
    pub fn add_patches(self, patches: &mut MemPatch) -> Result<(), PatchError> {
        let Some(lines) = self.lines else {
            return Ok(());
        };
        let parsed = parse(lines, self.build_id.as_deref().unwrap_or_default())?;
        patches.add_from(&parsed);
        Ok(())
    }
}

fn print(message: &str) {
    log::info!(target: LOG_TARGET, "Parse: IPSwitch:    {message}");
}

fn parse(lines: Lines, build_id: &str) -> Result<MemPatch, PatchError> {
    let mut patches = MemPatch::new();
    let mut enabled = false;
    let mut print_values = false;
    let mut offset_shift = 0i32;
    let mut line_number = 0;

    let parse_warn = |line_number: usize| {
        log::warn!(
            target: LOG_TARGET,
            "Parse: IPSwitch:    Parse error at line {line_number} for bid={build_id}"
        );
    };

    for line in lines {
        if line.iter().all(|&unit| text::is_white_space(unit)) {
            // A blank line ends the enabled block.
            enabled = false;
            continue;
        }

        let line = preprocess_line(&line);
        line_number += 1;

        if line.is_empty() {
            continue;
        } else if line.starts_with(&units("#")) {
            print(&String::from_utf16_lossy(&line));
        } else if line.starts_with(&units("@stop")) {
            break;
        } else if line.starts_with(&units("@enabled")) {
            enabled = true;
        } else if line.starts_with(&units("@disabled")) {
            enabled = false;
        } else if line.starts_with(&units("@flag")) {
            let tokens = text::split_spaces(&line, 3);
            if tokens.len() < 2 {
                parse_warn(line_number);
                continue;
            }
            if tokens[1] == units("offset_shift") {
                if tokens.len() != 3 {
                    parse_warn(line_number);
                    continue;
                }
                // A failed parse sets the shift to 0.
                let shift = parse_int(tokens[2], line_number)?;
                offset_shift = shift.unwrap_or(0);
                if shift.is_none() {
                    parse_warn(line_number);
                    continue;
                }
            } else if tokens[1] == units("print_values") {
                print_values = true;
            }
        } else if line.starts_with(&units("@")) {
            // Other directives are ignored.
        } else {
            if !enabled {
                continue;
            }

            let tokens = text::split_spaces(&line, 2);
            if tokens.len() < 2 {
                parse_warn(line_number);
                continue;
            }

            let Some(offset) = text::parse_hex_i32(tokens[0]) else {
                parse_warn(line_number);
                continue;
            };
            let offset = offset.wrapping_add(offset_shift);
            let value = tokens[1];

            if print_values {
                print(&format!(
                    "print_values 0x{offset:x} <= {}",
                    String::from_utf16_lossy(value)
                ));
            }

            if value[0] == u16::from(b'"') {
                // A quoted string: its ASCII bytes and a terminating NUL.
                let string = text::trim_by(value, |unit| unit == u16::from(b'"'));
                let mut patch = ascii_bytes(string);
                patch.push(0);
                patches.add(offset as u32, patch);
            } else {
                match hex_to_bytes(value) {
                    Some(patch) => patches.add(offset as u32, patch),
                    None => patches.add_null(offset as u32),
                }
            }
        }
    }

    Ok(patches)
}

fn units(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Token {
    Normal,
    String,
    EscapeChar,
    Comment,
}

/// Removes the comment and unescapes C-style string escapes, then trims.
///
/// Any `/` outside a string starts a comment. Quotes are kept; an unknown escape
/// becomes `?`.
fn preprocess_line(line: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(line.len());
    let mut state = Token::Normal;
    for &unit in line {
        let mut unit = unit;
        state = match state {
            Token::Normal if unit == u16::from(b'"') => Token::String,
            Token::Normal if unit == u16::from(b'/') => Token::Comment,
            Token::String if unit == u16::from(b'"') => Token::Normal,
            Token::String if unit == u16::from(b'\\') => Token::EscapeChar,
            Token::EscapeChar => {
                unit = match u8::try_from(unit) {
                    Ok(b'a') => 0x07,
                    Ok(b'b') => 0x08,
                    Ok(b'f') => 0x0C,
                    Ok(b'n') => 0x0A,
                    Ok(b'r') => 0x0D,
                    Ok(b't') => 0x09,
                    Ok(b'v') => 0x0B,
                    Ok(b'\\') => u16::from(b'\\'),
                    _ => u16::from(b'?'),
                };
                Token::String
            }
            state => state,
        };
        if state == Token::Comment {
            break;
        }
        if state < Token::EscapeChar {
            out.push(unit);
        }
    }
    text::trim(&out).to_vec()
}

/// Hex text to bytes in written order: `None` for an odd length; a character
/// that is not a hex digit (after truncation to its low byte) reads as 0.
fn hex_to_bytes(text: &[u16]) -> Option<Vec<u8>> {
    if text.len() % 2 == 1 {
        return None;
    }
    let digit = |unit: u16| char::from(unit as u8).to_digit(16).unwrap_or(0) as u8;
    Some(
        text.chunks_exact(2)
            .map(|pair| digit(pair[0]) << 4 | digit(pair[1]))
            .collect(),
    )
}

/// ASCII encoding: every UTF-16 code unit outside ASCII becomes `?`,
/// so a surrogate pair becomes two.
fn ascii_bytes(text: &[u16]) -> Vec<u8> {
    text.iter()
        .map(|&unit| u8::try_from(unit).ok().filter(u8::is_ascii).unwrap_or(b'?'))
        .collect()
}

/// Hex after `0x`/`0X`, decimal otherwise; `None` when the value does not
/// parse. A value that is exactly `0` is an error.
fn parse_int(value: &[u16], line: usize) -> Result<Option<i32>, PatchError> {
    if value[0] == u16::from(b'0') {
        match value.get(1) {
            None => return Err(PatchError::MalformedOffsetShift { line }),
            Some(&x) if x == u16::from(b'x') || x == u16::from(b'X') => {
                return Ok(text::parse_hex_i32(&value[2..]));
            }
            Some(_) => {}
        }
    }
    Ok(text::parse_decimal_i32(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::capture_logs;

    #[test]
    fn enabled_blocks_strings_and_offset_shift() {
        let file = b"@nsobid-0123ABCD000000  \r\n\
            @flag offset_shift 0x100\r\n\
            @enabled\r\n\
            0010 \"a\\nb\" // comment\r\n\
            0020 AABB\r\n\
            \r\n\
            0030 CCDD\r\n";
        let patcher = IpSwitchPatcher::new(file);
        assert_eq!(patcher.build_id(), Some("0123ABCD"));
        let mut set = MemPatch::new();
        patcher.add_patches(&mut set).unwrap();
        let entries: Vec<_> = set.entries().collect();
        assert_eq!(
            entries,
            [
                (0x110, Some(&b"a\nb\0"[..])),
                (0x120, Some(&[0xAA, 0xBB][..]))
            ]
        );
    }

    #[test]
    fn malformed_header_logs_and_adds_nothing() {
        let (patcher, logs) = capture_logs(|| IpSwitchPatcher::new(b"@enabled\n0000 00\n"));
        assert_eq!(patcher.build_id(), None);
        assert_eq!(logs.len(), 1);
        let mut set = MemPatch::new();
        patcher.add_patches(&mut set).unwrap();
        assert!(set.is_empty());
    }

    #[test]
    fn single_zero_offset_shift_fails_the_file() {
        let patcher = IpSwitchPatcher::new(b"@nsobid-01\n@enabled\n0 00\n@flag offset_shift 0\n");
        let mut set = MemPatch::new();
        assert_eq!(
            patcher.add_patches(&mut set),
            Err(PatchError::MalformedOffsetShift { line: 3 })
        );
        assert!(set.is_empty());
    }
}
