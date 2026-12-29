//! Keyboard output storages: the inline responses and the foreground result.
use crate::application::wire;
use jinnxd_ipc::ServiceFault;
use std::fmt;

/// Inline keyboard state, sent with every response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum InlineState {
    Uninitialized = 0,
    Initialized = 1,
    Appearing = 2,
    Shown = 3,
    Disappearing = 4,
}
impl fmt::Display for InlineState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Inline response codes the keyboard sends.
#[derive(Clone, Copy)]
enum Response {
    FinishedInitialize = 0x0,
    Default = 0x1,
    ChangedString = 0x2,
    DecidedEnter = 0x5,
    DecidedCancel = 0x6,
    ChangedStringUtf8 = 0x7,
    DecidedEnterUtf8 = 0x9,
    ReleasedUserWordInfo = 0xB,
}

const MAX_STRING_UTF8: usize = 0x7D4;
const MAX_STRING_UTF16: usize = 0x3EC;

/// UTF-8 or UTF-16LE bytes of UTF-16 code units; lone surrogates are replaced
/// with U+FFFD.
pub(super) fn encode(units: &[u16], utf8: bool) -> Vec<u8> {
    let chars = char::decode_utf16(units.iter().copied())
        .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER));
    if utf8 {
        return chars.collect::<String>().into_bytes();
    }
    let mut bytes = Vec::with_capacity(units.len() * 2);
    for c in chars {
        for unit in c.encode_utf16(&mut [0; 2]) {
            bytes.extend(unit.to_le_bytes());
        }
    }
    bytes
}

fn begin(size: usize, state: InlineState, response: Response) -> Vec<u8> {
    let mut bytes = vec![0; size];
    bytes[..4].copy_from_slice(&(state as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&(response as u32).to_le_bytes());
    bytes
}

/// Writes the text at offset 8: the longest prefix (in code units) whose
/// encoding fits `max` bytes, then the full text length in code units.
/// Returns the offset after the length.
fn write_string(bytes: &mut [u8], text: &[u16], max: usize, utf8: bool) -> usize {
    let encoded = (0..=text.len())
        .rev()
        .map(|units| encode(&text[..units], utf8))
        .find(|encoded| encoded.len() <= max)
        .unwrap_or_default();
    bytes[8..8 + encoded.len()].copy_from_slice(&encoded);
    bytes[8 + max..12 + max].copy_from_slice(&(text.len() as u32).to_le_bytes());
    12 + max
}

fn string_limit(utf8: bool) -> (usize, Response, Response) {
    if utf8 {
        (
            MAX_STRING_UTF8,
            Response::ChangedStringUtf8,
            Response::DecidedEnterUtf8,
        )
    } else {
        (
            MAX_STRING_UTF16,
            Response::ChangedString,
            Response::DecidedEnter,
        )
    }
}

pub(super) fn finished_initialize(state: InlineState) -> Vec<u8> {
    let mut bytes = begin(9, state, Response::FinishedInitialize);
    // Data ignored by the program.
    bytes[8] = 1;
    bytes
}
pub(super) fn default(state: InlineState) -> Vec<u8> {
    begin(8, state, Response::Default)
}
pub(super) fn decided_cancel(state: InlineState) -> Vec<u8> {
    begin(8, state, Response::DecidedCancel)
}
pub(super) fn released_user_word_info(state: InlineState) -> Vec<u8> {
    begin(8, state, Response::ReleasedUserWordInfo)
}
/// `ChangedString` or `ChangedStringUtf8`; the cursor is clamped to the text length.
pub(super) fn changed_string(text: &[u16], cursor: u32, state: InlineState, utf8: bool) -> Vec<u8> {
    let (max, response, _) = string_limit(utf8);
    let mut bytes = begin(24 + max, state, response);
    let at = write_string(&mut bytes, text, max, utf8);
    bytes[at..at + 8].fill(0xFF);
    let cursor = cursor.min(text.len() as u32);
    bytes[at + 8..at + 12].copy_from_slice(&cursor.to_le_bytes());
    bytes
}
/// `DecidedEnter` or `DecidedEnterUtf8`.
pub(super) fn decided_enter(text: &[u16], state: InlineState, utf8: bool) -> Vec<u8> {
    let (max, _, response) = string_limit(utf8);
    let mut bytes = begin(12 + max, state, response);
    write_string(&mut bytes, text, max, utf8);
    bytes
}

/// The foreground result: normal output `u32 result (0 accept, 1 otherwise) +
/// text` in 0x7D8 bytes, or interactive `u64 byte length + 8 + text` in 0x7D4
/// bytes. Text that does not fit is a host fault.
pub(super) fn foreground(
    text: &[u16],
    utf8: bool,
    accepted: bool,
    interactive: bool,
) -> Result<Vec<u8>, ServiceFault> {
    let encoded = encode(text, utf8);
    let (mut bytes, at) = if interactive {
        let mut bytes = vec![0; 0x7D4];
        bytes[..8].copy_from_slice(&(encoded.len() as u64 + 8).to_le_bytes());
        (bytes, 8)
    } else {
        let mut bytes = vec![0; 0x7D8];
        bytes[..4].copy_from_slice(&u32::from(!accepted).to_le_bytes());
        (bytes, 4)
    };
    bytes
        .get_mut(at..at + encoded.len())
        .ok_or_else(|| {
            wire::native(format!(
                "software keyboard text of {} bytes does not fit its result storage",
                encoded.len()
            ))
        })?
        .copy_from_slice(&encoded);
    Ok(bytes)
}
