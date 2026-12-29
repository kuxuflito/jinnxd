//! Shader discovery in ZIP and ZIP64 archives.
//!
//! The `zip` crate reads the archive structure; entries are taken raw and decoded here, because
//! game archives use codecs the crate does not decode in this workspace: Zstandard frames that
//! need the game's dictionaries, and Store entries whose compressed size is below their size,
//! which hold a sequence of length-prefixed LZ4 blocks. Entries with unknown or unhelpful names
//! are sniffed by their leading bytes before their whole payload is read.
use super::{
    containers::decompress,
    scanner::{ShaderScanner, has_shader_or_container_magic, is_ignored_media_or_text, u16_at},
};
use std::{
    collections::BTreeMap,
    io::{Read, Seek},
};
use zip::{CompressionMethod, ZipArchive, read::ZipFile};

const EOCD_SIGNATURE: [u8; 4] = *b"PK\x05\x06";
/// The bytes of an end-of-central-directory record without its comment.
const EOCD_BYTES: usize = 22;
/// The compressed bytes read to sniff an entry.
const SNIFF_BYTES: u64 = 64;
/// The decoded bytes the magic check looks at.
const SNIFF_DECODED_BYTES: usize = 16;
/// The bytes of the length that precedes each LZ4 block of a Store entry.
const LZ4_BLOCK_LENGTH_BYTES: usize = 4;

/// How an entry's raw bytes decode.
#[derive(Clone, Copy)]
enum EntryCodec {
    Stored,
    /// Length-prefixed LZ4 blocks in an entry marked Store.
    Lz4Blocks,
    Deflate,
    Zstd,
}

impl EntryCodec {
    fn of<R: Read>(entry: &ZipFile<'_, R>) -> Option<Self> {
        let method = entry.compression();
        if method == CompressionMethod::STORE {
            match entry.compressed_size().cmp(&entry.size()) {
                std::cmp::Ordering::Equal => Some(Self::Stored),
                std::cmp::Ordering::Less => Some(Self::Lz4Blocks),
                std::cmp::Ordering::Greater => None,
            }
        } else if method == CompressionMethod::DEFLATE {
            Some(Self::Deflate)
        } else if method == CompressionMethod::ZSTD {
            Some(Self::Zstd)
        } else {
            None
        }
    }
}

/// Whether `tail` (at least the last 22 bytes of a stream) ends in a ZIP EOCD record.
pub(super) fn has_zip_eocd(tail: &[u8]) -> bool {
    let Some(last) = tail.len().checked_sub(EOCD_BYTES) else {
        return false;
    };
    (0..=last).rev().any(|at| {
        tail[at..at + 4] == EOCD_SIGNATURE
            && u16_at(tail, at + 20)
                .is_some_and(|comment| at + EOCD_BYTES + usize::from(comment) == tail.len())
    })
}

/// Streams a ZIP or ZIP64 archive and passes shader-bearing or container entries to `visit`.
/// Entries that are encrypted, too large or do not decode are skipped.
pub(super) fn read_zip(
    stream: &mut (impl Read + Seek),
    dictionaries: &BTreeMap<u32, Vec<u8>>,
    max_file_bytes: usize,
    mut visit: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut archive = ZipArchive::new(stream)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index_raw(index)?;
        let Some(codec) = EntryCodec::of(&entry) else {
            continue;
        };
        if entry.encrypted()
            || entry.is_dir()
            || entry.compressed_size() == 0
            || entry.size() == 0
            || entry.size() > max_file_bytes as u64
            || entry.compressed_size() > max_file_bytes as u64
        {
            continue;
        }
        let size = entry.size() as usize;
        let (known_candidate, ignored) = {
            let name = String::from_utf8_lossy(entry.name_raw());
            (
                ShaderScanner::is_candidate(&name),
                is_ignored_media_or_text(&name),
            )
        };
        if !known_candidate && (ignored || !sniff(&mut entry, codec, size)?) {
            continue;
        }
        drop(entry);
        let mut raw = Vec::new();
        archive.by_index_raw(index)?.read_to_end(&mut raw)?;
        if let Some(payload) = decode(codec, raw, size, dictionaries, max_file_bytes) {
            visit(&payload)?;
        }
    }
    Ok(())
}

/// Whether the decoded start of `entry` holds shader or container magic.
fn sniff<R: Read>(
    entry: &mut ZipFile<'_, R>,
    codec: EntryCodec,
    size: usize,
) -> std::io::Result<bool> {
    let mut head = Vec::new();
    let mut decoded = [0u8; SNIFF_DECODED_BYTES];
    let decoded_bytes = match codec {
        EntryCodec::Lz4Blocks => return sniff_lz4_blocks(entry, size),
        EntryCodec::Stored => {
            entry.take(SNIFF_BYTES).read_to_end(&mut head)?;
            return Ok(has_shader_or_container_magic(&head));
        }
        EntryCodec::Deflate => {
            entry.take(SNIFF_BYTES).read_to_end(&mut head)?;
            flate2::read::DeflateDecoder::new(head.as_slice()).read(&mut decoded)
        }
        EntryCodec::Zstd => {
            entry.take(SNIFF_BYTES).read_to_end(&mut head)?;
            ruzstd::decoding::StreamingDecoder::new(head.as_slice())
                .map_err(|_| std::io::ErrorKind::InvalidData.into())
                .and_then(|mut decoder| decoder.read(&mut decoded))
        }
    };
    // The sniffed bytes are a cut-off stream, so a decode error only means the entry is not
    // looked at further.
    Ok(decoded_bytes
        .is_ok_and(|bytes| bytes >= 4 && has_shader_or_container_magic(&decoded[..bytes])))
}

/// Sniffs the first LZ4 block, which decodes whole: an LZ4 block cannot be decoded in part.
fn sniff_lz4_blocks<R: Read>(entry: &mut ZipFile<'_, R>, size: usize) -> std::io::Result<bool> {
    let compressed = entry.compressed_size();
    let Some(after_length) = compressed.checked_sub(LZ4_BLOCK_LENGTH_BYTES as u64) else {
        return Ok(false);
    };
    let mut length = [0u8; LZ4_BLOCK_LENGTH_BYTES];
    entry.read_exact(&mut length)?;
    let block_bytes = u64::from(u32::from_le_bytes(length));
    if block_bytes == 0 || block_bytes > after_length {
        return Ok(false);
    }
    let mut block = Vec::new();
    entry.take(block_bytes).read_to_end(&mut block)?;
    // One LZ4 block decodes to at most 255 bytes per input byte.
    let capacity =
        usize::try_from(block_bytes.saturating_mul(255)).map_or(size, |most| most.min(size));
    let mut decoded = vec![0; capacity];
    Ok(
        lz4_flex::block::decompress_into(&block, &mut decoded).is_ok_and(|written| {
            has_shader_or_container_magic(&decoded[..written.min(SNIFF_DECODED_BYTES)])
        }),
    )
}

/// Decodes an entry's raw bytes into its `size` bytes; `None` when they do not decode.
fn decode(
    codec: EntryCodec,
    raw: Vec<u8>,
    size: usize,
    dictionaries: &BTreeMap<u32, Vec<u8>>,
    max_file_bytes: usize,
) -> Option<Vec<u8>> {
    match codec {
        EntryCodec::Stored => Some(raw),
        EntryCodec::Lz4Blocks => lz4_blocks(&raw, size),
        EntryCodec::Deflate => {
            let mut output = Vec::with_capacity(size);
            flate2::read::DeflateDecoder::new(raw.as_slice())
                .take(max_file_bytes as u64 + 1)
                .read_to_end(&mut output)
                .ok()?;
            (output.len() <= max_file_bytes).then_some(output)
        }
        EntryCodec::Zstd => decompress(&raw, dictionaries, max_file_bytes).ok(),
    }
}

/// Decodes a sequence of `[u32 block bytes][LZ4 block]` that decodes to `size` bytes. A block's
/// matches may reach into the blocks before it.
fn lz4_blocks(mut source: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut output = vec![0u8; size];
    let mut written = 0;
    while !source.is_empty() {
        let (length, rest) = source.split_at_checked(LZ4_BLOCK_LENGTH_BYTES)?;
        let length = usize::try_from(u32::from_le_bytes(length.try_into().ok()?)).ok()?;
        if length == 0 {
            return None;
        }
        let (block, rest) = rest.split_at_checked(length)?;
        let (history, free) = output.split_at_mut(written);
        written += lz4_flex::block::decompress_into_with_dict(block, free, history).ok()?;
        source = rest;
    }
    (written == size).then_some(output)
}
