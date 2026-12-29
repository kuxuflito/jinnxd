//! RomFS patches: byte writes to files of the laid-out RomFS, read from
//! `romfs_patches/<path>.toml` in enabled mods. The game's file is decoded,
//! changed and encoded again; nothing here knows what the bytes mean.

use crate::romfs::host_files;
use crate::{LOG_TARGET, Mod, ModError, eq_ignore_case, split_extension};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::ops::Range;

const PATCH_EXTENSION: &str = ".toml";

/// The patches of each patched RomFS path, in the order of their mods'
/// directory names.
pub(crate) type PatchesByPath = BTreeMap<String, Vec<FilePatch>>;

/// How the game stores a file. Another storage format is a new variant.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Encoding {
    /// The bytes as they are.
    None,
    /// A Zstandard stream without a dictionary.
    Zstd,
}

impl Encoding {
    fn decode(self, stored: &[u8]) -> io::Result<Vec<u8>> {
        match self {
            Self::None => Ok(stored.to_vec()),
            Self::Zstd => zstd::decode_all(stored),
        }
    }

    /// For `Zstd`, writes one frame with the content size in its header, at
    /// the library's default level.
    fn encode(self, decoded: Vec<u8>) -> io::Result<Vec<u8>> {
        match self {
            Self::None => Ok(decoded),
            Self::Zstd => zstd::bulk::compress(&decoded, zstd::DEFAULT_COMPRESSION_LEVEL),
        }
    }
}

/// A patch file as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchFile {
    encoding: Encoding,
    writes: Vec<WriteEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteEntry {
    offset: u64,
    original: String,
    bytes: String,
}

/// One write: `original` and `bytes` have the same nonzero length.
struct ByteWrite {
    offset: usize,
    original: Vec<u8>,
    bytes: Vec<u8>,
}

impl ByteWrite {
    fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.bytes.len()
    }
}

/// One mod's patch of one file; it has writes, and they do not overlap.
pub(crate) struct FilePatch {
    mod_name: String,
    encoding: Encoding,
    writes: Vec<ByteWrite>,
}

/// Why a patch file is not applied.
#[derive(Debug)]
enum Rejection {
    NotUtf8(std::str::Utf8Error),
    Parse(toml::de::Error),
    NoWrites,
    NotHex { offset: u64 },
    Length { offset: u64 },
    Overlap { offset: u64 },
    Decode(io::Error),
    Encode(io::Error),
    EncodingDiffers,
    OutsideFile { offset: u64 },
    OriginalDiffers { offset: u64 },
    Conflict { offset: u64, earlier: String },
    MissingFile,
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotUtf8(error) => write!(f, "the patch is not UTF-8 text: {error}"),
            Self::Parse(error) => write!(f, "malformed patch: {error}"),
            Self::NoWrites => f.write_str("the patch has no writes"),
            Self::NotHex { offset } => {
                write!(f, "the write at {offset:#x} has bytes that are not hex")
            }
            Self::Length { offset } => write!(
                f,
                "the write at {offset:#x} needs `original` and `bytes` of the same nonzero length"
            ),
            Self::Overlap { offset } => {
                write!(
                    f,
                    "the write at {offset:#x} overlaps another write of the patch"
                )
            }
            Self::Decode(error) => {
                write!(f, "the file does not decode with its encoding: {error}")
            }
            Self::Encode(error) => write!(f, "the patched file does not encode: {error}"),
            Self::EncodingDiffers => {
                f.write_str("its encoding differs from that of an applied patch of the file")
            }
            Self::OutsideFile { offset } => {
                write!(f, "the write at {offset:#x} lies outside the decoded file")
            }
            Self::OriginalDiffers { offset } => {
                write!(f, "the file's bytes at {offset:#x} differ from `original`")
            }
            Self::Conflict { offset, earlier } => {
                write!(
                    f,
                    "the write at {offset:#x} overlaps a write of '{earlier}'"
                )
            }
            Self::MissingFile => f.write_str("the RomFS has no such file"),
        }
    }
}

fn warn_skipped(mod_name: &str, path: &str, reason: &Rejection) {
    log::warn!(
        target: LOG_TARGET,
        "ApplyRomFsMods: Skipped the patch of '{path}' from '{mod_name}': {reason}"
    );
}

/// Reads the patch files of the enabled mods, in the order of the mods'
/// directory names so the result is the same on every host. An I/O failure
/// fails the layout, as it does for `romfs/` directories; a patch file that
/// is not UTF-8 or does not parse is skipped with a warning.
pub(crate) fn read_patches(mods: &[Mod]) -> Result<PatchesByPath, ModError> {
    let mut enabled: Vec<&Mod> = mods.iter().filter(|mod_| mod_.enabled).collect();
    enabled.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    let mut patches = PatchesByPath::new();
    for mod_ in enabled {
        let mut entries = Vec::new();
        host_files(&mod_.path, &mut String::new(), &mut entries)?;
        for (path, host, _) in entries {
            let (target, extension) = split_extension(&path);
            if !eq_ignore_case(PATCH_EXTENSION, extension) {
                log::warn!(
                    target: LOG_TARGET,
                    "ApplyRomFsMods: Ignored '{path}' from '{}': a patch file ends in {PATCH_EXTENSION}",
                    mod_.name
                );
                continue;
            }
            match parse_patch(&std::fs::read(&host)?) {
                Ok((encoding, writes)) => {
                    patches
                        .entry(target.to_owned())
                        .or_default()
                        .push(FilePatch {
                            mod_name: mod_.name.clone(),
                            encoding,
                            writes,
                        })
                }
                Err(reason) => warn_skipped(&mod_.name, target, &reason),
            }
        }
    }
    Ok(patches)
}

fn parse_patch(bytes: &[u8]) -> Result<(Encoding, Vec<ByteWrite>), Rejection> {
    let text = std::str::from_utf8(bytes).map_err(Rejection::NotUtf8)?;
    let patch: PatchFile = toml::from_str(text).map_err(Rejection::Parse)?;
    if patch.writes.is_empty() {
        return Err(Rejection::NoWrites);
    }
    let mut writes = patch
        .writes
        .into_iter()
        .map(|entry| {
            let offset = entry.offset;
            let original = hex(&entry.original).ok_or(Rejection::NotHex { offset })?;
            let bytes = hex(&entry.bytes).ok_or(Rejection::NotHex { offset })?;
            if bytes.is_empty() || bytes.len() != original.len() {
                return Err(Rejection::Length { offset });
            }
            let start = usize::try_from(offset)
                .ok()
                .filter(|start| start.checked_add(bytes.len()).is_some())
                .ok_or(Rejection::OutsideFile { offset })?;
            Ok(ByteWrite {
                offset: start,
                original,
                bytes,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    writes.sort_by_key(|write| write.offset);
    if let Some(pair) = writes
        .windows(2)
        .find(|pair| pair[1].offset < pair[0].range().end)
    {
        return Err(Rejection::Overlap {
            offset: pair[1].offset as u64,
        });
    }
    Ok((patch.encoding, writes))
}

/// Bytes from hex digit pairs; `None` for an odd count or a non-hex digit.
fn hex(text: &str) -> Option<Vec<u8>> {
    let digits = text.as_bytes();
    if !digits.len().is_multiple_of(2) {
        return None;
    }
    let digit = |byte: u8| char::from(byte).to_digit(16);
    digits
        .chunks_exact(2)
        .map(|pair| Some((digit(pair[0])? << 4 | digit(pair[1])?) as u8))
        .collect()
}

/// The file at `path` with every applicable patch written, encoded again, or
/// `None` when no patch applies. Until a patch applies, each patch decodes the
/// stored file with its own encoding; the first patch that applies fixes the
/// file's encoding for the patches after it. A patch applies whole or not at
/// all; each skipped patch logs a warning.
pub(crate) fn apply(path: &str, patches: &[FilePatch], stored: &[u8]) -> Option<Vec<u8>> {
    let mut decoded: Option<(Encoding, Vec<u8>)> = None;
    let mut written: Vec<(Range<usize>, &str)> = Vec::new();
    let mut applied: Vec<&FilePatch> = Vec::new();
    for patch in patches {
        match write_patch(patch, stored, &mut decoded, &written) {
            Ok(()) => {
                let name = patch.mod_name.as_str();
                written.extend(patch.writes.iter().map(|write| (write.range(), name)));
                applied.push(patch);
            }
            Err(reason) => warn_skipped(&patch.mod_name, path, &reason),
        }
    }
    let (encoding, file) = decoded.filter(|_| !applied.is_empty())?;
    match encoding.encode(file) {
        Ok(bytes) => {
            for patch in applied {
                log::info!(
                    target: LOG_TARGET,
                    "ApplyRomFsMods: Patched '{path}' from '{}' with {} write(s)",
                    patch.mod_name,
                    patch.writes.len()
                );
            }
            Some(bytes)
        }
        Err(error) => {
            let reason = Rejection::Encode(error);
            for patch in applied {
                warn_skipped(&patch.mod_name, path, &reason);
            }
            None
        }
    }
}

/// Decodes `stored` with the patch's encoding unless an applied patch fixed
/// the file's encoding, checks every write of `patch` against the decoded file
/// and the writes of applied patches, then writes them.
fn write_patch(
    patch: &FilePatch,
    stored: &[u8],
    decoded: &mut Option<(Encoding, Vec<u8>)>,
    written: &[(Range<usize>, &str)],
) -> Result<(), Rejection> {
    let file = match decoded {
        Some((encoding, file)) if *encoding == patch.encoding => file,
        Some(_) if !written.is_empty() => return Err(Rejection::EncodingDiffers),
        _ => {
            let file = patch.encoding.decode(stored).map_err(Rejection::Decode)?;
            &mut decoded.insert((patch.encoding, file)).1
        }
    };
    for write in &patch.writes {
        let range = write.range();
        let offset = write.offset as u64;
        if let Some((_, earlier)) = written
            .iter()
            .find(|(other, _)| other.start < range.end && range.start < other.end)
        {
            return Err(Rejection::Conflict {
                offset,
                earlier: (*earlier).to_owned(),
            });
        }
        let current = file
            .get(range.clone())
            .ok_or(Rejection::OutsideFile { offset })?;
        if current != write.original {
            return Err(Rejection::OriginalDiffers { offset });
        }
    }
    for write in &patch.writes {
        file[write.range()].copy_from_slice(&write.bytes);
    }
    Ok(())
}

/// Warns for each patch whose file no layer of the RomFS has.
pub(crate) fn warn_missing(patches: &PatchesByPath) {
    for (path, file_patches) in patches {
        for patch in file_patches {
            warn_skipped(&patch.mod_name, path, &Rejection::MissingFile);
        }
    }
}
