//! NCZ: an NCA whose body is stored decrypted and zstd-compressed.
//!
//! The first [`NCA_HEADER_LENGTH`] bytes are the NCA's own leading bytes,
//! unchanged. A section table follows that says how each range of the rest of
//! the NCA is encrypted. Its sections follow each other without gaps; bytes
//! between the header and a first section that starts later are stored
//! unencrypted and have no entry. The body is the
//! decrypted NCA from [`NCA_HEADER_LENGTH`] to its end, either as one zstd
//! stream (solid) or as blocks of a fixed size that are each compressed or
//! stored (NCZBLOCK). Decompression encrypts each section again, so the output
//! is the original NCA byte for byte.
use crate::nca::{NcaError, crypto::Transform};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
};
use zeroize::Zeroizing;

/// Bytes at the start of an NCZ that are the NCA's first bytes, unchanged.
pub const NCA_HEADER_LENGTH: u64 = 0x4000;
const SECTION_MAGIC: &[u8; 8] = b"NCZSECTN";
const BLOCK_MAGIC: &[u8; 8] = b"NCZBLOCK";
const SECTION_ENTRY_LENGTH: usize = 0x40;
/// Bounds the memory read from the untrusted section table to 4 MiB of
/// 64-byte entries. A patch section has one entry per AES-CTR-EX counter
/// range, so the table is far longer than an NCA's four sections.
const MAX_SECTIONS: u64 = 1 << 16;
const BLOCK_VERSION: u8 = 2;
const BLOCK_TYPE: u8 = 1;
const BLOCK_EXPONENTS: std::ops::RangeInclusive<u8> = 14..=32;
/// Bounds the block size table to 16 MiB: a 64 GiB NCA at the smallest block size.
const MAX_BLOCKS: u64 = 1 << 22;
/// Section encryption types in the table; 2 (AES-XTS) is not used for NCA bodies.
const CRYPTO_NONE: u64 = 1;
const CRYPTO_CTR: u64 = 3;
const CRYPTO_CTR_EX: u64 = 4;
const CHUNK_LENGTH: usize = 1 << 20;

#[derive(Debug)]
pub enum NczError {
    Io(io::Error),
    /// The section table or block header is malformed or inconsistent.
    InvalidHeader,
    UnsupportedEncryption(u64),
    /// The body decompresses to more or fewer bytes than the sections cover.
    LengthMismatch,
}
impl fmt::Display for NczError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "NCZ I/O: {error}"),
            Self::InvalidHeader => f.write_str("invalid NCZ section table or block header"),
            Self::UnsupportedEncryption(value) => {
                write!(f, "unsupported NCZ section encryption type {value}")
            }
            Self::LengthMismatch => {
                f.write_str("NCZ body does not decompress to the length its sections cover")
            }
        }
    }
}
impl std::error::Error for NczError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}
impl From<io::Error> for NczError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
impl From<NcaError> for NczError {
    /// The CTR transform only fails for offsets past `i64::MAX`, which the
    /// section table check already rejects.
    fn from(_: NcaError) -> Self {
        Self::InvalidHeader
    }
}

enum Encryption {
    None,
    Ctr {
        key: Zeroizing<[u8; 16]>,
        upper: u64,
    },
}
struct Section {
    end: u64,
    encryption: Encryption,
}
enum Body {
    Solid,
    Blocks { size: u64, compressed: Vec<u32> },
}

/// The parsed tables of an NCZ; the body stays in the source until
/// [`NczHeader::decompress`].
pub struct NczHeader {
    sections: Vec<Section>,
    body: Body,
    body_offset: u64,
}
impl NczHeader {
    /// Reads the tables of the NCZ that starts at the source's offset 0.
    pub fn read(source: &mut (impl Read + Seek)) -> Result<Self, NczError> {
        source.seek(SeekFrom::Start(NCA_HEADER_LENGTH))?;
        let mut head = [0; 16];
        source.read_exact(&mut head)?;
        let count = u64_at(&head, 8);
        if &head[..8] != SECTION_MAGIC || count == 0 || count > MAX_SECTIONS {
            return Err(NczError::InvalidHeader);
        }
        let mut sections = Vec::with_capacity(count as usize + 1);
        let mut end = NCA_HEADER_LENGTH;
        for index in 0..count {
            let mut entry = [0; SECTION_ENTRY_LENGTH];
            source.read_exact(&mut entry)?;
            let offset = u64_at(&entry, 0);
            if index == 0 && offset > end {
                // The range before the first section is stored unencrypted.
                sections.push(Section {
                    end: offset,
                    encryption: Encryption::None,
                });
                end = offset;
            }
            let Some(section_end) = u64_at(&entry, 8)
                .checked_add(offset)
                .filter(|section_end| *section_end <= i64::MAX as u64)
            else {
                return Err(NczError::InvalidHeader);
            };
            if offset != end {
                return Err(NczError::InvalidHeader);
            }
            end = section_end;
            let encryption = match u64_at(&entry, 16) {
                CRYPTO_NONE => Encryption::None,
                CRYPTO_CTR | CRYPTO_CTR_EX => Encryption::Ctr {
                    key: Zeroizing::new(entry[0x20..0x30].try_into().unwrap()),
                    upper: u64::from_be_bytes(entry[0x30..0x38].try_into().unwrap()),
                },
                other => return Err(NczError::UnsupportedEncryption(other)),
            };
            sections.push(Section { end, encryption });
        }
        let body_offset = source.stream_position()?;
        let mut block_header = [0; 24];
        let body = match source.read_exact(&mut block_header) {
            Ok(()) if &block_header[..8] == BLOCK_MAGIC => {
                read_block_table(source, &block_header, end)?
            }
            Ok(()) => Body::Solid,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Body::Solid,
            Err(error) => return Err(error.into()),
        };
        let body_offset = match body {
            Body::Solid => body_offset,
            Body::Blocks { .. } => source.stream_position()?,
        };
        Ok(Self {
            sections,
            body,
            body_offset,
        })
    }
    /// The size of the NCA the NCZ decompresses to.
    pub fn nca_size(&self) -> u64 {
        self.sections.last().map_or(NCA_HEADER_LENGTH, |s| s.end)
    }
    /// Writes the original NCA to `destination` and returns its SHA-256.
    pub fn decompress(
        &self,
        source: impl Read + Seek,
        destination: &mut impl Write,
    ) -> Result<[u8; 32], NczError> {
        let mut source = BufReader::with_capacity(CHUNK_LENGTH, source);
        let mut output = Output {
            sections: &self.sections,
            index: 0,
            offset: 0,
            transform: None,
            hash: Sha256::new(),
            destination,
        };
        let mut chunk = vec![0; CHUNK_LENGTH];
        source.seek(SeekFrom::Start(0))?;
        copy(
            &mut (&mut source).take(NCA_HEADER_LENGTH),
            &mut chunk,
            &mut output,
        )?;
        if output.offset != NCA_HEADER_LENGTH {
            return Err(NczError::LengthMismatch);
        }
        source.seek(SeekFrom::Start(self.body_offset))?;
        match &self.body {
            Body::Solid => copy(
                &mut zstd::stream::read::Decoder::with_buffer(&mut source)?,
                &mut chunk,
                &mut output,
            )?,
            Body::Blocks { size, compressed } => {
                let mut context = zstd::zstd_safe::DCtx::create();
                for &length in compressed {
                    let stored = (self.nca_size() - output.offset).min(*size);
                    let block_end = output.offset + stored;
                    let mut block = (&mut source).take(length.into());
                    if u64::from(length) < stored {
                        let mut decoder =
                            zstd::stream::read::Decoder::with_context(block, &mut context);
                        copy(&mut decoder, &mut chunk, &mut output)?;
                    } else {
                        copy(&mut block, &mut chunk, &mut output)?;
                    }
                    if output.offset != block_end {
                        return Err(NczError::LengthMismatch);
                    }
                }
            }
        }
        if output.offset != self.nca_size() {
            return Err(NczError::LengthMismatch);
        }
        Ok(output.hash.finalize().into())
    }
}

fn read_block_table(
    source: &mut impl Read,
    header: &[u8; 24],
    nca_size: u64,
) -> Result<Body, NczError> {
    let exponent = header[11];
    let count = u64::from(u32::from_le_bytes(header[12..16].try_into().unwrap()));
    let body_length = u64_at(header, 16);
    if header[8] != BLOCK_VERSION
        || header[9] != BLOCK_TYPE
        || !BLOCK_EXPONENTS.contains(&exponent)
        || body_length != nca_size - NCA_HEADER_LENGTH
        || count != body_length.div_ceil(1 << exponent)
        || count > MAX_BLOCKS
    {
        return Err(NczError::InvalidHeader);
    }
    let mut table = vec![0; count as usize * 4];
    source.read_exact(&mut table)?;
    let size = 1u64 << exponent;
    let compressed: Vec<u32> = table
        .chunks_exact(4)
        .map(|length| u32::from_le_bytes(length.try_into().unwrap()))
        .collect();
    // A block is stored when compression would not make it smaller.
    if compressed.iter().any(|&length| u64::from(length) > size) {
        return Err(NczError::InvalidHeader);
    }
    Ok(Body::Blocks { size, compressed })
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// Reads `input` to its end and passes every byte to `output`.
fn copy(
    input: &mut impl Read,
    chunk: &mut [u8],
    output: &mut Output<'_, impl Write>,
) -> Result<(), NczError> {
    loop {
        match input.read(chunk) {
            Ok(0) => return Ok(()),
            Ok(count) => output.write(&mut chunk[..count])?,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
}

/// Encrypts decompressed bytes by section and writes them in NCA order.
struct Output<'a, W> {
    sections: &'a [Section],
    index: usize,
    offset: u64,
    transform: Option<Transform>,
    hash: Sha256,
    destination: &'a mut W,
}
impl<W: Write> Output<'_, W> {
    fn write(&mut self, mut bytes: &mut [u8]) -> Result<(), NczError> {
        while !bytes.is_empty() {
            let end = if self.offset < NCA_HEADER_LENGTH {
                NCA_HEADER_LENGTH
            } else {
                while self
                    .sections
                    .get(self.index)
                    .is_some_and(|section| section.end <= self.offset)
                {
                    self.index += 1;
                    self.transform = None;
                }
                let section = self
                    .sections
                    .get(self.index)
                    .ok_or(NczError::LengthMismatch)?;
                if self.transform.is_none()
                    && let Encryption::Ctr { key, upper } = &section.encryption
                {
                    self.transform = Some(Transform::new_ctr(key, *upper));
                }
                section.end
            };
            let length = bytes.len().min((end - self.offset) as usize);
            let (part, rest) = bytes.split_at_mut(length);
            if self.offset >= NCA_HEADER_LENGTH
                && let Some(transform) = &mut self.transform
            {
                transform.ctr(self.offset, part)?;
            }
            self.hash.update(&*part);
            self.destination.write_all(part)?;
            self.offset += length as u64;
            bytes = rest;
        }
        Ok(())
    }
}
