//! Read-only NCA0/2/3 payloads, update composition and transformed sections.
//! Encoding and keys are supplied explicitly; integrity follows the caller’s policy.
use crate::read_into::{ReadBuffer, ReadInto};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    sync::{Arc, Mutex},
};
mod bucket;
mod budget;
mod compression;
pub(crate) mod crypto;
mod header;
mod integrity;
mod layers;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaEncoding {
    Encrypted,
    Decrypted,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegrityPolicy {
    Verify,
    Unchecked,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NcaVersion {
    Nca0,
    Nca0FixedKey,
    Nca0RsaOaep,
    Nca2,
    Nca3,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaSectionFormat {
    Pfs0,
    RomFs,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaSectionRole {
    Code,
    Data,
    Logo,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaDistributionType {
    Download,
    GameCard,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaContentType {
    Program,
    Meta,
    Control,
    Manual,
    Data,
    PublicData,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NcaKeyAreaIndex {
    Application,
    Ocean,
    System,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaEncryptionType {
    None,
    AesXts,
    AesCtr,
    AesCtrEx,
    Unsupported(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaHashType {
    None,
    Sha256,
    Ivfc,
    Unsupported(u8),
}

#[derive(Clone, Copy, Debug)]
pub struct NcaLimits {
    /// Maximum bucket metadata size or retained SHA hash-table size.
    pub max_hash_table_bytes: usize,
    /// Maximum integrity block or individual encoded/decoded compression-entry size.
    pub max_integrity_block_bytes: usize,
    /// Admitted reader state and fixed scratch, excluding caller-owned backing data.
    pub max_working_bytes: usize,
}
impl Default for NcaLimits {
    fn default() -> Self {
        Self {
            max_hash_table_bytes: 16 << 20,
            max_integrity_block_bytes: 1 << 20,
            max_working_bytes: 24 << 20,
        }
    }
}
/// Borrowed key material is never included in diagnostics.
#[derive(Clone, Copy)]
pub enum NcaSectionKeys<'a> {
    None,
    Nca0RsaOaep(&'a rsa::RsaPrivateKey),
    KeyAreaKey(&'a [u8; 16]),
    DecryptedTitleKey(&'a [u8; 16]),
    EncryptedTitleKey {
        title_key: &'a [u8; 16],
        title_kek: &'a [u8; 16],
    },
}
impl fmt::Debug for NcaSectionKeys<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::None => "None",
            Self::Nca0RsaOaep(_) => "Nca0RsaOaep([redacted])",
            Self::KeyAreaKey(_) => "KeyAreaKey([redacted])",
            Self::DecryptedTitleKey(_) => "DecryptedTitleKey([redacted])",
            Self::EncryptedTitleKey { .. } => "EncryptedTitleKey([redacted])",
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NcaInfo {
    pub(crate) version: NcaVersion,
    pub distribution_type: NcaDistributionType,
    pub content_type: NcaContentType,
    pub size: u64,
    pub program_id: u64,
    pub content_index: u32,
    pub sdk_version: u32,
    pub key_generation: u8,
    pub master_key_revision: u8,
    pub key_area_index: NcaKeyAreaIndex,
    pub rights_id: [u8; 16],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NcaSectionInfo {
    pub index: usize,
    /// None identifies a disabled slot; unsupported slots retain their extent.
    pub extent: Option<Range<u64>>,
    pub format: Option<NcaSectionFormat>,
    pub format_tag: u8,
    pub encryption: NcaEncryptionType,
    pub hash: NcaHashType,
    pub upper_counter: u64,
    pub has_patch: bool,
    pub has_sparse: bool,
    pub has_compression: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaKeyKind {
    Header,
    KeyArea,
    Title,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcaUnsupportedFeature {
    Format(u8),
    Encryption(u8),
    Hash(u8),
    Patch,
    Sparse,
    Compression,
}
#[derive(Debug)]
pub enum NcaError {
    Io(io::Error),
    Truncated,
    InvalidHeader,
    InvalidLayout,
    UnsupportedVersion(u8),
    UnsupportedFeature(NcaUnsupportedFeature),
    AbsentSection(usize),
    MissingKey(NcaKeyKind),
    IncompatibleKeyInput,
    HeaderDecryption,
    KeyAreaDecryption,
    FsHeaderHashMismatch(usize),
    IntegrityMismatch {
        section: usize,
        level: usize,
        block: u64,
    },
    OutOfRange,
    ResourceLimit,
    AllocationFailed,
    InvalidCompression,
    PoisonedSource,
}
impl fmt::Display for NcaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "NCA I/O: {error}"),
            Self::Truncated => f.write_str("NCA data is truncated"),
            Self::InvalidHeader => f.write_str("invalid NCA header"),
            Self::InvalidLayout => f.write_str("invalid NCA section layout"),
            Self::UnsupportedVersion(version) => write!(f, "unsupported NCA version {version}"),
            Self::UnsupportedFeature(feature) => match feature {
                NcaUnsupportedFeature::Format(value) => {
                    write!(f, "unsupported NCA section format {value}")
                }
                NcaUnsupportedFeature::Encryption(value) => {
                    write!(f, "unsupported NCA encryption type {value}")
                }
                NcaUnsupportedFeature::Hash(value) => {
                    write!(f, "unsupported NCA hash type {value}")
                }
                NcaUnsupportedFeature::Patch => f.write_str("unsupported NCA patch section"),
                NcaUnsupportedFeature::Sparse => f.write_str("unsupported NCA sparse section"),
                NcaUnsupportedFeature::Compression => {
                    f.write_str("unsupported NCA compressed section")
                }
            },
            Self::AbsentSection(section) => write!(f, "NCA section {section} is absent"),
            Self::MissingKey(kind) => f.write_str(match kind {
                NcaKeyKind::Header => "missing NCA header key",
                NcaKeyKind::KeyArea => "missing NCA key-area key",
                NcaKeyKind::Title => "missing NCA title key",
            }),
            Self::IncompatibleKeyInput => f.write_str("key input does not match NCA encryption"),
            Self::HeaderDecryption => f.write_str("could not decrypt NCA header"),
            Self::KeyAreaDecryption => f.write_str("could not decrypt NCA key area"),
            Self::FsHeaderHashMismatch(section) => {
                write!(
                    f,
                    "NCA filesystem header hash mismatch in section {section}"
                )
            }
            Self::IntegrityMismatch {
                section,
                level,
                block,
            } => write!(
                f,
                "NCA integrity mismatch in section {section}, level {level}, block {block}"
            ),
            Self::OutOfRange => f.write_str("read range exceeds NCA section size"),
            Self::ResourceLimit => f.write_str("NCA data exceeds configured resource limits"),
            Self::AllocationFailed => f.write_str("could not allocate NCA reader memory"),
            Self::InvalidCompression => f.write_str("invalid NCA compressed data"),
            Self::PoisonedSource => f.write_str("NCA source lock is poisoned"),
        }
    }
}
impl std::error::Error for NcaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}
impl From<io::Error> for NcaError {
    fn from(e: io::Error) -> Self {
        // Storage layers preserve typed content failures through the standard I/O boundary.
        if e.get_ref().is_some_and(|inner| inner.is::<NcaError>()) {
            return *e.into_inner().unwrap().downcast::<NcaError>().unwrap();
        }
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Self::Truncated
        } else {
            Self::Io(e)
        }
    }
}

pub struct NcaArchive<R> {
    source: Arc<Mutex<R>>,
    header: header::Header,
    encoding: NcaEncoding,
    limits: NcaLimits,
}
impl<R: Read + Seek> NcaArchive<R> {
    pub fn open(
        mut source: R,
        encoding: NcaEncoding,
        header_key: Option<&[u8; 32]>,
        limits: NcaLimits,
    ) -> Result<Self, NcaError> {
        let header = header::Header::read(&mut source, encoding, header_key, limits)?;
        Ok(Self {
            source: Arc::new(Mutex::new(source)),
            header,
            encoding,
            limits,
        })
    }
    pub fn info(&self) -> &NcaInfo {
        &self.header.info
    }
    pub fn sections(&self) -> impl ExactSizeIterator<Item = &NcaSectionInfo> {
        self.header.sections.iter()
    }
    pub fn section_index(&self, role: NcaSectionRole) -> Option<usize> {
        let i = match (self.info().content_type, role) {
            (NcaContentType::Program, NcaSectionRole::Code) => 0,
            (NcaContentType::Program, NcaSectionRole::Data) => 1,
            (NcaContentType::Program, NcaSectionRole::Logo) => 2,
            (_, NcaSectionRole::Data) => 0,
            _ => return None,
        };
        self.header.sections[i].extent.as_ref().map(|_| i)
    }
}

/// An independently owned filesystem-payload reader.
/// Verification checks the retained archive root, not a publisher signature.
/// Readers keep the source alive after the opener is dropped. Source access is
/// serialized; normal auto-traits allow transfer when the source is Send.
/// Seeking permits positions through i64::MAX, including beyond EOF.
pub struct NcaSectionReader<R> {
    source: layers::RawStorage<R>,
    compression: Option<compression::Compression>,
    index: usize,
    format: NcaSectionFormat,
    state: integrity::State,
    position: u64,
}
impl<R: Read + Seek> NcaArchive<R> {
    pub fn open_section(
        &self,
        index: usize,
        keys: NcaSectionKeys<'_>,
        integrity: IntegrityPolicy,
    ) -> Result<NcaSectionReader<R>, NcaError> {
        let mut budget =
            budget::WorkingBudget::new(self.limits, integrity::Layout::fixed_working_bytes::<R>())?;
        let source = layers::RawStorage::open(self, index, keys, &mut budget)?;
        self.finish_section(index, source, integrity, false)
    }
    /// Compose base and update raw views, then apply the update's integrity and compression metadata.
    /// Both sources and their key schedules outlive their archive openers.
    pub fn open_section_with_patch(
        &self,
        patch: &Self,
        index: usize,
        base_keys: NcaSectionKeys<'_>,
        patch_keys: NcaSectionKeys<'_>,
        integrity: IntegrityPolicy,
    ) -> Result<NcaSectionReader<R>, NcaError> {
        let mut budget = budget::WorkingBudget::new(
            patch.limits,
            integrity::Layout::fixed_working_bytes::<R>(),
        )?;
        let source = layers::RawStorage::open(patch, index, patch_keys, &mut budget)?;
        let base = if self
            .header
            .sections
            .get(index)
            .is_some_and(|s| s.extent.is_some())
        {
            if bucket::long(patch.header.fs_bytes(index), 0x108)? != 0 {
                budget.reserve(layers::RawStorage::<R>::base_ownership_bytes(), 0)?;
            }
            Some(layers::RawStorage::open(
                self,
                index,
                base_keys,
                &mut budget,
            )?)
        } else {
            None
        };
        let source = source.compose(
            base,
            patch.header.fs_bytes(index),
            patch.limits,
            &mut budget,
        )?;
        patch.finish_section(index, source, integrity, true)
    }
    fn finish_section(
        &self,
        index: usize,
        mut source: layers::RawStorage<R>,
        integrity: IntegrityPolicy,
        composed: bool,
    ) -> Result<NcaSectionReader<R>, NcaError> {
        let fs = *source.fs_header(&self.header, index);
        let mut section = header::section_metadata(index, &fs);
        let original = section.clone();
        section.extent = Some(0..source.len());
        let standalone_patch = !composed && original.encryption == NcaEncryptionType::AesCtrEx;
        let layout = if standalone_patch {
            integrity::Layout::raw(bucket::long(&fs, 0x100)?)
        } else {
            integrity::Layout::parse(&fs, &section, self.limits)?
        };
        let used = layout.check_budget::<R>(integrity, self.limits, source.memory_bytes())?;
        let mut budget = budget::WorkingBudget::new(self.limits, used)?;
        let mut state = integrity::State::allocate(layout, integrity)?;
        if integrity == IntegrityPolicy::Verify {
            state.initialize(&mut source, index)?;
        }
        let mut reader = NcaSectionReader {
            source,
            compression: None,
            index,
            format: section.format.ok_or(NcaError::InvalidLayout)?,
            state,
            position: 0,
        };
        if original.has_compression && !standalone_patch {
            reader.compression = Some(compression::Compression::from_fs(
                &mut reader,
                &fs,
                self.limits,
                &mut budget,
            )?);
        }
        reader.state.grow_cache(&mut budget)?;
        if reader.state.uses_unchecked_storage() {
            let allowance = budget.remaining();
            reader.source.configure_cache(&mut budget, allowance)?;
        }
        Ok(reader)
    }
}

impl<R: Read + Seek> Read for NcaSectionReader<R> {
    /// Returns at most one authenticated block, staged transfer, or compression mapping.
    /// A late unchecked failure returns its complete successful 512-byte prefix.
    /// An error with no prefix leaves the destination and logical cursor unchanged.
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        self.read_into(ReadBuffer::Owned(destination))
    }
}
impl<R: Read + Seek> ReadInto for NcaSectionReader<R> {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        if destination.is_empty() || self.position >= self.len() {
            return Ok(0);
        }
        let count = (self.len() - self.position)
            .min(
                self.stream_chunk_len(self.position)
                    .map_err(io::Error::other)? as u64,
            )
            .min(destination.len() as u64) as usize;
        let progress = self.read_exact_at_progress(self.position, destination.slice(..count));
        if progress.completed != 0 {
            self.position += progress.completed as u64;
            return Ok(progress.completed);
        }
        if let Some(error) = progress.error {
            let kind = match &error {
                NcaError::Io(error) => error.kind(),
                NcaError::Truncated => io::ErrorKind::UnexpectedEof,
                NcaError::IntegrityMismatch { .. } => io::ErrorKind::InvalidData,
                _ => io::ErrorKind::Other,
            };
            return Err(io::Error::new(kind, error));
        }
        Ok(0)
    }
}

impl<R: Read + Seek> Seek for NcaSectionReader<R> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(offset) => self.len().checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .filter(|position| *position <= i64::MAX as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, NcaError::OutOfRange))?;
        self.position = position;
        Ok(position)
    }
}
impl<R: Read + Seek> NcaSectionReader<R> {
    pub fn len(&self) -> u64 {
        self.compression
            .as_ref()
            .map_or(self.state.len(), |c| c.table.end)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn format(&self) -> NcaSectionFormat {
        self.format
    }
    fn stream_chunk_len(&self, offset: u64) -> Result<usize, NcaError> {
        if let Some(compression) = &self.compression {
            let (entry, end) = compression.table.at(offset)?;
            let remaining = usize::try_from(end - offset).map_err(|_| NcaError::ResourceLimit)?;
            Ok(if entry.kind == 0 {
                remaining.min(
                    self.state
                        .read_chunk_len(entry.physical + offset - entry.start),
                )
            } else {
                remaining
            })
        } else {
            Ok(self.state.read_chunk_len(offset))
        }
    }
    fn read_exact_at_progress(
        &mut self,
        offset: u64,
        destination: ReadBuffer<'_>,
    ) -> layers::ReadProgress {
        let mut completed = 0;
        let result = (|| {
            let end = offset
                .checked_add(destination.len() as u64)
                .ok_or(NcaError::OutOfRange)?;
            if end > self.len() {
                return Err(NcaError::OutOfRange);
            }
            if destination.is_empty() {
                return Ok(());
            }
            if self.compression.is_none() {
                let progress =
                    self.state
                        .read_progress(&mut self.source, self.index, offset, destination);
                completed = progress.completed;
                return progress.error.map_or(Ok(()), Err);
            }
            let mut at = offset;
            let mut output = destination;
            let mut written = 0;
            while written < output.len() {
                let compression = self.compression.as_ref().unwrap();
                let (entry, next) = compression.table.at(at)?;
                let n = (next - at).min((output.len() - written) as u64) as usize;
                let within = (at - entry.start) as usize;
                match entry.kind {
                    0 => {
                        let progress = self.state.read_progress(
                            &mut self.source,
                            self.index,
                            entry.physical + at - entry.start,
                            output.slice(written..written + n),
                        );
                        completed += progress.completed;
                        if let Some(error) = progress.error {
                            return Err(error);
                        }
                    }
                    1 => {
                        output.slice(written..written + n).fill(0)?;
                        completed += n;
                    }
                    3 => {
                        let compression = self.compression.as_mut().unwrap();
                        let decoded = compression.decoded_entry(entry, next, |at, data| {
                            self.state.read(&mut self.source, self.index, at, data)
                        })?;
                        output
                            .slice(written..written + n)
                            .write(&decoded[within..within + n])?;
                        completed += n;
                    }
                    _ => return Err(NcaError::InvalidCompression),
                }
                at += n as u64;
                written += n;
            }
            Ok(())
        })();
        layers::ReadProgress {
            completed,
            error: result.err(),
        }
    }
    fn read_storage_at(&mut self, offset: u64, destination: &mut [u8]) -> Result<(), NcaError> {
        if offset
            .checked_add(destination.len() as u64)
            .ok_or(NcaError::OutOfRange)?
            > self.state.len()
        {
            return Err(NcaError::OutOfRange);
        }
        self.state
            .read(&mut self.source, self.index, offset, destination)
    }
}
