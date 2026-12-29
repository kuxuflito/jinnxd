//! Bounded record parsing and immutable publication bytes.
use super::{FORMAT, HEADER, MAGIC, Record};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    sync::{Arc, OnceLock},
};

/// Retaining the handle prevents native file identifiers from being reused
/// while an observation can still authorize removal.
pub(super) struct FileIdentity {
    _file: File,
    #[cfg(unix)]
    id: (u64, u64),
    #[cfg(windows)]
    id: (u64, [u8; 16]),
}
impl FileIdentity {
    pub fn capture(file: File) -> io::Result<Self> {
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            let metadata = file.metadata()?;
            (metadata.dev(), metadata.ino())
        };
        #[cfg(windows)]
        let id = {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Storage::FileSystem::{
                FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
            };
            let mut info = FILE_ID_INFO::default();
            let queried = unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    FileIdInfo,
                    (&mut info as *mut FILE_ID_INFO).cast(),
                    std::mem::size_of::<FILE_ID_INFO>() as u32,
                )
            };
            if queried == 0 {
                return Err(io::Error::last_os_error());
            }
            (info.VolumeSerialNumber, info.FileId.Identifier)
        };
        #[cfg(not(any(unix, windows)))]
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "shader cache file identity",
        ));
        #[cfg(any(unix, windows))]
        Ok(Self { _file: file, id })
    }
}

/// Pending observations share the writer's actual publication identity. A
/// skipped or failed write never authorizes removing an existing file.
pub(super) type Publication = Arc<OnceLock<FileIdentity>>;

/// Header/length identify intended content; the retained native identity
/// distinguishes that observed publication from an identical-content repair.
#[derive(Clone)]
pub(super) struct Version {
    size: u64,
    header: Vec<u8>,
    publication: Publication,
}
impl Version {
    pub fn of(record: &Record, publication: Publication) -> Self {
        let bytes = encode_header(record);
        Self {
            size: (HEADER + record.key.len() + record.payload.len()) as u64,
            header: bytes,
            publication,
        }
    }
    pub fn read(file: &mut File) -> io::Result<Self> {
        let size = file.metadata()?.len();
        let publication = Arc::new(OnceLock::new());
        if let Ok(identity) = file.try_clone().and_then(FileIdentity::capture) {
            let _ = publication.set(identity);
        }
        let mut header = Vec::with_capacity(HEADER);
        file.take(HEADER as u64).read_to_end(&mut header)?;
        Ok(Self {
            size,
            header,
            publication,
        })
    }
    /// Validated content identity for an in-memory specialization footprint.
    /// This does not authorize publication replacement or removal.
    pub fn content_stamp(&self) -> Option<[u8; HEADER]> {
        self.lengths()?;
        self.header.as_slice().try_into().ok()
    }
    /// The generator version of a well-formed record.
    pub(super) fn generator(&self) -> Option<u32> {
        self.lengths().map(|(generator, ..)| generator)
    }
    pub fn matches(&self, current: &Self) -> bool {
        self.size == current.size
            && self.header == current.header
            && self
                .publication
                .get()
                .zip(current.publication.get())
                .is_some_and(|(observed, current)| observed.id == current.id)
    }
    fn lengths(&self) -> Option<(u32, usize, usize)> {
        let size = usize::try_from(self.size).ok()?;
        if size < HEADER || self.header.len() != HEADER || &self.header[..8] != MAGIC {
            return None;
        }
        let word = |offset| u32::from_le_bytes(self.header[offset..offset + 4].try_into().unwrap());
        if word(8) != FORMAT {
            return None;
        }
        let key = word(16) as usize;
        let payload = word(20) as usize;
        if HEADER.checked_add(key)?.checked_add(payload)? != size {
            return None;
        }
        Some((word(12), key, payload))
    }
}

/// Check only a persisted record's content stamp without retaining a handle or
/// allocating publication/version state. Selected payloads use read().
pub(super) fn read_content_stamp(file: &mut File) -> Option<[u8; HEADER]> {
    let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
    let mut header = [0; HEADER];
    file.read_exact(&mut header).ok()?;
    let word = |offset| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
    if &header[..8] != MAGIC
        || word(8) != FORMAT
        || HEADER
            .checked_add(word(16) as usize)?
            .checked_add(word(20) as usize)?
            != size
    {
        return None;
    }
    Some(header)
}

pub(super) fn read_key(file: &mut File) -> Option<Vec<u8>> {
    let version = Version::read(file).ok()?;
    let (_, length, _) = version.lengths()?;
    let mut key = vec![0; length];
    file.read_exact(&mut key).ok()?;
    Some(key)
}

/// Only a key and a bounded checksum buffer are allocated by startup iteration.
pub(super) fn read_capture(file: &mut File) -> (Option<Version>, Option<Vec<u8>>) {
    let Ok(version) = Version::read(file) else {
        return (None, None);
    };
    let mut parse = || -> Option<Vec<u8>> {
        let (_, length, payload) = version.lengths()?;
        let mut key = vec![0; length];
        file.read_exact(&mut key).ok()?;
        let mut hash = Sha256::new();
        hash.update(&key);
        let mut remaining = payload;
        let mut buffer = [0; 8192];
        while remaining != 0 {
            let count = remaining.min(buffer.len());
            file.read_exact(&mut buffer[..count]).ok()?;
            hash.update(&buffer[..count]);
            remaining -= count;
        }
        let mut extra = [0];
        if file.read(&mut extra).ok()? != 0 || hash.finalize().as_slice() != &version.header[24..] {
            return None;
        }
        Some(key)
    };
    let key = parse();
    (Some(version), key)
}

pub(super) fn read(file: &mut File) -> (Option<Version>, Option<Record>) {
    let Ok(version) = Version::read(file) else {
        return (None, None);
    };
    let mut parse = || -> Option<Record> {
        let (generator, key, payload) = version.lengths()?;
        let mut data = vec![0; key + payload];
        file.read_exact(&mut data).ok()?;
        let mut extra = [0];
        if file.read(&mut extra).ok()? != 0
            || Sha256::digest(&data).as_slice() != &version.header[24..]
        {
            return None;
        }
        Some(Record {
            generator,
            key: data[..key].to_vec(),
            payload: data[key..].to_vec(),
        })
    };
    let record = parse();
    (Some(version), record)
}

/// The record in `bytes`, all of them; none when it is damaged.
pub(super) fn decode(bytes: &[u8]) -> Option<Record> {
    let (header, data) = bytes.split_at_checked(HEADER)?;
    let version = Version {
        size: bytes.len() as u64,
        header: header.to_vec(),
        publication: Publication::default(),
    };
    let (generator, key, _) = version.lengths()?;
    if Sha256::digest(data).as_slice() != &header[24..] {
        return None;
    }
    let (key, payload) = data.split_at(key);
    Some(Record {
        generator,
        key: key.to_vec(),
        payload: payload.to_vec(),
    })
}

/// Whether the key and payload sizes fit the header's u32 fields.
pub(super) fn fits(record: &Record) -> bool {
    u32::try_from(record.key.len()).is_ok() && u32::try_from(record.payload.len()).is_ok()
}
pub(super) fn encode(record: &Record) -> Option<Vec<u8>> {
    if !fits(record) {
        return None;
    }
    let size = HEADER
        .checked_add(record.key.len())?
        .checked_add(record.payload.len())?;
    let mut bytes = Vec::with_capacity(size);
    bytes.extend_from_slice(&encode_header(record));
    bytes.extend_from_slice(&record.key);
    bytes.extend_from_slice(&record.payload);
    Some(bytes)
}
fn encode_header(record: &Record) -> Vec<u8> {
    let mut header = Vec::with_capacity(HEADER);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&FORMAT.to_le_bytes());
    header.extend_from_slice(&record.generator.to_le_bytes());
    header.extend_from_slice(&(record.key.len() as u32).to_le_bytes());
    header.extend_from_slice(&(record.payload.len() as u32).to_le_bytes());
    let mut hash = Sha256::new();
    hash.update(&record.key);
    hash.update(&record.payload);
    header.extend_from_slice(&hash.finalize());
    header
}
