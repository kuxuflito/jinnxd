//! Packed PTC chunks. Unit blobs are skipped while the address index is loaded.
use super::{codec, hash, invalid, number};
use crate::dispatch::provider::Compatibility;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Arc,
};

const MAGIC: &[u8; 8] = b"UPPTCV2\0";
pub(super) const HEADER_SIZE: usize = 153;
pub(super) const INDEX_SIZE: usize = 66;
const MAX_PAYLOAD: usize = 64 << 20;
const MAX_TRANSFER_DICTIONARY: i64 = 1 << 20;
const MAX_TRANSFER_INDEX: i32 = 64 << 20;
pub(super) const MAX_TRANSFER_PAYLOAD: usize = MAX_PAYLOAD + (1 << 20);

#[derive(Clone, PartialEq, Eq)]
pub(in crate::dispatch) struct Identity([u8; 63]);
impl Identity {
    pub(in crate::dispatch) fn new(compatibility: &Compatibility, native_memory: bool) -> Self {
        let mut bytes = Vec::with_capacity(63);
        bytes.extend_from_slice(&compatibility.schema.to_le_bytes());
        bytes.push(u8::from(cfg!(target_endian = "little")));
        bytes.extend_from_slice(&compatibility.host_features.to_le_bytes());
        let mut compiler = (compatibility.host_abi.len() as u64).to_le_bytes().to_vec();
        compiler.extend_from_slice(compatibility.host_abi.as_bytes());
        compiler.extend_from_slice(&(compatibility.compiler.len() as u64).to_le_bytes());
        compiler.extend_from_slice(compatibility.compiler.as_bytes());
        bytes.extend_from_slice(&hash(&compiler));
        bytes.extend_from_slice(&[0; 16]);
        bytes.push(if native_memory { 2 } else { 0 });
        bytes.extend_from_slice(
            &(if cfg!(target_os = "windows") {
                8u32
            } else {
                2u32
            })
            .to_le_bytes(),
        );
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&0u64.to_le_bytes());
        Self(bytes.try_into().unwrap())
    }

    pub(super) fn stored(path: &Path) -> io::Result<Self> {
        let mut header = [0; HEADER_SIZE];
        File::open(path)?.read_exact(&mut header)?;
        if header[..8] != *MAGIC || hash(&header[..137]) != header[137..] {
            return Err(invalid("invalid translation cache header"));
        }
        Ok(Self(number(&header, 8)))
    }

    pub(super) fn transfer_key(&self) -> String {
        hash(&self.0)
            .iter()
            .fold(String::with_capacity(32), |mut output, byte| {
                use std::fmt::Write;
                write!(output, "{byte:02x}").expect("writing to a string");
                output
            })
    }
}
#[derive(Clone)]
pub(in crate::dispatch) struct Record {
    pub address: u64,
    pub guest_start: u64,
    pub guest_size: u64,
    pub hash: [u8; 16],
    pub high_quality: bool,
    pub code_length: usize,
    pub relocation_count: usize,
    pub payload: Vec<u8>,
}
#[derive(Clone, Debug)]
pub(in crate::dispatch) struct Location {
    pub guest_start: u64,
    pub guest_size: u64,
    pub hash: [u8; 16],
    pub high_quality: bool,
    pub codec: u8,
    pub code_length: usize,
    pub relocation_count: usize,
    pub offset: u64,
    pub compressed_length: usize,
    pub length: usize,
    pub generation: u64,
}
impl Location {
    fn encode(&self, address: u64, out: &mut Vec<u8>) {
        out.extend_from_slice(&address.to_le_bytes());
        out.extend_from_slice(&self.guest_start.to_le_bytes());
        out.extend_from_slice(&self.guest_size.to_le_bytes());
        out.extend_from_slice(&self.hash);
        out.extend_from_slice(&[u8::from(self.high_quality), self.codec]);
        out.extend_from_slice(&(self.code_length as i32).to_le_bytes());
        out.extend_from_slice(&(self.relocation_count as i32).to_le_bytes());
        out.extend_from_slice(&(self.offset as i64).to_le_bytes());
        out.extend_from_slice(&(self.compressed_length as i32).to_le_bytes());
        out.extend_from_slice(&(self.length as i32).to_le_bytes());
    }
    fn decode(
        bytes: &[u8],
        blob_length: u64,
        blob_start: u64,
        generation: u64,
    ) -> Option<(u64, Self)> {
        let code = i32::from_le_bytes(number(bytes, 42));
        let relocations = i32::from_le_bytes(number(bytes, 46));
        let offset = i64::from_le_bytes(number(bytes, 50));
        let compressed = i32::from_le_bytes(number(bytes, 58));
        let length = i32::from_le_bytes(number(bytes, 62));
        if code < 0
            || relocations < 0
            || offset < 0
            || compressed < 0
            || length < 0
            || length as usize > MAX_PAYLOAD
            || code > length
            || (offset as u64).checked_add(compressed as u64)? > blob_length
        {
            return None;
        }
        Some((
            u64::from_le_bytes(number(bytes, 0)),
            Self {
                guest_start: u64::from_le_bytes(number(bytes, 8)),
                guest_size: u64::from_le_bytes(number(bytes, 16)),
                hash: number(bytes, 24),
                high_quality: bytes[40] != 0,
                codec: bytes[41],
                code_length: code as usize,
                relocation_count: relocations as usize,
                offset: blob_start + offset as u64,
                compressed_length: compressed as usize,
                length: length as usize,
                generation,
            },
        ))
    }
}
#[derive(Default, Clone)]
pub(super) struct Loaded {
    pub locations: Vec<(u64, Location)>,
    pub dictionary: Option<Arc<[u8]>>,
    pub length: u64,
    pub chunks: usize,
    pub failed: bool,
}

pub(super) fn read(path: &Path, identity: &Identity, generation: u64) -> io::Result<Loaded> {
    read_file(path, identity, generation, Recovery::TruncateInvalidTail)
}

/// Indexes an immutable transfer without modifying it.
pub(super) fn read_verified(
    path: &Path,
    identity: &Identity,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<Loaded> {
    read_file(path, identity, 0, Recovery::RequireComplete(check))
}

/// Indexes the valid chunks of a cache of `identity` without modifying the file.
pub(super) fn read_valid_chunks(path: &Path, identity: &Identity) -> io::Result<Loaded> {
    read_file(path, identity, 0, Recovery::LeaveInvalidTail)
}

enum Recovery<'a> {
    TruncateInvalidTail,
    LeaveInvalidTail,
    RequireComplete(&'a dyn Fn() -> io::Result<()>),
}

fn read_file(
    path: &Path,
    identity: &Identity,
    generation: u64,
    recovery: Recovery<'_>,
) -> io::Result<Loaded> {
    let mut loaded = Loaded::default();
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(loaded),
        Err(error) => return Err(error),
    };
    let length = file.metadata()?.len();
    let mut identity_mismatch = false;
    while length - loaded.length >= HEADER_SIZE as u64 {
        let mut header = [0; HEADER_SIZE];
        file.read_exact(&mut header)?;
        let index_length = i32::from_le_bytes(number(&header, 93));
        let blob_length = i64::from_le_bytes(number(&header, 97));
        let count = i32::from_le_bytes(number(&header, 89));
        let remaining = length - loaded.length - HEADER_SIZE as u64;
        if header[..8] != *MAGIC
            || hash(&header[..137]) != header[137..]
            || index_length < 0
            || blob_length < 0
            || count < 0
            || index_length as u64 > remaining
            || blob_length as u64 > remaining - index_length as u64
        {
            break;
        }
        if header[8..71] != identity.0 {
            identity_mismatch = loaded.chunks == 0;
            break;
        }
        let dictionary_hash: [u8; 16] = number(&header, 73);
        match header[71] {
            2 => {
                if count != 0 || index_length != 0 {
                    break;
                }
                if let Recovery::RequireComplete(check) = recovery {
                    check()?;
                    if blob_length > MAX_TRANSFER_DICTIONARY || loaded.dictionary.is_some() {
                        break;
                    }
                }
                let mut dictionary = vec![0; blob_length as usize];
                file.read_exact(&mut dictionary)?;
                if hash(&dictionary) != header[121..137] || dictionary_hash != hash(&dictionary) {
                    break;
                }
                loaded.dictionary = Some(dictionary.into());
            }
            1 => {
                if index_length as u64 != count as u64 * INDEX_SIZE as u64 {
                    break;
                }
                if let Recovery::RequireComplete(check) = recovery {
                    check()?;
                    if index_length > MAX_TRANSFER_INDEX {
                        break;
                    }
                }
                if dictionary_hash != [0; 16]
                    && loaded
                        .dictionary
                        .as_ref()
                        .is_none_or(|dictionary| hash(dictionary) != dictionary_hash)
                {
                    break;
                }
                let mut index = vec![0; index_length as usize];
                file.read_exact(&mut index)?;
                if hash(&index) != header[105..121] {
                    break;
                }
                let blob_start = file.stream_position()?;
                let locations: Option<Vec<_>> = index
                    .chunks_exact(INDEX_SIZE)
                    .map(|bytes| {
                        Location::decode(bytes, blob_length as u64, blob_start, generation)
                    })
                    .collect();
                let Some(locations) = locations else {
                    break;
                };
                loaded.locations.extend(locations);
                file.seek(SeekFrom::Current(blob_length))?;
            }
            _ => break,
        }
        loaded.chunks += 1;
        loaded.length = file.stream_position()?;
    }
    drop(file);
    if matches!(recovery, Recovery::RequireComplete(_)) {
        if identity_mismatch || loaded.length != length {
            return Err(invalid("incomplete or incompatible translation cache"));
        }
        return Ok(loaded);
    }
    if matches!(recovery, Recovery::LeaveInvalidTail) {
        return Ok(loaded);
    }
    if identity_mismatch {
        fs::remove_file(path)?;
        log::info!(target: "Ptc", "Translation cache '{}' belongs to a different identity; deleted.", path.display());
    } else if loaded.length != length {
        match OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|file| file.set_len(loaded.length))
        {
            Ok(()) => {
                log::warn!(target: "Ptc", "Translation cache truncated from {length} to {} bytes (invalid tail).", loaded.length)
            }
            Err(error) => {
                loaded.failed = true;
                log::warn!(target: "Ptc", "Translation cache has an invalid tail after {} of {length} bytes but could not be truncated ({error}).", loaded.length);
            }
        }
    }
    Ok(loaded)
}
fn header(
    identity: &Identity,
    kind: u8,
    codec: u8,
    dictionary_hash: [u8; 16],
    index: &[u8],
    blob: &[u8],
    count: usize,
) -> Vec<u8> {
    let mut header = Vec::with_capacity(HEADER_SIZE);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&identity.0);
    header.extend_from_slice(&[kind, codec]);
    header.extend_from_slice(&dictionary_hash);
    header.extend_from_slice(&(count as i32).to_le_bytes());
    header.extend_from_slice(&(index.len() as i32).to_le_bytes());
    header.extend_from_slice(&(blob.len() as i64).to_le_bytes());
    header.extend_from_slice(&if index.is_empty() {
        [0; 16]
    } else {
        hash(index)
    });
    header.extend_from_slice(&hash(blob));
    header.extend_from_slice(&hash(&header));
    header
}
pub(super) fn append(
    path: &Path,
    identity: &Identity,
    records: &[Record],
    level: i32,
    dictionary: Option<&Arc<[u8]>>,
    generation: u64,
) -> io::Result<Vec<(u64, Location)>> {
    let mut blob = Vec::new();
    let mut index = Vec::with_capacity(records.len() * INDEX_SIZE);
    let mut locations = Vec::with_capacity(records.len());
    for record in records {
        if record.payload.len() > MAX_PAYLOAD
            || record.code_length > record.payload.len()
            || record.relocation_count > i32::MAX as usize
        {
            return Err(invalid("invalid translation cache unit"));
        }
        let (packed, codec) = codec::compress(&record.payload, level, dictionary)?;
        let location = Location {
            guest_start: record.guest_start,
            guest_size: record.guest_size,
            hash: record.hash,
            high_quality: record.high_quality,
            code_length: record.code_length,
            relocation_count: record.relocation_count,
            codec,
            offset: blob.len() as u64,
            compressed_length: packed.len(),
            length: record.payload.len(),
            generation,
        };
        location.encode(record.address, &mut index);
        locations.push((record.address, location));
        blob.extend_from_slice(&packed);
    }
    let header = header(
        identity,
        1,
        if dictionary.is_some() { 2 } else { 1 },
        dictionary.map_or([0; 16], |bytes| hash(bytes)),
        &index,
        &blob,
        records.len(),
    );
    let mut file = append_file(path)?;
    let start = file.seek(SeekFrom::End(0))?;
    file.write_all(&header)?;
    file.write_all(&index)?;
    file.write_all(&blob)?;
    for (_, location) in &mut locations {
        location.offset += start + HEADER_SIZE as u64 + index.len() as u64;
    }
    Ok(locations)
}
pub(super) fn append_dictionary(
    path: &Path,
    identity: &Identity,
    dictionary: &[u8],
) -> io::Result<()> {
    let mut file = append_file(path)?;
    file.write_all(&header(
        identity,
        2,
        0,
        hash(dictionary),
        &[],
        dictionary,
        0,
    ))?;
    file.write_all(dictionary)
}

fn append_file(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.append(true).create(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ);
    }
    options.open(path)
}
