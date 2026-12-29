//! Stores prepared programs and failures so static prewarm work resumes
//! across sessions.
use super::{
    PreparedProgram, RECORD_TRANSFER_LIMIT, Record, ShaderDiskCache, digest, record, record_files,
};
use crate::{Error, Result};
use jinnxd_shader::{
    CompilationInput, ComputeState, GRAPHICS_HEADER_WORDS, Stage, StageCapture, StageParameters,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{Arc, Mutex, MutexGuard},
};

/// The store's own file in the prewarm record directory.
pub(super) const STORE_FILE: &str = "store.bin";
const MAGIC: &[u8; 4] = b"JPW1";
const VERSION: u32 = 6;
/// Magic, version, shader generator version, a reserved word, the static
/// programs file's identity, the driver key and the translation key.
const HEADER: usize = 104;
const IDENTITY_OFFSET: usize = 16;
const DRIVER_KEY_OFFSET: usize = 24;
/// The translation key of the device the programs were prepared for, as the
/// 64 hexadecimal digits of its SHA-256 digest.
const TRANSLATION_KEY_OFFSET: usize = 40;
/// The identity of a store whose programs come from no static programs file.
const NO_IDENTITY: u64 = 0;
/// Kind, flags, two reserved bytes, and the 64-bit program identifier.
const RECORD_HEADER: usize = 12;
const KIND_PROGRAM: u8 = 1;
const KIND_FAILURE: u8 = 2;
/// A program made when the game created it. Its identifier comes from its record's name, so it
/// holds for every static programs file.
const KIND_CREATED: u8 = 3;
/// The compression level of the record files: on 903 programs of Ocarina of Time it leaves 38 %
/// of their size, and level 3 does not make them smaller.
const COMPRESSION_LEVEL: i32 = 1;
/// A program record's flag for a stored code key.
const HAS_CODE_KEY: u8 = 1;

const MAX_INDEX_BYTES: u64 = 64 << 20;
/// The most bytes of one index record. A larger size field is damage.
const MAX_INDEX_RECORD_BYTES: usize = 4096;

struct IndexRecord<'a> {
    kind: u8,
    id: u64,
    key: Option<CodeKey>,
    name: Option<&'a str>,
    bytes: &'a [u8],
}

fn index_records<'a>(
    bytes: &'a [u8],
    generator: u32,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<Option<(Vec<IndexRecord<'a>>, bool)>> {
    if bytes.len() < HEADER
        || !bytes.starts_with(MAGIC)
        || u32_at(bytes, 4) != VERSION
        || u32_at(bytes, 8) != generator
    {
        return Ok(None);
    }
    let mut remaining = &bytes[HEADER..];
    let mut records = Vec::new();
    while let Some((record, next)) = index_record(remaining) {
        check()?;
        records.push(record);
        remaining = next;
    }
    Ok(Some((records, remaining.is_empty())))
}

fn index_record(bytes: &[u8]) -> Option<(IndexRecord<'_>, &[u8])> {
    let (size, following) = bytes.split_at_checked(4)?;
    let size = u32_at(size, 0) as usize;
    if !(RECORD_HEADER..=MAX_INDEX_RECORD_BYTES).contains(&size) {
        return None;
    }
    let (record, next) = following.split_at_checked(size)?;
    let mut body = &record[RECORD_HEADER..];
    let mut key = None;
    let name = match record[0] {
        KIND_PROGRAM | KIND_CREATED => {
            if record[1] & HAS_CODE_KEY != 0 {
                let (decoded, rest) = CodeKey::decode(body)?;
                key = Some(decoded);
                body = rest;
            }
            Some(
                std::str::from_utf8(body)
                    .ok()
                    .filter(|name| record_name(name))?,
            )
        }
        KIND_FAILURE => {
            std::str::from_utf8(body).ok()?;
            None
        }
        _ => return None,
    };
    Some((
        IndexRecord {
            kind: record[0],
            id: u64_at(record, 4),
            key,
            name,
            bytes: &bytes[..4 + size],
        },
        next,
    ))
}

fn read_index(file: fs::File) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(MAX_INDEX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prewarm store exceeds its size limit",
        ));
    }
    Ok(bytes)
}

pub(super) fn validate_index(
    file: fs::File,
    generator: u32,
    expected_input: Option<u64>,
    contains: impl Fn(&str) -> bool,
) -> io::Result<bool> {
    let bytes = read_index(file)?;
    Ok(
        index_records(&bytes, generator, &|| Ok(()))?.is_some_and(|(records, complete)| {
            complete
                && expected_input.is_none_or(|identity| u64_at(&bytes, IDENTITY_OFFSET) == identity)
                && records
                    .iter()
                    .all(|record| record.name.is_none_or(&contains))
        }),
    )
}

/// The static programs file identity of the prewarm store index at `path`, or `None` for an
/// index of another version, shorter than its header or without programs of such a file.
pub fn prewarm_input_identity(path: &Path) -> io::Result<Option<u64>> {
    let mut header = Vec::with_capacity(HEADER);
    fs::File::open(path)?
        .take(HEADER as u64)
        .read_to_end(&mut header)?;
    Ok(
        (header.len() == HEADER && header.starts_with(MAGIC) && u32_at(&header, 4) == VERSION)
            .then(|| u64_at(&header, IDENTITY_OFFSET))
            .filter(|&identity| identity != NO_IDENTITY),
    )
}

/// Adds complete records to an idle prewarm store. Of a store of other static input, only the
/// programs made when the game created them stay.
/// The caller holds the program's cache lock until the new index is published.
/// A failed checkpoint leaves the existing index readable.
pub fn merge_prewarm_store(
    destination: &Path,
    incoming: &Path,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<bool> {
    check()?;
    let local_index = destination.join(STORE_FILE);
    let local = match fs::File::open(&local_index) {
        Ok(file) => read_index(file)?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error),
    };
    check()?;
    let supplied = read_index(fs::File::open(incoming.join(STORE_FILE))?)?;
    let generator = jinnxd_shader::GENERATOR_VERSION;
    let Some((incoming_records, true)) = index_records(&supplied, generator, check)? else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid incoming prewarm index",
        ));
    };
    let retained = index_records(&local, generator, check)?.filter(|_| {
        local[TRANSLATION_KEY_OFFSET..HEADER] == supplied[TRANSLATION_KEY_OFFSET..HEADER]
    });
    let (mut local_records, mut complete) = retained.unwrap_or((Vec::new(), false));
    if complete && u64_at(&local, IDENTITY_OFFSET) != u64_at(&supplied, IDENTITY_OFFSET) {
        local_records.retain(|record| record.kind == KIND_CREATED);
        complete = false;
    }
    let mut changed = !complete;
    let mut merged = BTreeMap::<_, BTreeMap<_, _>>::new();
    for record in local_records {
        check()?;
        if record
            .name
            .is_none_or(|name| destination.join(name).is_file())
        {
            merged
                .entry(record.id)
                .or_default()
                .insert(record.name, record);
        } else {
            changed = true;
        }
    }
    for record in incoming_records {
        check()?;
        let variants = merged.entry(record.id).or_default();
        if let Some(name) = record.name {
            if variants.contains_key(&Some(name)) {
                continue;
            }
            let path = destination.join(name);
            if !path.is_file() {
                fs::rename(incoming.join(name), &path)?;
            }
            variants.remove(&None);
        } else if !variants.is_empty() {
            continue;
        }
        variants.insert(record.name, record);
        changed = true;
    }
    if !changed {
        return Ok(false);
    }
    let temporary = incoming.join("merged-store.bin");
    let mut output = fs::File::create(&temporary)?;
    let mut header = supplied[..HEADER].to_vec();
    header[DRIVER_KEY_OFFSET..TRANSLATION_KEY_OFFSET].fill(0);
    output.write_all(&header)?;
    for record in merged.into_values().flat_map(BTreeMap::into_values) {
        check()?;
        output.write_all(record.bytes)?;
    }
    output.sync_all()?;
    drop(output);
    check()?;
    fs::rename(temporary, local_index)?;
    Ok(true)
}

/// One append-only file beside prepared program records.
pub struct PrewarmStore {
    cache: Arc<ShaderDiskCache>,
    state: Mutex<StoreState>,
}
struct StoreState {
    file: fs::File,
    end: u64,
    programs: Vec<StoredProgram>,
    /// The record file of each of `programs`.
    names: HashSet<String>,
    processed: HashSet<u64>,
    failures: usize,
    driver: [u8; 16],
}
/// A prepared program, its code key and the file name of its
/// capture/translation record.
#[derive(Clone, Debug)]
pub struct StoredProgram {
    id: u64,
    key: Option<CodeKey>,
    file_name: String,
}
impl StoredProgram {
    /// The code a launch must have to use this program; `None` for an incomplete group.
    pub fn key(&self) -> Option<&CodeKey> {
        self.key.as_ref()
    }
    /// The name of its record.
    pub fn name(&self) -> &str {
        self.file_name
            .strip_suffix(".cache")
            .unwrap_or(&self.file_name)
    }
    /// The index record's bytes after its header.
    fn index_text(&self) -> (u8, Vec<u8>) {
        let mut text = Vec::with_capacity(256 + self.file_name.len());
        if let Some(key) = &self.key {
            key.encode(&mut text);
        }
        text.extend_from_slice(self.file_name.as_bytes());
        let flags = if self.key.is_some() { HAS_CODE_KEY } else { 0 };
        (flags, text)
    }
}

/// Index key for `Prewarmer` lookups: ordered `(Stage, StageHead)` entries for
/// primary stages followed by vertex A when present.
pub type ProgramLookupKey = Box<[(Stage, StageHead)]>;

/// The stage metadata matched at lookup before reading full code digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageHead {
    Compute(ComputeState),
    Graphics([u64; GRAPHICS_HEADER_WORDS]),
}

/// The code key of a prepared graphics or compute program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeKey {
    stages: Box<[StageCodeKey]>,
    vertex_a: Option<StageCodeKey>,
}
/// One stage of a `CodeKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageCodeKey {
    stage: Stage,
    head: StageHead,
    words: u32,
    digest: CodeDigest,
}
/// A digest of a stage's leading code words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CodeDigest([u8; 16]);

fn encode_stage(stage: Stage) -> u8 {
    match stage {
        Stage::Compute => 0,
        Stage::Vertex => 1,
        Stage::TessellationControl => 2,
        Stage::TessellationEvaluation => 3,
        Stage::Geometry => 4,
        Stage::Fragment => 5,
        Stage::Task => 6,
        Stage::Mesh => 7,
    }
}

fn decode_stage(byte: u8) -> Option<Stage> {
    match byte {
        0 => Some(Stage::Compute),
        1 => Some(Stage::Vertex),
        2 => Some(Stage::TessellationControl),
        3 => Some(Stage::TessellationEvaluation),
        4 => Some(Stage::Geometry),
        5 => Some(Stage::Fragment),
        6 => Some(Stage::Task),
        7 => Some(Stage::Mesh),
        _ => None,
    }
}

impl CodeKey {
    /// The key of a compute shader or valid graphics stage group; `None` for
    /// incomplete stage groups or graphics stages without a raw header.
    pub(super) fn of(input: &CompilationInput) -> Option<Self> {
        let is_compute = input.stages().len() == 1 && input.stages()[0].stage() == Stage::Compute;
        if !is_compute && !input.is_graphics_group() {
            return None;
        }
        let stage_key = |stage: &StageCapture| {
            let code = stage.discovery().code_words();
            let head = match stage.parameters() {
                StageParameters::Compute(state) => StageHead::Compute(*state),
                StageParameters::Graphics { .. } => {
                    StageHead::Graphics(*stage.raw_graphics_header()?)
                }
            };
            Some(StageCodeKey {
                stage: stage.stage(),
                head,
                words: u32::try_from(code.len()).ok()?,
                digest: CodeDigest::of(code),
            })
        };
        let stages = input
            .stages()
            .iter()
            .map(stage_key)
            .collect::<Option<Vec<_>>>()?
            .into_boxed_slice();
        let vertex_a = match input.vertex_a() {
            Some(stage) => Some(stage_key(stage)?),
            None => None,
        };
        Some(Self { stages, vertex_a })
    }
    /// The primary stages in pipeline order.
    pub fn stages(&self) -> &[StageCodeKey] {
        &self.stages
    }
    /// Vertex A when paired with the vertex stage.
    pub fn vertex_a(&self) -> Option<&StageCodeKey> {
        self.vertex_a.as_ref()
    }
    /// The lookup headers in pipeline order, with vertex A appended if present.
    pub fn lookup_key(&self) -> ProgramLookupKey {
        self.stages
            .iter()
            .chain(self.vertex_a.iter())
            .map(|stage| (stage.stage, stage.head))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    }
    fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.push(self.stages.len() as u8);
        bytes.push(u8::from(self.vertex_a.is_some()));
        for stage in self.stages.iter().chain(self.vertex_a.iter()) {
            stage.encode(bytes);
        }
    }
    fn decode(mut bytes: &[u8]) -> Option<(Self, &[u8])> {
        let count = usize::from(*bytes.first()?);
        let has_vertex_a = match *bytes.get(1)? {
            0 => false,
            1 => true,
            _ => return None,
        };
        if !(1..=6).contains(&count) {
            return None;
        }
        bytes = &bytes[2..];
        let mut stages = Vec::with_capacity(count);
        for _ in 0..count {
            let (stage, rest) = StageCodeKey::decode(bytes)?;
            stages.push(stage);
            bytes = rest;
        }
        let vertex_a = if has_vertex_a {
            let (stage, rest) = StageCodeKey::decode(bytes)?;
            bytes = rest;
            Some(stage)
        } else {
            None
        };
        Some((
            Self {
                stages: stages.into_boxed_slice(),
                vertex_a,
            },
            bytes,
        ))
    }
}

impl StageCodeKey {
    /// The number of leading code words the digest covers.
    pub fn words(&self) -> usize {
        self.words as usize
    }
    pub fn digest(&self) -> CodeDigest {
        self.digest
    }
    fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.push(encode_stage(self.stage));
        match self.head {
            StageHead::Compute(state) => {
                bytes.push(0);
                for value in state.local_size {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                bytes.extend_from_slice(&state.local_memory_bytes.to_le_bytes());
                bytes.extend_from_slice(&state.shared_memory_bytes.to_le_bytes());
            }
            StageHead::Graphics(header) => {
                bytes.push(1);
                for word in header {
                    bytes.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        bytes.extend_from_slice(&self.words.to_le_bytes());
        bytes.extend_from_slice(&self.digest.0);
    }
    fn decode(mut bytes: &[u8]) -> Option<(Self, &[u8])> {
        let stage = decode_stage(*bytes.first()?)?;
        let head = match *bytes.get(1)? {
            0 => {
                bytes = bytes.get(2..)?;
                if bytes.len() < 20 {
                    return None;
                }
                let state = ComputeState {
                    local_size: std::array::from_fn(|i| u32_at(bytes, 4 * i)),
                    local_memory_bytes: u32_at(bytes, 12),
                    shared_memory_bytes: u32_at(bytes, 16),
                };
                bytes = &bytes[20..];
                StageHead::Compute(state)
            }
            1 => {
                bytes = bytes.get(2..)?;
                let header_bytes = 8 * GRAPHICS_HEADER_WORDS;
                if bytes.len() < header_bytes {
                    return None;
                }
                let header = std::array::from_fn(|i| u64_at(bytes, 8 * i));
                bytes = &bytes[header_bytes..];
                StageHead::Graphics(header)
            }
            _ => return None,
        };
        if bytes.len() < 20 {
            return None;
        }
        let words = u32_at(bytes, 0);
        let digest = CodeDigest(bytes[4..20].try_into().unwrap());
        Some((
            Self {
                stage,
                head,
                words,
                digest,
            },
            &bytes[20..],
        ))
    }
}

impl CodeDigest {
    /// The digest of `code`: the first 16 bytes of SHA-256 over its
    /// little-endian words.
    pub fn of(code: &[u64]) -> Self {
        let mut hash = Sha256::new();
        for word in code {
            hash.update(word.to_le_bytes());
        }
        Self(hash.finalize()[..16].try_into().unwrap())
    }
}

impl PrewarmStore {
    /// Opens the store for the static programs file `identity`; without one, for whichever file
    /// its programs were prepared from. A store of another file keeps only the programs made
    /// when the game created them.
    pub(super) fn open(cache: Arc<ShaderDiskCache>, identity: Option<u64>) -> Result<Self> {
        let disk = &cache;
        if !disk.config.persistent {
            return Err(Error::Message("the shader cache does not persist".into()));
        }
        let io = |error: io::Error| Error::Message(format!("prewarm store: {error}"));
        fs::create_dir_all(&disk.prepared).map_err(io)?;
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(disk.prepared.join(STORE_FILE))
            .map_err(io)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(Error::Message(
                    "the prewarm store is in use by another process".into(),
                ));
            }
            Err(fs::TryLockError::Error(error)) => return Err(io(error)),
        }
        remove_temporaries(&disk.prepared).map_err(io)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(io)?;
        let mut state = StoreState {
            file,
            end: HEADER as u64,
            programs: vec![],
            names: HashSet::new(),
            processed: HashSet::new(),
            failures: 0,
            driver: [0; 16],
        };
        let current = bytes.len() >= HEADER
            && bytes.starts_with(MAGIC)
            && u32_at(&bytes, 4) == VERSION
            && u32_at(&bytes, 8) == disk.generator
            && bytes[TRANSLATION_KEY_OFFSET..HEADER] == *disk.translation_key.as_bytes();
        if !current {
            for path in record_files(&disk.prepared) {
                fs::remove_file(path).map_err(io)?;
            }
            let mut header = [0; HEADER];
            header[..4].copy_from_slice(MAGIC);
            header[4..8].copy_from_slice(&VERSION.to_le_bytes());
            header[8..12].copy_from_slice(&disk.generator.to_le_bytes());
            header[IDENTITY_OFFSET..IDENTITY_OFFSET + 8]
                .copy_from_slice(&identity.unwrap_or(NO_IDENTITY).to_le_bytes());
            header[TRANSLATION_KEY_OFFSET..].copy_from_slice(disk.translation_key.as_bytes());
            state.file.set_len(0).map_err(io)?;
            state.write_at(0, &header).map_err(io)?;
            return Ok(Self {
                cache,
                state: Mutex::new(state),
            });
        }
        state
            .driver
            .copy_from_slice(&bytes[DRIVER_KEY_OFFSET..DRIVER_KEY_OFFSET + 16]);
        let present: HashSet<_> = record_files(&disk.prepared)
            .into_iter()
            .filter_map(|path| path.file_name()?.to_str().map(str::to_owned))
            .collect();
        let created = state.take_index(&bytes, &present).map_err(io)?;
        if let Some(identity) = identity
            && u64_at(&bytes, IDENTITY_OFFSET) != identity
        {
            state.keep(created).map_err(io)?;
            for name in present.difference(&state.names) {
                fs::remove_file(disk.prepared.join(name)).map_err(io)?;
            }
            // Last, so that an interrupted change starts again.
            state
                .write_at(IDENTITY_OFFSET as u64, &identity.to_le_bytes())
                .map_err(io)?;
        }
        Ok(Self {
            cache,
            state: Mutex::new(state),
        })
    }
    fn lock(&self) -> MutexGuard<'_, StoreState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }
    /// Whether the program was prepared or could not be prepared.
    pub fn is_processed(&self, id: u64) -> bool {
        self.lock().processed.contains(&id)
    }
    /// The number of stored programs.
    pub fn program_count(&self) -> usize {
        self.lock().programs.len()
    }
    /// The number of recorded preparation failures.
    pub fn failure_count(&self) -> usize {
        self.lock().failures
    }
    /// The stored programs, read from the store file without opening
    /// their records; `ShaderCacheHandle::stored_program` reads one.
    pub fn stored(&self) -> Vec<StoredProgram> {
        self.lock().programs.clone()
    }
    /// Reads stored captures one by one; their translations stay on disk.
    pub fn programs(&self) -> StoredPrograms {
        StoredPrograms {
            programs: self.stored().into_iter(),
            cache: self.cache.clone(),
        }
    }
    /// Stores the prepared program `id` of the static programs file, writing its record file
    /// first.
    pub fn add_program(
        &self,
        id: u64,
        record: PrewarmRecord,
    ) -> io::Result<(StoredProgram, PreparedProgram)> {
        self.add(KIND_PROGRAM, id, record)
    }
    /// Stores a program made when the game created it, writing its record file first.
    pub fn add_created(&self, record: PrewarmRecord) -> io::Result<StoredProgram> {
        let name = record.program.name();
        let id = name
            .get(..16)
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            .ok_or_else(|| io::Error::other("a program record without a digest name"))?;
        self.add(KIND_CREATED, id, record).map(|(stored, _)| stored)
    }
    /// Records that the stored program `program` is program `id` of the static programs file.
    pub fn add_name(&self, id: u64, program: &StoredProgram) -> io::Result<()> {
        let (flags, text) = program.index_text();
        self.lock().append(KIND_PROGRAM, flags, id, &text)
    }
    fn add(
        &self,
        kind: u8,
        id: u64,
        record: PrewarmRecord,
    ) -> io::Result<(StoredProgram, PreparedProgram)> {
        let PrewarmRecord { program, bytes } = record;
        let name = program
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| record_name(name))
            .ok_or_else(|| io::Error::other("prepared program outside the prewarm store"))?
            .to_owned();
        let stored = StoredProgram {
            id,
            key: CodeKey::of(&program.input),
            file_name: name,
        };
        let (flags, text) = stored.index_text();
        let bytes = zstd::bulk::compress(&bytes, COMPRESSION_LEVEL)?;
        let mut state = self.lock();
        let temporary = self.cache.prepared.join(TEMPORARY);
        fs::write(&temporary, &bytes)?;
        fs::rename(&temporary, &program.path)?;
        // Another thread may have stored the program, or a damaged record of it is replaced.
        let known = state.names.contains(&stored.file_name);
        if !known || !state.processed.contains(&id) {
            state.append(kind, flags, id, &text)?;
        }
        if !known {
            state.take(stored.clone());
        }
        Ok((stored, program))
    }
    /// Records a program that could not be prepared.
    pub fn add_failure(&self, id: u64, reason: &str) -> io::Result<()> {
        let most = reason.floor_char_boundary(MAX_INDEX_RECORD_BYTES - RECORD_HEADER);
        let mut state = self.lock();
        state.append(KIND_FAILURE, 0, id, &reason.as_bytes()[..most])?;
        state.failures += 1;
        Ok(())
    }
    /// Whether stored programs were prepared for this device and driver.
    pub fn is_current_driver(&self) -> bool {
        self.lock().driver == self.cache.driver
    }
    /// Marks the stored programs as prepared for this device and driver.
    pub fn set_current_driver(&self) -> io::Result<()> {
        let mut state = self.lock();
        let driver = self.cache.driver;
        state.write_at(DRIVER_KEY_OFFSET as u64, &driver)?;
        state.driver = driver;
        Ok(())
    }
}
impl StoreState {
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(bytes)
    }
    /// Adds `program`, unless another has its record file.
    fn take(&mut self, program: StoredProgram) {
        if self.names.insert(program.file_name.clone()) {
            self.programs.push(program);
        }
    }
    /// Takes the programs of the index `bytes` whose record files are among `present`, and cuts a
    /// damaged end off the file. Returns the programs made when the game created them.
    fn take_index(
        &mut self,
        bytes: &[u8],
        present: &HashSet<String>,
    ) -> io::Result<Vec<StoredProgram>> {
        let mut created = Vec::new();
        let mut remaining = &bytes[HEADER..];
        while let Some((record, next)) = index_record(remaining) {
            remaining = next;
            let Some(name) = record.name else {
                self.failures += 1;
                self.processed.insert(record.id);
                continue;
            };
            if !present.contains(name) {
                continue;
            }
            self.processed.insert(record.id);
            let program = StoredProgram {
                id: record.id,
                key: record.key,
                file_name: name.into(),
            };
            if record.kind == KIND_CREATED {
                created.push(program.clone());
            }
            // One record file may have several identifiers.
            self.take(program);
        }
        let end = bytes.len() - remaining.len();
        if !remaining.is_empty() {
            self.file.set_len(end as u64)?;
        }
        self.end = end as u64;
        Ok(created)
    }
    /// Starts the index again with the created programs `programs`.
    fn keep(&mut self, programs: Vec<StoredProgram>) -> io::Result<()> {
        self.file.set_len(HEADER as u64)?;
        self.end = HEADER as u64;
        self.processed.clear();
        self.failures = 0;
        for program in &programs {
            let (flags, text) = program.index_text();
            self.append(KIND_CREATED, flags, program.id, &text)?;
        }
        self.programs.clear();
        self.names.clear();
        for program in programs {
            self.take(program);
        }
        Ok(())
    }
    /// Appends a program or failure record and marks its identifier processed.
    fn append(&mut self, kind: u8, flags: u8, id: u64, text: &[u8]) -> io::Result<()> {
        let size = u32::try_from(RECORD_HEADER + text.len())
            .map_err(|_| io::Error::other("prewarm store record too large"))?;
        let mut record = Vec::with_capacity(4 + size as usize);
        record.extend_from_slice(&size.to_le_bytes());
        record.extend_from_slice(&[kind, flags, 0, 0]);
        record.extend_from_slice(&id.to_le_bytes());
        record.extend_from_slice(text);
        let end = self.end;
        self.write_at(end, &record)?;
        self.end += record.len() as u64;
        self.processed.insert(id);
        Ok(())
    }
}
/// The stored programs (`PrewarmStore::programs`).
pub struct StoredPrograms {
    programs: std::vec::IntoIter<StoredProgram>,
    cache: Arc<ShaderDiskCache>,
}
impl Iterator for StoredPrograms {
    type Item = std::result::Result<PreparedProgram, u64>;
    fn next(&mut self) -> Option<Self::Item> {
        let stored = self.programs.next()?;
        Some(load(&self.cache, &stored).map_err(|_| stored.id))
    }
}
/// Why a stored program's capture could not be read.
#[derive(Debug)]
pub enum StoredProgramError {
    /// The record file could not be opened.
    Open(io::Error),
    /// The record is truncated or fails its checksum.
    Damaged,
    /// The record was written by another shader generator.
    OtherGenerator,
    /// The record's capture does not match its file name.
    OtherCapture,
    /// The capture does not parse.
    Capture(serde_json::Error),
}
impl std::fmt::Display for StoredProgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(error) => write!(f, "opening capture: {error}"),
            Self::Damaged => f.write_str("damaged capture record"),
            Self::OtherGenerator => f.write_str("other shader generator"),
            Self::OtherCapture => f.write_str("mismatched capture key"),
            Self::Capture(error) => write!(f, "reading capture: {error}"),
        }
    }
}
/// Reads and validates a stored program's capture.
pub(super) fn load(
    cache: &ShaderDiskCache,
    stored: &StoredProgram,
) -> std::result::Result<PreparedProgram, StoredProgramError> {
    load_record(cache, stored).map(|(program, _)| program)
}
/// Reads and validates a stored program's capture, with the record that also holds its
/// translation.
pub(super) fn load_record(
    cache: &ShaderDiskCache,
    stored: &StoredProgram,
) -> std::result::Result<(PreparedProgram, Record), StoredProgramError> {
    let path = cache.prepared.join(&stored.file_name);
    let bytes = fs::read(&path).map_err(StoredProgramError::Open)?;
    let record = decode_record(&bytes).ok_or(StoredProgramError::Damaged)?;
    if record.generator != cache.generator {
        return Err(StoredProgramError::OtherGenerator);
    }
    if format!("{}.cache", digest(&record.key)) != stored.file_name {
        return Err(StoredProgramError::OtherCapture);
    }
    let (_, input): (String, CompilationInput) =
        serde_json::from_slice(&record.key).map_err(StoredProgramError::Capture)?;
    let program = PreparedProgram {
        input: Arc::new(input),
        path,
    };
    Ok((program, record))
}
/// The record in a compressed record file's bytes; none when it is damaged or larger than a
/// transferred record may be.
pub(super) fn decode_record(bytes: &[u8]) -> Option<Record> {
    let mut record = Vec::new();
    zstd::stream::read::Decoder::new(bytes)
        .ok()?
        .take(RECORD_TRANSFER_LIMIT)
        .read_to_end(&mut record)
        .ok()?;
    record::decode(&record)
}
/// Prepared program whose capture and translation wait for a store entry.
#[derive(Debug)]
pub struct PrewarmRecord {
    pub(super) program: PreparedProgram,
    pub(super) bytes: Vec<u8>,
}
/// A prepared program's record: `None` when it is missing or damaged.
pub(super) fn read_record(path: &Path) -> Option<Record> {
    decode_record(&fs::read(path).ok()?).filter(|record| {
        path.file_name().and_then(|name| name.to_str())
            == Some(format!("{}.cache", digest(&record.key)).as_str())
    })
}
const TEMPORARY: &str = "record.tmp";
fn remove_temporaries(directory: &Path) -> io::Result<()> {
    match fs::remove_file(directory.join(TEMPORARY)) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}
fn record_name(name: &str) -> bool {
    name.is_ascii()
        && Path::new(name)
            .extension()
            .is_some_and(|extension| extension == "cache")
        && name.len() == 64 + ".cache".len()
        && name[..64]
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[cfg(test)]
mod transfer_tests {
    use super::{
        HEADER, KIND_PROGRAM, MAGIC, RECORD_HEADER, STORE_FILE, VERSION, index_records,
        merge_prewarm_store,
    };
    use jinnxd_shader::GENERATOR_VERSION;
    use std::fs;

    #[test]
    fn prewarm_merge_keeps_variants_and_repairs_torn_index() {
        let directory =
            std::env::temp_dir().join(format!("jdx-prewarm-merge-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let local = directory.join("local");
        let incoming = directory.join("incoming");
        let write = |path: &std::path::Path, variants: &[u8], torn: bool| {
            fs::create_dir(path).unwrap();
            let mut bytes = vec![0; HEADER];
            bytes[..4].copy_from_slice(MAGIC);
            bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
            bytes[8..12].copy_from_slice(&GENERATOR_VERSION.to_le_bytes());
            for variant in variants {
                let name = format!("{variant:064x}.cache");
                let size = (RECORD_HEADER + name.len()) as u32;
                bytes.extend_from_slice(&size.to_le_bytes());
                bytes.extend_from_slice(&[KIND_PROGRAM, 0, 0, 0]);
                bytes.extend_from_slice(&12u64.to_le_bytes());
                bytes.extend_from_slice(name.as_bytes());
                fs::write(path.join(name), [*variant]).unwrap();
            }
            if torn {
                bytes.push(4);
            }
            fs::write(path.join(STORE_FILE), bytes).unwrap();
        };
        write(&local, &[7, 8], true);
        write(&incoming, &[8, 9], false);
        assert!(merge_prewarm_store(&local, &incoming, &|| Ok(())).unwrap());
        let bytes = fs::read(local.join(STORE_FILE)).unwrap();
        let (records, complete) = index_records(&bytes, GENERATOR_VERSION, &|| Ok(()))
            .unwrap()
            .unwrap();
        assert!(complete);
        assert_eq!(records.len(), 3);
        for (record, variant) in records.iter().zip([7, 8, 9]) {
            assert_eq!(record.id, 12);
            assert_eq!(
                fs::read(local.join(record.name.unwrap())).unwrap(),
                [variant]
            );
        }
        assert!(!merge_prewarm_store(&local, &incoming, &|| Ok(())).unwrap());
        fs::remove_dir_all(directory).unwrap();
    }
}
