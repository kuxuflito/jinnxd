//! Versioned per-title shader records. Compilation workers read independent
//! records; a background writer persists optional results.
use crate::{Device, Error, Result, graphics::StageSource};
use jinnxd_shader::{CompilationInput, GENERATOR_VERSION, Stage, StageHash};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
mod index;
mod prewarm_store;
mod record;
mod replaced_stages;
mod storage;
pub use prewarm_store::{
    CodeDigest, CodeKey, PrewarmRecord, PrewarmStore, ProgramLookupKey, StageCodeKey, StageHead,
    StoredProgram, StoredProgramError, StoredPrograms, merge_prewarm_store, prewarm_input_identity,
};

/// Layout and meaning of the records and their keys. Bump it when either
/// changes, or when this crate changes what it stores for an unchanged key or
/// where it stores it: the static prewarm checks in
/// `NativeWorker::translate_graphics` and the prewarm store.
/// Changes to translation output bump `GENERATOR_VERSION` in jinnxd-shader
/// instead. The format names the directory, so a new one starts an empty
/// cache, without the captures that name the shaders a game used. A change to
/// the binaries' keys alone renames `BINARIES` instead. Payloads are
/// MessagePack.
const FORMAT: u32 = 16;
/// The directory of a driver's binaries, below the driver's own.
const BINARIES: &str = "binaries";
/// The directory of binaries whose keys hold whole modules. No key matches
/// them, and together they are larger than every other record of a title.
const UNREADABLE_BINARIES: &str = "objects";
const MAGIC: &[u8; 8] = b"JDXSHDR2";
/// Magic, format, generator version, key and payload sizes, and the SHA-256
/// of key and payload.
const HEADER: usize = 56;
static TEMP: AtomicU64 = AtomicU64::new(1);

pub const SHADER_CAPTURE_FORMAT: u32 = 1;
const CAPTURE_GENERATOR: u32 = 0;
const RECORD_TRANSFER_LIMIT: u64 = 64 << 20;
const CAPTURE_TRANSFER_LIMIT: usize = 8 << 20;

/// Extracts the guest input from a translation. Its prepared payload is never transferred.
pub fn export_shader_capture(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() > RECORD_TRANSFER_LIMIT {
        return Ok(None);
    }
    let (_, key) = record::read_capture(&mut file);
    let Some(key) = key.filter(|key| capture_key_valid(key)) else {
        return Ok(None);
    };
    Ok(record::encode(&Record {
        generator: CAPTURE_GENERATOR,
        key,
        payload: Vec::new(),
    }))
}

pub fn validate_shader_capture(
    path: &Path,
    version: &str,
    title: &str,
    program: u64,
    name: &str,
) -> std::io::Result<bool> {
    if version != format!("v{FORMAT}") || title != digest(format!("{program:016x}").as_bytes()) {
        return Ok(false);
    }
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() > CAPTURE_TRANSFER_LIMIT as u64 {
        return Ok(false);
    }
    let (_, record) = record::read(&mut file);
    Ok(record.is_some_and(|record| {
        record.generator == CAPTURE_GENERATOR
            && record.payload.is_empty()
            && name == format!("{}.cache", digest(&record.key))
            && capture_key_valid(&record.key)
    }))
}

fn capture_key_valid(key: &[u8]) -> bool {
    key.len() + HEADER <= CAPTURE_TRANSFER_LIMIT
        && serde_json::from_slice::<(String, CompilationInput)>(key)
            .is_ok_and(|(_, input)| super::ProgramSource::guest(input).is_ok())
}

pub enum ShaderCacheArtifact<'a> {
    Binary,
    Translation { host: &'a str },
}

/// Checks a transferred shader record without a Vulkan device.
pub fn validate_shader_cache_file(
    path: &Path,
    version: &str,
    name: &str,
    generator: u32,
    kind: ShaderCacheArtifact<'_>,
) -> std::io::Result<bool> {
    if version != format!("v{FORMAT}") {
        return Ok(false);
    }
    if fs::metadata(path)?.len() > RECORD_TRANSFER_LIMIT {
        return Ok(false);
    }
    let bytes = fs::read(path)?;
    // The prewarm store's records are compressed, the others are not.
    let record = if bytes.starts_with(MAGIC) {
        record::decode(&bytes)
    } else {
        prewarm_store::decode_record(&bytes)
    };
    let Some(record) = record.filter(|record| {
        record.generator == generator && name == format!("{}.cache", digest(&record.key))
    }) else {
        return Ok(false);
    };
    Ok(match kind {
        ShaderCacheArtifact::Binary => validate_binary(&record),
        ShaderCacheArtifact::Translation { host } => validate_translation(&record, host),
    })
}

pub fn validate_shader_store(
    path: &Path,
    version: &str,
    generator: u32,
    expected_input: Option<u64>,
    contains: impl Fn(&str) -> bool,
) -> std::io::Result<bool> {
    if version != format!("v{FORMAT}") {
        return Ok(false);
    }
    prewarm_store::validate_index(fs::File::open(path)?, generator, expected_input, contains)
}

fn validate_binary(record: &Record) -> bool {
    let Some(binaries) = decode_payload::<Vec<serde_bytes_vec::Bytes>>(&record.payload) else {
        return false;
    };
    let Ok(key) = serde_json::from_slice::<serde_json::Value>(&record.key) else {
        return false;
    };
    let key = key.as_array().and_then(|key| match key.as_slice() {
        [_, _, _, _] => Some(key),
        [key, _] => key.as_array().filter(|key| key.len() == 4),
        _ => None,
    });
    let Some(stages) = key.and_then(|key| key[1].as_array()) else {
        return false;
    };
    let names_module = |stage: &serde_json::Value| {
        stage
            .get(1)
            .is_some_and(|module| StageHash::deserialize(module).is_ok())
    };
    !stages.is_empty()
        && stages.iter().all(names_module)
        && binaries.len() == stages.len()
        && binaries.iter().all(|bytes| !bytes.0.is_empty())
}

/// The translation `record` holds, decoded as the kind its key names.
fn translated_payload(record: &Record) -> Option<super::TranslatedProgram> {
    let (kind, _) = serde_json::from_slice::<(String, serde::de::IgnoredAny)>(&record.key).ok()?;
    match kind.as_str() {
        "compute" => decode_payload(&record.payload)
            .map(|shader| super::TranslatedProgram::Compute(Arc::new(shader))),
        "graphics" => decode_payload(&record.payload)
            .map(|graphics| super::TranslatedProgram::Graphics(Arc::new(graphics))),
        _ => None,
    }
}
fn validate_translation(record: &Record, host: &str) -> bool {
    use jinnxd_shader::spirv::{ComputeShader, GraphicsProgram};
    let Ok((kind, input)) = serde_json::from_slice::<(String, CompilationInput)>(&record.key)
    else {
        return false;
    };
    if !serde_json::to_vec(input.host()).is_ok_and(|capabilities| digest(&capabilities) == host) {
        return false;
    }
    let words_valid = |words: &[u32]| rspirv::dr::load_words(words).is_ok();
    match kind.as_str() {
        "compute" => {
            input.stages().len() == 1
                && input.stages()[0].stage() == Stage::Compute
                && decode_payload::<ComputeShader>(&record.payload).is_some_and(|shader| {
                    shader.local_size().iter().all(|size| *size != 0) && words_valid(shader.words())
                })
        }
        "graphics" => {
            input.is_graphics_group()
                && decode_payload::<GraphicsProgram>(&record.payload).is_some_and(|graphics| {
                    !graphics.stages().is_empty()
                        && graphics
                            .stages()
                            .iter()
                            .chain(graphics.vertex_as_compute())
                            .chain(graphics.geometry_as_compute())
                            .chain(graphics.task_as_compute())
                            .all(|shader| words_valid(shader.words()))
                })
        }
        _ => false,
    }
}
#[derive(Clone)]
struct Record {
    /// Generator version of the payload; the key stays valid across versions.
    generator: u32,
    key: Vec<u8>,
    payload: Vec<u8>,
}
/// Payloads use MessagePack; keys stay JSON for the capture reader.
fn encode_payload(value: &impl Serialize) -> Option<Vec<u8>> {
    rmp_serde::to_vec(value).ok()
}
fn decode_payload<T: DeserializeOwned>(payload: &[u8]) -> Option<T> {
    rmp_serde::from_slice(payload).ok()
}
/// Driver binaries as MessagePack byte strings rather than integer arrays.
mod serde_bytes_vec {
    pub struct Borrowed<'a>(pub &'a [u8]);
    impl serde::Serialize for Borrowed<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }
    pub struct Bytes(pub Vec<u8>);
    impl<'de> serde::Deserialize<'de> for Bytes {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct Visitor;
            impl serde::de::Visitor<'_> for Visitor {
                type Value = Bytes;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a byte string")
                }
                fn visit_bytes<E>(self, bytes: &[u8]) -> Result<Bytes, E> {
                    Ok(Bytes(bytes.to_vec()))
                }
                fn visit_byte_buf<E>(self, bytes: Vec<u8>) -> Result<Bytes, E> {
                    Ok(Bytes(bytes))
                }
            }
            deserializer.deserialize_byte_buf(Visitor)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderCacheConfig {
    pub directory: PathBuf,
    /// Stable content/title identity, supplied by the game launch owner.
    pub title: String,
    /// Optional worker-side immutable guest capture and translated host dump.
    pub dump_directory: Option<PathBuf>,
    /// Dump-only sessions never read or write persistent shader records.
    pub persistent: bool,
    /// The translations the static prewarm store holds.
    pub prewarm_translation: PrewarmTranslation,
}
/// The GPU path whose translations a title's static prewarm store holds. Each path keeps its
/// own store, so a game prepared for one path is not prepared for the other.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum PrewarmTranslation {
    /// The emulated GPU's, keyed by the device's shader host capabilities.
    #[default]
    Emulated,
    /// The host driver's, keyed by these serialized translation parameters.
    HostDriver(Vec<u8>),
}
impl ShaderCacheConfig {
    /// Whether a store of this format holds programs prepared from the title's static programs
    /// file, for any GPU vendor.
    pub fn has_prewarm_store(&self) -> bool {
        let base = self
            .directory
            .join(format!("v{FORMAT}"))
            .join(digest(self.title.as_bytes()));
        fs::read_dir(base).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                entry.file_name().to_string_lossy().starts_with("prewarm_")
                    && matches!(
                        prewarm_input_identity(&entry.path().join(prewarm_store::STORE_FILE)),
                        Ok(Some(_))
                    )
            })
        })
    }
    pub fn with_dump_directory(mut self, path: impl Into<PathBuf>) -> Self {
        self.dump_directory = Some(path.into());
        self
    }
    pub fn new(directory: impl Into<PathBuf>, title: impl Into<String>) -> Self {
        Self {
            directory: directory.into(),
            title: title.into(),
            dump_directory: None,
            persistent: true,
            prewarm_translation: PrewarmTranslation::Emulated,
        }
    }
}
/// A retained per-process persistence/dump policy, shared by jobs using it.
#[derive(Clone)]
pub struct ShaderCacheHandle(
    pub(crate) std::sync::Arc<ShaderDiskCache>,
    pub(crate) std::sync::Arc<Device>,
);
impl std::fmt::Debug for ShaderCacheHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShaderCacheHandle")
            .field("title", &self.0.config.title)
            .field("persistent", &self.0.config.persistent)
            .finish()
    }
}
impl PartialEq for ShaderCacheHandle {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for ShaderCacheHandle {}
impl ShaderCacheHandle {
    pub fn stats(&self) -> ShaderCacheStats {
        self.0.stats()
    }
    /// Drain persistence admitted before this call. Use at teardown or when
    /// another process must read these records; shader readiness never waits here.
    pub fn flush(&self) -> Result<()> {
        self.0.flush()
    }
    /// The device this cache's programs are created on.
    pub fn device(&self) -> &Arc<Device> {
        &self.1
    }
    /// The regular cache's programs, excluding the static prewarm store, as
    /// the inputs `retarget` gives for their captures; it returns `None` for a
    /// program the session does not run. Checks cancellation before each
    /// record, including corrupt records that do not produce a program. No
    /// payload is retained.
    pub fn cached_programs_while(
        &self,
        retarget: impl Fn(CompilationInput) -> Option<CompilationInput> + Send + 'static,
        continue_reading: impl Fn() -> bool + Send + 'static,
    ) -> CachedPrograms {
        CachedPrograms {
            captures: self.0.session_captures_while(retarget, continue_reading),
            cache: self.clone(),
            replaced_stages: replaced_stages::ReplacedStages::default(),
            replaced: Vec::new(),
            programs: 0,
            replaced_programs: 0,
        }
    }
    /// Whether persistence is enabled and this host's prewarm store exists.
    pub fn has_prewarm_store(&self) -> bool {
        self.0.config.persistent && self.0.prepared.join(prewarm_store::STORE_FILE).is_file()
    }
    /// Opens the prewarm store for the static programs file `identity`; without one, whichever
    /// file its programs were prepared from.
    pub fn open_prewarm_store(&self, identity: Option<u64>) -> Result<PrewarmStore> {
        PrewarmStore::open(self.0.clone(), identity)
    }
    /// Reads the capture of a program in the prewarm store.
    pub fn stored_program(
        &self,
        stored: &StoredProgram,
    ) -> std::result::Result<PreparedProgram, StoredProgramError> {
        prewarm_store::load(&self.0, stored)
    }
    /// Whether the cache reads and writes persistent records.
    pub fn is_persistent(&self) -> bool {
        self.0.config.persistent
    }
    /// Reads a program in the prewarm store with its translation, to create as an inline
    /// program.
    pub fn stored_translation(
        &self,
        stored: &StoredProgram,
    ) -> std::result::Result<super::InlineProgram, StoredProgramError> {
        let (program, record) = prewarm_store::load_record(&self.0, stored)?;
        self.inline_program(program.input.as_ref().clone(), &record)
            .map_err(|_| StoredProgramError::Damaged)
    }
    /// Reads a prepared translation for a draw to create as an inline program.
    pub fn prepared_translation(&self, program: &PreparedProgram) -> Result<super::InlineProgram> {
        let record = prewarm_store::read_record(&program.path)
            .ok_or(Error::Message("prepared program record unreadable".into()))?;
        if record.generator != self.0.generator {
            return Err(Error::Message(
                "prepared program from another shader generator".into(),
            ));
        }
        self.inline_program(program.input.as_ref().clone(), &record)
    }
    fn inline_program(
        &self,
        input: CompilationInput,
        record: &Record,
    ) -> Result<super::InlineProgram> {
        let translated = translated_payload(record)
            .ok_or(Error::Message("prepared program record damaged".into()))?;
        let source = super::ProgramSource::guest(input)?
            .with_cache_handle(Some(self.clone()))
            .canonical_translation(&translated);
        Ok(super::InlineProgram {
            source,
            translated: Arc::new(translated),
        })
    }
}
/// A program of the regular cache, for `ComputeCompiler::prepare_cached`.
pub struct CachedProgram {
    pub(crate) source: super::ProgramSource,
    /// An earlier generator's record that a saved translation replaces.
    pub(crate) replaces: Option<storage::Removal>,
}
impl CachedProgram {
    pub fn source(&self) -> &super::ProgramSource {
        &self.source
    }
}
/// The regular cache's programs (`cached_programs_while`).
pub struct CachedPrograms {
    captures: SessionCaptures,
    cache: ShaderCacheHandle,
    replaced_stages: replaced_stages::ReplacedStages,
    /// The last record's program with its stages replaced, to return next.
    replaced: Vec<CachedProgram>,
    /// The number of programs returned so far, and how many of them have replaced stages.
    programs: usize,
    replaced_programs: usize,
}
impl CachedPrograms {
    /// Also returns, for each program with a stage that an earlier session saved as replaced, the
    /// program with the modules of `modules` in those stages, as the draws that use them name it.
    pub fn with_stage_modules(mut self, modules: super::StageModules) -> Self {
        self.replaced_stages = replaced_stages::ReplacedStages::read(&self.cache.0, modules);
        self
    }
    /// The number of records listed for reading, including unreadable ones, and of programs with
    /// replaced stages returned so far.
    pub fn total(&self) -> usize {
        self.captures.records.total + self.replaced_programs
    }
    /// The number of records read so far that gave no program.
    pub fn skipped(&self) -> usize {
        self.total() - self.captures.records.files.len() - self.programs
    }
}
impl Iterator for CachedPrograms {
    type Item = CachedProgram;
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(program) = self.replaced.pop() {
            self.programs += 1;
            self.replaced_programs += 1;
            return Some(program);
        }
        loop {
            let (input, replaces) = self.captures.next()?;
            let replacements = self.replaced_stages.of_program(&input);
            if let Ok(source) = super::ProgramSource::guest(input) {
                let source = source.with_cache_handle(Some(self.cache.clone()));
                self.replaced
                    .extend(replacements.into_iter().map(|replacements| CachedProgram {
                        source: source.clone().with_replacements(replacements),
                        replaces: None,
                    }));
                self.programs += 1;
                return Some(CachedProgram { source, replaces });
            }
        }
    }
}
/// A program in the static prewarm's store: its capture, with the record
/// that holds its translation.
#[derive(Clone, Debug)]
pub struct PreparedProgram {
    input: Arc<CompilationInput>,
    path: PathBuf,
}
impl PreparedProgram {
    pub fn input(&self) -> &CompilationInput {
        &self.input
    }
    /// The name of its record.
    pub fn name(&self) -> &str {
        self.path
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
    }
}
/// The regular record files, listed once with their total count.
struct ShaderCaptureReader {
    files: std::vec::IntoIter<PathBuf>,
    total: usize,
    storage: Option<Arc<storage::Storage>>,
    continue_reading: Box<dyn Fn() -> bool + Send>,
}
impl Iterator for ShaderCaptureReader {
    type Item = storage::StoredCapture;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if !(self.continue_reading)() {
                return None;
            }
            let path = self.files.next()?;
            if let Some(capture) = self.storage.as_ref()?.read_capture(&path) {
                return Some(capture);
            }
        }
    }
}
/// How a capture is read for the session that loads it: the input the session translates the
/// program with, or `None` for a program it does not run.
type Retarget = Box<dyn Fn(CompilationInput) -> Option<CompilationInput> + Send>;
/// A program read for a session, with the earlier generator's record it replaces.
type SessionCapture = (CompilationInput, Option<storage::Removal>);
/// The regular records' captures as one session's inputs.
///
/// A record keeps the device capabilities and options it was translated for, and only an input
/// with the session's own serves a draw. An emulator update, a driver update or a changed
/// setting can change them, so each capture is read as the session's input: the programs
/// already met in play are then translated and compiled during the load instead of in play.
struct SessionCaptures {
    records: ShaderCaptureReader,
    retarget: Retarget,
    directory: PathBuf,
    generator: u32,
    /// The record names of the retargeted inputs returned so far.
    returned: HashSet<String>,
}
impl SessionCaptures {
    /// The session's input for `record`. `None` when the session does not run the program, and
    /// when another record or an input already returned holds it; an earlier generator's
    /// record that another record holds is removed.
    fn read(&mut self, record: storage::StoredCapture) -> Option<SessionCapture> {
        let (kind, stored) =
            serde_json::from_slice::<(String, CompilationInput)>(&record.key).ok()?;
        let input = (self.retarget)(stored.clone())?;
        if input == stored {
            return Some((input, None));
        }
        // An imported capture has no translation to replace and stays for other devices.
        let replaced = record
            .observed
            .version
            .generator()
            .filter(|generator| (CAPTURE_GENERATOR + 1..self.generator).contains(generator))
            .map(|_| record.observed);
        let name = digest(&serde_json::to_vec(&(kind, &input)).ok()?);
        let storage = self.records.storage.as_ref()?;
        let holder = self.directory.join(format!("{name}.cache"));
        // Reading the holder checks its content, so a torn one does not cost the program.
        if storage.read_capture(&holder).is_some() {
            if let Some(replaced) = &replaced {
                storage.remove(replaced);
            }
            return None;
        }
        self.returned.insert(name).then_some((input, replaced))
    }
}
impl Iterator for SessionCaptures {
    type Item = SessionCapture;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let record = self.records.next()?;
            if let Some(capture) = self.read(record) {
                return Some(capture);
            }
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheStats {
    pub translation_hits: u64,
    pub binary_hits: u64,
    pub binary_misses: u64,
    pub binary_rejections: u64,
    pub misses: u64,
    pub writes: u64,
    pub persistence_skipped: u64,
    pub persistence_errors: u64,
}
#[derive(Default)]
struct Counters {
    translation: AtomicU64,
    binary: AtomicU64,
    binary_misses: AtomicU64,
    binary_rejections: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    skipped: AtomicU64,
    errors: AtomicU64,
}

/// Where a translation's record belongs: the regular records, or, for a
/// program the static prewarm admitted, the prewarm store. A prepared program
/// created and saved by a draw goes into the regular records for startup loading.
pub(crate) enum TranslationStore {
    /// A saved translation that serves the program replaces this earlier record. A new
    /// translation leaves it for the next start, when its own record has been read back.
    Regular(Option<storage::Removal>),
    Prewarm,
}
/// A translation record built for the writer queue, with its file name and
/// index entry, off the GPU thread.
pub(crate) struct PreparedTranslation {
    record: storage::PreparedWrite,
    /// The records of the program's replaced stages.
    replaced_stages: Vec<storage::PreparedWrite>,
}
/// A translation and, when it is new, its record, which is saved once the
/// program is created: a regular record for the writer queue, or a static
/// prewarm program's record for the prewarm store.
pub(crate) struct Translation<T> {
    pub(crate) value: T,
    pub(crate) record: Option<PreparedTranslation>,
    pub(crate) prewarm: Option<PrewarmRecord>,
}
impl<T> Translation<T> {
    /// A translation made without a disk cache.
    pub(crate) fn new(value: T) -> Self {
        Self {
            value,
            record: None,
            prewarm: None,
        }
    }
}
/// The device and its shader binary format, which compiled binaries belong
/// to.
struct BinaryIdentity {
    vendor: u32,
    device: u32,
    text: String,
}
impl BinaryIdentity {
    fn of(device: &Device) -> Self {
        let mut properties = ash::vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut query = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        // SAFETY: the physical device belongs to the device's live instance,
        // and the query chain outlives the call.
        unsafe {
            device
                .instance
                .raw
                .get_physical_device_properties2(device.physical, &mut query);
        }
        Self {
            vendor: query.properties.vendor_id,
            device: query.properties.device_id,
            text: format!(
                "{}:{}:{}:{:?}:{}",
                query.properties.vendor_id,
                query.properties.device_id,
                query.properties.driver_version,
                properties.shader_binary_uuid,
                properties.shader_binary_version
            ),
        }
    }
}
/// Shader binary compatibility key: `<vendor>:<device>:<binary identity>`.
/// The final part hashes the device, driver version and shader binary format.
pub fn shader_binary_key(device: &Device) -> String {
    let identity = BinaryIdentity::of(device);
    format!(
        "{:04x}:{:04x}:{}",
        identity.vendor,
        identity.device,
        &digest(identity.text.as_bytes())[..32]
    )
}

/// Returns the namespace and host capabilities required to reuse translations.
pub fn shader_translation_key(device: &Device) -> Result<(String, String)> {
    let namespace = host_name(&device.hardware().vendor);
    let capabilities = serde_json::to_vec(&device.capabilities().shader_host())
        .map_err(|error| Error::Message(format!("shader capabilities: {error}")))?;
    Ok((namespace, digest(&capabilities)))
}
pub(crate) struct ShaderDiskCache {
    translated: PathBuf,
    /// The records of replaced stages (`replaced_stages`).
    replaced_stages: PathBuf,
    /// Static prewarm records and their store file, beside the regular
    /// records, under `prewarm_vulkan_<vendor>`. Created when the store
    /// opens; the regular startup cache load does not read it.
    prepared: PathBuf,
    binary: PathBuf,
    config: ShaderCacheConfig,
    storage: Option<Arc<storage::Storage>>,
    dump_io: Mutex<()>,
    stats: Arc<Counters>,
    generator: u32,
    /// Hash of the device, driver version and shader binary format properties.
    driver: [u8; 16],
    /// The device's translation key, the second part of
    /// [`shader_translation_key`]: the digest of its shader host capabilities.
    translation_key: String,
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
impl ShaderDiskCache {
    pub(crate) fn configuration(&self) -> &ShaderCacheConfig {
        &self.config
    }
    pub(crate) fn open(device: &Device, config: ShaderCacheConfig) -> Result<Self> {
        let identity = BinaryIdentity::of(device);
        let (host, emulated_key) = shader_translation_key(device)?;
        let (prewarm_host, translation_key) = match &config.prewarm_translation {
            PrewarmTranslation::Emulated => (host, emulated_key),
            PrewarmTranslation::HostDriver(parameters) => {
                (format!("{host}_host_driver"), digest(parameters))
            }
        };
        Self::open_identity(
            config,
            identity.text.as_bytes(),
            &prewarm_host,
            translation_key,
            GENERATOR_VERSION,
        )
    }
    /// `host`: the API, vendor and GPU path the prewarm store belongs to.
    fn open_identity(
        config: ShaderCacheConfig,
        identity: &[u8],
        host: &str,
        translation_key: String,
        generator: u32,
    ) -> Result<Self> {
        if config.title.is_empty() {
            return Err(Error::InvalidComputeInput(
                "invalid shader disk cache title",
            ));
        }
        let mut base = config
            .directory
            .join(format!("v{FORMAT}"))
            .join(digest(config.title.as_bytes()));
        let mut translated = base.join("translated");
        let mut replaced_stages = base.join(replaced_stages::DIRECTORY);
        let mut binary = base.join(digest(identity)).join(BINARIES);
        if config.persistent {
            remove_earlier_formats(&config.directory);
            let canonical = |path: &Path| {
                fs::create_dir_all(path)
                    .and_then(|_| fs::canonicalize(path))
                    .map_err(|e| Error::Message(format!("shader cache: {e}")))
            };
            translated = canonical(&translated)?;
            replaced_stages = canonical(&replaced_stages)?;
            binary = canonical(&binary)?;
            base = canonical(&base)?;
        }
        let storage = config
            .persistent
            .then(|| storage::Storage::open(&base, &translated))
            .transpose()
            .map_err(|e| Error::Message(format!("shader cache writer: {e}")))?;
        Ok(Self {
            translated,
            replaced_stages,
            prepared: base.join(format!("prewarm_{host}")),
            binary,
            config,
            storage,
            dump_io: Mutex::new(()),
            stats: Arc::new(Counters::default()),
            generator,
            driver: Sha256::digest(identity)[..16]
                .try_into()
                .expect("a SHA-256 digest has 16 leading bytes"),
            translation_key,
        })
    }
    pub(crate) fn stats(&self) -> ShaderCacheStats {
        ShaderCacheStats {
            translation_hits: self.stats.translation.load(Ordering::Relaxed),
            binary_hits: self.stats.binary.load(Ordering::Relaxed),
            binary_misses: self.stats.binary_misses.load(Ordering::Relaxed),
            binary_rejections: self.stats.binary_rejections.load(Ordering::Relaxed),
            misses: self.stats.misses.load(Ordering::Relaxed),
            writes: self.stats.writes.load(Ordering::Relaxed),
            persistence_skipped: self.stats.skipped.load(Ordering::Relaxed),
            persistence_errors: self.stats.errors.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn flush(&self) -> Result<()> {
        self.storage
            .iter()
            .try_for_each(|storage| storage.flush())
            .map_err(|e| Error::Message(format!("shader cache: {e}")))
    }
    pub(crate) fn translate<
        T: Serialize + DeserializeOwned + jinnxd_shader::spirv::CompiledShaderMetadata,
    >(
        &self,
        input: &CompilationInput,
        kind: &str,
        store: TranslationStore,
        compile: impl FnOnce() -> Result<T>,
    ) -> Result<Translation<T>> {
        self.translate_with_decoder(input, kind, store, compile, decode_payload::<T>)
    }
    fn translate_with_decoder<
        T: Serialize + DeserializeOwned + jinnxd_shader::spirv::CompiledShaderMetadata,
    >(
        &self,
        input: &CompilationInput,
        kind: &str,
        store: TranslationStore,
        compile: impl FnOnce() -> Result<T>,
        mut decode: impl FnMut(&[u8]) -> Option<T>,
    ) -> Result<Translation<T>> {
        let compile = || compile().inspect_err(|error| self.dump_failure(input, error));
        if !self.config.persistent {
            let value = compile()?;
            self.dump(input, kind, &value);
            return Ok(Translation::new(value));
        }
        // Static prewarm compiles each pair and returns its record for the
        // prewarm store, without probing the regular translation cache.
        let TranslationStore::Regular(replaced) = store else {
            let value = compile()?;
            self.dump(input, kind, &value);
            let prewarm = self.prewarm_record(input, kind, &value);
            return Ok(Translation {
                value,
                record: None,
                prewarm,
            });
        };
        let mut earlier = None;
        let directory = &self.translated;
        let Some(storage) = &self.storage else {
            unreachable!("a persistent cache has its storage")
        };
        let mut probe = index::Probe::new(kind, input);
        for candidate in storage.candidates(&mut probe) {
            let known = storage.specialization(&candidate);
            if known.is_some_and(|footprint| !footprint.matches(input)) {
                continue;
            }
            let path = directory.join(&candidate.name);
            let (observed, record) = storage.read(&path);
            let Some(record) = record else {
                continue;
            };
            let Ok((stored_kind, canonical)) =
                serde_json::from_slice::<(String, CompilationInput)>(&record.key)
            else {
                continue;
            };
            if stored_kind != kind {
                continue;
            }
            if record.generator != self.generator {
                // No success metadata from another generator can widen this match.
                if canonical.matches_canonical(input) {
                    earlier = observed;
                }
                continue;
            }
            match decode(&record.payload) {
                Some(value) => {
                    let known = known.filter(|_| {
                        candidate
                            .specialization()
                            .zip(observed.as_ref())
                            .is_some_and(|(primed, observed)| {
                                observed.version.content_stamp() == Some(primed.stamp)
                            })
                    });
                    let cold = if known.is_none() {
                        canonical.successful_specialization(&value).map(Arc::new)
                    } else {
                        None
                    };
                    if let (Some(footprint), Some(observed)) = (&cold, &observed) {
                        storage.prime(&candidate, observed, footprint.clone());
                    }
                    let footprint = known.or(cold.as_ref());
                    let matches = footprint.map_or_else(
                        || canonical.matches_canonical(input),
                        |footprint| canonical.matches_successful(input, footprint),
                    );
                    if !matches {
                        continue;
                    }
                    self.stats.translation.fetch_add(1, Ordering::Relaxed);
                    input.record_cached_resource_queries(&value);
                    self.dump(input, kind, &value);
                    if let Some(replaced) = &replaced {
                        storage.remove(replaced);
                    }
                    return Ok(Translation::new(value));
                }
                None => {
                    // A malformed payload has no successful dependency metadata.
                    // Preserve the existing conservative removal boundary.
                    if canonical.matches_canonical(input)
                        && let Some(observed) = observed
                    {
                        storage.remove(&observed);
                    }
                }
            }
        }
        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        let value = compile()?;
        self.dump(input, kind, &value);
        let canonical = input.specialization_only(&value);
        let key = serde_json::to_vec(&(kind, &canonical))
            .map_err(|e| Error::Message(format!("shader cache specialization: {e}")))?;
        let record = encode_payload(&value).and_then(|payload| {
            let specialization = canonical.successful_specialization(&value).map(Arc::new);
            self.prepare_record(&key, &payload, earlier, specialization)
        });
        Ok(Translation {
            value,
            record,
            prewarm: None,
        })
    }
    /// A static prewarm program's record for the prewarm store, keyed by
    /// its canonical capture as the regular records are.
    fn prewarm_record<T: Serialize + jinnxd_shader::spirv::CompiledShaderMetadata>(
        &self,
        input: &CompilationInput,
        kind: &str,
        value: &T,
    ) -> Option<PrewarmRecord> {
        let canonical = input.specialization_only(value);
        let key = serde_json::to_vec(&(kind, &canonical)).ok()?;
        let bytes = record::encode(&Record {
            generator: self.generator,
            payload: encode_payload(value)?,
            key: key.clone(),
        })?;
        Some(PrewarmRecord {
            program: PreparedProgram {
                input: Arc::new(canonical),
                path: self.prepared.join(format!("{}.cache", digest(&key))),
            },
            bytes,
        })
    }
    /// A translated program's record, with the records of the stages
    /// `replacements` replaces, made on a compile worker. `None` when
    /// the cache does not persist or record serialization fails.
    pub(crate) fn prepare_translated(
        &self,
        input: &CompilationInput,
        translated: &super::TranslatedProgram,
        replacements: Option<&super::StageReplacements>,
    ) -> Option<PreparedTranslation> {
        match translated {
            super::TranslatedProgram::Compute(value) => {
                self.prepare_translation(input, "compute", value.as_ref(), replacements)
            }
            super::TranslatedProgram::Graphics(value) => {
                self.prepare_translation(input, "graphics", value.as_ref(), replacements)
            }
        }
    }
    fn prepare_translation<T: Serialize + jinnxd_shader::spirv::CompiledShaderMetadata>(
        &self,
        input: &CompilationInput,
        kind: &str,
        translated: &T,
        replacements: Option<&super::StageReplacements>,
    ) -> Option<PreparedTranslation> {
        // This entry runs only on native workers; even dump-only policies stay
        // off the GPU producer. No translation-record probe is performed.
        self.dump(input, kind, translated);
        if !self.config.persistent {
            return None;
        }
        let canonical = input.specialization_only(translated);
        let key = serde_json::to_vec(&(kind, &canonical)).ok()?;
        let payload = encode_payload(translated)?;
        let specialization = canonical
            .successful_specialization(translated)
            .map(Arc::new);
        let record = self.prepare_record(&key, &payload, None, specialization)?;
        Some(PreparedTranslation {
            replaced_stages: replacements.map_or_else(Vec::new, |replacements| {
                self.prepare_replaced_stages(&canonical, replacements)
            }),
            ..record
        })
    }
    /// A translation record for the writer queue, replacing `earlier`.
    fn prepare_record(
        &self,
        key: &[u8],
        payload: &[u8],
        earlier: Option<storage::Removal>,
        specialization: Option<Arc<jinnxd_shader::SuccessfulSpecialization>>,
    ) -> Option<PreparedTranslation> {
        self.storage.as_ref()?;
        Some(PreparedTranslation {
            record: self.prepare_write(&self.translated, key, payload, earlier, specialization),
            replaced_stages: Vec::new(),
        })
    }
    /// Queues the record, with those of its replaced stages, for the writer
    /// thread.
    pub(crate) fn save_translated(&self, translation: PreparedTranslation) {
        if let Some(storage) = &self.storage {
            storage.queue(translation.record);
            for stage in translation.replaced_stages {
                storage.queue(stage);
            }
        }
    }
    fn dump(&self, input: &CompilationInput, kind: &str, host: &impl Serialize) {
        if self.config.dump_directory.is_none() {
            return;
        }
        let Ok(host) = serde_json::to_vec(host) else {
            return;
        };
        self.write_dump(input, kind, ("host.json", host));
    }
    /// Failed programs keep their guest capture next to the error, so the
    /// failing shader can be replayed offline.
    pub(crate) fn dump_failure(&self, input: &CompilationInput, error: &Error) {
        if self.config.dump_directory.is_some() {
            let kind = if input.stages()[0].stage() == Stage::Compute {
                "compute"
            } else {
                "graphics"
            };
            self.write_dump(input, kind, ("error.txt", error.to_string().into_bytes()));
        }
    }
    fn write_dump(&self, input: &CompilationInput, kind: &str, result: (&str, Vec<u8>)) {
        if self.config.dump_directory.is_none() {
            return;
        }
        let Ok(guest) = serde_json::to_vec(input) else {
            return;
        };
        let name = format!("{kind}-{}", digest(&guest));
        // Diagnostics must not change shader readiness. Captured code contains
        // the exact SPH and sparse discovery extensions, without rereading guest
        // memory or manufacturing bytes for unmapped holes.
        for (suffix, bytes) in [("guest.json", guest), result] {
            self.write_dump_file(&format!("{name}.{suffix}"), &bytes);
        }
    }
    /// Whether the cache writes dumps: a dump directory is set.
    pub(crate) fn dumps(&self) -> bool {
        self.config.dump_directory.is_some()
    }
    /// Writes the module `words` whose SHA-256 is `hash` as `<hash>.spv` in the dump directory,
    /// unless it is there.
    pub(crate) fn dump_module(&self, hash: &str, words: &[u32]) {
        let Some(directory) = &self.config.dump_directory else {
            return;
        };
        let name = format!("{hash}.spv");
        let path = directory
            .join(digest(self.config.title.as_bytes()))
            .join(&name);
        if !path.exists() {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            self.write_dump_file(&name, &bytes);
        }
    }
    /// Writes `bytes` as the file `name` in the title's dump directory, through a temporary file
    /// so a reader never sees part of it.
    fn write_dump_file(&self, name: &str, bytes: &[u8]) {
        let Some(directory) = &self.config.dump_directory else {
            return;
        };
        let directory = directory.join(digest(self.config.title.as_bytes()));
        let _io = self.dump_io.lock().unwrap_or_else(|e| e.into_inner());
        if fs::create_dir_all(&directory).is_err() {
            return;
        }
        let path = directory.join(name);
        let temporary = directory.join(format!(
            ".dump-{}-{}",
            std::process::id(),
            TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temporary, &path)
        })();
        if let Err(error) = result {
            log::debug!(target: "Gpu", "Shader dump {} not written: {error}", path.display());
            if temporary.exists()
                && let Err(error) = fs::remove_file(&temporary)
            {
                log::debug!(target: "Gpu", "Shader dump temporary {} not removed: {error}", temporary.display());
            }
        }
    }
    pub(crate) fn binary_key(
        sources: &[StageSource],
        layout: &crate::descriptor_pool::DescriptorLayoutKey,
        push_constants: &[ash::vk::PushConstantRange],
        fragment_flags: ash::vk::ShaderCreateFlagsEXT,
    ) -> Vec<u8> {
        let stages: Vec<_> = sources
            .iter()
            .map(|s| {
                (
                    s.stage.as_raw(),
                    // A record holds its key: the module itself is ten times its binary.
                    super::replacement::module_hash(&s.words),
                    &s.specialization,
                    s.transform_feedback.as_ref().map(|v| {
                        v.iter()
                            .map(|b| (b.buffer, b.stride, b.data_size))
                            .collect::<Vec<_>>()
                    }),
                )
            })
            .collect();
        // The driver compiles against the declared set layouts, including the
        // push descriptor flag of the uniform set.
        let constants: Vec<_> = push_constants
            .iter()
            .map(|p| (p.stage_flags.as_raw(), p.offset, p.size))
            .collect();
        // Ordered stages define next_stage and whether LINK_STAGE is enabled.
        let key = (FORMAT, stages, layout.encoded(), constants);
        // Required subgroup sizes are keyed only where a stage has one.
        let required: Vec<_> = sources
            .iter()
            .map(|s| {
                s.required_subgroup_size
                    .map(|required| (required.size, required.full_subgroups))
            })
            .collect();
        // Creation flags a device feature adds to the fragment stage are keyed only where set.
        let fragment_flags = sources
            .iter()
            .any(|s| s.stage == ash::vk::ShaderStageFlags::FRAGMENT)
            .then_some(fragment_flags.as_raw())
            .filter(|flags| *flags != 0);
        match (required.iter().all(Option::is_none), fragment_flags) {
            (true, None) => serde_json::to_vec(&key),
            (false, None) => serde_json::to_vec(&(key, required)),
            (_, Some(flags)) => serde_json::to_vec(&(key, required, flags)),
        }
        .expect("shader key contains serializable values")
    }
    /// Binaries are keyed by their SPIR-V, so they stay valid across generator
    /// versions.
    pub(crate) fn binaries(&self, key: &[u8], stages: usize) -> Option<Vec<Vec<u8>>> {
        if !self.config.persistent {
            return None;
        }
        let values = self.read_binaries(key, stages);
        let counter = if values.is_some() {
            &self.stats.binary
        } else {
            &self.stats.binary_misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        values
    }

    pub(crate) fn reject_binaries(&self) {
        self.stats.binary_rejections.fetch_add(1, Ordering::Relaxed);
    }

    fn read_binaries(&self, key: &[u8], stages: usize) -> Option<Vec<Vec<u8>>> {
        let values: Vec<serde_bytes_vec::Bytes> =
            decode_payload(&self.read(&self.binary, key)?.payload)?;
        let values: Vec<Vec<u8>> = values.into_iter().map(|bytes| bytes.0).collect();
        if values.len() != stages || values.iter().any(Vec::is_empty) {
            return None;
        }
        Some(values)
    }
    pub(crate) fn store_binaries(&self, key: &[u8], binaries: &[Vec<u8>]) {
        let binaries: Vec<_> = binaries
            .iter()
            .map(|b| serde_bytes_vec::Borrowed(b))
            .collect();
        if let Some(payload) = encode_payload(&binaries) {
            self.write(&self.binary, key, &payload);
        }
    }
    /// The regular records' captures.
    fn captures_while(
        &self,
        continue_reading: impl Fn() -> bool + Send + 'static,
    ) -> ShaderCaptureReader {
        let files = if self.config.persistent {
            record_files(&self.translated)
        } else {
            Default::default()
        };
        ShaderCaptureReader {
            total: files.len(),
            files: files.into_iter(),
            storage: self.storage.clone(),
            continue_reading: Box::new(continue_reading),
        }
    }
    /// The regular records' captures as the inputs `retarget` gives.
    fn session_captures_while(
        &self,
        retarget: impl Fn(CompilationInput) -> Option<CompilationInput> + Send + 'static,
        continue_reading: impl Fn() -> bool + Send + 'static,
    ) -> SessionCaptures {
        SessionCaptures {
            records: self.captures_while(continue_reading),
            retarget: Box::new(retarget),
            directory: self.translated.clone(),
            generator: self.generator,
            returned: HashSet::new(),
        }
    }
    /// The record stored for `key`, from any generator version.
    fn read(&self, directory: &Path, key: &[u8]) -> Option<Record> {
        if !self.config.persistent {
            return None;
        }
        let (_, record) = self
            .storage
            .as_ref()?
            .read(&directory.join(format!("{}.cache", digest(key))));
        let record = record?;
        (record.key == key).then_some(record)
    }
    /// Queue a bounded record without waiting for disk IO. True means admitted;
    /// flush provides an explicit publication barrier.
    fn write(&self, directory: &Path, key: &[u8], payload: &[u8]) -> bool {
        self.write_replacing(directory, key, payload, None)
    }
    fn write_replacing(
        &self,
        directory: &Path,
        key: &[u8],
        payload: &[u8],
        earlier: Option<storage::Removal>,
    ) -> bool {
        self.write_specialized(directory, key, payload, earlier, None)
    }
    fn write_specialized(
        &self,
        directory: &Path,
        key: &[u8],
        payload: &[u8],
        earlier: Option<storage::Removal>,
        specialization: Option<Arc<jinnxd_shader::SuccessfulSpecialization>>,
    ) -> bool {
        let Some(storage) = &self.storage else {
            return false;
        };
        storage.queue(self.prepare_write(directory, key, payload, earlier, specialization))
    }
    fn prepare_write(
        &self,
        directory: &Path,
        key: &[u8],
        payload: &[u8],
        earlier: Option<storage::Removal>,
        specialization: Option<Arc<jinnxd_shader::SuccessfulSpecialization>>,
    ) -> storage::PreparedWrite {
        storage::Storage::prepare(
            directory.join(format!("{}.cache", digest(key))),
            Record {
                generator: self.generator,
                key: key.into(),
                payload: payload.into(),
            },
            directory == self.translated,
            earlier,
            self.stats.clone(),
            specialization,
        )
    }
}

/// The API and the vendor's first word in lowercase, without invalid file
/// name characters. Prepared programs carry host SPIR-V, so the API and
/// vendor select the prewarm store directory.
fn host_name(vendor: &str) -> String {
    let vendor = vendor.to_lowercase();
    let vendor = vendor.split(' ').next().unwrap_or_default();
    let vendor: String = vendor
        .chars()
        .filter(|c| {
            !matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*') && !c.is_control()
        })
        .collect();
    format!("vulkan_{vendor}")
}
/// The record files of a directory.
fn record_files(directory: &Path) -> Vec<PathBuf> {
    fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "cache")
        })
        .collect()
}
/// Removes the directories of earlier record formats (`v` and a number below
/// `FORMAT`) next to the current one.
fn remove_earlier_formats(directory: &Path) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let earlier = name
            .to_str()
            .and_then(|name| name.strip_prefix('v'))
            .filter(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|number| number.parse::<u32>().ok())
            .is_some_and(|format| format < FORMAT);
        if earlier && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(test)]
mod tests;
