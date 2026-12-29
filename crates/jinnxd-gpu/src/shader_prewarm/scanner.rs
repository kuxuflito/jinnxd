use super::{
    archive,
    bnsh::{bnsh, merge_bnsh_pair, sharcb},
    containers::{decompress, gunzip, narc, read_bounded, sarc, u8_archive, yaz0},
    glslc, ndsr, unreal, zip_archive,
};
use jinnxd_shader::{ComputeState, GRAPHICS_HEADER_WORDS, MeshState, ShaderIsa, Stage};
use std::{
    collections::{BTreeMap, HashSet},
    io::{Read, Seek, SeekFrom},
    rc::Rc,
    sync::Arc,
};

pub trait ShaderScanStream: Read + Seek {}
impl<T: Read + Seek> ShaderScanStream for T {}
/// File enumerators provide startup-owned handles; scanning performs no title IO
/// on compiler or command threads. The same API accepts mounted content streams.
pub struct ShaderScanFile<'a> {
    pub path: String,
    pub open: Box<dyn FnMut() -> std::io::Result<Box<dyn ShaderScanStream + 'a>> + 'a>,
}
#[derive(Clone, Debug, Default)]
pub struct ScanProgress {
    pub files_read: usize,
    pub files_with_shaders: usize,
    pub failed_files: usize,
    pub programs: usize,
    pub stages: usize,
    /// The program count or byte limit stopped the scan; files after the one
    /// that reached it were not read.
    pub limit_reached: bool,
}
/// A guest stage by its code, which a graphics stage starts with its program header, and the
/// compiler's constant data, which it reads as constant bank 1.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StaticStage {
    pub stage: Stage,
    pub code: Arc<[u8]>,
    pub cb1: Arc<[u8]>,
}
/// A guest program as its files or its creation give it, without a draw's state and resources.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StaticProgram {
    Graphics {
        isa: ShaderIsa,
        vertex_a: Option<StaticStage>,
        /// In pipeline order.
        stages: Vec<StaticStage>,
        /// The `SET_TESSELLATION_PARAMETERS` word a bind of the program writes, if it writes one.
        tessellation: Option<u32>,
        mesh: Option<MeshState>,
        primitive_header: Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>,
    },
    Compute {
        isa: ShaderIsa,
        stage: StaticStage,
        state: ComputeState,
        /// The first and end byte of the buffer records in a packed bank 0.
        packed_buffer_bytes: Option<(u16, u16)>,
    },
}
/// A stage's order: its kind, then its code and constant bank 1 bytes.
type StageSortKey<'a> = (u8, &'a [u8], &'a [u8]);
fn stage_sort_key(stage: &StaticStage) -> StageSortKey<'_> {
    (stage_ordinal(stage.stage), &stage.code, &stage.cb1)
}
/// The instruction sets by their number in sort keys and SSP1 program records.
const ISA_ORDER: [ShaderIsa; 2] = [ShaderIsa::Maxwell, ShaderIsa::Ampere];
pub(super) fn isa_ordinal(isa: ShaderIsa) -> u8 {
    ISA_ORDER
        .iter()
        .position(|&known| known == isa)
        .expect("every instruction set has an ordinal") as u8
}
pub(super) fn isa_from_ordinal(ordinal: u8) -> Option<ShaderIsa> {
    ISA_ORDER.get(usize::from(ordinal)).copied()
}
impl StaticProgram {
    pub(super) fn sort_key(
        &self,
    ) -> (
        u8,
        u8,
        Vec<StageSortKey<'_>>,
        [u32; 6],
        Option<&[u64; GRAPHICS_HEADER_WORDS]>,
    ) {
        match self {
            Self::Graphics {
                isa,
                vertex_a,
                stages,
                tessellation,
                mesh,
                primitive_header,
            } => {
                let mut entries =
                    Vec::with_capacity(stages.len() + usize::from(vertex_a.is_some()));
                if let Some(a) = vertex_a {
                    entries.push(stage_sort_key(a));
                }
                entries.extend(stages.iter().map(stage_sort_key));
                let [with_mesh, shader_a, shader_b, init_shader] = match mesh {
                    Some(m) => [1, m.shader_a, m.shader_b, m.init_shader],
                    None => [0; 4],
                };
                let meta = [
                    with_mesh,
                    shader_a,
                    shader_b,
                    init_shader,
                    u32::from(tessellation.is_some()),
                    tessellation.unwrap_or(0),
                ];
                (
                    0,
                    isa_ordinal(*isa),
                    entries,
                    meta,
                    primitive_header.as_deref(),
                )
            }
            Self::Compute {
                isa,
                stage,
                state,
                packed_buffer_bytes,
            } => {
                let packed = match packed_buffer_bytes {
                    Some((start, end)) => (u32::from(*end) << 16) | u32::from(*start),
                    None => 0,
                };
                (
                    1,
                    isa_ordinal(*isa),
                    vec![stage_sort_key(stage)],
                    [
                        state.local_size[0],
                        state.local_size[1],
                        state.local_size[2],
                        state.local_memory_bytes,
                        state.shared_memory_bytes,
                        packed,
                    ],
                    None,
                )
            }
        }
    }
    pub(super) fn iter_stages(&self) -> impl Iterator<Item = &StaticStage> {
        let (first, rest) = match self {
            Self::Graphics {
                vertex_a, stages, ..
            } => (vertex_a.as_ref(), stages.as_slice()),
            Self::Compute { stage, .. } => (Some(stage), &[][..]),
        };
        first.into_iter().chain(rest.iter())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ScanLimits {
    pub max_file_bytes: usize,
    pub max_programs: usize,
    pub max_shader_bytes: usize,
}
impl Default for ScanLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 512 * 1024 * 1024,
            max_programs: 65536,
            max_shader_bytes: 2048 * 1024 * 1024,
        }
    }
}
/// The most zstd dictionary bytes a scan keeps.
const MAX_DICTIONARY_BYTES: usize = 256 * 1024 * 1024;
/// Dictionary-first scanning, bounded decompression and content deduplication.
/// Run on the startup/prewarm thread, never the command/render thread.
pub struct ShaderScanner {
    limits: ScanLimits,
    /// Zstd dictionaries by id. An archive reader shares the map for the archive's duration;
    /// a dictionary found inside the archive copies it (`Rc::make_mut`).
    dictionaries: Rc<BTreeMap<u32, Vec<u8>>>,
    programs: HashSet<StaticProgram>,
    bytes: usize,
    dictionary_bytes: usize,
    found_in_file: bool,
    limit_reached: bool,
}
impl ShaderScanner {
    pub fn new(limits: ScanLimits) -> Self {
        Self {
            limits,
            dictionaries: Rc::default(),
            programs: HashSet::new(),
            bytes: 0,
            dictionary_bytes: 0,
            found_in_file: false,
            limit_reached: false,
        }
    }
    /// Whether the scanner stopped because it reached a program or byte limit.
    pub fn limit_reached(&self) -> bool {
        self.limit_reached
    }
    /// Whether a game file may hold shader binaries. Every Yaz0-compressed
    /// SARC archive (`.szs`) is a candidate, whatever its base name: games
    /// such as Super Mario Odyssey keep shaders in model and object archives.
    pub fn is_candidate(path: &str) -> bool {
        let mut name = path.to_ascii_lowercase();
        if name.ends_with(".pak")
            || name.ends_with(".pak.patch")
            || name.ends_with(".zip")
            || name.ends_with(".narc")
            || name.ends_with(".utoc")
            || name.ends_with(".ucas")
            || name.ends_with(".ushaderbytecode")
            || name.ends_with("materialarchive.arc")
            || name.ends_with(".mtrl")
            || name.contains("zsdic")
            || name.ends_with(".szs")
            || name.ends_with(".sbfsha")
            || name.ends_with(".sbnsh")
            || name.ends_with(".bnsh_vsh")
            || name.ends_with(".bnsh_fsh")
        {
            return true;
        }
        let file_name = name.rsplit('/').next().unwrap_or(&name);
        let in_shader_dir = name.contains("/shader/")
            || name.contains("/shaders/")
            || name.contains("/shd/")
            || name.starts_with("shader/")
            || name.starts_with("shaders/")
            || name.starts_with("shd/");
        // The video library keeps its shaders in the data files it names after itself.
        if file_name.starts_with("ndve-") {
            return true;
        }
        let shader_hint = in_shader_dir || file_name.contains("shader");
        if shader_hint
            && (name.ends_with(".arc")
                || name.ends_with(".arc.gz")
                || name.ends_with(".bin.gz")
                || (in_shader_dir && !file_name.contains('.')))
        {
            return true;
        }
        let mut zst = false;
        if name.ends_with(".zst") {
            name.truncate(name.len() - 4);
            zst = true;
        } else if name.ends_with(".zs") {
            name.truncate(name.len() - 3);
        }
        if name.ends_with(".bfres") {
            return !zst || shader_hint;
        }
        if zst && name.ends_with(".arc") {
            return true;
        }
        [
            ".bfsha",
            ".bnsh",
            ".bshdat",
            ".nsh",
            ".sharcb",
            ".sharc",
            ".esetb.byml",
            ".vsetb.byml",
            ".ptcl",
            ".blarc",
            ".sarc",
            ".ssarc",
            ".gfpak",
            ".pack",
            ".zsdic",
            ".nin_nx_nvn",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    }
    /// Whether an unknown or extensionless file path is worth magic-sniffing for
    /// container or shader signatures (skips already-known candidates and
    /// common media/text/metadata extensions).
    pub fn is_sniff_candidate(path: &str) -> bool {
        !Self::is_candidate(path) && !is_ignored_media_or_text(path)
    }
    /// Peeks the header and footer of `stream` (rewinding afterward) to detect
    /// any supported container or shader format purely by magic bytes.
    pub fn sniff_stream(stream: &mut (impl Read + Seek)) -> std::io::Result<bool> {
        let (head, tail) = peek_head_and_tail(stream)?;
        Ok(classify_stream(&head, &tail) != StreamContainer::Flat
            || has_shader_or_container_magic(&head))
    }
    /// Scans `files`, dictionaries (`zsdic` files) first, and atomically publishes SSP1.
    /// Each file is read as the container its magic bytes name, or as flat bytes.
    /// Unreadable files do not stop discovery of the remaining game's files;
    /// reaching the output limit does.
    pub fn build(
        &mut self,
        files: &mut [ShaderScanFile<'_>],
        output: impl AsRef<std::path::Path>,
    ) -> std::io::Result<ScanProgress> {
        let mut progress = ScanProgress::default();
        let (mut skip, bnsh_pairs) = find_bnsh_pairs(files);
        let utoc_pairs = find_utoc_pairs(files, &mut skip);
        'files: for dictionary in [true, false] {
            for (index, file) in files.iter_mut().enumerate() {
                if skip[index] || file.path.to_ascii_lowercase().contains("zsdic") != dictionary {
                    continue;
                }
                progress.files_read += 1;
                self.found_in_file = false;
                let result = (|| {
                    let mut stream = (file.open)()?;
                    self.scan_stream(&mut stream)
                })();
                match result {
                    Ok(()) => {}
                    Err(_) => progress.failed_files += 1,
                }
                if !dictionary && self.found_in_file {
                    progress.files_with_shaders += 1;
                }
                if self.limit_reached {
                    break 'files;
                }
            }
        }
        self.scan_utoc_pairs(files, &utoc_pairs, &mut progress);
        self.scan_bnsh_pairs(files, &bnsh_pairs, &mut progress);
        progress.limit_reached = self.limit_reached;
        let mut programs = self.programs.iter().cloned().collect::<Vec<_>>();
        programs.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
        super::StaticProgramFile::write(output, &programs)?;
        progress.programs = programs.len();
        let mut stages = HashSet::new();
        for program in &programs {
            for stage in program.iter_stages() {
                stages.insert((stage.stage, stage.code.clone(), stage.cb1.clone()));
            }
        }
        progress.stages = stages.len();
        Ok(progress)
    }
    fn scan_utoc_pairs(
        &mut self,
        files: &mut [ShaderScanFile<'_>],
        pairs: &[(usize, usize)],
        progress: &mut ScanProgress,
    ) {
        for &(utoc_idx, ucas_idx) in pairs {
            if self.limit_reached {
                break;
            }
            progress.files_read += 1;
            self.found_in_file = false;
            let result = (|| {
                let mut utoc = (files[utoc_idx].open)()?;
                let mut ucas = (files[ucas_idx].open)()?;
                self.scan_iostore(&mut utoc, &mut ucas)
            })();
            if result.is_err() {
                progress.failed_files += 1;
            }
            if self.found_in_file {
                progress.files_with_shaders += 1;
            }
        }
    }
    fn scan_bnsh_pairs(
        &mut self,
        files: &mut [ShaderScanFile<'_>],
        pairs: &[(usize, usize)],
        progress: &mut ScanProgress,
    ) {
        for &(vsh_idx, fsh_idx) in pairs {
            if self.limit_reached {
                break;
            }
            self.found_in_file = false;
            let (vsh, fsh) = (
                read_scan_file(&mut files[vsh_idx], self.limits.max_file_bytes, progress),
                read_scan_file(&mut files[fsh_idx], self.limits.max_file_bytes, progress),
            );
            let succeeded = usize::from(vsh.is_ok()) + usize::from(fsh.is_ok());
            match (vsh, fsh) {
                (Ok(vsh), Ok(fsh)) => {
                    if self.scan_paired_bnsh(&vsh, &fsh).is_err() {
                        progress.failed_files += 2;
                    }
                }
                (Ok(data), Err(_)) | (Err(_), Ok(data)) => {
                    if self.scan(&data).is_err() {
                        progress.failed_files += 1;
                    }
                }
                (Err(_), Err(_)) => {}
            }
            if self.found_in_file {
                progress.files_with_shaders += succeeded;
            }
        }
    }
    pub fn scan(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.visit(data, 0)
    }
    /// Dispatches a seekable stream by magic bytes (Retro package, UE Pak,
    /// ZIP/ZIP64) without relying on filename extensions. A stream that is no
    /// container, or that fails to read as the one it looks like, is scanned
    /// as flat bytes.
    fn scan_stream(&mut self, stream: &mut (impl Read + Seek)) -> std::io::Result<()> {
        let (head, tail) = peek_head_and_tail(stream)?;
        let container = classify_stream(&head, &tail);
        let result = match container {
            StreamContainer::RetroPackage => self.scan_package(stream),
            StreamContainer::UePak => self.scan_ue_pak(stream),
            StreamContainer::Zip => self.scan_zip(stream),
            StreamContainer::Flat => return self.scan_flat(stream),
        };
        result.or_else(|error| {
            log::debug!("Static shaders: read a file as flat bytes, not as {container:?}: {error}");
            stream.seek(SeekFrom::Start(0))?;
            self.scan_flat(stream)
        })
    }
    fn scan_flat(&mut self, stream: &mut impl Read) -> std::io::Result<()> {
        let data = read_bounded(stream, self.limits.max_file_bytes)?;
        self.scan(&data)
    }
    fn scan_package(&mut self, stream: &mut (impl Read + Seek)) -> std::io::Result<()> {
        archive::read_package(stream, |data| self.visit(data, 0))
    }
    fn scan_zip(&mut self, stream: &mut (impl Read + Seek)) -> std::io::Result<()> {
        let dictionaries = Rc::clone(&self.dictionaries);
        let max_file_bytes = self.limits.max_file_bytes;
        zip_archive::read_zip(stream, &dictionaries, max_file_bytes, |data| {
            self.visit(data, 0)
        })
    }
    fn scan_ue_pak(&mut self, stream: &mut (impl Read + Seek)) -> std::io::Result<()> {
        let dictionaries = Rc::clone(&self.dictionaries);
        let max_file_bytes = self.limits.max_file_bytes;
        unreal::read_pak(stream, &dictionaries, max_file_bytes, |data| {
            self.visit(data, 0)
        })
    }
    fn scan_iostore(
        &mut self,
        utoc: &mut (impl Read + Seek),
        ucas: &mut (impl Read + Seek),
    ) -> std::io::Result<()> {
        let dictionaries = Rc::clone(&self.dictionaries);
        let max_file_bytes = self.limits.max_file_bytes;
        unreal::read_iostore(utoc, ucas, &dictionaries, max_file_bytes, |data| {
            self.visit(data, 0)
        })
    }
    fn scan_paired_bnsh(&mut self, vsh: &[u8], fsh: &[u8]) -> std::io::Result<()> {
        let vsh_programs = bnsh(vsh);
        let fsh_programs = bnsh(fsh);
        if !vsh_programs.is_empty()
            && vsh_programs.len() == fsh_programs.len()
            && let Some(merged) = vsh_programs
                .into_iter()
                .zip(fsh_programs)
                .map(|(v, f)| merge_bnsh_pair(v, f))
                .collect::<Option<Vec<_>>>()
        {
            for program in merged {
                self.add(program)?;
            }
            return Ok(());
        }
        self.scan(vsh)?;
        self.scan(fsh)
    }
    fn visit(&mut self, data: &[u8], depth: usize) -> std::io::Result<()> {
        if data.len() < 8 || depth > 4 || self.limit_reached {
            return Ok(());
        }
        if data.len() > self.limits.max_file_bytes {
            return Err(invalid("shader scan file exceeds limit"));
        }
        if matches!(&data[..4], b"BNTX" | b"FSTM" | b"FSAR" | b"\x1aE\xdf\xa3") {
            return Ok(());
        }
        if data.starts_with(b"RFRM") {
            return archive::read_programs(data, |program| self.add(program));
        }
        if u32_at(data, 0) == Some(0xec30_a437) {
            let id = u32_at(data, 4).ok_or_else(|| invalid("truncated zstd dictionary"))?;
            let old = self.dictionaries.get(&id).map_or(0, Vec::len);
            let total = self
                .dictionary_bytes
                .saturating_sub(old)
                .checked_add(data.len())
                .ok_or_else(|| invalid("dictionary bytes overflow"))?;
            if total > MAX_DICTIONARY_BYTES || (old == 0 && self.dictionaries.len() >= 1024) {
                return Err(invalid("dictionary capture exceeds limits"));
            }
            Rc::make_mut(&mut self.dictionaries).insert(id, data.to_vec());
            self.dictionary_bytes = total;
            return Ok(());
        }
        if u32_at(data, 0) == Some(0xfd2f_b528) {
            let expanded = decompress(data, &self.dictionaries, self.limits.max_file_bytes)?;
            return self.visit(&expanded, depth + 1);
        }
        if data.starts_with(b"Yaz0") {
            return self.visit(&yaz0(data, self.limits.max_file_bytes)?, depth + 1);
        }
        if data.starts_with(&[0x1f, 0x8b, 0x08]) {
            return self.visit(&gunzip(data, self.limits.max_file_bytes)?, depth + 1);
        }
        if data.starts_with(b"SARC") {
            for file in sarc(data)? {
                self.visit(file, depth + 1)?;
            }
            return Ok(());
        }
        if data.starts_with(b"NARC") {
            for file in narc(data)? {
                self.visit(file, depth + 1)?;
            }
            return Ok(());
        }
        if data.starts_with(b"U\xaa8-") {
            for file in u8_archive(data)? {
                self.visit(file, depth + 1)?;
            }
            return Ok(());
        }
        if data.starts_with(b"BAHS") {
            for program in sharcb(data) {
                self.add(program)?;
            }
            return Ok(());
        }
        if data.starts_with(b"NDSR") {
            return ndsr::read_ndsr(data, &mut |program| self.add(program));
        }
        if data.starts_with(b"NDVE") {
            return ndsr::read_ndve(data, &mut |program| self.add(program));
        }
        if data.starts_with(b"MSHD") {
            return glslc::read_mshd(data, &mut |program| self.add(program));
        }
        if data.starts_with(b"NSNX") {
            return glslc::read_nsnx(data, &mut |program| self.add(program));
        }
        if glslc::read_s2g_container(data, &mut |program| self.add(program))? {
            return Ok(());
        }
        let mut excluded = Vec::new();
        for offset in occurrences(data, b"BNSH") {
            if data.get(offset + 12..offset + 14) != Some(&[0xff, 0xfe]) {
                continue;
            }
            let Some(size) = u32_at(data, offset + 0x1c) else {
                continue;
            };
            let end = offset.saturating_add(size as usize).min(data.len());
            if end > offset {
                let parsed = bnsh(&data[offset..end]);
                if !parsed.is_empty() {
                    excluded.push(offset..end);
                    for program in parsed {
                        self.add(program)?;
                    }
                }
            }
        }
        glslc::scan_glslc(data, &mut excluded, &mut |program| self.add(program))?;
        archive::scan_raw_nvn(data, &excluded, &mut |program| self.add(program))?;
        Ok(())
    }
    fn add(&mut self, program: StaticProgram) -> std::io::Result<()> {
        if !is_valid_program(&program) {
            return Ok(());
        }
        self.found_in_file = true;
        if self.programs.contains(&program) {
            return Ok(());
        }
        let size = program
            .iter_stages()
            .try_fold(0usize, |total, stage| {
                total
                    .checked_add(stage.code.len())
                    .and_then(|n| n.checked_add(stage.cb1.len()))
            })
            .ok_or_else(|| invalid("shader scan bytes overflow"))?;
        if self.programs.len() >= self.limits.max_programs
            || size > self.limits.max_shader_bytes.saturating_sub(self.bytes)
        {
            self.limit_reached = true;
            return Ok(());
        }
        self.bytes += size;
        self.programs.insert(program);
        Ok(())
    }
}

fn is_valid_program(program: &StaticProgram) -> bool {
    match program {
        StaticProgram::Compute { stage, state, .. } => {
            stage.stage == Stage::Compute
                && state.local_size.iter().all(|&s| s > 0)
                && !stage.code.is_empty()
        }
        StaticProgram::Graphics {
            isa,
            vertex_a,
            stages,
            mesh,
            primitive_header,
            ..
        } => {
            if stages.is_empty()
                || stages.iter().any(|s| s.stage == Stage::Compute)
                || stages
                    .windows(2)
                    .any(|w| stage_ordinal(w[0].stage) >= stage_ordinal(w[1].stage))
            {
                return false;
            }
            let is_mesh = stages
                .iter()
                .any(|s| matches!(s.stage, Stage::Task | Stage::Mesh));
            if is_mesh {
                let kinds: Vec<Stage> = stages.iter().map(|s| s.stage).collect();
                if *isa != ShaderIsa::Ampere
                    || vertex_a.is_some()
                    || mesh.is_none()
                    || !matches!(
                        kinds.as_slice(),
                        [Stage::Task, Stage::Mesh]
                            | [Stage::Task, Stage::Mesh, Stage::Fragment]
                            | [Stage::Mesh]
                            | [Stage::Mesh, Stage::Fragment]
                    )
                {
                    return false;
                }
            } else {
                if mesh.is_some()
                    || primitive_header.is_some()
                    || stages[0].stage != Stage::Vertex
                    || stages.iter().any(|s| s.stage == Stage::TessellationControl)
                        != stages
                            .iter()
                            .any(|s| s.stage == Stage::TessellationEvaluation)
                {
                    return false;
                }
                if let Some(a) = vertex_a
                    && (a.stage != Stage::Vertex || !sph_is_vertex_a(*isa, &a.code))
                {
                    return false;
                }
            }
            stages
                .iter()
                .all(|s| sph_matches_stage(*isa, &s.code, s.stage))
        }
    }
}

pub(super) fn stage_ordinal(stage: Stage) -> u8 {
    match stage {
        Stage::Compute => 0,
        Stage::Vertex => 1,
        Stage::TessellationControl => 2,
        Stage::TessellationEvaluation => 3,
        Stage::Geometry => 4,
        Stage::Fragment => 5,
        Stage::Task => 1,
        Stage::Mesh => 2,
    }
}

const AMPERE_SPH_VERSION: u32 = 4;

pub(super) fn invalid(reason: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, reason)
}
pub(super) fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        data.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
    ))
}
pub(super) fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}
pub(super) fn u64_at(data: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        data.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}
pub(super) fn range(data: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let size = usize::try_from(size).ok()?;
    data.get(start..start.checked_add(size)?)
}
fn sph_version(data: &[u8]) -> Option<u32> {
    Some((u32_at(data, 0)? >> 5) & 31)
}
pub(super) fn sph_stage_raw(data: &[u8]) -> Option<u32> {
    Some((u32_at(data, 0)? >> 10) & 15)
}
pub(super) fn sph_stage(data: &[u8]) -> Option<Stage> {
    match sph_stage_raw(data)? {
        1 => Some(Stage::Vertex),
        2 => Some(Stage::TessellationControl),
        3 => Some(Stage::TessellationEvaluation),
        4 => Some(Stage::Geometry),
        5 => Some(Stage::Fragment),
        _ => None,
    }
}
fn has_valid_sph(isa: ShaderIsa, data: &[u8]) -> bool {
    let header_bytes = isa.graphics_header_words() * size_of::<u64>();
    if data.len() < header_bytes {
        return false;
    }
    match isa {
        ShaderIsa::Maxwell => true,
        ShaderIsa::Ampere => sph_version(data) == Some(AMPERE_SPH_VERSION),
    }
}
pub(super) fn sph_matches_stage(isa: ShaderIsa, data: &[u8], stage: Stage) -> bool {
    if !has_valid_sph(isa, data) {
        return false;
    }
    match stage {
        Stage::Task | Stage::Mesh => {
            isa == ShaderIsa::Ampere && sph_stage_raw(data).is_some_and(|raw| raw <= 5)
        }
        Stage::Compute => false,
        _ => sph_stage(data) == Some(stage),
    }
}
pub(super) fn sph_is_vertex_a(isa: ShaderIsa, data: &[u8]) -> bool {
    has_valid_sph(isa, data) && sph_stage_raw(data) == Some(0)
}
pub(super) fn occurrences<'a>(
    data: &'a [u8],
    needle: &'a [u8],
) -> impl Iterator<Item = usize> + 'a {
    data.windows(needle.len())
        .enumerate()
        .filter_map(move |(i, window)| (window == needle).then_some(i))
}
fn read_scan_file(
    file: &mut ShaderScanFile<'_>,
    maximum: usize,
    progress: &mut ScanProgress,
) -> std::io::Result<Vec<u8>> {
    progress.files_read += 1;
    let result = (|| {
        let mut stream = (file.open)()?;
        read_bounded(&mut stream, maximum)
    })();
    if result.is_err() {
        progress.failed_files += 1;
    }
    result
}

fn find_bnsh_pairs(files: &[ShaderScanFile<'_>]) -> (Vec<bool>, Vec<(usize, usize)>) {
    let mut vsh_by_stem: BTreeMap<String, usize> = BTreeMap::new();
    let mut fsh_by_stem: BTreeMap<String, usize> = BTreeMap::new();
    for (index, file) in files.iter().enumerate() {
        let lower = file.path.to_ascii_lowercase();
        if lower.contains("zsdic") {
            continue;
        }
        if let Some(stem) = lower.strip_suffix(".bnsh_vsh") {
            vsh_by_stem.entry(stem.to_owned()).or_insert(index);
        } else if let Some(stem) = lower.strip_suffix(".bnsh_fsh") {
            fsh_by_stem.entry(stem.to_owned()).or_insert(index);
        }
    }
    let mut paired = vec![false; files.len()];
    let mut pairs = Vec::new();
    for (stem, vsh_idx) in vsh_by_stem {
        if let Some(&fsh_idx) = fsh_by_stem.get(&stem) {
            paired[vsh_idx] = true;
            paired[fsh_idx] = true;
            pairs.push((vsh_idx, fsh_idx));
        }
    }
    (paired, pairs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamContainer {
    RetroPackage,
    UePak,
    Zip,
    Flat,
}

fn peek_head_and_tail(stream: &mut (impl Read + Seek)) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let file_len = stream.seek(SeekFrom::End(0))?;
    let head_len = file_len.min(32) as usize;
    let mut head = vec![0u8; head_len];
    if head_len > 0 {
        stream.seek(SeekFrom::Start(0))?;
        stream.read_exact(&mut head)?;
    }
    let tail_len = file_len.min(256) as usize;
    let mut tail = vec![0u8; tail_len];
    if tail_len > 0 {
        stream.seek(SeekFrom::Start(file_len - tail_len as u64))?;
        stream.read_exact(&mut tail)?;
    }
    stream.seek(SeekFrom::Start(0))?;
    Ok((head, tail))
}

fn classify_stream(head: &[u8], tail: &[u8]) -> StreamContainer {
    if head.starts_with(b"RFRM") || head.starts_with(b"PACK") {
        return StreamContainer::RetroPackage;
    }
    if unreal::has_ue_pak_footer(tail) {
        return StreamContainer::UePak;
    }
    if head.starts_with(b"PK\x03\x04") || zip_archive::has_zip_eocd(tail) {
        return StreamContainer::Zip;
    }
    StreamContainer::Flat
}

/// Whether `head` begins with a known shader binary or recursive container magic.
pub(super) fn has_shader_or_container_magic(head: &[u8]) -> bool {
    if head.len() < 4 {
        return false;
    }
    matches!(
        &head[..4],
        b"BNSH"
            | b"FSHA"
            | b"BAHS"
            | b"NDSR"
            | b"NDVE"
            | b"MSHD"
            | b"NSNX"
            | b"RFRM"
            | b"PACK"
            | b"SARC"
            | b"NARC"
            | b"U\xaa8-"
            | b"Yaz0"
            | b"PK\x03\x04"
            | [0x91, 0x68, 0x86, 0x19] // GLSLC / compact NVN shader
            | [0x34, 0x12, 0x76, 0x98] // NVN control section
            | [0x28, 0xb5, 0x2f, 0xfd] // Zstd frame
            | [0x37, 0xa4, 0x30, 0xec] // Zstd dictionary
    ) || head.starts_with(&[0x1f, 0x8b, 0x08]) // gzip
        || (head.len() >= 16 && &head[..16] == unreal::UTOC_MAGIC)
}

/// Whether `path` has a well-known non-shader media, font, audio, or text extension.
pub(super) fn is_ignored_media_or_text(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    let Some((_, ext)) = file_name.rsplit_once('.') else {
        return false;
    };
    matches!(
        ext,
        "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "bmp"
            | "tga"
            | "dds"
            | "svg"
            | "ico"
            | "wav"
            | "ogg"
            | "mp3"
            | "flac"
            | "opus"
            | "bwav"
            | "bfstm"
            | "bfsar"
            | "bfwar"
            | "bnk"
            | "wem"
            | "webm"
            | "mp4"
            | "mkv"
            | "avi"
            | "ivf"
            | "ttf"
            | "otf"
            | "bfotf"
            | "bfttf"
            | "ufont"
            | "txt"
            | "json"
            | "xml"
            | "html"
            | "htm"
            | "css"
            | "csv"
            | "ini"
            | "cfg"
            | "yaml"
            | "yml"
            | "md"
            | "lua"
            | "py"
            | "cvar"
            | "npdm"
            | "nrr"
            | "locres"
            | "locmeta"
            | "uplugin"
            | "bgyml"
            | "ainb"
            | "extm"
            | "hght"
            | "mate"
            | "bntx"
            | "bnvib"
    )
}

fn find_utoc_pairs(files: &[ShaderScanFile<'_>], skip: &mut [bool]) -> Vec<(usize, usize)> {
    let mut utoc_by_stem: BTreeMap<String, usize> = BTreeMap::new();
    let mut ucas_by_stem: BTreeMap<String, usize> = BTreeMap::new();
    for (index, file) in files.iter().enumerate() {
        let lower = file.path.to_ascii_lowercase();
        if let Some(stem) = lower.strip_suffix(".utoc") {
            utoc_by_stem.entry(stem.to_owned()).or_insert(index);
        } else if let Some(stem) = lower.strip_suffix(".ucas") {
            // Standalone `.ucas` files are raw chunk stores and cannot be scanned without `.utoc`.
            skip[index] = true;
            ucas_by_stem.entry(stem.to_owned()).or_insert(index);
        }
    }
    let mut pairs = Vec::new();
    for (stem, utoc_idx) in utoc_by_stem {
        if let Some(&ucas_idx) = ucas_by_stem.get(&stem) {
            skip[utoc_idx] = true;
            skip[ucas_idx] = true;
            pairs.push((utoc_idx, ucas_idx));
        } else {
            // Unpaired `.utoc` has no backing `.ucas`.
            skip[utoc_idx] = true;
        }
    }
    pairs
}
