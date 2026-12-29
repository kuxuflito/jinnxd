use super::scanner::{
    StaticProgram, StaticStage, invalid, isa_from_ordinal, isa_ordinal, sph_is_vertex_a,
    sph_matches_stage, stage_ordinal, u16_at, u32_at, u64_at,
};
use jinnxd_shader::{ComputeState, GRAPHICS_HEADER_WORDS, MeshState, ShaderIsa, Stage};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

/// The SSP1 stage kind of a vertex A program.
const STAGE_KIND_VERTEX_A: u32 = 0;
/// The SSP1 stage kind of each of the eight stages.
const STAGE_KINDS: [(Stage, u32); 8] = [
    (Stage::Vertex, 1),
    (Stage::TessellationControl, 2),
    (Stage::TessellationEvaluation, 3),
    (Stage::Geometry, 4),
    (Stage::Fragment, 5),
    (Stage::Compute, STAGE_KIND_COMPUTE),
    (Stage::Task, 7),
    (Stage::Mesh, 8),
];
const STAGE_KIND_COMPUTE: u32 = 6;
/// The SSP1 stage kind of a mesh program's second program header.
const STAGE_KIND_PRIMITIVE_HEADER: u32 = 9;
const PRIMITIVE_HEADER_BYTES: usize = GRAPHICS_HEADER_WORDS * size_of::<u64>();

const FLAG_VERTEX_A: u8 = 1 << 0;
const FLAG_MESH: u8 = 1 << 1;
const FLAG_PRIMITIVE_HEADER: u8 = 1 << 2;
const FLAG_PACKED_BUFFER_BYTES: u8 = 1 << 3;
/// Records before version 6 do not have it.
const FLAG_TESSELLATION: u8 = 1 << 4;
const V4_PROGRAM_STRIDE: usize = 52;

struct StageEntry {
    code: u64,
    size: usize,
    kind: u32,
    constants: u64,
    constant_size: usize,
}

#[derive(Clone)]
struct ProgramEntry {
    kind: u8,
    isa: ShaderIsa,
    has_vertex_a: bool,
    stages: Vec<usize>,
    compute: ComputeState,
    packed_buffer_bytes: Option<(u16, u16)>,
    tessellation: Option<u32>,
    mesh: Option<MeshState>,
    primitive_header_stage: Option<usize>,
    id: u64,
}

/// Read SSP1 input of every version without retaining all shader code in memory.
pub struct StaticProgramFile {
    file: File,
    stages: Vec<StageEntry>,
    programs: Vec<ProgramEntry>,
    identity: u64,
    version: u32,
}

impl StaticProgramFile {
    /// The version of files the scanner writes. Version 7 keeps the layout of version 6; its
    /// Maxwell compute programs state the memory sizes the GPU is given.
    pub const FORMAT_VERSION: u32 = 7;

    /// Checks that the file has the requested SSP1 version and that every
    /// program entry can be read cleanly.
    pub fn validate(path: &Path, format: u32) -> std::io::Result<bool> {
        let mut programs = Self::open(path)?;
        if programs.version != format {
            return Ok(false);
        }
        for index in 0..programs.program_count() {
            programs.read_program(index)?;
        }
        Ok(true)
    }

    /// Write bounded discovered programs as SSP1, preserving per-stage CB1,
    /// ISA, compute state, packed compute buffer ranges, tessellation parameters
    /// and mesh metadata.
    /// Publication is atomic; a failed scan never exposes a partial program file.
    pub(crate) fn write(path: impl AsRef<Path>, programs: &[StaticProgram]) -> std::io::Result<()> {
        let (stages, records) = collect_programs(programs)?;
        let stage_offset = 24u32;
        let program_offset = stage_offset + stages.len() as u32 * 24;
        let program_end = program_offset + records.len() as u32 * V4_PROGRAM_STRIDE as u32;
        let table = build_stage_table(&stages, program_end)?;
        let path = path.as_ref();
        let temporary = path.with_extension(format!(
            "tmp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let result = write_program_file(
            &temporary,
            &stages,
            &table,
            &records,
            stage_offset,
            program_offset,
        )
        .and_then(|()| std::fs::rename(&temporary, path));
        if result.is_err() {
            let _ = std::fs::remove_file(temporary);
        }
        result
    }

    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let length = file.metadata()?.len();
        let mut header = [0; 24];
        file.read_exact(&mut header)?;
        let version = u32_at(&header, 4).unwrap();
        if !header.starts_with(b"SSP1") || !matches!(version, 1..=Self::FORMAT_VERSION) {
            return Err(invalid("unsupported static programs file"));
        }
        let stage_count = u32_at(&header, 8).unwrap() as usize;
        let program_count = u32_at(&header, 12).unwrap() as usize;
        if stage_count > 65536 * 6 || program_count > 65536 {
            return Err(invalid("static program tables exceed limits"));
        }
        let stage_stride = match version {
            1 => 12,
            2 => 20,
            _ => 24,
        };
        let program_stride = match version {
            1 | 2 => 8,
            3 => 48,
            _ => V4_PROGRAM_STRIDE,
        };
        let stages = read_table(
            &mut file,
            u32_at(&header, 16).unwrap().into(),
            stage_count * stage_stride,
            length,
        )?;
        let program_bytes = read_table(
            &mut file,
            u32_at(&header, 20).unwrap().into(),
            program_count * program_stride,
            length,
        )?;
        let entries = read_stage_entries(&stages, stage_stride, version, length)?;
        let identity = identity(
            &mut file,
            &header,
            &stages,
            &program_bytes,
            &entries,
            version,
        )?;
        let programs = decode_program_entries(&program_bytes, program_count, stage_count, version)?;
        Ok(Self {
            file,
            stages: entries,
            programs,
            identity,
            version,
        })
    }

    pub(crate) fn program_count(&self) -> usize {
        self.programs.len()
    }
    pub(crate) fn program_id(&self, index: usize) -> u64 {
        self.programs[index].id
    }
    pub(crate) fn is_graphics(&self, index: usize) -> bool {
        self.programs[index].kind == 1
    }
    /// The content identity used to select the prepared-program store.
    pub fn identity(&self) -> u64 {
        self.identity
    }

    pub(crate) fn read_program(&mut self, index: usize) -> std::io::Result<StaticProgram> {
        let entry = self
            .programs
            .get(index)
            .ok_or_else(|| invalid("static program index"))?
            .clone();
        let mut read_stage = |idx: usize| -> std::io::Result<(u32, StaticStage)> {
            let meta = &self.stages[idx];
            let stage = kind_to_stage(meta.kind)
                .ok_or_else(|| invalid("static program has unsupported stage"))?;
            let code = read_table(&mut self.file, meta.code, meta.size, u64::MAX)?.into();
            let cb1 =
                read_table(&mut self.file, meta.constants, meta.constant_size, u64::MAX)?.into();
            Ok((meta.kind, StaticStage { stage, code, cb1 }))
        };
        match entry.kind {
            1 => {
                let mut iter = entry.stages.iter().copied();
                let vertex_a = if entry.has_vertex_a {
                    let first = iter
                        .next()
                        .ok_or_else(|| invalid("missing vertex A stage"))?;
                    let (kind, stage) = read_stage(first)?;
                    if kind != STAGE_KIND_VERTEX_A {
                        return Err(invalid("static vertex A stage mismatch"));
                    }
                    Some(stage)
                } else {
                    None
                };
                let mut stages = Vec::with_capacity(entry.stages.len());
                for idx in iter {
                    let (kind, stage) = read_stage(idx)?;
                    if kind == STAGE_KIND_VERTEX_A || kind == STAGE_KIND_COMPUTE {
                        return Err(invalid("unexpected stage kind in graphics program"));
                    }
                    stages.push(stage);
                }
                if stages
                    .windows(2)
                    .any(|w| stage_ordinal(w[0].stage) >= stage_ordinal(w[1].stage))
                {
                    return Err(invalid("unsorted static graphics stages"));
                }
                let primitive_header = match entry.primitive_header_stage {
                    Some(idx) => {
                        let meta = &self.stages[idx];
                        if meta.kind != STAGE_KIND_PRIMITIVE_HEADER
                            || meta.size != PRIMITIVE_HEADER_BYTES
                            || meta.constant_size != 0
                        {
                            return Err(invalid("static mesh primitive header mismatch"));
                        }
                        let bytes = read_table(&mut self.file, meta.code, meta.size, u64::MAX)?;
                        Some(Box::new(std::array::from_fn(|i| {
                            u64_at(&bytes, i * 8).unwrap()
                        })))
                    }
                    None => None,
                };
                Ok(StaticProgram::Graphics {
                    isa: entry.isa,
                    vertex_a,
                    stages,
                    tessellation: entry.tessellation,
                    mesh: entry.mesh,
                    primitive_header,
                })
            }
            2 => {
                if entry.stages.len() != 1 || entry.has_vertex_a {
                    return Err(invalid("invalid static compute stage list"));
                }
                let (kind, stage) = read_stage(entry.stages[0])?;
                if kind != STAGE_KIND_COMPUTE {
                    return Err(invalid("static compute stage mismatch"));
                }
                Ok(StaticProgram::Compute {
                    isa: entry.isa,
                    stage,
                    state: entry.compute,
                    packed_buffer_bytes: entry.packed_buffer_bytes,
                })
            }
            _ => Err(invalid("unsupported static program kind")),
        }
    }
}

fn decode_isa(ordinal: u8) -> std::io::Result<ShaderIsa> {
    isa_from_ordinal(ordinal).ok_or_else(|| invalid("unsupported static program ISA"))
}

fn zero_compute_state() -> ComputeState {
    ComputeState {
        local_size: [0; 3],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    }
}

fn stage_to_kind(stage: Stage) -> u32 {
    STAGE_KINDS
        .iter()
        .find(|&&(known, _)| known == stage)
        .map(|&(_, kind)| kind)
        .expect("every stage has an SSP1 kind")
}

fn kind_to_stage(kind: u32) -> Option<Stage> {
    if kind == STAGE_KIND_VERTEX_A {
        return Some(Stage::Vertex);
    }
    STAGE_KINDS
        .iter()
        .find(|&&(_, known)| known == kind)
        .map(|&(stage, _)| stage)
}

impl ProgramEntry {
    fn with_computed_id(mut self) -> Self {
        let mut buf = Vec::with_capacity(48 + self.stages.len() * 4);
        buf.push(self.kind);
        buf.push(isa_ordinal(self.isa));
        buf.push(u8::from(self.has_vertex_a));
        for &idx in &self.stages {
            buf.extend_from_slice(&(idx as u32).to_le_bytes());
        }
        if self.kind == 2 {
            for word in [
                self.compute.local_size[0],
                self.compute.local_size[1],
                self.compute.local_size[2],
                self.compute.local_memory_bytes,
                self.compute.shared_memory_bytes,
            ] {
                buf.extend_from_slice(&word.to_le_bytes());
            }
        }
        if let Some((start, end)) = self.packed_buffer_bytes {
            buf.push(1);
            buf.extend_from_slice(&start.to_le_bytes());
            buf.extend_from_slice(&end.to_le_bytes());
        }
        if let Some(word) = self.tessellation {
            buf.push(4);
            buf.extend_from_slice(&word.to_le_bytes());
        }
        if let Some(mesh) = self.mesh {
            buf.push(2);
            for word in [mesh.shader_a, mesh.shader_b, mesh.init_shader] {
                buf.extend_from_slice(&word.to_le_bytes());
            }
        }
        if let Some(idx) = self.primitive_header_stage {
            buf.push(3);
            buf.extend_from_slice(&(idx as u32).to_le_bytes());
        }
        let hash = xxhash_rust::xxh3::xxh3_128(&buf);
        self.id = (hash as u64) ^ ((hash >> 64) as u64);
        self
    }
}

/// Hashes the header, tables and stage contents for the prewarm store identity.
fn identity(
    file: &mut File,
    header: &[u8],
    stages: &[u8],
    programs: &[u8],
    entries: &[StageEntry],
    version: u32,
) -> std::io::Result<u64> {
    let low = |bytes: &[u8]| xxhash_rust::xxh3::xxh3_128(bytes) as u64;
    let hash = xxhash_rust::xxh3::xxh3_128(&[header, stages, programs].concat());
    let mut identity = (hash as u64) ^ ((hash >> 64) as u64);
    for entry in entries {
        let size = if version == 1 {
            entry.size.min(64)
        } else {
            entry.size
        };
        let code = read_table(file, entry.code, size, u64::MAX)?;
        identity = identity.wrapping_mul(0x1_0000_01B3) ^ low(&code);
        if version >= 2 {
            let constants = read_table(file, entry.constants, entry.constant_size, u64::MAX)?;
            identity = identity.wrapping_mul(0x1_0000_01B3) ^ low(&constants);
        }
    }
    Ok(identity)
}

fn fits(length: u64, offset: u64, size: usize) -> bool {
    offset <= length && size as u64 <= length - offset
}

fn read_stage_entries(
    stages: &[u8],
    stage_stride: usize,
    version: u32,
    length: u64,
) -> std::io::Result<Vec<StageEntry>> {
    let mut entries = Vec::with_capacity(stages.len() / stage_stride);
    for data in stages.chunks_exact(stage_stride) {
        let entry = StageEntry {
            code: u32_at(data, 0).unwrap().into(),
            size: u32_at(data, 4).unwrap() as usize,
            kind: u32_at(data, 8).unwrap(),
            constants: if version >= 2 {
                u32_at(data, 12).unwrap().into()
            } else {
                0
            },
            constant_size: if version >= 2 {
                u32_at(data, 16).unwrap() as usize
            } else {
                0
            },
        };
        if !fits(length, entry.code, entry.size)
            || !fits(length, entry.constants, entry.constant_size)
            || entry.constant_size > 65536
            || entry.size > 16 * 1024 * 1024
        {
            return Err(invalid(
                "static shader range exceeds file or capture limits",
            ));
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn decode_program_entries(
    program_bytes: &[u8],
    program_count: usize,
    stage_count: usize,
    version: u32,
) -> std::io::Result<Vec<ProgramEntry>> {
    let mut programs = Vec::with_capacity(program_count);
    if version < 3 {
        for pair in program_bytes.chunks_exact(8) {
            let vertex = u32_at(pair, 0).unwrap() as usize;
            let fragment = u32_at(pair, 4).unwrap() as usize;
            if vertex >= stage_count || fragment >= stage_count {
                return Err(invalid("static pair references missing stage"));
            }
            programs.push(
                ProgramEntry {
                    kind: 1,
                    isa: ShaderIsa::Maxwell,
                    has_vertex_a: false,
                    stages: vec![vertex, fragment],
                    compute: zero_compute_state(),
                    packed_buffer_bytes: None,
                    tessellation: None,
                    mesh: None,
                    primitive_header_stage: None,
                    id: 0,
                }
                .with_computed_id(),
            );
        }
        return Ok(programs);
    }
    let stride = if version == 3 { 48 } else { V4_PROGRAM_STRIDE };
    for record in program_bytes.chunks_exact(stride) {
        let kind = record[0];
        let count = usize::from(record[1]);
        let flags = record[2];
        if !(1..=6).contains(&count) {
            return Err(invalid("invalid static program record"));
        }
        if version < 6 && flags & FLAG_TESSELLATION != 0 {
            return Err(invalid("invalid static program flags"));
        }
        let (isa, has_vertex_a, has_mesh, has_primitive_header, has_packed) = if version == 3 {
            let has_vertex_a = match flags {
                0 => false,
                1 => true,
                _ => return Err(invalid("invalid vertex A flag")),
            };
            if record[3] != 0 {
                return Err(invalid("invalid static program record"));
            }
            (ShaderIsa::Maxwell, has_vertex_a, false, false, false)
        } else {
            let allowed = FLAG_VERTEX_A
                | FLAG_MESH
                | FLAG_PRIMITIVE_HEADER
                | FLAG_PACKED_BUFFER_BYTES
                | FLAG_TESSELLATION;
            if flags & !allowed != 0 {
                return Err(invalid("invalid static program flags"));
            }
            (
                decode_isa(record[3])?,
                flags & FLAG_VERTEX_A != 0,
                flags & FLAG_MESH != 0,
                flags & FLAG_PRIMITIVE_HEADER != 0,
                flags & FLAG_PACKED_BUFFER_BYTES != 0,
            )
        };
        let tessellation = (flags & FLAG_TESSELLATION != 0).then(|| u32_at(record, 44).unwrap());
        let mut indices = Vec::with_capacity(count);
        for slot in 0..count {
            let idx = u32_at(record, 4 + 4 * slot).unwrap() as usize;
            if idx >= stage_count {
                return Err(invalid("static program references missing stage"));
            }
            indices.push(idx);
        }
        let (compute, packed_buffer_bytes, mesh, primitive_header_stage) = if kind == 2 {
            if has_mesh || has_primitive_header || tessellation.is_some() {
                return Err(invalid("invalid compute program flags"));
            }
            let compute = ComputeState {
                local_size: [
                    u32_at(record, 28).unwrap(),
                    u32_at(record, 32).unwrap(),
                    u32_at(record, 36).unwrap(),
                ],
                local_memory_bytes: u32_at(record, 40).unwrap(),
                shared_memory_bytes: u32_at(record, 44).unwrap(),
            };
            let packed = if has_packed {
                let start = u16_at(record, 48).unwrap();
                let end = u16_at(record, 50).unwrap();
                if start >= end {
                    return Err(invalid("invalid packed compute buffer range"));
                }
                Some((start, end))
            } else {
                None
            };
            (compute, packed, None, None)
        } else if kind == 1 {
            if has_packed || (has_primitive_header && !has_mesh) {
                return Err(invalid("invalid graphics program flags"));
            }
            let mesh = has_mesh.then(|| MeshState {
                shader_a: u32_at(record, 28).unwrap(),
                shader_b: u32_at(record, 32).unwrap(),
                init_shader: u32_at(record, 36).unwrap(),
            });
            let primitive_header_stage = if has_primitive_header {
                let idx = u32_at(record, 40).unwrap() as usize;
                if idx >= stage_count {
                    return Err(invalid(
                        "static mesh primitive header references missing stage",
                    ));
                }
                Some(idx)
            } else {
                None
            };
            (zero_compute_state(), None, mesh, primitive_header_stage)
        } else {
            return Err(invalid("unsupported static program kind"));
        };
        programs.push(
            ProgramEntry {
                kind,
                isa,
                has_vertex_a,
                stages: indices,
                compute,
                packed_buffer_bytes,
                tessellation,
                mesh,
                primitive_header_stage,
                id: 0,
            }
            .with_computed_id(),
        );
    }
    Ok(programs)
}

fn read_table(file: &mut File, offset: u64, size: usize, length: u64) -> std::io::Result<Vec<u8>> {
    if !fits(length, offset, size) {
        return Err(invalid("truncated static programs file"));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0; size];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

type StageBlob = (std::sync::Arc<[u8]>, std::sync::Arc<[u8]>, u32);

fn collect_programs(
    programs: &[StaticProgram],
) -> std::io::Result<(Vec<StageBlob>, Vec<ProgramEntry>)> {
    use std::collections::HashMap;
    if programs.len() > 65536 {
        return Err(invalid("static programs exceed limit"));
    }
    let mut stages = Vec::<StageBlob>::new();
    let mut ids = HashMap::new();
    let mut records = Vec::<ProgramEntry>::with_capacity(programs.len());
    let mut intern_raw = |code: std::sync::Arc<[u8]>,
                          cb1: std::sync::Arc<[u8]>,
                          kind: u32|
     -> std::io::Result<usize> {
        if code.len() > 16 * 1024 * 1024 || cb1.len() > 65536 {
            return Err(invalid("invalid static stage size"));
        }
        let key = (code, cb1, kind);
        let idx = *ids.entry(key.clone()).or_insert_with(|| {
            let index = stages.len() as u32;
            stages.push(key);
            index
        });
        Ok(idx as usize)
    };
    for program in programs {
        match program {
            StaticProgram::Graphics {
                isa,
                vertex_a,
                stages: group,
                tessellation,
                mesh,
                primitive_header,
            } => {
                let count = group.len() + usize::from(vertex_a.is_some());
                if group.is_empty() || count > 6 {
                    return Err(invalid("invalid static graphics stage count"));
                }
                let mut indices = Vec::with_capacity(count);
                if let Some(a) = vertex_a {
                    if !sph_is_vertex_a(*isa, &a.code) {
                        return Err(invalid("invalid static vertex A stage"));
                    }
                    indices.push(intern_raw(
                        a.code.clone(),
                        a.cb1.clone(),
                        STAGE_KIND_VERTEX_A,
                    )?);
                }
                for s in group {
                    if !sph_matches_stage(*isa, &s.code, s.stage) {
                        return Err(invalid("invalid static graphics stage"));
                    }
                    indices.push(intern_raw(
                        s.code.clone(),
                        s.cb1.clone(),
                        stage_to_kind(s.stage),
                    )?);
                }
                let primitive_header_stage = match primitive_header {
                    Some(words) => {
                        let mut bytes = Vec::with_capacity(PRIMITIVE_HEADER_BYTES);
                        for word in words.iter() {
                            bytes.extend_from_slice(&word.to_le_bytes());
                        }
                        Some(intern_raw(
                            bytes.into(),
                            std::sync::Arc::from([]),
                            STAGE_KIND_PRIMITIVE_HEADER,
                        )?)
                    }
                    None => None,
                };
                records.push(
                    ProgramEntry {
                        kind: 1,
                        isa: *isa,
                        has_vertex_a: vertex_a.is_some(),
                        stages: indices,
                        compute: zero_compute_state(),
                        packed_buffer_bytes: None,
                        tessellation: *tessellation,
                        mesh: *mesh,
                        primitive_header_stage,
                        id: 0,
                    }
                    .with_computed_id(),
                );
            }
            StaticProgram::Compute {
                isa,
                stage,
                state,
                packed_buffer_bytes,
            } => {
                if stage.stage != Stage::Compute || stage.code.is_empty() {
                    return Err(invalid("invalid static compute stage"));
                }
                let idx = intern_raw(stage.code.clone(), stage.cb1.clone(), STAGE_KIND_COMPUTE)?;
                records.push(
                    ProgramEntry {
                        kind: 2,
                        isa: *isa,
                        has_vertex_a: false,
                        stages: vec![idx],
                        compute: *state,
                        packed_buffer_bytes: *packed_buffer_bytes,
                        tessellation: None,
                        mesh: None,
                        primitive_header_stage: None,
                        id: 0,
                    }
                    .with_computed_id(),
                );
            }
        }
    }
    Ok((stages, records))
}

fn build_stage_table(stages: &[StageBlob], mut offset: u32) -> std::io::Result<Vec<[u32; 6]>> {
    let mut table = Vec::with_capacity(stages.len());
    for (code, constants, kind) in stages {
        let code_offset = offset;
        offset = offset
            .checked_add(code.len() as u32)
            .ok_or_else(|| invalid("static file exceeds 4GiB"))?;
        let constants_offset = offset;
        offset = offset
            .checked_add(constants.len() as u32)
            .ok_or_else(|| invalid("static file exceeds 4GiB"))?;
        table.push([
            code_offset,
            code.len() as u32,
            *kind,
            constants_offset,
            constants.len() as u32,
            0,
        ]);
    }
    if offset > 512 * 1024 * 1024 {
        return Err(invalid("static file exceeds capture budget"));
    }
    Ok(table)
}

fn write_program_file(
    temporary: &Path,
    stages: &[StageBlob],
    table: &[[u32; 6]],
    records: &[ProgramEntry],
    stage_offset: u32,
    program_offset: u32,
) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(temporary)?;
    file.write_all(b"SSP1")?;
    for value in [
        StaticProgramFile::FORMAT_VERSION,
        stages.len() as u32,
        records.len() as u32,
        stage_offset,
        program_offset,
    ] {
        file.write_all(&value.to_le_bytes())?;
    }
    for entry in table {
        for value in entry {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    for entry in records {
        let mut flags = 0u8;
        if entry.has_vertex_a {
            flags |= FLAG_VERTEX_A;
        }
        if entry.mesh.is_some() {
            flags |= FLAG_MESH;
        }
        if entry.primitive_header_stage.is_some() {
            flags |= FLAG_PRIMITIVE_HEADER;
        }
        if entry.packed_buffer_bytes.is_some() {
            flags |= FLAG_PACKED_BUFFER_BYTES;
        }
        if entry.tessellation.is_some() {
            flags |= FLAG_TESSELLATION;
        }
        file.write_all(&[
            entry.kind,
            entry.stages.len() as u8,
            flags,
            isa_ordinal(entry.isa),
        ])?;
        for slot in 0..6 {
            let value = entry.stages.get(slot).copied().unwrap_or(0) as u32;
            file.write_all(&value.to_le_bytes())?;
        }
        let payload = if entry.kind == 2 {
            let packed = match entry.packed_buffer_bytes {
                Some((start, end)) => (u32::from(end) << 16) | u32::from(start),
                None => 0,
            };
            [
                entry.compute.local_size[0],
                entry.compute.local_size[1],
                entry.compute.local_size[2],
                entry.compute.local_memory_bytes,
                entry.compute.shared_memory_bytes,
                packed,
            ]
        } else {
            let [shader_a, shader_b, init_shader] = entry.mesh.map_or([0; 3], |mesh| {
                [mesh.shader_a, mesh.shader_b, mesh.init_shader]
            });
            [
                shader_a,
                shader_b,
                init_shader,
                entry.primitive_header_stage.unwrap_or(0) as u32,
                entry.tessellation.unwrap_or(0),
                0,
            ]
        };
        for value in payload {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    for (code, constants, _) in stages {
        file.write_all(code)?;
        file.write_all(constants)?;
    }
    file.sync_all()
}
