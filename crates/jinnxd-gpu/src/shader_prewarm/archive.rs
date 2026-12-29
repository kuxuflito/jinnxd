use super::containers::decompress;
use super::scanner::{
    StaticProgram, StaticStage, invalid, occurrences, range, sph_is_vertex_a, sph_matches_stage,
    sph_stage, sph_stage_raw, stage_ordinal, u32_at, u64_at,
};
use jinnxd_shader::{
    ComputeState, GRAPHICS_HEADER_WORDS, MeshState, ShaderIsa, Stage,
    nvn_control::{
        self, AmpereControl, ComputeMemory, DeclaredTessellation, MeshControl, StageFields,
        TessellationFields, nvn_stage,
    },
};
use std::{
    collections::{BTreeMap, HashSet},
    io::{Read, Seek, SeekFrom},
};

const MATERIAL_LIMIT: usize = 128 * 1024 * 1024;
const DIRECTORY_LIMIT: usize = 64 * 1024 * 1024;
const NVN_CONTROL_MAGIC: u32 = 0x9876_1234;
const NVN_CODE_MAGIC: u32 = 0x1234_5678;
const MAXWELL_CONTROL_MAJOR: u32 = 1;
const AMPERE_CONTROL_MAJOR: u32 = 201;
const MAXWELL_CODE_OFFSET: u32 = 0x30;
/// Where a Maxwell compute stage's code starts in its code section.
const MAXWELL_COMPUTE_CODE_OFFSET: u32 = 0x100;
/// Where a Maxwell control states its stage number.
const MAXWELL_STAGE: usize = 0x714;
/// The stage number of a compute stage in a Maxwell control.
const MAXWELL_COMPUTE_STAGE: u32 = 5;
const MAX_CB1_SIZE: u32 = 0x10000;
const MAX_AMPERE_CONTROL_SIZE: usize = 0x10000;
const MIN_MAXWELL_CONTROL_SIZE: usize = 0x800;
/// Smallest Ampere NVN2 control section: the fields the decoder reads. Minor 7
/// and 11 controls are 0xd8 bytes and minor 20 controls start at 0xe0.
const MIN_AMPERE_CONTROL_SIZE: usize = nvn_control::FIELD_BYTES;
/// The smallest control section of either ISA.
pub(super) const MIN_CONTROL_SIZE: usize = if MIN_AMPERE_CONTROL_SIZE < MIN_MAXWELL_CONTROL_SIZE {
    MIN_AMPERE_CONTROL_SIZE
} else {
    MIN_MAXWELL_CONTROL_SIZE
};

pub(super) struct NvnControl {
    pub(super) isa: ShaderIsa,
    pub(super) stage: Option<Stage>,
    pub(super) code_offset: u32,
    pub(super) code_end: u32,
    pub(super) cb1_size: u32,
    pub(super) cb1_offset: u32,
    pub(super) stage_size: u32,
    pub(super) total_bytes: usize,
    pub(super) local_size: [u32; 3],
    /// The memory the control states, which only a compute stage uses.
    pub(super) memory: Option<ComputeMemory>,
    pub(super) packed_buffer_bytes: Option<(u16, u16)>,
    pub(super) vertex_a_b: Option<(u32, u32, u32, u32)>,
    pub(super) mesh_control: Option<MeshControl>,
    /// The parameters a tessellation stage declares.
    pub(super) tessellation: Option<TessellationFields>,
}

pub(super) fn parse_nvn_control(data: &[u8]) -> Option<NvnControl> {
    if u32_at(data, 0) != Some(NVN_CONTROL_MAGIC) {
        return None;
    }
    match u32_at(data, 4)? {
        MAXWELL_CONTROL_MAJOR => parse_maxwell_control(data),
        AMPERE_CONTROL_MAJOR => parse_ampere_control(data),
        _ => None,
    }
}

fn parse_maxwell_control(data: &[u8]) -> Option<NvnControl> {
    let header = data.get(..MIN_MAXWELL_CONTROL_SIZE)?;
    let asm_offset = u32_at(header, 0x14)?;
    let section_a = u32_at(header, 0x20)?;
    let section_b = u32_at(header, 0x6f0)?;
    // A control without an assembly listing names neither the listing nor the section after
    // it; its first section starts where the fixed fields end.
    let (base_size, section_b) = if asm_offset == 0 && section_b == 0 {
        (MIN_MAXWELL_CONTROL_SIZE as u32, section_a)
    } else if (0x800..=0x880).contains(&asm_offset) && asm_offset.is_multiple_of(8) {
        (asm_offset + 8, section_b)
    } else {
        return None;
    };
    let instructions = u32_at(header, 0x6f8)?;
    let cb1_size = u32_at(header, 0x6fc)?;
    let cb1_offset = u32_at(header, 0x700)?;
    let stage_size = u32_at(header, 0x704)?;
    let reloc_offset = u32_at(header, 0x7e8)?;
    let relocations = u32_at(header, 0x7ec)?;
    let code_offset = if u32_at(header, MAXWELL_STAGE)? == MAXWELL_COMPUTE_STAGE {
        MAXWELL_COMPUTE_CODE_OFFSET
    } else {
        MAXWELL_CODE_OFFSET
    };
    if section_a < base_size
        || section_b < section_a
        || reloc_offset < section_b
        || u32_at(header, 0x708) != Some(code_offset)
        || cb1_size > MAX_CB1_SIZE
        || u64::from(instructions) + u64::from(code_offset) > u64::from(cb1_offset)
        || !fits(stage_size.into(), cb1_offset.into(), cb1_size.into())
        || u64::from(u32_at(header, 0x7f0)?) * u64::from(u32_at(header, 0x7f4)?)
            != u64::from(relocations)
    {
        return None;
    }
    let total_bytes = usize::try_from(reloc_offset)
        .ok()?
        .checked_add(usize::try_from(relocations).ok()?)?;
    data.get(..total_bytes)?;
    Some(NvnControl {
        isa: ShaderIsa::Maxwell,
        stage: None,
        code_offset,
        code_end: stage_size,
        cb1_size,
        cb1_offset,
        stage_size,
        total_bytes,
        local_size: read_words(header, 0x748)?,
        memory: ComputeMemory::from_maxwell(|offset| read_words(header, offset).ok_or(())).ok()?,
        packed_buffer_bytes: None,
        vertex_a_b: None,
        mesh_control: None,
        tessellation: maxwell_tessellation(data),
    })
}

/// The parameters the Maxwell control section `data` declares; none for a stage that is no
/// tessellation stage and for a section that ends before its parameters.
fn maxwell_tessellation(data: &[u8]) -> Option<TessellationFields> {
    let stage = nvn_stage(u32_at(data, MAXWELL_STAGE)? as usize)?;
    let minor = u32_at(data, 8)?;
    TessellationFields::from_maxwell(stage, minor, |offset| read_words(data, offset).ok_or(()))
        .ok()?
}

/// The little-endian words of `data` from `offset`; none where the data ends before them.
fn read_words<const WORDS: usize>(data: &[u8], offset: u64) -> Option<[u32; WORDS]> {
    let bytes = range(data, offset, (WORDS * size_of::<u32>()) as u64)?;
    Some(std::array::from_fn(|i| {
        u32_at(bytes, i * size_of::<u32>()).unwrap()
    }))
}

/// Decodes an Ampere control with `nvn_control` and checks that the code, compiler constants
/// and control fit the package and control bytes found beside it.
fn parse_ampere_control(data: &[u8]) -> Option<NvnControl> {
    let control =
        AmpereControl::decode(data.get(..nvn_control::FIELD_BYTES)?.try_into().ok()?).ok()?;
    // A control without an assembly listing leaves its size unset and ends with its fields.
    let total_bytes = match usize::try_from(control.control_size).ok()? {
        0 => MIN_AMPERE_CONTROL_SIZE,
        stated => stated,
    };
    if !(MIN_AMPERE_CONTROL_SIZE..=MAX_AMPERE_CONTROL_SIZE).contains(&total_bytes)
        || !total_bytes.is_multiple_of(8)
        || data.len() < total_bytes
        || control.code_end > control.package_size
        || control.constants_size > MAX_CB1_SIZE
        || (control.constants_size != 0
            && !fits(
                control.package_size.into(),
                control.constants_offset.into(),
                control.constants_size.into(),
            ))
    {
        return None;
    }
    let mut nvn_control = NvnControl {
        isa: ShaderIsa::Ampere,
        stage: Some(control.stage),
        code_offset: control.code_offset,
        code_end: control.code_end,
        cb1_size: control.constants_size,
        cb1_offset: control.constants_offset,
        stage_size: control.package_size,
        total_bytes,
        local_size: [0; 3],
        memory: None,
        packed_buffer_bytes: None,
        vertex_a_b: None,
        mesh_control: None,
        tessellation: None,
    };
    match control.fields {
        StageFields::Compute(compute) => {
            nvn_control.local_size = compute.local_size;
            nvn_control.memory = Some(compute.memory);
            nvn_control.packed_buffer_bytes = compute
                .bank
                .filter(|bank| bank.uniforms != bank.textures)
                .map(|bank| (bank.uniforms, bank.textures));
        }
        StageFields::Vertex(pair) => {
            nvn_control.vertex_a_b =
                pair.map(|pair| (pair.a_offset, pair.a_size, pair.b_offset, pair.b_size));
        }
        StageFields::Mesh(mesh) => nvn_control.mesh_control = Some(mesh),
        StageFields::Tessellation(fields) => nvn_control.tessellation = Some(fields),
        StageFields::Other => {}
    }
    Some(nvn_control)
}

pub(super) fn stage_code<'a>(code_blob: &'a [u8], ctrl: &NvnControl) -> Option<&'a [u8]> {
    match ctrl.isa {
        ShaderIsa::Maxwell => code_blob.get(usize::try_from(ctrl.code_offset).ok()?..),
        ShaderIsa::Ampere => {
            let start = usize::try_from(ctrl.code_offset).ok()?;
            let end = usize::try_from(ctrl.code_end).ok()?;
            code_blob.get(start..end)
        }
    }
}

pub(super) fn stage_cb1<'a>(code_blob: &'a [u8], ctrl: &NvnControl) -> Option<&'a [u8]> {
    if usize::try_from(ctrl.stage_size).ok()? != code_blob.len() {
        return None;
    }
    range(
        code_blob,
        u64::from(ctrl.cb1_offset),
        u64::from(ctrl.cb1_size),
    )
}

fn read_primitive_header(
    code_blob: &[u8],
    offset: u32,
) -> Option<Box<[u64; GRAPHICS_HEADER_WORDS]>> {
    let bytes = range(
        code_blob,
        u64::from(offset),
        (GRAPHICS_HEADER_WORDS * size_of::<u64>()) as u64,
    )?;
    Some(Box::new(std::array::from_fn(|i| {
        u64_at(bytes, i * 8).unwrap()
    })))
}

pub(super) fn ampere_vertex_a_b(
    code_blob: &[u8],
    ctrl: &NvnControl,
) -> Option<(StaticStage, StaticStage)> {
    let (off_a, size_a, off_b, size_b) = ctrl.vertex_a_b?;
    let a_code = range(code_blob, u64::from(off_a), u64::from(size_a))?;
    let b_code = range(code_blob, u64::from(off_b), u64::from(size_b))?;
    if !sph_is_vertex_a(ShaderIsa::Ampere, a_code)
        || !sph_matches_stage(ShaderIsa::Ampere, b_code, Stage::Vertex)
    {
        return None;
    }
    let cb1 = stage_cb1(code_blob, ctrl).unwrap_or(&[]);
    Some((
        StaticStage {
            stage: Stage::Vertex,
            code: a_code.into(),
            cb1: cb1.into(),
        },
        StaticStage {
            stage: Stage::Vertex,
            code: b_code.into(),
            cb1: cb1.into(),
        },
    ))
}

pub(super) fn valid_compute_state(ctrl: &NvnControl) -> Option<ComputeState> {
    if ctrl.stage.is_some_and(|stage| stage != Stage::Compute) {
        return None;
    }
    if !ctrl.local_size.iter().all(|&d| (1..=1024).contains(&d)) {
        return None;
    }
    let threads = u64::from(ctrl.local_size[0])
        * u64::from(ctrl.local_size[1])
        * u64::from(ctrl.local_size[2]);
    if threads > 1024 {
        return None;
    }
    let memory = ctrl.memory?;
    Some(ComputeState {
        local_size: ctrl.local_size,
        local_memory_bytes: memory.local_bytes,
        shared_memory_bytes: memory.shared_bytes,
    })
}

fn form(data: &[u8], tag: &[u8], version: u32) -> bool {
    data.len() >= 32
        && data.starts_with(b"RFRM")
        && data.get(20..24) == Some(tag)
        && u32_at(data, 24) == Some(version)
        && u32_at(data, 28) == Some(version)
}

fn fits(length: u64, offset: u64, size: u64) -> bool {
    offset <= length && size <= length - offset
}

pub(super) fn read_package(
    stream: &mut (impl Read + Seek),
    mut visit: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let length = stream.seek(SeekFrom::End(0))?;
    stream.seek(SeekFrom::Start(0))?;
    if length < 64 {
        return Ok(());
    }
    let mut header = [0; 64];
    stream.read_exact(&mut header)?;
    if !form(&header, b"PACK", 1) || !form(&header[32..], b"TOCC", 4) {
        return Ok(());
    }
    let package_size = u64_at(&header, 4).unwrap();
    let toc_size = u64_at(&header, 36).unwrap();
    if !fits(length, 32, package_size) {
        return Err(invalid("truncated Retro package"));
    }
    let package_end = 32 + package_size;
    if !fits(package_end, 64, toc_size) {
        return Err(invalid("truncated Retro TOCC"));
    }
    let end = 64 + toc_size;
    let mut position = 64;
    while position <= end.saturating_sub(24) {
        stream.seek(SeekFrom::Start(position))?;
        let mut chunk = [0; 24];
        stream.read_exact(&mut chunk)?;
        let size = u64_at(&chunk, 4).unwrap();
        position += 24;
        if !fits(end, position, size) {
            return Err(invalid("truncated Retro chunk"));
        }
        if chunk.starts_with(b"ADIR")
            && u32_at(&chunk, 12) == Some(1)
            && (4..=DIRECTORY_LIMIT as u64).contains(&size)
        {
            let mut directory = vec![0; size as usize];
            stream.read_exact(&mut directory)?;
            let count = u32_at(&directory, 0).unwrap() as usize;
            if count > (directory.len() - 4) / 60 {
                return Err(invalid("truncated Retro asset directory"));
            }
            for i in 0..count {
                let entry = &directory[4 + i * 60..4 + (i + 1) * 60];
                if !entry.starts_with(b"MTRL") {
                    continue;
                }
                let offset = u64_at(entry, 28).unwrap();
                let unpacked = u64_at(entry, 36).unwrap();
                let stored = u64_at(entry, 44).unwrap();
                if stored != unpacked
                    || !(32..=MATERIAL_LIMIT as u64).contains(&stored)
                    || !fits(package_end, offset, stored)
                {
                    continue;
                }
                stream.seek(SeekFrom::Start(offset))?;
                let mut material = vec![0; stored as usize];
                stream.read_exact(&mut material)?;
                visit(&material)?;
            }
        }
        position += size;
    }
    Ok(())
}

pub(super) fn read_programs(
    data: &[u8],
    mut emit: impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    walk(data, &mut emit, 0)
}

fn walk(
    data: &[u8],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
    depth: usize,
) -> std::io::Result<()> {
    if depth > 4 || data.len() > MATERIAL_LIMIT {
        return Ok(());
    }
    let mut position = 0;
    while position + 24 <= data.len() {
        let section = &data[position..];
        let is_form = section.starts_with(b"RFRM");
        let header_size = if is_form { 32 } else { 24 };
        let size = u64_at(section, 4).ok_or_else(|| invalid("Retro section header"))?;
        let payload =
            range(section, header_size, size).ok_or_else(|| invalid("truncated Retro material"))?;
        if is_form && (form(section, b"MTRL", 22) || form(section, b"MTRL", 219)) {
            if u32_at(payload, 0) == Some(0xfd2f_b528) {
                if let Ok(expanded) = decompress(payload, &BTreeMap::new(), MATERIAL_LIMIT) {
                    walk(&expanded, emit, depth + 1)?;
                }
            } else {
                walk(payload, emit, depth + 1)?;
            }
        } else if !is_form && section.starts_with(b"SNVN") && u32_at(section, 12) == Some(1) {
            switch_programs(payload, emit)?;
        }
        position += header_size as usize + size as usize;
    }
    Ok(())
}

fn switch_programs(
    data: &[u8],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if data.len() < 12 || u32_at(data, 0) != Some(1) {
        return Ok(());
    }
    let count = u32_at(data, 8).unwrap() as usize;
    let base = u32_at(data, 4).unwrap() as u64 + 8;
    if 12usize
        .checked_add(count.saturating_mul(8))
        .is_none_or(|end| end as u64 > base)
        || range(data, base, 4).and_then(|v| u32_at(v, 0)) != Some(count as u32)
    {
        return Err(invalid("truncated SNVN index"));
    }
    let mut seen = HashSet::new();
    for i in 0..count {
        let Some((offset, size)) = u32_at(data, 12 + i * 8).zip(u32_at(data, 16 + i * 8)) else {
            return Err(invalid("truncated SNVN program table"));
        };
        let offset = base + u64::from(offset);
        if offset < base + 4 || size < 22 || !seen.insert((offset, size)) {
            continue;
        }
        let Some(program) = range(data, offset, u64::from(size)) else {
            continue;
        };
        let binary_size = u32_at(program, 5).unwrap();
        let code_size = u32_at(program, 9).unwrap() as usize;
        let total = code_size as u64 + u64::from(u32_at(program, 13).unwrap());
        let compressed = u32_at(program, 18).unwrap();
        if u32_at(program, 0) != Some(1)
            || program[4] != 0
            || program[17] != 0
            || binary_size < 13
            || compressed > binary_size - 13
            || range(program, 9, binary_size.into()).is_none()
            || code_size < 0x100
            || total > MATERIAL_LIMIT as u64
        {
            continue;
        }
        let Some(bytes) = range(program, 22, compressed.into()) else {
            continue;
        };
        let Ok(binary) = decompress(bytes, &BTreeMap::new(), MATERIAL_LIMIT) else {
            continue;
        };
        if binary.len() != total as usize {
            continue;
        }
        if let Some(program) = extract_nvn_program(&binary[..code_size], &binary[code_size..]) {
            emit(program)?;
        }
    }
    Ok(())
}

/// Scans raw buffers (such as ExeFS `.rodata`/`.data`) for adjacent NVN/NVN2
/// control sections (`0x9876_1234`) and their code blocks.
pub(super) fn scan_raw_nvn(
    data: &[u8],
    excluded: &[std::ops::Range<usize>],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    const CTRL_MAGIC: [u8; 4] = NVN_CONTROL_MAGIC.to_le_bytes();
    const CODE_MAGIC: [u8; 4] = NVN_CODE_MAGIC.to_le_bytes();
    let mut min_next_ctrl = 0usize;
    for ctrl_off in occurrences(data, &CTRL_MAGIC) {
        if ctrl_off < min_next_ctrl || excluded.iter().any(|range| range.contains(&ctrl_off)) {
            continue;
        }
        let Some(first_ctrl) = parse_nvn_control(&data[ctrl_off..]) else {
            continue;
        };
        let isa = first_ctrl.isa;
        let mut chains = Vec::with_capacity(6);
        let mut ctrl_end = ctrl_off + first_ctrl.total_bytes;
        let mut total_code = first_ctrl.stage_size as usize;
        chains.push((ctrl_end, total_code));
        if valid_compute_state(&first_ctrl).is_none() {
            for _ in 1..6 {
                let next_ctrl = (ctrl_end + 7) & !7;
                let Some(ctrl) = data.get(next_ctrl..).and_then(parse_nvn_control) else {
                    break;
                };
                if ctrl.isa != isa || valid_compute_state(&ctrl).is_some() {
                    break;
                }
                ctrl_end = next_ctrl + ctrl.total_bytes;
                total_code = total_code.saturating_add(ctrl.stage_size as usize);
                chains.push((ctrl_end, total_code));
            }
        }
        for (end, code_bytes) in chains.into_iter().rev() {
            let padded_ctrl_end = (end + 7) & !7;
            let ctrl_slice = &data[ctrl_off..end];
            for align in [end, padded_ctrl_end, (end + 0xff) & !0xff] {
                let Some(code_slice) = data.get(align..align.saturating_add(code_bytes)) else {
                    continue;
                };
                let program = match isa {
                    ShaderIsa::Maxwell if code_slice.starts_with(&CODE_MAGIC) => {
                        extract_nvn_program(code_slice, ctrl_slice)
                    }
                    ShaderIsa::Ampere => extract_ampere_nvn_program(code_slice, ctrl_slice),
                    ShaderIsa::Maxwell => None,
                };
                if let Some(program) = program {
                    emit(program)?;
                    min_next_ctrl = align + code_bytes;
                    break;
                }
            }
            if min_next_ctrl > ctrl_off {
                break;
            }
            // Check 4-byte length-prefixed serialization (`[u32 code_len][code][u32 ctrl_len][ctrl]`)
            // first when both length prefixes match, so compute shaders (which have no SPH) do not
            // get sliced 4 bytes late by the unprefixed `[code][ctrl]` fallback.
            let len_prefixed = (ctrl_off >= 4
                && u32_at(data, ctrl_off - 4) == Some(ctrl_slice.len() as u32))
            .then(|| (ctrl_off - 4).checked_sub(code_bytes))
            .flatten();
            let both_prefixed = len_prefixed.is_some_and(|start| {
                start >= 4 && u32_at(data, start - 4) == Some(code_bytes as u32)
            });
            let pre_offsets = if both_prefixed {
                [len_prefixed, ctrl_off.checked_sub(code_bytes)]
            } else {
                [ctrl_off.checked_sub(code_bytes), len_prefixed]
            };
            for code_start in pre_offsets.into_iter().flatten() {
                if let Some(code_slice) = data.get(code_start..code_start + code_bytes) {
                    let program = match isa {
                        ShaderIsa::Maxwell if code_slice.starts_with(&CODE_MAGIC) => {
                            extract_nvn_program(code_slice, ctrl_slice)
                        }
                        ShaderIsa::Ampere => extract_ampere_nvn_program(code_slice, ctrl_slice),
                        ShaderIsa::Maxwell => None,
                    };
                    if let Some(program) = program {
                        emit(program)?;
                        min_next_ctrl = end;
                        break;
                    }
                }
            }
            if min_next_ctrl > ctrl_off {
                break;
            }
        }
    }
    Ok(())
}

pub(super) fn extract_nvn_program(code: &[u8], control: &[u8]) -> Option<StaticProgram> {
    let starts: Vec<_> = (0..code.len().saturating_sub(0x7f))
        .step_by(0x100)
        .filter(|&p| {
            u32_at(code, p) == Some(NVN_CODE_MAGIC)
                && code[p + 4..p + MAXWELL_CODE_OFFSET as usize]
                    .iter()
                    .all(|b| *b == 0)
        })
        .collect();
    if starts.is_empty() || starts[0] != 0 || starts.len() > 6 {
        return None;
    }
    let stage_blobs: Vec<_> = starts
        .iter()
        .enumerate()
        .map(|(i, &start)| {
            let end = starts.get(i + 1).copied().unwrap_or(code.len());
            code.get(start..end)
        })
        .collect::<Option<_>>()?;

    let controls = match_nvn_controls(control, &stage_blobs);
    if let [blob] = stage_blobs.as_slice()
        && let Some(ctrls) = &controls
        && let Some(state) = valid_compute_state(&ctrls[0])
    {
        let stage_code = blob.get(MAXWELL_CODE_OFFSET as usize..)?;
        let cb1 = range(
            blob,
            u64::from(ctrls[0].cb1_offset),
            u64::from(ctrls[0].cb1_size),
        )?;
        return Some(StaticProgram::Compute {
            isa: ShaderIsa::Maxwell,
            stage: StaticStage {
                stage: Stage::Compute,
                code: stage_code.into(),
                cb1: cb1.into(),
            },
            state,
            packed_buffer_bytes: None,
        });
    }

    let mut vertex_a = None;
    let mut stages = Vec::with_capacity(stage_blobs.len());
    let mut tessellation = DeclaredTessellation::default();
    for (index, blob) in stage_blobs.iter().enumerate() {
        let stage_code = blob.get(MAXWELL_CODE_OFFSET as usize..)?;
        let cb1 = match &controls {
            Some(ctrls) => range(
                blob,
                u64::from(ctrls[index].cb1_offset),
                u64::from(ctrls[index].cb1_size),
            )?,
            None => &[],
        };
        if sph_stage_raw(stage_code) == Some(0) {
            if vertex_a.is_some() {
                return None;
            }
            vertex_a = Some(StaticStage {
                stage: Stage::Vertex,
                code: stage_code.into(),
                cb1: cb1.into(),
            });
        } else {
            let stage = sph_stage(stage_code)?;
            if let Some(ctrls) = &controls
                && let Some(fields) = ctrls[index].tessellation
            {
                tessellation.insert(stage, fields);
            }
            stages.push(StaticStage {
                stage,
                code: stage_code.into(),
                cb1: cb1.into(),
            });
        }
    }
    stages.sort_by_key(|s| stage_ordinal(s.stage));
    Some(StaticProgram::Graphics {
        isa: ShaderIsa::Maxwell,
        vertex_a,
        stages,
        tessellation: tessellation.register(),
        mesh: None,
        primitive_header: None,
    })
}

fn extract_ampere_nvn_program(code: &[u8], control: &[u8]) -> Option<StaticProgram> {
    let mut ctrl_pos = 0usize;
    let mut code_pos = 0usize;
    let mut pairs = Vec::with_capacity(6);
    while ctrl_pos < control.len() {
        let ctrl = parse_ampere_control(control.get(ctrl_pos..)?)?;
        let blob_len = usize::try_from(ctrl.stage_size).ok()?;
        let blob = code.get(code_pos..code_pos.checked_add(blob_len)?)?;
        ctrl_pos += ctrl.total_bytes;
        code_pos += blob_len;
        pairs.push((ctrl, blob));
        if pairs.len() > 6 {
            return None;
        }
        if ctrl_pos < control.len() {
            let aligned = (ctrl_pos + 7) & !7;
            if aligned <= control.len()
                && control[ctrl_pos..aligned].iter().all(|&b| b == 0)
                && aligned < control.len()
            {
                ctrl_pos = aligned;
            } else if control[ctrl_pos..].len() <= 7 && control[ctrl_pos..].iter().all(|&b| b == 0)
            {
                break;
            }
        }
    }
    if pairs.is_empty() || code_pos != code.len() {
        return None;
    }
    if let [(ctrl, blob)] = pairs.as_slice()
        && ctrl.stage == Some(Stage::Compute)
    {
        let state = valid_compute_state(ctrl)?;
        let stage_bytes = stage_code(blob, ctrl)?;
        // Ampere instructions are 16 bytes each.
        if stage_bytes.len() < 16 || !stage_bytes.len().is_multiple_of(16) {
            return None;
        }
        let cb1 = stage_cb1(blob, ctrl)?;
        return Some(StaticProgram::Compute {
            isa: ShaderIsa::Ampere,
            stage: StaticStage {
                stage: Stage::Compute,
                code: stage_bytes.into(),
                cb1: cb1.into(),
            },
            state,
            packed_buffer_bytes: ctrl.packed_buffer_bytes,
        });
    }
    let mut vertex_a = None;
    let mut stages = Vec::with_capacity(pairs.len());
    let mut tessellation = DeclaredTessellation::default();
    let mut mesh = MeshAssembly::default();
    for (ctrl, blob) in &pairs {
        let expected = ctrl.stage?;
        if expected == Stage::Compute {
            return None;
        }
        if expected == Stage::Vertex
            && let Some((a_stage, b_stage)) = ampere_vertex_a_b(blob, ctrl)
        {
            if vertex_a.is_some() {
                return None;
            }
            vertex_a = Some(a_stage);
            stages.push(b_stage);
            continue;
        }
        let stage_bytes = stage_code(blob, ctrl)?;
        if !sph_matches_stage(ShaderIsa::Ampere, stage_bytes, expected) {
            return None;
        }
        let cb1 = stage_cb1(blob, ctrl)?;
        if let Some(fields) = ctrl.tessellation {
            tessellation.insert(expected, fields);
        }
        if let Some(control) = ctrl.mesh_control {
            mesh.add(control, mesh_primitive_header(control, blob)?);
        }
        stages.push(StaticStage {
            stage: expected,
            code: stage_bytes.into(),
            cb1: cb1.into(),
        });
    }
    stages.sort_by_key(|s| stage_ordinal(s.stage));
    let (mesh, primitive_header) = mesh.finish();
    Some(StaticProgram::Graphics {
        isa: ShaderIsa::Ampere,
        vertex_a,
        stages,
        tessellation: tessellation.register(),
        mesh,
        primitive_header,
    })
}

/// A program's mesh state, gathered from the controls of its task and mesh stages.
#[derive(Default)]
pub(super) struct MeshAssembly {
    task_init: u32,
    mesh: Option<(u32, u32)>,
    primitive_header: Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>,
}

impl MeshAssembly {
    /// Adds one stage's mesh control and, for a mesh stage, its second program header.
    pub(super) fn add(
        &mut self,
        control: MeshControl,
        primitive_header: Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>,
    ) {
        match control {
            MeshControl::Task { init_shader } => self.task_init = init_shader,
            MeshControl::Mesh {
                shader_a, shader_b, ..
            } => {
                self.mesh = Some((shader_a, shader_b));
                if primitive_header.is_some() {
                    self.primitive_header = primitive_header;
                }
            }
        }
    }

    /// The program's mesh state and second program header; none without a mesh stage.
    pub(super) fn finish(self) -> (Option<MeshState>, Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>) {
        let mesh = self.mesh.map(|(shader_a, shader_b)| MeshState {
            shader_a,
            shader_b,
            init_shader: self.task_init,
        });
        (mesh, self.primitive_header)
    }
}

/// The second program header a mesh control places in the stage's code blob: `Some(None)`
/// when the control names none, `None` when it does not fit the blob.
pub(super) fn mesh_primitive_header(
    control: MeshControl,
    code_blob: &[u8],
) -> Option<Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>> {
    match control {
        MeshControl::Mesh {
            primitive_header_offset: Some(offset),
            ..
        } => read_primitive_header(code_blob, offset).map(Some),
        _ => Some(None),
    }
}

fn match_nvn_controls(control: &[u8], stage_blobs: &[&[u8]]) -> Option<Vec<NvnControl>> {
    let mut position = 0;
    let mut controls = Vec::with_capacity(stage_blobs.len());
    for (index, blob) in stage_blobs.iter().enumerate() {
        let ctrl = parse_maxwell_control(control.get(position..)?)?;
        if ctrl.stage_size as usize != blob.len() {
            return None;
        }
        position += ctrl.total_bytes;
        controls.push(ctrl);
        if index + 1 < stage_blobs.len() {
            position = (position + 7) & !7;
        }
    }
    let suffix = control.get(position..)?;
    if suffix.len() > 7 || suffix.iter().any(|b| *b != 0) {
        return None;
    }
    Some(controls)
}

/// A shader a container records with its control: the control and the code section it
/// describes.
pub(super) struct RecordedShader<'a> {
    pub(super) control: NvnControl,
    pub(super) blob: &'a [u8],
}
impl RecordedShader<'_> {
    fn stage(&self, stage: Stage) -> Option<StaticStage> {
        let code = stage_code(self.blob, &self.control)?;
        let cb1 = stage_cb1(self.blob, &self.control).unwrap_or(&[]);
        Some(StaticStage {
            stage,
            code: code.into(),
            cb1: cb1.into(),
        })
    }
    /// The compute program of this compute shader.
    pub(super) fn compute_program(&self) -> Option<StaticProgram> {
        let state = valid_compute_state(&self.control)?;
        Some(StaticProgram::Compute {
            isa: self.control.isa,
            stage: self.stage(Stage::Compute)?,
            state,
            packed_buffer_bytes: self.control.packed_buffer_bytes,
        })
    }
    /// The graphics program of this vertex shader and `fragment`.
    pub(super) fn graphics_program(&self, fragment: &Self) -> Option<StaticProgram> {
        let isa = self.control.isa;
        if fragment.control.isa != isa {
            return None;
        }
        let vertex = self.stage(Stage::Vertex)?;
        let fragment = fragment.stage(Stage::Fragment)?;
        (sph_matches_stage(isa, &vertex.code, Stage::Vertex)
            && sph_matches_stage(isa, &fragment.code, Stage::Fragment))
        .then(|| StaticProgram::Graphics {
            isa,
            vertex_a: None,
            stages: vec![vertex, fragment],
            tessellation: None,
            mesh: None,
            primitive_header: None,
        })
    }
}
