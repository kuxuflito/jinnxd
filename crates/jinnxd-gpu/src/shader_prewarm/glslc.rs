//! NVN `GLSLCoutput` section parsing and game shader container readers.
use super::{
    archive::{
        self, MeshAssembly, ampere_vertex_a_b, mesh_primitive_header, parse_nvn_control,
        stage_cb1 as nvn_stage_cb1, stage_code as nvn_stage_code, valid_compute_state,
    },
    bnsh::vertex_a_b_pair,
    scanner::{
        StaticProgram, StaticStage, occurrences, range, sph_matches_stage, sph_stage,
        stage_ordinal, u16_at, u32_at,
    },
};
use jinnxd_shader::{
    ComputeState, GRAPHICS_HEADER_WORDS, ShaderIsa, Stage,
    nvn_control::{DeclaredTessellation, MeshControl, TessellationFields},
};
use std::ops::Range;

const GLSLC_MAGIC: [u8; 4] = [0x91, 0x68, 0x86, 0x19];
const HEADER_SIZE: usize = 0x90;
const SECTION_STRIDE: usize = 0x90;
const SECTION_GPU_CODE: u32 = 0;
const MAX_SECTIONS: usize = 64;
const MAX_S2G_PACK_ENTRIES: usize = 65536;

enum GlslcStage {
    Graphics {
        isa: ShaderIsa,
        vertex_a: Option<StaticStage>,
        stage: StaticStage,
        tessellation: Option<TessellationFields>,
        mesh_control: Option<MeshControl>,
        primitive_header: Option<Box<[u64; GRAPHICS_HEADER_WORDS]>>,
    },
    Compute {
        isa: ShaderIsa,
        stage: StaticStage,
        state: ComputeState,
        packed_buffer_bytes: Option<(u16, u16)>,
    },
}

#[derive(Clone)]
struct GraphicsStage {
    isa: ShaderIsa,
    vertex_a: Option<StaticStage>,
    stage: StaticStage,
}

fn glslc_stage_kind(raw: u32) -> Option<Stage> {
    match raw {
        0 => Some(Stage::Vertex),
        1 => Some(Stage::Fragment),
        2 => Some(Stage::Geometry),
        3 => Some(Stage::TessellationControl),
        4 => Some(Stage::TessellationEvaluation),
        5 => Some(Stage::Compute),
        6 => Some(Stage::Task),
        7 => Some(Stage::Mesh),
        _ => None,
    }
}

fn parse_gpu_code_section(body: &[u8], section: usize) -> Option<Option<GlslcStage>> {
    let sec_data_off = u32_at(body, section + 0x04)?;
    if u32_at(body, section + 0x08)? != SECTION_GPU_CODE {
        return Some(None);
    }
    let stage = glslc_stage_kind(u32_at(body, section + 0x2c)?)?;
    let ctrl_size = u32_at(body, section + 0x34)?;
    let code_size = u32_at(body, section + 0x38)?;
    let code_rel = u32_at(body, section + 0x3c)?;
    let ctrl_rel = u32_at(body, section + 0x40)?;
    let ctrl_slice = range(
        body,
        u64::from(sec_data_off).checked_add(u64::from(ctrl_rel))?,
        u64::from(ctrl_size),
    )?;
    let code_blob = range(
        body,
        u64::from(sec_data_off).checked_add(u64::from(code_rel))?,
        u64::from(code_size),
    )?;
    if let Some(ctrl) = parse_nvn_control(ctrl_slice)
        && ctrl.isa == ShaderIsa::Ampere
    {
        return parse_ampere_gpu_section(stage, &ctrl, code_blob);
    }
    if code_blob.len() <= 0x30
        || u32_at(code_blob, 0) != Some(0x1234_5678)
        || !code_blob[4..0x30].iter().all(|&b| b == 0)
    {
        return None;
    }
    if stage == Stage::Vertex
        && let Some((a_stage, b_stage)) = vertex_a_b_pair(code_blob, Some(ctrl_slice))
    {
        return Some(Some(GlslcStage::Graphics {
            isa: ShaderIsa::Maxwell,
            vertex_a: Some(a_stage),
            stage: b_stage,
            tessellation: None,
            mesh_control: None,
            primitive_header: None,
        }));
    }
    if stage == Stage::Compute {
        let ctrl = archive::parse_nvn_control(ctrl_slice)?;
        let state = valid_compute_state(&ctrl)?;
        let code = nvn_stage_code(code_blob, &ctrl)?;
        let cb1 = nvn_stage_cb1(code_blob, &ctrl)?;
        return Some(Some(GlslcStage::Compute {
            isa: ShaderIsa::Maxwell,
            stage: StaticStage {
                stage: Stage::Compute,
                code: code.into(),
                cb1: cb1.into(),
            },
            state,
            packed_buffer_bytes: None,
        }));
    }
    let code = code_blob.get(0x30..)?;
    if sph_stage(code) != Some(stage) {
        return None;
    }
    let control = parse_nvn_control(ctrl_slice);
    let cb1 = control
        .as_ref()
        .and_then(|control| nvn_stage_cb1(code_blob, control))
        .unwrap_or(&[]);
    Some(Some(GlslcStage::Graphics {
        isa: ShaderIsa::Maxwell,
        vertex_a: None,
        stage: StaticStage {
            stage,
            code: code.into(),
            cb1: cb1.into(),
        },
        tessellation: control.and_then(|control| control.tessellation),
        mesh_control: None,
        primitive_header: None,
    }))
}

fn parse_ampere_gpu_section(
    stage: Stage,
    ctrl: &archive::NvnControl,
    code_blob: &[u8],
) -> Option<Option<GlslcStage>> {
    if ctrl.stage != Some(stage) {
        return None;
    }
    let cb1 = nvn_stage_cb1(code_blob, ctrl)?;
    if stage == Stage::Compute {
        let state = valid_compute_state(ctrl)?;
        let code = nvn_stage_code(code_blob, ctrl)?;
        return Some(Some(GlslcStage::Compute {
            isa: ShaderIsa::Ampere,
            stage: StaticStage {
                stage: Stage::Compute,
                code: code.into(),
                cb1: cb1.into(),
            },
            state,
            packed_buffer_bytes: ctrl.packed_buffer_bytes,
        }));
    }
    if stage == Stage::Vertex
        && let Some((a_stage, b_stage)) = ampere_vertex_a_b(code_blob, ctrl)
    {
        return Some(Some(GlslcStage::Graphics {
            isa: ShaderIsa::Ampere,
            vertex_a: Some(a_stage),
            stage: b_stage,
            tessellation: None,
            mesh_control: None,
            primitive_header: None,
        }));
    }
    let code = nvn_stage_code(code_blob, ctrl)?;
    if !sph_matches_stage(ShaderIsa::Ampere, code, stage) {
        return None;
    }
    let primitive_header = match ctrl.mesh_control {
        Some(control) => mesh_primitive_header(control, code_blob)?,
        None => None,
    };
    Some(Some(GlslcStage::Graphics {
        isa: ShaderIsa::Ampere,
        vertex_a: None,
        stage: StaticStage {
            stage,
            code: code.into(),
            cb1: cb1.into(),
        },
        tessellation: ctrl.tessellation,
        mesh_control: ctrl.mesh_control,
        primitive_header,
    }))
}

fn parse_glslc_output(data: &[u8]) -> Option<(usize, Vec<GlslcStage>)> {
    if !data.starts_with(&GLSLC_MAGIC) || data.len() < HEADER_SIZE {
        return None;
    }
    let total_size = u32_at(data, 0x44)? as usize;
    let data_offset = u32_at(data, 0x48)? as usize;
    let num_sections = u32_at(data, 0x4c)? as usize;
    if num_sections == 0 || num_sections > MAX_SECTIONS {
        return None;
    }
    let headers_end = HEADER_SIZE.checked_add(num_sections.checked_mul(SECTION_STRIDE)?)?;
    if headers_end > data_offset || data_offset > total_size || total_size > data.len() {
        return None;
    }
    let body = &data[..total_size];
    let mut stages = Vec::new();
    for i in 0..num_sections {
        if let Some(stage) = parse_gpu_code_section(body, HEADER_SIZE + i * SECTION_STRIDE)? {
            stages.push(stage);
        }
    }
    (!stages.is_empty()).then_some((total_size, stages))
}

fn build_program(stages: Vec<GlslcStage>) -> Option<StaticProgram> {
    if stages.len() == 1
        && let Some(GlslcStage::Compute {
            isa,
            stage,
            state,
            packed_buffer_bytes,
        }) = stages.first()
    {
        return Some(StaticProgram::Compute {
            isa: *isa,
            stage: stage.clone(),
            state: *state,
            packed_buffer_bytes: *packed_buffer_bytes,
        });
    }
    let mut isa = None;
    let mut vertex_a = None;
    let mut graphics = Vec::with_capacity(stages.len());
    let mut tessellation = DeclaredTessellation::default();
    let mut mesh = MeshAssembly::default();
    for item in stages {
        let GlslcStage::Graphics {
            isa: item_isa,
            vertex_a: item_va,
            stage,
            tessellation: fields,
            mesh_control,
            primitive_header: item_prim,
        } = item
        else {
            return None;
        };
        if let Some(existing) = isa
            && existing != item_isa
        {
            return None;
        }
        isa = Some(item_isa);
        if let Some(va) = item_va {
            if vertex_a.is_some() {
                return None;
            }
            vertex_a = Some(va);
        }
        if let Some(fields) = fields {
            tessellation.insert(stage.stage, fields);
        }
        if let Some(control) = mesh_control {
            mesh.add(control, item_prim);
        }
        graphics.push(stage);
    }
    let (mesh_state, primitive_header) = mesh.finish();
    graphics.sort_by_key(|stage| stage_ordinal(stage.stage));
    if graphics
        .windows(2)
        .any(|w| stage_ordinal(w[0].stage) >= stage_ordinal(w[1].stage))
    {
        return None;
    }
    (!graphics.is_empty()).then_some(StaticProgram::Graphics {
        isa: isa?,
        vertex_a,
        stages: graphics,
        tessellation: tessellation.register(),
        mesh: mesh_state,
        primitive_header,
    })
}

fn collect_glslc_stages(data: &[u8]) -> Vec<GlslcStage> {
    let mut out = Vec::new();
    let mut min_next = 0usize;
    for off in occurrences(data, &GLSLC_MAGIC) {
        if off < min_next {
            continue;
        }
        let Some((total_size, stages)) = parse_glslc_output(&data[off..]) else {
            continue;
        };
        min_next = off + total_size;
        out.extend(stages);
    }
    out
}

pub(super) fn scan_glslc(
    data: &[u8],
    excluded: &mut Vec<Range<usize>>,
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut min_next = 0usize;
    for off in occurrences(data, &GLSLC_MAGIC) {
        if off < min_next || excluded.iter().any(|range| range.contains(&off)) {
            continue;
        }
        let Some((total_size, stages)) = parse_glslc_output(&data[off..]) else {
            continue;
        };
        let end = off + total_size;
        excluded.push(off..end);
        min_next = end;
        if let Some(program) = build_program(stages) {
            emit(program)?;
        }
    }
    Ok(())
}

/// Scans an `MSHD` file holding sequential single-stage or multi-stage `GLSLCoutput` blocks.
pub(super) fn read_mshd(
    data: &[u8],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut pending: Vec<GlslcStage> = Vec::new();
    let mut last_ordinal: Option<u8> = None;
    let mut min_next = 0usize;
    for off in occurrences(data, &GLSLC_MAGIC) {
        if off < min_next {
            continue;
        }
        let Some((total_size, stages)) = parse_glslc_output(&data[off..]) else {
            continue;
        };
        min_next = off + total_size;
        let is_compute = matches!(stages.first(), Some(GlslcStage::Compute { .. }));
        if stages.len() != 1 || is_compute {
            if !pending.is_empty()
                && let Some(program) = build_program(std::mem::take(&mut pending))
            {
                emit(program)?;
            }
            last_ordinal = None;
            if let Some(program) = build_program(stages) {
                emit(program)?;
            }
            continue;
        }
        if let [
            GlslcStage::Graphics {
                isa,
                vertex_a,
                stage,
                tessellation,
                mesh_control,
                primitive_header,
            },
        ] = stages.as_slice()
        {
            let ordinal = stage_ordinal(stage.stage);
            if last_ordinal.is_some_and(|prev| ordinal <= prev)
                && let Some(program) = build_program(std::mem::take(&mut pending))
            {
                emit(program)?;
            }
            last_ordinal = Some(ordinal);
            pending.push(GlslcStage::Graphics {
                isa: *isa,
                vertex_a: vertex_a.clone(),
                stage: stage.clone(),
                tessellation: *tessellation,
                mesh_control: *mesh_control,
                primitive_header: primitive_header.clone(),
            });
        }
    }
    if !pending.is_empty()
        && let Some(program) = build_program(pending)
    {
        emit(program)?;
    }
    Ok(())
}

/// Scans an `NSNX` container whose entry headers hold back-to-back sizes at `+0x18`.
pub(super) fn read_nsnx(
    data: &[u8],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if !data.starts_with(b"NSNX") || data.len() < 0x20 {
        return Ok(());
    }
    let file_size = (u32_at(data, 4).unwrap_or(0) as usize).min(data.len());
    let count = usize::from(u16_at(data, 10).unwrap_or(0));
    let mut pos = 0x20usize;
    for _ in 0..count {
        let Some(entry_size) = data.get(pos..).and_then(|s| u32_at(s, 0x18)) else {
            break;
        };
        let entry_size = entry_size as usize;
        if entry_size < 0x20 {
            break;
        }
        let Some(end) = pos.checked_add(entry_size).filter(|&end| end <= file_size) else {
            break;
        };
        let stages = collect_glslc_stages(&data[pos..end]);
        if let Some(program) = build_program(stages) {
            emit(program)?;
        }
        pos = end;
    }
    Ok(())
}

/// Reads an `_S2G` shader object or a packed table of `_S2G` objects.
pub(super) fn read_s2g_container(
    data: &[u8],
    emit: &mut impl FnMut(StaticProgram) -> std::io::Result<()>,
) -> std::io::Result<bool> {
    if data.starts_with(b"_S2G") {
        if let Some(programs) = parse_s2g(data) {
            for program in programs {
                emit(program)?;
            }
        }
        return Ok(true);
    }
    let Some(count) = u32_at(data, 0).map(|n| n as usize) else {
        return Ok(false);
    };
    if count == 0 || count > MAX_S2G_PACK_ENTRIES {
        return Ok(false);
    }
    let Some(table_end) = count.checked_mul(8).and_then(|n| 4usize.checked_add(n)) else {
        return Ok(false);
    };
    let Some((off0, sz0)) = u32_at(data, 4).zip(u32_at(data, 8)) else {
        return Ok(false);
    };
    if off0 as usize != table_end
        || !range(data, u64::from(off0), u64::from(sz0)).is_some_and(|sub| sub.starts_with(b"_S2G"))
    {
        return Ok(false);
    }
    for i in 0..count {
        let Some((off, sz)) = u32_at(data, 4 + i * 8).zip(u32_at(data, 8 + i * 8)) else {
            break;
        };
        let Some(sub) = range(data, u64::from(off), u64::from(sz)) else {
            continue;
        };
        if let Some(programs) = parse_s2g(sub) {
            for program in programs {
                emit(program)?;
            }
        }
    }
    Ok(true)
}

fn s2g_stage(
    sub: &[u8],
    table_off: usize,
    index: usize,
    glslc_data: &[u8],
    expected: Stage,
) -> Option<GraphicsStage> {
    let off = u32_at(sub, table_off + index * 8)?;
    let size = u32_at(sub, table_off + index * 8 + 4)?;
    let slice = range(glslc_data, u64::from(off), u64::from(size))?;
    let (_, stages) = parse_glslc_output(slice)?;
    let [
        GlslcStage::Graphics {
            isa,
            vertex_a,
            stage,
            mesh_control: None,
            primitive_header: None,
            ..
        },
    ] = stages.as_slice()
    else {
        return None;
    };
    (stage.stage == expected).then(|| GraphicsStage {
        isa: *isa,
        vertex_a: vertex_a.clone(),
        stage: stage.clone(),
    })
}

fn parse_s2g(sub: &[u8]) -> Option<Vec<StaticProgram>> {
    if !sub.starts_with(b"_S2G") || sub.len() < 0xb8 {
        return None;
    }
    let vs_cnt = u32_at(sub, 0x68)? as usize;
    let fs_cnt = u32_at(sub, 0x6c)? as usize;
    let pass_off = u32_at(sub, 0x94)? as usize;
    let vs_off = u32_at(sub, 0x98)? as usize;
    let fs_off = u32_at(sub, 0x9c)? as usize;
    let data_off = u32_at(sub, 0xb0)?;
    let data_sz = u32_at(sub, 0xb4)?;
    if vs_cnt == 0
        || fs_cnt == 0
        || pass_off > vs_off
        || !(vs_off - pass_off).is_multiple_of(16)
        || vs_off.checked_add(vs_cnt.checked_mul(8)?) != Some(fs_off)
        || fs_off.checked_add(fs_cnt.checked_mul(8)?)? > sub.len()
    {
        return None;
    }
    let glslc_data = range(sub, u64::from(data_off), u64::from(data_sz))?;
    let vs_stages: Vec<_> = (0..vs_cnt)
        .map(|i| s2g_stage(sub, vs_off, i, glslc_data, Stage::Vertex))
        .collect();
    let fs_stages: Vec<_> = (0..fs_cnt)
        .map(|i| s2g_stage(sub, fs_off, i, glslc_data, Stage::Fragment))
        .collect();
    let pass_cnt = (vs_off - pass_off) / 16;
    let mut programs = Vec::with_capacity(pass_cnt);
    for pi in 0..pass_cnt {
        let entry = pass_off + pi * 16;
        let vs_idx = u16_at(sub, entry)? as usize;
        let fs_idx = u16_at(sub, entry + 2)? as usize;
        if let (Some(Some(vs)), Some(Some(fs))) = (vs_stages.get(vs_idx), fs_stages.get(fs_idx))
            && vs.isa == fs.isa
        {
            programs.push(StaticProgram::Graphics {
                isa: vs.isa,
                vertex_a: vs.vertex_a.clone(),
                stages: vec![vs.stage.clone(), fs.stage.clone()],
                tessellation: None,
                mesh: None,
                primitive_header: None,
            });
        }
    }
    Some(programs)
}
