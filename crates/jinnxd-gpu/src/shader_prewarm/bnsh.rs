//! BNSH programs, SHARCB archives and vertex A+B splitting.
use super::archive::{self, MeshAssembly, RecordedShader};
use super::scanner::{
    StaticProgram, StaticStage, occurrences, range, sph_matches_stage, sph_stage, sph_stage_raw,
    stage_ordinal, u32_at, u64_at,
};
use jinnxd_shader::{
    ShaderIsa, Stage,
    nvn_control::{DeclaredTessellation, MeshControl},
};
use std::{collections::BTreeMap, sync::Arc};

fn graphics_pair(vertex: &[u8], fragment: &[u8]) -> StaticProgram {
    StaticProgram::Graphics {
        isa: ShaderIsa::Maxwell,
        vertex_a: None,
        stages: vec![
            StaticStage {
                stage: Stage::Vertex,
                code: vertex.into(),
                cb1: Arc::from([]),
            },
            StaticStage {
                stage: Stage::Fragment,
                code: fragment.into(),
                cb1: Arc::from([]),
            },
        ],
        tessellation: None,
        mesh: None,
        primitive_header: None,
    }
}

struct BnshStage<'a> {
    code_ptr: u64,
    code_blob: &'a [u8],
    control: Option<&'a [u8]>,
}

pub(super) fn bnsh(data: &[u8]) -> Vec<StaticProgram> {
    let mut output = Vec::new();
    for grsc in occurrences(data, b"grsc") {
        let Some((count, base)) = u32_at(data, grsc + 0x1c).zip(u64_at(data, grsc + 0x20)) else {
            continue;
        };
        for i in 0..count.min((data.len() / 0x40) as u32) {
            let Some(offset) = base
                .checked_add(u64::from(i) * 0x40 + 0x10)
                .and_then(|n| usize::try_from(n).ok())
            else {
                break;
            };
            let Some(program) = u64_at(data, offset).filter(|n| *n != 0) else {
                continue;
            };
            if let Some(compute) = bnsh_compute(data, program) {
                output.push(compute);
            }
            if let Some(graphics) = bnsh_graphics(data, program) {
                output.push(graphics);
            }
        }
    }
    output
}

fn bnsh_compute(data: &[u8], program: u64) -> Option<StaticProgram> {
    let stage = bnsh_stage_entry(data, program, 5)?;
    let ctrl = stage.control.and_then(archive::parse_nvn_control)?;
    let state = archive::valid_compute_state(&ctrl)?;
    let code = archive::stage_code(stage.code_blob, &ctrl)?;
    let cb1 = bnsh_stage_cb1(data, &stage, 0, Some(&ctrl))?;
    Some(StaticProgram::Compute {
        isa: ctrl.isa,
        stage: StaticStage {
            stage: Stage::Compute,
            code: code.into(),
            cb1: cb1.into(),
        },
        state,
        packed_buffer_bytes: ctrl.packed_buffer_bytes,
    })
}

fn bnsh_graphics(data: &[u8], program: u64) -> Option<StaticProgram> {
    const SLOTS: [(u64, Stage); 5] = [
        (0, Stage::Vertex),
        (1, Stage::TessellationControl),
        (2, Stage::TessellationEvaluation),
        (3, Stage::Geometry),
        (4, Stage::Fragment),
    ];
    let mut isa = None;
    let mut vertex_a = None;
    let mut stages = Vec::new();
    let mut tessellation = DeclaredTessellation::default();
    for (slot, expected_stage) in SLOTS {
        let Some(entry) = bnsh_stage_entry(data, program, slot) else {
            continue;
        };
        let ctrl = entry.control.and_then(archive::parse_nvn_control);
        let stage_isa = ctrl.as_ref().map_or(ShaderIsa::Maxwell, |c| c.isa);
        if let Some(existing) = isa
            && existing != stage_isa
        {
            return None;
        }
        if let Some(ctrl) = &ctrl
            && ctrl.stage.is_some_and(|stage| stage != expected_stage)
        {
            continue;
        }
        if slot == 0 {
            if stage_isa == ShaderIsa::Ampere {
                if let Some(ctrl) = &ctrl
                    && let Some((a_stage, b_stage)) =
                        archive::ampere_vertex_a_b(entry.code_blob, ctrl)
                {
                    isa = Some(ShaderIsa::Ampere);
                    vertex_a = Some(a_stage);
                    stages.push(b_stage);
                    continue;
                }
            } else if let Some((a_stage, b_stage)) = vertex_a_b_pair(entry.code_blob, entry.control)
            {
                isa = Some(ShaderIsa::Maxwell);
                vertex_a = Some(a_stage);
                stages.push(b_stage);
                continue;
            }
        }
        let code = match &ctrl {
            Some(ctrl) => archive::stage_code(entry.code_blob, ctrl),
            None => entry.code_blob.get(0x30..),
        };
        let Some(code) = code else {
            continue;
        };
        if !sph_matches_stage(stage_isa, code, expected_stage) {
            continue;
        }
        let cb1 = bnsh_stage_cb1(data, &entry, 0, ctrl.as_ref()).unwrap_or(&[]);
        isa = Some(stage_isa);
        if let Some(fields) = ctrl.and_then(|ctrl| ctrl.tessellation) {
            tessellation.insert(expected_stage, fields);
        }
        stages.push(StaticStage {
            stage: expected_stage,
            code: code.into(),
            cb1: cb1.into(),
        });
    }
    if stages.iter().any(|s| s.stage == Stage::Vertex) {
        return Some(StaticProgram::Graphics {
            isa: isa.unwrap_or(ShaderIsa::Maxwell),
            vertex_a,
            stages,
            tessellation: tessellation.register(),
            mesh: None,
            primitive_header: None,
        });
    }
    if let Some(mesh_program) = bnsh_mesh_graphics(data, program, isa, &stages) {
        return Some(mesh_program);
    }
    (!stages.is_empty()).then_some(StaticProgram::Graphics {
        isa: isa.unwrap_or(ShaderIsa::Maxwell),
        vertex_a,
        stages,
        tessellation: tessellation.register(),
        mesh: None,
        primitive_header: None,
    })
}

fn bnsh_mesh_graphics(
    data: &[u8],
    program: u64,
    existing_isa: Option<ShaderIsa>,
    existing_stages: &[StaticStage],
) -> Option<StaticProgram> {
    if existing_isa.is_some_and(|isa| isa != ShaderIsa::Ampere) {
        return None;
    }
    let fragment = existing_stages
        .iter()
        .find(|s| s.stage == Stage::Fragment)
        .cloned();
    if existing_stages.len() != usize::from(fragment.is_some()) {
        return None;
    }
    let (mesh_entry, mesh_ctrl) = bnsh_ampere_mesh_stage(data, program, Stage::Mesh)?;
    let mesh_control = mesh_ctrl.mesh_control?;
    if !matches!(mesh_control, MeshControl::Mesh { .. }) {
        return None;
    }
    let mesh_code = archive::stage_code(mesh_entry.code_blob, &mesh_ctrl)?;
    if !sph_matches_stage(ShaderIsa::Ampere, mesh_code, Stage::Mesh) {
        return None;
    }
    let mesh_cb1 = bnsh_stage_cb1(data, &mesh_entry, 0, Some(&mesh_ctrl)).unwrap_or(&[]);
    let mut mesh = MeshAssembly::default();
    mesh.add(
        mesh_control,
        archive::mesh_primitive_header(mesh_control, mesh_entry.code_blob)?,
    );
    let mut stages = Vec::with_capacity(3);
    if let Some((task_entry, task_ctrl)) = bnsh_ampere_mesh_stage(data, program, Stage::Task)
        && let Some(task_control @ MeshControl::Task { .. }) = task_ctrl.mesh_control
        && let Some(task_code) = archive::stage_code(task_entry.code_blob, &task_ctrl)
        && sph_matches_stage(ShaderIsa::Ampere, task_code, Stage::Task)
    {
        mesh.add(task_control, None);
        let task_cb1 = bnsh_stage_cb1(data, &task_entry, 0, Some(&task_ctrl)).unwrap_or(&[]);
        stages.push(StaticStage {
            stage: Stage::Task,
            code: task_code.into(),
            cb1: task_cb1.into(),
        });
    }
    stages.push(StaticStage {
        stage: Stage::Mesh,
        code: mesh_code.into(),
        cb1: mesh_cb1.into(),
    });
    if let Some(fragment) = fragment {
        stages.push(fragment);
    }
    let (mesh, primitive_header) = mesh.finish();
    Some(StaticProgram::Graphics {
        isa: ShaderIsa::Ampere,
        vertex_a: None,
        stages,
        tessellation: None,
        mesh,
        primitive_header,
    })
}

fn bnsh_ampere_mesh_stage<'a>(
    data: &'a [u8],
    program: u64,
    expected: Stage,
) -> Option<(BnshStage<'a>, archive::NvnControl)> {
    let field_offsets: [u64; 2] = match expected {
        Stage::Task => [0x80, 0x38],
        Stage::Mesh => [0x88, 0x40],
        _ => return None,
    };
    for offset in field_offsets {
        let Some(entry) = bnsh_stage_entry_at(data, program, offset) else {
            continue;
        };
        let Some(ctrl) = entry.control.and_then(archive::parse_nvn_control) else {
            continue;
        };
        if ctrl.isa == ShaderIsa::Ampere && ctrl.stage == Some(expected) {
            return Some((entry, ctrl));
        }
    }
    None
}

struct SplitVertexBlobs<'a> {
    first_blob: &'a [u8],
    first_code: &'a [u8],
    second_blob: &'a [u8],
    second_code: &'a [u8],
}

pub(super) fn vertex_a_b_pair(
    code_blob: &[u8],
    control: Option<&[u8]>,
) -> Option<(StaticStage, StaticStage)> {
    let SplitVertexBlobs {
        first_blob,
        first_code,
        second_blob,
        second_code,
    } = split_vertex_a_b(code_blob)?;
    let (a_cb1, b_cb1) = if let Some((a_ctrl, b_ctrl)) = control.and_then(|control| {
        let first = archive::parse_nvn_control(control)?;
        let second_start = (first.total_bytes + 7) & !7;
        let second = archive::parse_nvn_control(control.get(second_start..)?)?;
        (first.stage_size as usize == first_blob.len()
            && second.stage_size as usize == second_blob.len())
        .then_some((first, second))
    }) {
        (
            range(
                first_blob,
                u64::from(a_ctrl.cb1_offset),
                u64::from(a_ctrl.cb1_size),
            )
            .unwrap_or(&[]),
            range(
                second_blob,
                u64::from(b_ctrl.cb1_offset),
                u64::from(b_ctrl.cb1_size),
            )
            .unwrap_or(&[]),
        )
    } else {
        (&[][..], &[][..])
    };
    Some((
        StaticStage {
            stage: Stage::Vertex,
            code: first_code.into(),
            cb1: a_cb1.into(),
        },
        StaticStage {
            stage: Stage::Vertex,
            code: second_code.into(),
            cb1: b_cb1.into(),
        },
    ))
}

fn split_vertex_a_b(blob: &[u8]) -> Option<SplitVertexBlobs<'_>> {
    let second = (0x100..blob.len().saturating_sub(0x34))
        .step_by(0x100)
        .find(|&p| {
            u32_at(blob, p) == Some(0x1234_5678) && blob[p + 4..p + 0x30].iter().all(|b| *b == 0)
        })?;
    let first_blob = blob.get(..second)?;
    let second_blob = blob.get(second..)?;
    let first_code = first_blob.get(0x30..)?;
    let second_code = second_blob.get(0x30..)?;
    if sph_stage_raw(first_code) != Some(0) || sph_stage(second_code) != Some(Stage::Vertex) {
        return None;
    }
    Some(SplitVertexBlobs {
        first_blob,
        first_code,
        second_blob,
        second_code,
    })
}

fn bnsh_stage_entry<'a>(data: &'a [u8], program: u64, slot: u64) -> Option<BnshStage<'a>> {
    bnsh_stage_entry_at(data, program, 8 + slot * 8)
}

fn bnsh_stage_entry_at<'a>(
    data: &'a [u8],
    program: u64,
    field_offset: u64,
) -> Option<BnshStage<'a>> {
    let entry = u64_at(
        data,
        usize::try_from(program.checked_add(field_offset)?).ok()?,
    )?;
    if entry == 0 {
        return None;
    }
    let control_ptr = u64_at(data, usize::try_from(entry.checked_add(0x08)?).ok()?)?;
    let code_ptr = u64_at(data, usize::try_from(entry.checked_add(0x10)?).ok()?)?;
    let code_size = u32_at(data, usize::try_from(entry.checked_add(0x18)?).ok()?)?;
    let control_size = u32_at(data, usize::try_from(entry.checked_add(0x1c)?).ok()?)?;
    if code_size == 0 {
        return None;
    }
    let code_blob = range(data, code_ptr, u64::from(code_size))?;
    let control = (control_ptr != 0 && control_size >= archive::MIN_CONTROL_SIZE as u32)
        .then(|| range(data, control_ptr, u64::from(control_size)))
        .flatten();
    Some(BnshStage {
        code_ptr,
        code_blob,
        control,
    })
}

fn bnsh_stage_cb1<'a>(
    data: &'a [u8],
    stage: &BnshStage<'a>,
    stage_offset: u64,
    ctrl: Option<&archive::NvnControl>,
) -> Option<&'a [u8]> {
    let ctrl = ctrl?;
    if usize::try_from(ctrl.stage_size).ok()? != stage.code_blob.len() {
        return None;
    }
    range(
        data,
        stage
            .code_ptr
            .checked_add(stage_offset)?
            .checked_add(u64::from(ctrl.cb1_offset))?,
        u64::from(ctrl.cb1_size),
    )
}

/// Where a SHARCB archive's shader records start, from the start of its description section.
const SHARCB_RECORDS: usize = 0x150;
/// The kinds of a SHARCB shader record.
const SHARCB_VERTEX: u32 = 0;
const SHARCB_FRAGMENT: u32 = 1;
const SHARCB_COMPUTE: u32 = 3;

/// The shader records of a SHARCB archive with their kinds, in the archive's order: none
/// unless every record names a control this scanner reads and the records fill their array.
fn sharcb_shaders(data: &[u8]) -> Option<Vec<(u32, RecordedShader<'_>)>> {
    let description = usize::try_from(u32_at(data, 0x14)?).ok()?;
    let code = u64::from(u32_at(data, 0x1c)?);
    let array = description.checked_add(SHARCB_RECORDS)?;
    let end = array.checked_add(usize::try_from(u32_at(data, array)?).ok()?)?;
    let count = u32_at(data, array + 4)?;
    let mut record = array + 8;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let size = usize::try_from(u32_at(data, record)?).ok()?;
        let fields = record.checked_add(0x10)?;
        let control_at = fields.checked_add_signed(u32_at(data, record + 0x1c)? as i32 as isize)?;
        let control = archive::parse_nvn_control(data.get(control_at..)?)?;
        let blob = range(
            data,
            code.checked_add(u64::from(u32_at(data, fields)?))?,
            u64::from(control.stage_size),
        )?;
        shaders.push((u32_at(data, record + 4)?, RecordedShader { control, blob }));
        record = record.checked_add(size.max(0x20))?;
    }
    (record == end).then_some(shaders)
}

/// The programs of a SHARCB archive: each compute shader, and each vertex shader with the
/// fragment shader recorded after it, which is how the archive lays out a program's variations.
pub(super) fn sharcb(data: &[u8]) -> Vec<StaticProgram> {
    let Some(shaders) = sharcb_shaders(data) else {
        return sharcb_adjacent_code(data);
    };
    let mut programs = Vec::new();
    for (index, (kind, shader)) in shaders.iter().enumerate() {
        let program = match *kind {
            SHARCB_COMPUTE => shader.compute_program(),
            SHARCB_VERTEX => shaders
                .get(index + 1)
                .filter(|(next, _)| *next == SHARCB_FRAGMENT)
                .and_then(|(_, fragment)| shader.graphics_program(fragment)),
            _ => None,
        };
        programs.extend(program);
    }
    programs
}

/// The programs of a SHARCB archive whose shader records this scanner does not read: each
/// vertex code section with the fragment code section after it, without their controls.
fn sharcb_adjacent_code(data: &[u8]) -> Vec<StaticProgram> {
    let Some(base) = u32_at(data, 0x1c).map(|n| (n as usize).min(data.len())) else {
        return vec![];
    };
    let starts: Vec<_> = occurrences(&data[base..], &[0x78, 0x56, 0x34, 0x12])
        .map(|n| n + base)
        .collect();
    let mut code = BTreeMap::new();
    for (i, &offset) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(data.len());
        if let Some(bytes) = data.get(offset + 0x30..end) {
            let end = bytes.iter().rposition(|n| *n != 0).map_or(0, |n| n + 1);
            if end >= 0x60 {
                code.insert((offset - base) as u32, &bytes[..end]);
            }
        }
    }
    let mut blocks = BTreeMap::new();
    for p in (0x20..base.saturating_sub(0x13)).step_by(4) {
        let Some((size, kind)) = u32_at(data, p).zip(u32_at(data, p + 4)) else {
            continue;
        };
        let Some(offset) = u32_at(data, p + 16) else {
            continue;
        };
        if u32_at(data, p + 8) == Some(0)
            && kind <= 1
            && size > 0x20
            && u32_at(data, p + 12) == Some(size - 0x10)
            && code
                .get(&offset)
                .is_some_and(|bytes| sph_stage_raw(bytes) == Some(if kind == 0 { 1 } else { 5 }))
        {
            blocks.insert(p, (size, kind, offset));
        }
    }
    blocks
        .iter()
        .filter_map(|(&p, &(size, kind, offset))| {
            if kind != 0 {
                return None;
            }
            let &(_, following, next) = blocks.get(&p.checked_add(size as usize)?)?;
            (following == 1).then(|| graphics_pair(code[&offset], code[&next]))
        })
        .collect()
}

pub(super) fn merge_bnsh_pair(vsh: StaticProgram, fsh: StaticProgram) -> Option<StaticProgram> {
    let (
        StaticProgram::Graphics {
            isa: v_isa,
            vertex_a: v_va,
            stages: v_stages,
            tessellation: v_tessellation,
            mesh: None,
            primitive_header: None,
        },
        StaticProgram::Graphics {
            isa: f_isa,
            vertex_a: None,
            stages: f_stages,
            tessellation: f_tessellation,
            mesh: None,
            primitive_header: None,
        },
    ) = (vsh, fsh)
    else {
        return None;
    };
    if v_isa != f_isa
        || !v_stages.iter().any(|s| s.stage == Stage::Vertex)
        || v_stages.iter().any(|s| s.stage == Stage::Fragment)
        || !f_stages.iter().any(|s| s.stage == Stage::Fragment)
        || f_stages.iter().any(|s| s.stage == Stage::Vertex)
    {
        return None;
    }
    let mut combined = v_stages;
    combined.extend(f_stages);
    combined.sort_by_key(|stage| stage_ordinal(stage.stage));
    if combined
        .windows(2)
        .any(|w| stage_ordinal(w[0].stage) >= stage_ordinal(w[1].stage))
    {
        return None;
    }
    Some(StaticProgram::Graphics {
        isa: v_isa,
        vertex_a: v_va,
        stages: combined,
        tessellation: v_tessellation.or(f_tessellation),
        mesh: None,
        primitive_header: None,
    })
}
