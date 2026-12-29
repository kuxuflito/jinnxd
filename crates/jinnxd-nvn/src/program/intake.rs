//! Shader data and control sections consumed when a game installs a program.
use super::shader_tail::ShaderTail;
use super::{
    ComputeBank, Parameters, Program, Shader, Stage, capturing_stage, content, transform_feedback,
};
use crate::{
    entries,
    guest::{self, Result},
    release::family::{ControlLayout, MaxwellControl, ShaderControl},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_shader::{
    ShaderIsa,
    nvn_control::{
        AmpereControl, ComputeBankError, ComputeMemory, ControlError, DeclaredTessellation,
        FIELD_BYTES, FeedbackControl, MeshControl, StageFields, TessellationFields, nvn_stage,
    },
};

#[derive(Clone, Copy)]
pub(super) enum ShaderData {
    Regular,
    Extended,
    Builder { hashes: u64, count: u32 },
}
impl ShaderData {
    fn stride(self) -> u64 {
        match self {
            Self::Extended => super::SHADER_DATA_EXT_SIZE,
            _ => super::SHADER_DATA_SIZE,
        }
    }

    fn debug_hash(self, call: &HostCall<'_>, entry: u64, i: u64) -> Result<u64> {
        let address = match self {
            Self::Extended => guest::read_u64(call, entry + 16)?,
            Self::Builder { hashes, count } if i < u64::from(count) => hashes + i * 24,
            _ => 0,
        };
        if address == 0 {
            return Ok(0);
        }
        // The final eight bytes of the 24-byte debug record identify the code in the shader tail.
        guest::read_u64(call, address + 16)
    }
}

/// What an Ampere stage keeps from its control section until every stage is read: its code's
/// tail and its transform feedback fields.
#[derive(Clone, Copy)]
struct AmpereStage {
    tail: ShaderTail,
    feedback: FeedbackControl,
}

pub(super) fn read(
    call: &mut HostCall<'_>,
    section: &ShaderControl,
    count: u64,
    entries_address: u64,
    format: ShaderData,
) -> Result<Option<(Program, Vec<u8>)>> {
    let mut program = Program::default();
    let mut parameters = Parameters::default();
    let mut primitive_header = None;
    let mut tessellation = DeclaredTessellation::default();
    let mut controls = [0; crate::release::family::STAGES];
    let mut ampere_stages: [Option<AmpereStage>; crate::release::family::STAGES] =
        [None; crate::release::family::STAGES];
    if count > section.stages as u64 {
        return Ok(None);
    }
    for i in 0..count {
        let entry = entries_address + i * format.stride();
        let base = guest::read_u64(call, entry)?;
        let control = guest::read_u64(call, entry + 8)?;
        if control == 0 || (section.isa() == ShaderIsa::Ampere && !control.is_multiple_of(8)) {
            return Ok(None);
        }
        let version = guest::read_u64(call, control + 4)?;
        let (major, minor) = (version as u32, (version >> 32) as u32);
        if major != section.major || !section.minors.contains(&minor) {
            let name = entries::name(call.data() as usize);
            log::warn!(target: "Nvn", "{name}: shader control at {control:#x} uses version {major}.{minor}");
            return Ok(None);
        }
        let result = match section.layout {
            ControlLayout::Ampere => {
                ampere(call, control, base, &mut parameters, &mut primitive_header)?
                    .map(|(shader, decoded)| (Stage::from(decoded.stage), shader, Some(decoded)))
            }
            ControlLayout::Maxwell(fields) => {
                match maxwell(call, control, base, section.stages, fields, &mut parameters)? {
                    Some((stage, shader)) => {
                        let words = |offset| read_words(call, control + offset);
                        if let Some(fields) = TessellationFields::from_maxwell(stage, minor, words)?
                        {
                            tessellation.insert(stage, fields);
                        }
                        Some((Stage::from(stage), shader, None))
                    }
                    None => None,
                }
            }
        };
        let Some((stage, shader, decoded)) = result else {
            return Ok(None);
        };
        controls[stage as usize] = control;
        let slot = &mut program.stages[stage as usize];
        if let Some(decoded) = decoded {
            if slot.is_some() {
                return Ok(None);
            }
            if let StageFields::Tessellation(fields) = decoded.fields {
                tessellation.insert(decoded.stage, fields);
            }
            let tail = ShaderTail {
                base,
                bytes: decoded.code_end,
                hash: format.debug_hash(call, entry, i)?,
                stage,
            };
            ampere_stages[stage as usize] = Some(AmpereStage {
                tail,
                feedback: decoded.feedback,
            });
        }
        *slot = Some(shader);
    }
    for ampere_stage in ampere_stages.iter().flatten() {
        ampere_stage.tail.write(call)?;
    }
    parameters.tessellation = tessellation.register();
    let capturing = capturing_stage(|stage| program.stages[stage as usize].is_some());
    let layout = match capturing {
        Some(stage) => {
            let control = controls[stage as usize];
            match section.layout {
                ControlLayout::Maxwell(fields) => {
                    transform_feedback::read(call, control, fields.transform_feedback)?
                }
                ControlLayout::Ampere => {
                    let ampere_stage = ampere_stages[stage as usize]
                        .expect("every stage of an Ampere program was read from its control");
                    transform_feedback::read_ampere(call, control, ampere_stage.feedback)?
                }
            }
            .map(|layout| (stage, layout))
        }
        None => None,
    };
    let bytes = content(call, &program.stages, parameters, primitive_header, layout)?;
    Ok(Some((program, bytes)))
}

/// The little-endian words of guest memory from `address`.
fn read_words<const WORDS: usize>(call: &HostCall<'_>, address: u64) -> Result<[u32; WORDS]> {
    let mut words = [0; WORDS];
    for (word, at) in words.iter_mut().zip((address..).step_by(size_of::<u32>())) {
        *word = guest::read_u32(call, at)?;
    }
    Ok(words)
}

fn maxwell(
    call: &HostCall<'_>,
    control: u64,
    base: u64,
    stages: usize,
    fields: MaxwellControl,
    parameters: &mut Parameters,
) -> Result<Option<(jinnxd_shader::Stage, Shader)>> {
    let index = guest::read_u32(call, control + fields.stage)? as usize;
    let Some(stage) = nvn_stage(index).filter(|_| index < stages) else {
        return Ok(None);
    };
    let local_size = if stage == jinnxd_shader::Stage::Compute {
        let words = |offset| read_words(call, control + offset);
        let Some(memory) = ComputeMemory::from_maxwell(words)? else {
            return Ok(None);
        };
        parameters.shared_memory = memory.shared_bytes;
        parameters.local_memory = memory.local_bytes;
        read_words(call, control + fields.local_size)?
    } else {
        [0; 3]
    };
    Ok(Some((
        stage,
        Shader {
            code: base + u64::from(guest::read_u32(call, control + fields.code_offset)?),
            constants: base + u64::from(guest::read_u32(call, control + fields.constants_offset)?),
            constants_size: guest::read_u32(call, control + fields.constants_size)?,
            local_size,
        },
    )))
}

/// Decodes an Ampere control section; returns the stage's shader and the decoded section.
/// The section's first `FIELD_BYTES` bytes must be readable guest memory: a shorter or unmapped
/// section fails the call. A packed compute bank layout the host cannot bind also fails the
/// call; any other unusable field refuses the program.
fn ampere(
    call: &mut HostCall<'_>,
    control: u64,
    base: u64,
    parameters: &mut Parameters,
    primitive_header: &mut Option<u64>,
) -> Result<Option<(Shader, AmpereControl)>> {
    let bytes = guest::read_array::<FIELD_BYTES>(call, control)?;
    let decoded = match AmpereControl::decode(&bytes) {
        Ok(decoded) => decoded,
        Err(ControlError::ComputeBank(error)) => {
            let reason = match error {
                ComputeBankError::Layout(bytes) => {
                    format!("compute bank layout {bytes:x?} at {control:#x}")
                }
                ComputeBankError::Extent(end) => {
                    format!("compute bank extent {end:#x} at {control:#x}")
                }
            };
            return Err(call.fail(unsupported("nvnProgramSetShaders", reason)));
        }
        Err(_) => return Ok(None),
    };
    let mut shader = Shader {
        code: base + u64::from(decoded.code_offset),
        constants: base + u64::from(decoded.constants_offset),
        constants_size: decoded.constants_size,
        local_size: [0; 3],
    };
    match decoded.fields {
        StageFields::Compute(compute) => {
            shader.local_size = compute.local_size;
            parameters.shared_memory = compute.memory.shared_bytes;
            parameters.local_memory = compute.memory.local_bytes;
            parameters.compute = compute.bank.map_or(ComputeBank::Fixed, ComputeBank::Packed);
        }
        StageFields::Vertex(Some(pair)) => {
            let first = pair.a_offset.min(pair.b_offset);
            shader.code = base + u64::from(first);
            parameters.vertex_a = Some(pair.a_offset - first);
            parameters.vertex_b = pair.b_offset - first;
        }
        StageFields::Mesh(MeshControl::Task { init_shader }) => parameters.task_init = init_shader,
        StageFields::Mesh(MeshControl::Mesh {
            shader_a,
            shader_b,
            primitive_header_offset,
        }) => {
            parameters.mesh_a = shader_a;
            parameters.mesh_b = shader_b;
            if let Some(offset) = primitive_header_offset {
                *primitive_header = Some(base + u64::from(offset));
            }
        }
        StageFields::Vertex(None) | StageFields::Tessellation(_) | StageFields::Other => {}
    }
    Ok(Some((shader, decoded)))
}
