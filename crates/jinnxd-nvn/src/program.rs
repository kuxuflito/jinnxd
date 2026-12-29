//! Programs: the stages a program's shaders name and the identity of their contents, which the
//! executor's program table is keyed by (`draw::programs`).
pub(crate) mod compute_bank;
mod intake;
mod shader_tail;
pub(crate) mod transform_feedback;

use super::{
    entries::{Driver, Entry},
    executor::Work,
    fields::{u32_at, u64_at},
    guest::{self, Result},
    objects,
    release::family::STAGES,
};
use compute_bank::ComputeBank;
use intake::ShaderData;
use jinnxd_cpu::guest::HostCall;
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// The stages of a graphics or compute program, in `NVNshaderStage` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Vertex,
    Fragment,
    Geometry,
    TessellationControl,
    TessellationEvaluation,
    Compute,
    Task,
    Mesh,
}
impl From<jinnxd_shader::Stage> for Stage {
    fn from(stage: jinnxd_shader::Stage) -> Self {
        use jinnxd_shader::Stage as ShaderStage;
        match stage {
            ShaderStage::Vertex => Self::Vertex,
            ShaderStage::Fragment => Self::Fragment,
            ShaderStage::Geometry => Self::Geometry,
            ShaderStage::TessellationControl => Self::TessellationControl,
            ShaderStage::TessellationEvaluation => Self::TessellationEvaluation,
            ShaderStage::Compute => Self::Compute,
            ShaderStage::Task => Self::Task,
            ShaderStage::Mesh => Self::Mesh,
        }
    }
}

/// One stage's shader: the GPU address of its code, which for a graphics stage begins with the
/// program header, and of the compiler's constant data and its bytes, which the control section
/// places after the code; for a compute shader, its local size. The control section gives both
/// addresses as offsets from the shader's data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shader {
    pub(crate) code: u64,
    pub(crate) constants: u64,
    pub(crate) constants_size: u32,
    pub(crate) local_size: [u32; 3],
}

/// What the host keeps for a program: its stages and the identity of their contents, counted
/// from one; zero before `nvnProgramSetShaders`.
#[derive(Default)]
pub(crate) struct Program {
    pub(crate) stages: [Option<Shader>; STAGES],
    pub(crate) content: u32,
}

/// The identity of each distinct program content a process's programs were given: every
/// stage's code and constant data, read at `nvnProgramSetShaders`, and the control fields the
/// driver keeps. The executor translates the bytes read here (`Work::ProgramContent`): a program
/// whose code the game rewrites after setting it keeps the content read here, where the
/// console's GPU would read the code when it runs it.
///
/// Contents are kept for the process's life: their bytes are bounded by the distinct shader code
/// and constant data the game sets, which it loads from its own files.
#[derive(Default)]
pub(crate) struct Contents(HashMap<Arc<[u8]>, u32>);
/// The most bytes of code and constant data one stage may have; a larger stage faults.
const MAX_STAGE_BYTES: u64 = 16 << 20;

/// The bytes of one `NVNshaderData`: the code's GPU address, then the control pointer; and of
/// one `NVNshaderDataExt`, which adds the shader's debug hash.
const SHADER_DATA_SIZE: u64 = 0x10;
const SHADER_DATA_EXT_SIZE: u64 = 0x18;
/// A program builder's debug hash count and the address of its hashes.
const BUILDER_HASH_COUNT: u32 = 0x1c;
const BUILDER_HASHES: u32 = 0x20;
const BUILDER_SHADERS: u32 = 0x30;
const BUILDER_COUNT: u32 = 0x28;
pub(crate) const BUILDER_END: u32 = 0x64;
const SAMPLE_SHADING: u32 = objects::ID_END;

/// A recorded bind retains the content identity and addresses that the installed program
/// had when the command was recorded. Only present stages occupy space.
const STAGE_RECORD: usize = 32;
const BIND_HEADER: usize = 5;

/// What a bind of a program records, published for recording threads.
pub(crate) struct Binding {
    record: Box<[u8]>,
    content: u32,
    /// Whether a command buffer bound the program since it was published. Set by the recording
    /// threads, which hold the binding shared; it orders nothing.
    bound: AtomicBool,
}
impl Binding {
    pub(crate) fn record(&self) -> &[u8] {
        &self.record
    }
    /// The content the program binds, the first time it is bound since it was published.
    #[inline]
    pub(crate) fn first_bound_content(&self) -> Option<u32> {
        let first =
            !self.bound.load(Ordering::Relaxed) && !self.bound.swap(true, Ordering::Relaxed);
        first.then_some(self.content)
    }
}

impl Program {
    fn binding(&self) -> Binding {
        Binding {
            record: self.binding_record(),
            content: self.content,
            bound: AtomicBool::new(false),
        }
    }
    fn binding_record(&self) -> Box<[u8]> {
        let mask = self
            .stages
            .iter()
            .enumerate()
            .fold(0u8, |mask, (i, stage)| {
                mask | (u8::from(stage.is_some()) << i)
            });
        let mut bytes = Vec::with_capacity(BIND_HEADER + mask.count_ones() as usize * STAGE_RECORD);
        bytes.extend_from_slice(&self.content.to_le_bytes());
        bytes.push(mask);
        for shader in self.stages.iter().flatten() {
            bytes.extend_from_slice(&shader.code.to_le_bytes());
            bytes.extend_from_slice(&shader.constants.to_le_bytes());
            bytes.extend_from_slice(&shader.constants_size.to_le_bytes());
            for size in shader.local_size {
                bytes.extend_from_slice(&size.to_le_bytes());
            }
        }
        bytes.into_boxed_slice()
    }
}

pub(crate) fn read_record(bytes: &[u8]) -> Program {
    let (header, records) = bytes.split_at(BIND_HEADER);
    let mut records = records.chunks_exact(STAGE_RECORD);
    let mut mask = header[4];
    Program {
        content: u32::from_le_bytes(header[..4].try_into().unwrap()),
        stages: std::array::from_fn(|_| {
            let present = mask & 1 != 0;
            mask >>= 1;
            present.then(|| {
                let stage = records.next().expect("a present stage has a bind record");
                let word =
                    |offset| u32::from_le_bytes(stage[offset..offset + 4].try_into().unwrap());
                Shader {
                    code: u64::from_le_bytes(stage[..8].try_into().unwrap()),
                    constants: u64::from_le_bytes(stage[8..16].try_into().unwrap()),
                    constants_size: word(16),
                    local_size: std::array::from_fn(|axis| word(20 + axis * 4)),
                }
            })
        }),
    }
}

/// A null program clears each optional stage in the requested mask.
pub(crate) const UNBOUND: [u8; BIND_HEADER] = [0; BIND_HEADER];

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    ("nvnProgramInitialize", Entry::Call(initialize)),
    (
        "nvnProgramBuilderSetDefaults",
        Entry::defaults(0x18..BUILDER_END, &[(u32_at(0x58), 2), (u32_at(0x5c), 2)]),
    ),
    ("nvnProgramBuilderSetDevice", Entry::set(&[u64_at(8)])),
    ("nvnProgramBuilderGetDevice", Entry::get(u64_at(8))),
    (
        "nvnProgramBuilderGetShaders",
        Entry::get(u64_at(BUILDER_SHADERS)),
    ),
    (
        "nvnProgramBuilderGetShaderCount",
        Entry::get(u32_at(BUILDER_COUNT)),
    ),
    (
        "nvnProgramBuilderSetDebugDataHashes",
        Entry::set(&[u32_at(BUILDER_HASH_COUNT), u64_at(BUILDER_HASHES)]),
    ),
    (
        "nvnProgramBuilderGetDebugDataHashes",
        Entry::get(u64_at(BUILDER_HASHES)),
    ),
    (
        "nvnProgramBuilderSetShaders",
        Entry::set(&[u32_at(BUILDER_COUNT), u64_at(BUILDER_SHADERS)]),
    ),
    ("nvnProgramInitializeFromBuilder", Entry::Call(from_builder)),
    ("nvnProgramFinalize", Entry::Call(finalize)),
    ("nvnProgramSetDebugLabel", Entry::NOTHING),
    (
        "nvnProgramSetSampleShading",
        Entry::set(&[u32_at(SAMPLE_SHADING)]),
    ),
    (
        "nvnProgramSetShaders",
        Entry::Call(|call| set_shaders(call, ShaderData::Regular)),
    ),
    (
        "nvnProgramSetShadersExt",
        Entry::Call(|call| set_shaders(call, ShaderData::Extended)),
    ),
];

fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let program = guest::argument(call, 0);
    create(call, driver, program, Program::default())?;
    guest::set_result(call, 1);
    Ok(())
}

fn create(call: &HostCall<'_>, driver: &Driver, address: u64, program: Program) -> Result {
    let mut objects = driver.objects();
    let id = objects.programs.insert(());
    // The id and sample-shading value share the first eight bytes of the guest object.
    if let Err(error) = guest::write_u64(call, address, u64::from(id) + 1) {
        objects.programs.remove(id);
        return Err(error);
    }
    driver
        .recording_objects
        .programs
        .publish(id, Some(program.binding()));
    Ok(())
}

fn finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let program = guest::argument(call, 0);
    let id = objects::load_id(call, program, "program")?;
    let mut objects = driver.objects();
    objects.programs.remove(id);
    driver.recording_objects.programs.publish(id, None);
    drop(objects);
    objects::clear_id(call, program)
}

enum Destination {
    New(u64),
    Existing(u32),
}

fn from_builder(call: &mut HostCall<'_>) -> Result {
    let [address, builder] = guest::arguments(call);
    let count = guest::read_u32(call, builder + u64::from(BUILDER_COUNT))?;
    let data = guest::read_u64(call, builder + u64::from(BUILDER_SHADERS))?;
    let hashes = ShaderData::Builder {
        hashes: guest::read_u64(call, builder + u64::from(BUILDER_HASHES))?,
        count: guest::read_u32(call, builder + u64::from(BUILDER_HASH_COUNT))?,
    };
    set_program(call, Destination::New(address), count.into(), data, hashes)
}

fn set_shaders(call: &mut HostCall<'_>, format: ShaderData) -> Result {
    let [address, count, data] = guest::arguments(call);
    let id = objects::load_id(call, address, "program")?;
    set_program(call, Destination::Existing(id), count, data, format)
}

fn set_program(
    call: &mut HostCall<'_>,
    destination: Destination,
    count: u64,
    data: u64,
    format: ShaderData,
) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let Some((mut program, bytes)) =
        intake::read(call, driver.release().shader_control(), count, data, format)?
    else {
        guest::set_result(call, 0);
        return Ok(());
    };
    let mut objects = driver.objects();
    if let Destination::Existing(id) = destination {
        objects::found(objects.programs.get(id), "program")?;
    }
    let contents = &mut objects.program_contents.0;
    let id = if let Some(id) = contents.get(bytes.as_slice()) {
        *id
    } else {
        let id = contents.len() as u32 + 1;
        let bytes: Arc<[u8]> = bytes.into();
        driver.created_programs().add(id, bytes.clone());
        driver
            .submit(
                &mut claim,
                Work::ProgramContent {
                    id,
                    bytes: bytes.clone(),
                },
            )
            .map_err(|error| call.fail(error))?;
        contents.insert(bytes, id);
        id
    };
    program.content = id;
    match destination {
        Destination::New(address) => {
            drop(objects);
            create(call, driver, address, program)?;
        }
        Destination::Existing(id) => {
            driver
                .recording_objects
                .programs
                .publish(id, Some(program.binding()));
        }
    }
    guest::set_result(call, 1);
    Ok(())
}

/// Stage state shared by every binding of one program content. The content key includes these
/// values so different controls over identical code cannot share a translation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Parameters {
    pub(crate) compute: ComputeBank,
    pub(crate) shared_memory: u32,
    pub(crate) local_memory: u32,
    pub(crate) vertex_a: Option<u32>,
    pub(crate) vertex_b: u32,
    pub(crate) task_init: u32,
    pub(crate) mesh_a: u32,
    pub(crate) mesh_b: u32,
    /// The `SET_TESSELLATION_PARAMETERS` word a graphics bind of the program writes.
    pub(crate) tessellation: Option<u32>,
}
impl Parameters {
    const BYTES: usize = ComputeBank::RECORD_SIZE + 8 * 4;

    fn append(self, bytes: &mut Vec<u8>) {
        let start = bytes.len();
        bytes.resize(start + ComputeBank::RECORD_SIZE, 0);
        self.compute.write(&mut bytes[start..]);
        for word in [
            self.shared_memory,
            self.task_init,
            self.mesh_a,
            self.mesh_b,
            self.local_memory,
            self.vertex_a.unwrap_or(u32::MAX),
            self.vertex_b,
            self.tessellation.unwrap_or(u32::MAX),
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    pub(crate) fn of(bytes: &[u8]) -> Self {
        let (bank, words) = bytes.split_at(ComputeBank::RECORD_SIZE);
        let word = |at| u32::from_le_bytes(words[at..at + 4].try_into().unwrap());
        let optional = |at| Some(word(at)).filter(|&word| word != u32::MAX);
        Self {
            compute: ComputeBank::from_record(bank),
            shared_memory: word(0),
            task_init: word(4),
            mesh_a: word(8),
            mesh_b: word(12),
            local_memory: word(16),
            vertex_a: optional(20),
            vertex_b: word(24),
            tessellation: optional(28),
        }
    }
}

/// The bytes before each stage's code and constant data in a content: its index, captured byte
/// count, constant bytes and local size.
const CONTENT_STAGE_HEADER: usize = 1 + 4 + 4 + 12;
/// The bytes a program's identity is made of: the control fields, which sections follow, the
/// mesh primitive header and transform feedback layout where present, then for each stage its
/// index, control fields, code and constant data. The control section places the constant data
/// after the code, which bounds the code; a stage whose constant data does not follow its code
/// faults.
fn content(
    call: &HostCall<'_>,
    stages: &[Option<Shader>; STAGES],
    parameters: Parameters,
    primitive_header: Option<u64>,
    layout: Option<(Stage, transform_feedback::Layout)>,
) -> Result<Vec<u8>> {
    let mut content = Vec::new();
    parameters.append(&mut content);
    content.push(
        (u8::from(primitive_header.is_some()) * HAS_PRIMITIVE_HEADER)
            | (u8::from(layout.is_some()) * HAS_TRANSFORM_FEEDBACK_LAYOUT),
    );
    if let Some(address) = primitive_header {
        let words = guest::read_array::<PRIMITIVE_HEADER_BYTES>(call, address)?;
        content.extend_from_slice(&words);
    }
    if let Some((stage, layout)) = &layout {
        transform_feedback::append(*stage, layout, &mut content);
    }
    for (index, shader) in stages.iter().enumerate() {
        let Some(shader) = shader else { continue };
        let bytes = shader
            .constants
            .checked_add(u64::from(shader.constants_size))
            .filter(|&end| end <= crate::memory::ADDRESS_SPACE_SIZE)
            .and_then(|end| end.checked_sub(shader.code))
            .filter(|bytes| shader.constants > shader.code && *bytes <= MAX_STAGE_BYTES);
        let Some(bytes) = bytes else {
            log::error!(target: "Nvn", "shader at {:#x} has constant data at {:#x} with size {:#x}", shader.code, shader.constants, shader.constants_size);
            return Err(jinnxd_cpu::guest::HostCallFailed);
        };
        content.push(index as u8);
        content.extend_from_slice(&(bytes as u32).to_le_bytes());
        content.extend_from_slice(&shader.constants_size.to_le_bytes());
        for size in shader.local_size {
            content.extend_from_slice(&size.to_le_bytes());
        }
        let start = content.len();
        content.resize(start + bytes as usize, 0);
        guest::read(call, shader.code, &mut content[start..])?;
    }
    Ok(content)
}

/// The output maps used by the shader compiler occupy the first ten 64-bit header words.
const PRIMITIVE_HEADER_BYTES: usize = jinnxd_shader::GRAPHICS_HEADER_WORDS * size_of::<u64>();

/// The bits of a content's section byte for the optional sections that follow its control
/// fields, in this order.
const HAS_PRIMITIVE_HEADER: u8 = 1 << 0;
const HAS_TRANSFORM_FEEDBACK_LAYOUT: u8 = 1 << 1;

/// A content's mesh primitive header, transform feedback layout and stages, each empty when
/// absent.
fn split_content(bytes: &[u8]) -> (&[u8], &[u8], &[u8]) {
    let (&sections, data) = bytes[Parameters::BYTES..].split_first().unwrap();
    let present = |section: u8| usize::from(sections & section != 0);
    let (header, data) = data.split_at(present(HAS_PRIMITIVE_HEADER) * PRIMITIVE_HEADER_BYTES);
    let (layout, stages) =
        data.split_at(present(HAS_TRANSFORM_FEEDBACK_LAYOUT) * transform_feedback::RECORD_BYTES);
    (header, layout, stages)
}

pub(crate) fn primitive_header(
    bytes: &[u8],
) -> Option<[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]> {
    let (header, ..) = split_content(bytes);
    (!header.is_empty()).then(|| {
        std::array::from_fn(|i| u64::from_le_bytes(header[8 * i..8 * i + 8].try_into().unwrap()))
    })
}

/// The NVN stage that captures with a content's transform feedback layout, and what
/// translation captures or what the host cannot capture with; none for a content without a
/// layout.
pub(crate) fn capture_layout(
    bytes: &[u8],
) -> Option<(
    usize,
    std::result::Result<jinnxd_shader::TransformFeedback, transform_feedback::Fault>,
)> {
    let (_, layout, _) = split_content(bytes);
    (!layout.is_empty()).then(|| transform_feedback::decode(layout))
}

/// The stages of the vertex pipeline that can capture transform feedback, in pipeline order.
///
/// The Switch 2 driver picks the geometry stage, else tessellation evaluation, else tessellation
/// control, else vertex. Tessellation control is not listed: the draw path refuses a draw with a
/// tessellation control stage and no evaluation stage, so the choice between it and the vertex
/// stage is never made, and the Switch 1 drivers' choice has not been read.
const VERTEX_PIPELINE: [Stage; 3] = [
    Stage::Vertex,
    Stage::TessellationEvaluation,
    Stage::Geometry,
];

/// The stage that captures transform feedback: the last stage of the vertex pipeline of those
/// `present` holds.
pub(crate) fn capturing_stage(present: impl Fn(Stage) -> bool) -> Option<Stage> {
    VERTEX_PIPELINE
        .into_iter()
        .rev()
        .find(|&stage| present(stage))
}

/// One stage of a content: its code, then `constants_size` bytes of constant data.
#[derive(Clone, Copy)]
pub(crate) struct ContentStage<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) constants_size: usize,
    pub(crate) local_size: [u32; 3],
}
/// The stages of the content `bytes`.
pub(crate) fn content_stages(bytes: &[u8]) -> [Option<ContentStage<'_>>; STAGES] {
    let (.., mut content) = split_content(bytes);
    let mut stages = [None; STAGES];
    while let Some(&index) = content.first() {
        let word = |at: usize| u32::from_le_bytes(content[at..at + 4].try_into().unwrap());
        let (bytes, remaining) = content[CONTENT_STAGE_HEADER..].split_at(word(1) as usize);
        stages[usize::from(index)] = Some(ContentStage {
            bytes,
            constants_size: word(5) as usize,
            local_size: std::array::from_fn(|axis| word(9 + axis * 4)),
        });
        content = remaining;
    }
    stages
}
/// Each stage's code and constants in `content`.
pub(crate) fn stage_bytes(bytes: &[u8]) -> [Option<&[u8]>; STAGES] {
    content_stages(bytes).map(|stage| stage.map(|stage| stage.bytes))
}
