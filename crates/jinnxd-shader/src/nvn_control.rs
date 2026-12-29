//! The fields of an NVN2 (Ampere) shader control section that a program's translation and
//! binding depend on, decoded from the section's bytes, and the compute memory of an NVN
//! (Maxwell) one. The host driver decodes the bytes it reads from guest memory when a game sets
//! a program; static shader prewarm decodes the sections it finds in game files. Both must
//! decode a section the same way, or a prewarmed program stops matching the translation the
//! running game asks for.
use crate::{PACKED_GROUP_COUNT_WORDS, ShaderIsa, Stage};
use std::ops::Range;

mod tessellation;
pub use tessellation::{DeclaredTessellation, TessellationFields};

/// The stages in `NVNshaderStage` order, which a control's stage field indexes.
const STAGE_ORDER: [Stage; 8] = [
    Stage::Vertex,
    Stage::Fragment,
    Stage::Geometry,
    Stage::TessellationControl,
    Stage::TessellationEvaluation,
    Stage::Compute,
    Stage::Task,
    Stage::Mesh,
];

/// The NVN binding limits of one stage, which also bound the tables of a packed compute bank.
pub const UNIFORM_BINDINGS: usize = 14;
pub const STORAGE_BINDINGS: usize = 16;
pub const TEXTURE_BINDINGS: usize = 32;
pub const SEPARATE_TEXTURE_BINDINGS: usize = 128;
pub const SEPARATE_SAMPLER_BINDINGS: usize = 32;
pub const IMAGE_BINDINGS: usize = 8;
/// Each driver buffer range contains a 64-bit address, a 32-bit size and padding.
pub const BUFFER_DESCRIPTOR_BYTES: usize = 16;
/// The bytes of one texture, sampler or image handle in a packed compute bank.
pub const HANDLE_BYTES: usize = 8;
/// The push constant blocks of a packed compute bank and the largest one, in bytes.
pub const PUSH_BLOCKS: usize = 8;
pub const PUSH_BYTES: usize = 256;
/// The bytes of a packed compute bank before its push blocks: the bank size and the group
/// counts.
pub const GROUP_HEADER_BYTES: usize = PACKED_GROUP_COUNT_WORDS.end as usize * size_of::<u32>();

/// The two 16-bit device identifiers of an Ampere control.
const AMPERE_DEVICE: u32 = (0xe << 16) | 0x170;
/// The bytes of a control section that hold every field decoded here; every Ampere control
/// section is longer.
pub const FIELD_BYTES: usize = FEEDBACK_BLOCK + size_of::<u32>();

/// Field offsets in an Ampere control section. From `STAGE_FIELDS` to 0x76, the last byte the
/// console's driver reads for stage kind 8, each stage kind keeps its own fields.
const DEVICE: usize = 0x0c;
const CONTROL_SIZE: usize = 0x30;
/// The end of the code, from the shader's data.
const CODE_END: usize = 0x38;
const CONSTANTS_SIZE: usize = 0x3c;
/// The offsets of the compiler's constant data and of the code, from the shader's data.
const CONSTANTS_OFFSET: usize = 0x40;
const CODE_OFFSET: usize = 0x48;
/// The size of the shader package.
const PACKAGE_SIZE: usize = 0x44;
/// The number of buffers the transform feedback block describes.
const FEEDBACK_BUFFERS: usize = 0x54;
/// The stage, as an `NVNshaderStage` value.
const STAGE: usize = 0x56;
const STAGE_FIELDS: usize = 0x58;
/// A compute stage's workgroup size, shared memory bytes and its two local memory sizes.
const LOCAL_SIZE: usize = STAGE_FIELDS;
const SHARED_MEMORY: usize = 0x64;
const LOCAL_MEMORY_LOW: usize = 0x68;
const LOCAL_MEMORY_HIGH: usize = 0x6c;
/// A vertex stage's A and B programs, by offset from the shader's data and size.
const VERTEX_A_OFFSET: usize = STAGE_FIELDS;
const VERTEX_A_SIZE: usize = 0x5c;
const VERTEX_B_OFFSET: usize = 0x64;
const VERTEX_B_SIZE: usize = 0x68;
/// A tessellation stage's parameters, then whether the stage sets each: four words each.
const TESSELLATION: usize = STAGE_FIELDS;
const TESSELLATION_SET: usize = TESSELLATION + 16;
/// A task or mesh stage's mesh control fields.
const MESH: Range<usize> = STAGE_FIELDS..0x6a;
/// Nonzero where the transform feedback block lists output words. The console's driver also
/// reads it for a compute stage: it refuses a compute stage whose byte is zero where the device
/// sets bit 2 of its byte +0xa.
const FEEDBACK_WORD_LISTS: usize = 0xa7;
/// A compute stage's bank 0 layout.
const COMPUTE_BANK: Range<usize> = 0xa8..0xbc;
/// The offset of the transform feedback block from the control section.
const FEEDBACK_BLOCK: usize = 0xc4;
/// The granule of a compute stage's shared memory.
const SHARED_MEMORY_GRANULE: u32 = 256;
/// The bits of each local memory size field that hold the size.
const LOCAL_MEMORY_MASK: u32 = 0xff_ffff;
/// The offset in a Maxwell control section of a compute stage's shared memory bytes, which its
/// two local memory sizes follow.
const MAXWELL_COMPUTE_MEMORY: u64 = 0x754;
/// The bytes of a mesh stage-buffer line, the unit of the mesh control's byte counts.
const MESH_LINE_BYTES: u32 = 128;

/// An Ampere control section's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmpereControl {
    pub stage: Stage,
    /// The bytes of the control section.
    pub control_size: u32,
    /// The code's start and end, from the shader's data.
    pub code_offset: u32,
    pub code_end: u32,
    /// The compiler's constant data, from the shader's data; at the code's end when empty.
    pub constants_offset: u32,
    pub constants_size: u32,
    /// The bytes of the shader package: code, compiler constants and any second mesh header.
    pub package_size: u32,
    pub fields: StageFields,
    /// Where the stage's transform feedback layout is and how it names what each buffer
    /// captures. The console's driver reads it from the last stage of the vertex pipeline.
    pub feedback: FeedbackControl,
}

/// A control section's transform feedback fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackControl {
    /// The buffers the layout block describes; zero where the stage captures nothing.
    pub buffers: u8,
    /// The layout block's offset from the control section.
    pub block_offset: u32,
    pub entries: FeedbackEntries,
}

/// How a transform feedback layout block's entries name what a buffer captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackEntries {
    /// Each entry is an output word, as the GPU's stream output layout takes it.
    Words,
    /// Each entry is an output, its first component and its component count.
    Outputs,
}

/// The fields of one stage kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageFields {
    Compute(ComputeFields),
    /// A vertex stage, with its A and B programs when it has both.
    Vertex(Option<VertexPair>),
    Tessellation(TessellationFields),
    Mesh(MeshControl),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeFields {
    pub local_size: [u32; 3],
    pub memory: ComputeMemory,
    /// The packed bank 0 layout; none for the fixed layout.
    pub bank: Option<PackedBank>,
}

/// The memory of a compute stage's workgroup and of each invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeMemory {
    pub shared_bytes: u32,
    pub local_bytes: u32,
}

impl ComputeMemory {
    /// The memory the console's driver launches a stage with, from its control section's shared
    /// memory bytes and low and high local memory sizes; none where the shared memory overflows
    /// when rounded to its granule.
    fn new([shared, low, high]: [u32; 3]) -> Option<Self> {
        Some(Self {
            shared_bytes: shared.checked_next_multiple_of(SHARED_MEMORY_GRANULE)?,
            local_bytes: (low & LOCAL_MEMORY_MASK) + (high & LOCAL_MEMORY_MASK),
        })
    }

    /// The memory a compute stage states in a Maxwell control section, whose three words at an
    /// offset `words` reads; none where [`Self::new`] gives none.
    ///
    /// # Errors
    /// Returns the error of `words`.
    pub fn from_maxwell<E>(
        words: impl FnOnce(u64) -> Result<[u32; 3], E>,
    ) -> Result<Option<Self>, E> {
        words(MAXWELL_COMPUTE_MEMORY).map(Self::new)
    }
}

/// A vertex stage's A and B programs, by offset from the shader's data and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexPair {
    pub a_offset: u32,
    pub a_size: u32,
    pub b_offset: u32,
    pub b_size: u32,
}

/// The task and mesh control words written to SET_MESH_INIT_SHADER and SET_MESH_SHADER_A/B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshControl {
    Task {
        init_shader: u32,
    },
    Mesh {
        shader_a: u32,
        shader_b: u32,
        /// The second mesh bank's program header, from the shader's data. It can follow the
        /// code and the compiler constants in the shader package.
        primitive_header_offset: Option<u32>,
    },
}

/// Byte offsets in a packed compute bank 0, which holds the bindings and push blocks a compute
/// program uses after its group counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedBank {
    pub push_words: [u8; PUSH_BLOCKS],
    pub uniforms: u16,
    pub storage: u16,
    pub textures: u16,
    pub separate_textures: u16,
    pub samplers: u16,
    pub images: u16,
    pub end: u16,
}

impl PackedBank {
    /// The bank size in its first word, including padding after the last table.
    pub fn aligned_size(self) -> usize {
        usize::from(self.end).next_multiple_of(16)
    }
}

/// Why a control section does not describe a program the decoder accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlError {
    /// The device identifiers are not Ampere's.
    Device,
    /// The stage byte selects no stage.
    Stage,
    /// The code starts at or after its end.
    Code,
    /// The compiler constants start inside the code.
    Constants,
    /// The shared memory size overflows when rounded to its granule.
    SharedMemory,
    /// The vertex A or B program ends after the code.
    VertexPair,
    /// The second mesh program header does not fit its package.
    PrimitiveHeader,
    ComputeBank(ComputeBankError),
}

/// Why a packed compute bank layout is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBankError {
    /// An unknown layout kind, nonzero reserved bytes, or a count above its binding limit.
    Layout([u8; COMPUTE_BANK.end - COMPUTE_BANK.start]),
    /// The recorded end does not match the end of the tables.
    Extent(u16),
}

/// The stage an `NVNshaderStage` value selects.
#[must_use]
pub fn nvn_stage(value: usize) -> Option<Stage> {
    STAGE_ORDER.get(value).copied()
}

impl AmpereControl {
    /// Decodes the fields of the control section that starts with `bytes`.
    ///
    /// # Errors
    /// Returns which field makes the section unusable.
    pub fn decode(bytes: &[u8; FIELD_BYTES]) -> Result<Self, ControlError> {
        if word(bytes, DEVICE) != AMPERE_DEVICE {
            return Err(ControlError::Device);
        }
        let stage = nvn_stage(usize::from(bytes[STAGE])).ok_or(ControlError::Stage)?;
        let code_offset = word(bytes, CODE_OFFSET);
        let code_end = word(bytes, CODE_END);
        if code_offset >= code_end {
            return Err(ControlError::Code);
        }
        let constants_size = word(bytes, CONSTANTS_SIZE);
        let constants_offset = if constants_size == 0 {
            code_end
        } else {
            let offset = word(bytes, CONSTANTS_OFFSET);
            if offset < code_end || offset == u32::MAX {
                return Err(ControlError::Constants);
            }
            offset
        };
        let package_size = word(bytes, PACKAGE_SIZE);
        let fields = match stage {
            Stage::Compute => StageFields::Compute(compute_fields(bytes)?),
            Stage::Vertex => StageFields::Vertex(vertex_pair(bytes, code_end)?),
            Stage::Task | Stage::Mesh => {
                StageFields::Mesh(mesh_control(bytes, stage, code_offset, package_size)?)
            }
            Stage::TessellationControl | Stage::TessellationEvaluation => {
                let words = |at| std::array::from_fn(|i| word(bytes, at + 4 * i));
                StageFields::Tessellation(TessellationFields::new(
                    words(TESSELLATION),
                    words(TESSELLATION_SET),
                ))
            }
            Stage::Geometry | Stage::Fragment => StageFields::Other,
        };
        Ok(Self {
            stage,
            control_size: word(bytes, CONTROL_SIZE),
            code_offset,
            code_end,
            constants_offset,
            constants_size,
            package_size,
            fields,
            feedback: FeedbackControl {
                buffers: bytes[FEEDBACK_BUFFERS],
                block_offset: word(bytes, FEEDBACK_BLOCK),
                entries: if bytes[FEEDBACK_WORD_LISTS] == 0 {
                    FeedbackEntries::Outputs
                } else {
                    FeedbackEntries::Words
                },
            },
        })
    }
}

fn word(bytes: &[u8; FIELD_BYTES], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn compute_fields(bytes: &[u8; FIELD_BYTES]) -> Result<ComputeFields, ControlError> {
    let memory = [SHARED_MEMORY, LOCAL_MEMORY_LOW, LOCAL_MEMORY_HIGH].map(|at| word(bytes, at));
    let memory = ComputeMemory::new(memory).ok_or(ControlError::SharedMemory)?;
    let bank =
        packed_bank(bytes[COMPUTE_BANK].try_into().unwrap()).map_err(ControlError::ComputeBank)?;
    Ok(ComputeFields {
        local_size: std::array::from_fn(|i| word(bytes, LOCAL_SIZE + 4 * i)),
        memory,
        bank,
    })
}

fn vertex_pair(
    bytes: &[u8; FIELD_BYTES],
    code_end: u32,
) -> Result<Option<VertexPair>, ControlError> {
    let pair = VertexPair {
        a_offset: word(bytes, VERTEX_A_OFFSET),
        a_size: word(bytes, VERTEX_A_SIZE),
        b_offset: word(bytes, VERTEX_B_OFFSET),
        b_size: word(bytes, VERTEX_B_SIZE),
    };
    if pair.a_size == 0 || pair.b_size == 0 {
        return Ok(None);
    }
    let ends_in_code =
        |offset: u32, size: u32| u64::from(offset) + u64::from(size) <= u64::from(code_end);
    if !ends_in_code(pair.a_offset, pair.a_size) || !ends_in_code(pair.b_offset, pair.b_size) {
        return Err(ControlError::VertexPair);
    }
    Ok(Some(pair))
}

/// Byte counts become stage-buffer lines; a task reserves at least one payload line.
fn mesh_control(
    bytes: &[u8; FIELD_BYTES],
    stage: Stage,
    code_offset: u32,
    package_size: u32,
) -> Result<MeshControl, ControlError> {
    let fields = &bytes[MESH];
    let half = |at: usize| u32::from(u16::from_le_bytes([fields[at], fields[at + 1]]));
    let threads = half(0) & 63;
    let extra = half(4).div_ceil(MESH_LINE_BYTES);
    if stage == Stage::Task {
        let payload = half(2).div_ceil(MESH_LINE_BYTES).max(1);
        let init_shader = threads | (((payload + extra) & 0x1ff) << 12) | ((payload & 0x1ff) << 22);
        return Ok(MeshControl::Task { init_shader });
    }
    let topology = match fields[7] {
        1 => 0,
        2 => 1,
        _ => 4,
    };
    let shader_a = topology | ((half(8) & 0x1ff) << 4) | ((half(10) & 0x3ff) << 13);
    let shader_b = (threads << 20) | ((extra & 0x1ff) << 8);
    let primitive_header_size = half(16);
    let primitive_header_offset = if primitive_header_size == 0 {
        None
    } else {
        // The second mesh bank addresses its program header relative to the first one's.
        let displacement = i32::from_le_bytes(fields[12..16].try_into().unwrap());
        let offset = code_offset
            .checked_add_signed(displacement)
            .ok_or(ControlError::PrimitiveHeader)?;
        let header_bytes = (ShaderIsa::Ampere.graphics_header_words() * size_of::<u64>()) as u32;
        if primitive_header_size < header_bytes
            || package_size.saturating_sub(offset) < header_bytes
        {
            return Err(ControlError::PrimitiveHeader);
        }
        Some(offset)
    };
    Ok(MeshControl::Mesh {
        shader_a,
        shader_b,
        primitive_header_offset,
    })
}

/// Decodes bank 0's layout: zero selects the fixed layout, one the packed layout.
fn packed_bank(
    bytes: &[u8; COMPUTE_BANK.end - COMPUTE_BANK.start],
) -> Result<Option<PackedBank>, ComputeBankError> {
    if bytes[0] == 0 {
        return Ok(None);
    }
    let push_words: [u8; PUSH_BLOCKS] = bytes[1..9].try_into().unwrap();
    let [
        uniforms,
        storage,
        textures,
        separate_textures,
        samplers,
        images,
        extra_samplers,
        reserved,
        extra_range,
    ] = <[u8; 9]>::try_from(&bytes[9..18]).unwrap();
    let end = u16::from_le_bytes([bytes[18], bytes[19]]);
    if bytes[0] != 1
        || [extra_samplers, reserved, extra_range] != [0; 3]
        || usize::from(uniforms) > UNIFORM_BINDINGS
        || usize::from(storage) > STORAGE_BINDINGS
        || usize::from(textures) > TEXTURE_BINDINGS
        || usize::from(separate_textures) > SEPARATE_TEXTURE_BINDINGS
        || usize::from(samplers) > SEPARATE_SAMPLER_BINDINGS
        || usize::from(images) > IMAGE_BINDINGS
        || push_words
            .iter()
            .any(|&words| usize::from(words) * 4 > PUSH_BYTES)
    {
        return Err(ComputeBankError::Layout(*bytes));
    }
    let uniform_at = GROUP_HEADER_BYTES
        + push_words
            .iter()
            .map(|&words| (usize::from(words) * 4).next_multiple_of(16))
            .sum::<usize>();
    let storage_at = uniform_at + usize::from(uniforms) * BUFFER_DESCRIPTOR_BYTES;
    let texture_at = storage_at + usize::from(storage) * BUFFER_DESCRIPTOR_BYTES;
    let separate_texture_at = texture_at + usize::from(textures) * HANDLE_BYTES;
    let sampler_at = separate_texture_at + usize::from(separate_textures) * HANDLE_BYTES;
    let image_at = sampler_at + usize::from(samplers) * HANDLE_BYTES;
    if image_at + usize::from(images) * HANDLE_BYTES != usize::from(end) {
        return Err(ComputeBankError::Extent(end));
    }
    // Every offset is at most `end`, so each fits in 16 bits.
    Ok(Some(PackedBank {
        push_words,
        uniforms: uniform_at as u16,
        storage: storage_at as u16,
        textures: texture_at as u16,
        separate_textures: separate_texture_at as u16,
        samplers: sampler_at as u16,
        images: image_at as u16,
        end,
    }))
}
