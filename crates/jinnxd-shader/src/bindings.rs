use super::Stage;
use std::ops::Range;

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindingLimits {
    pub set: u32,
    pub per_stage: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindingPolicy {
    pub constant_buffers: BindingLimits,
    pub storage_buffers: BindingLimits,
    pub textures: BindingLimits,
    pub images: BindingLimits,
    pub extra_set_base: u32,
    pub extra_sets: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingError {
    Overflow,
}
impl std::fmt::Display for BindingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Vulkan binding index overflow")
    }
}
impl std::error::Error for BindingError {}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindingLimitWarning {
    pub set: u32,
    pub index: u32,
    pub limit: u32,
}

/// One allocator belongs to a complete graphics stage group or compute job.
/// Static lanes are per guest stage; arrays and extra sets share job counters.
pub(crate) struct BindingAllocator {
    policy: BindingPolicy,
    static_textures: [u32; 5],
    static_images: [u32; 5],
    dynamic_textures: u32,
    dynamic_images: u32,
    extra_sets: u32,
    warnings: Vec<BindingLimitWarning>,
}

/// The constant banks a guest binds to a stage, which the stage reads at
/// the bank's index.
pub(crate) const GUEST_CONSTANT_BANKS: u32 = 18;
/// The constant banks that read the Ampere 3D class's eight root tables:
/// bank `24 + i` reads table `i`. The tables are engine state rather than
/// guest memory, so the renderer supplies their words.
pub const ROOT_TABLE_BANKS: Range<u32> = 24..32;
/// A constant bank a stage can read: a guest bank or a root table.
pub(crate) fn readable_constant_bank(bank: u32) -> bool {
    bank < GUEST_CONSTANT_BANKS || ROOT_TABLE_BANKS.contains(&bank)
}
/// The bytes of one root table.
pub(crate) const ROOT_TABLE_BYTES: u32 = 256;
/// The words of a guest constant bank a stage can name.
const GUEST_CONSTANT_BANK_WORDS: u32 = 16384;
/// A word a stage can name statically: inside a guest bank or a root table.
pub(crate) fn readable_constant_word(bank: u32, word: u32) -> bool {
    if ROOT_TABLE_BANKS.contains(&bank) {
        word < ROOT_TABLE_BYTES / 4
    } else {
        bank < GUEST_CONSTANT_BANKS && word < GUEST_CONSTANT_BANK_WORDS
    }
}
/// The stage binding ranges of each set, one per [`stage_index`].
const STAGE_RANGES: u32 = 5;

/// The bindings each stage owns in each Vulkan descriptor set.
const MAX_UNIFORM_BUFFERS_PER_STAGE: u32 = GUEST_CONSTANT_BANKS;
const MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 16;
const MAX_TEXTURES_PER_STAGE: u32 = 64;
const MAX_IMAGES_PER_STAGE: u32 = 16;
/// Vulkan descriptor set indices; texture and image arrays take the sets after
/// `DESCRIPTOR_SET_LAYOUTS`.
const UNIFORM_SET_INDEX: u32 = 0;
const STORAGE_SET_INDEX: u32 = 1;
const TEXTURE_SET_INDEX: u32 = 2;
const IMAGE_SET_INDEX: u32 = 3;
const DESCRIPTOR_SET_LAYOUTS: u32 = 4;

impl BindingPolicy {
    /// The most descriptors the texture set of a guest layout under [`Self::vulkan`] declares
    /// outside its arrays: every stage's ranges of textures and texel buffers, and the bindings
    /// reserved ahead of them.
    pub(crate) const TEXTURE_SET_DESCRIPTORS: u32 =
        AS_COMPUTE_TEXTURES + STAGE_RANGES * 2 * MAX_TEXTURES_PER_STAGE;
    /// The most descriptors the image set of a guest layout under [`Self::vulkan`] declares
    /// outside its arrays: every stage's ranges of storage images and storage texel buffers.
    pub(crate) const IMAGE_SET_DESCRIPTORS: u32 = STAGE_RANGES * 2 * MAX_IMAGES_PER_STAGE;

    /// Binding limits of the Vulkan backend, with the bound sets that remain for
    /// texture and image arrays.
    pub fn vulkan(max_bound_descriptor_sets: u32) -> Self {
        Self {
            constant_buffers: BindingLimits {
                set: UNIFORM_SET_INDEX,
                per_stage: MAX_UNIFORM_BUFFERS_PER_STAGE,
            },
            storage_buffers: BindingLimits {
                set: STORAGE_SET_INDEX,
                per_stage: MAX_STORAGE_BUFFERS_PER_STAGE,
            },
            textures: BindingLimits {
                set: TEXTURE_SET_INDEX,
                per_stage: MAX_TEXTURES_PER_STAGE,
            },
            images: BindingLimits {
                set: IMAGE_SET_INDEX,
                per_stage: MAX_IMAGES_PER_STAGE,
            },
            extra_set_base: DESCRIPTOR_SET_LAYOUTS,
            extra_sets: max_bound_descriptor_sets.saturating_sub(DESCRIPTOR_SET_LAYOUTS),
        }
    }

    /// The uniform binding of root table `table` in `stage`. Each stage has
    /// a range of eight in the constant buffer set, after every stage's
    /// constant buffer range.
    pub fn root_table(
        self,
        reserved: ReservedBindings,
        stage: Stage,
        table: u32,
    ) -> Result<Binding, BindingError> {
        let tables = ROOT_TABLE_BANKS.end - ROOT_TABLE_BANKS.start;
        let first = add(
            reserved.constant_buffers,
            multiply(STAGE_RANGES, self.constant_buffers.per_stage)?,
        )?;
        Ok(Binding {
            set: self.constant_buffers.set,
            binding: add(add(first, multiply(stage_index(stage), tables)?)?, table)?,
        })
    }
}

/// Bindings reserved ahead of the stage ranges of each set: the support buffer, the transform
/// feedback buffers when transform feedback is emulated, and the vertex information, output buffers
/// and vertex buffer textures when vertex shading runs as compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedBindings {
    pub constant_buffers: u32,
    pub storage_buffers: u32,
    pub textures: u32,
    pub images: u32,
}
impl ReservedBindings {
    pub fn new(transform_feedback_emulated: bool, as_compute: bool) -> Self {
        Self {
            constant_buffers: 1 + u32::from(as_compute),
            storage_buffers: TRANSFORM_FEEDBACK_BUFFERS * u32::from(transform_feedback_emulated)
                + 3 * u32::from(as_compute),
            textures: AS_COMPUTE_TEXTURES * u32::from(as_compute),
            images: 0,
        }
    }
}
const TRANSFORM_FEEDBACK_BUFFERS: u32 = 4;
const VERTEX_BUFFER_TEXTURES: u32 = 32;
/// The texture bindings reserved when vertex shading runs as compute: the vertex information,
/// the output buffers and the vertex buffer textures.
const AS_COMPUTE_TEXTURES: u32 = 2 + VERTEX_BUFFER_TEXTURES;

/// The stage's position among the per-stage binding ranges: the most common
/// stages get the lowest bindings.
pub fn stage_index(stage: Stage) -> u32 {
    match stage {
        Stage::Compute | Stage::Vertex | Stage::Task => 0,
        Stage::Fragment => 1,
        Stage::Geometry => 2,
        Stage::TessellationControl => 3,
        Stage::TessellationEvaluation | Stage::Mesh => 4,
    }
}
fn add(a: u32, b: u32) -> Result<u32, BindingError> {
    a.checked_add(b).ok_or(BindingError::Overflow)
}
fn multiply(a: u32, b: u32) -> Result<u32, BindingError> {
    a.checked_mul(b).ok_or(BindingError::Overflow)
}

impl BindingAllocator {
    pub(crate) fn new(policy: BindingPolicy) -> Self {
        Self {
            policy,
            static_textures: [0; 5],
            static_images: [0; 5],
            dynamic_textures: 0,
            dynamic_images: 0,
            extra_sets: 0,
            warnings: Vec::new(),
        }
    }
    pub(crate) fn warnings(&self) -> &[BindingLimitWarning] {
        &self.warnings
    }
    fn fixed(
        &mut self,
        stage: Stage,
        index: u32,
        limits: BindingLimits,
        reserved: u32,
    ) -> Result<Binding, BindingError> {
        if index >= limits.per_stage {
            // A binding past the per-stage limit is recorded as a warning and still
            // assigned, so the shader still translates.
            self.warnings.push(BindingLimitWarning {
                set: limits.set,
                index,
                limit: limits.per_stage,
            });
        }
        let binding = add(
            add(multiply(stage_index(stage), limits.per_stage)?, index)?,
            reserved,
        )?;
        Ok(Binding {
            set: limits.set,
            binding,
        })
    }
    pub(crate) fn constant_buffer(
        &mut self,
        stage: Stage,
        slot: u32,
        as_compute: bool,
    ) -> Result<Binding, BindingError> {
        let reserved = ReservedBindings::new(false, as_compute);
        if ROOT_TABLE_BANKS.contains(&slot) {
            return self
                .policy
                .root_table(reserved, stage, slot - ROOT_TABLE_BANKS.start);
        }
        self.fixed(
            stage,
            slot,
            self.policy.constant_buffers,
            reserved.constant_buffers,
        )
    }
    pub(crate) fn indirect_draw_parameters(
        &self,
        stage: Stage,
        as_compute: bool,
    ) -> Result<Binding, BindingError> {
        let last = self.policy.root_table(
            ReservedBindings::new(false, as_compute),
            Stage::TessellationEvaluation,
            ROOT_TABLE_BANKS.end - ROOT_TABLE_BANKS.start - 1,
        )?;
        Ok(Binding {
            set: last.set,
            binding: add(add(last.binding, 1)?, stage_index(stage))?,
        })
    }
    pub(crate) fn storage_buffer(
        &mut self,
        stage: Stage,
        slot: u32,
        transform_feedback_emulated: bool,
        as_compute: bool,
    ) -> Result<Binding, BindingError> {
        self.fixed(
            stage,
            slot,
            self.policy.storage_buffers,
            ReservedBindings::new(transform_feedback_emulated, as_compute).storage_buffers,
        )
    }
    pub(crate) fn texture(
        &mut self,
        stage: Stage,
        count: u32,
        buffer: bool,
        as_compute: bool,
    ) -> Result<Binding, BindingError> {
        let limits = self.policy.textures;
        let reserved = ReservedBindings::new(false, as_compute).textures;
        if count == 1 {
            let index = self.static_textures[stage_index(stage) as usize];
            self.static_textures[stage_index(stage) as usize] = add(index, 1)?;
            let index = add(index, multiply(u32::from(buffer), limits.per_stage)?)?;
            let limits = BindingLimits {
                per_stage: multiply(limits.per_stage, 2)?,
                ..limits
            };
            self.fixed(stage, index, limits, reserved)
        } else {
            let index = self.dynamic_textures;
            self.dynamic_textures = add(index, 1)?;
            Ok(Binding {
                set: limits.set,
                binding: add(add(multiply(limits.per_stage, 10)?, index)?, reserved)?,
            })
        }
    }
    pub(crate) fn image(
        &mut self,
        stage: Stage,
        count: u32,
        buffer: bool,
    ) -> Result<Binding, BindingError> {
        let limits = self.policy.images;
        if count == 1 {
            let index = self.static_images[stage_index(stage) as usize];
            self.static_images[stage_index(stage) as usize] = add(index, 1)?;
            let index = add(index, multiply(u32::from(buffer), limits.per_stage)?)?;
            let limits = BindingLimits {
                per_stage: multiply(limits.per_stage, 2)?,
                ..limits
            };
            self.fixed(stage, index, limits, 0)
        } else {
            let index = self.dynamic_images;
            self.dynamic_images = add(index, 1)?;
            Ok(Binding {
                set: limits.set,
                binding: add(multiply(limits.per_stage, 10)?, index)?,
            })
        }
    }
    pub(crate) fn extra_set(&mut self) -> Option<u32> {
        if self.extra_sets >= self.policy.extra_sets {
            return None;
        }
        let set = self.policy.extra_set_base.checked_add(self.extra_sets)?;
        self.extra_sets += 1;
        Some(set)
    }
}
