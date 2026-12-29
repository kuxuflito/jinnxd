//! What a stage's SPIR-V module declares to its pipeline and writes (`reader`), and the checks
//! that a mod's module declares and writes nothing its stage's translation and the device do not
//! provide.
//!
//! The checks compare a module with the translated module of the same stage and its metadata:
//! its version and entry point; its capabilities, extensions and instruction sets, which may also
//! be ones the device enables (`device_support`), and its cooperative matrices against the
//! device's configurations (`cooperative_matrix`); its descriptors and push constants against the
//! translation's, which the pipeline layout was built from; the memory it writes against what the
//! translation's metadata says the stage writes, which places the program's barriers; its inputs
//! against the translation's inputs, which match the previous stage's outputs; its outputs and
//! built-in outputs against the translation's; and the execution modes that shape the stage's
//! work, including the local size. The checks catch a module that does not fit its stage; they do
//! not make a module safe to run.
use super::{
    cooperative_matrix::MatrixUses,
    device_support,
    reader::{AddressRoot, Input, Reader, Resource, Shape, Slot, Writes},
};
use crate::Device;
use jinnxd_shader::{blocks::BlockWord, device_address::GlobalAddressUse, spirv::ShaderMetadata};
use rspirv::spirv::{BuiltIn, Capability, ExecutionMode, ExecutionModel};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Range,
};

/// The newest SPIR-V version a Vulkan 1.3 device accepts, as (major, minor).
const NEWEST_VERSION: (u8, u8) = (1, 6);
/// The entry point name every pipeline stage is created with.
const ENTRY_POINT: &str = "main";
/// Capabilities a module may declare without its translation: Vulkan 1.3 requires them of every
/// device, with no feature to enable.
const CORE_CAPABILITIES: [Capability; 9] = [
    Capability::Shader,
    Capability::Matrix,
    Capability::Sampled1D,
    Capability::Image1D,
    Capability::SampledBuffer,
    Capability::ImageBuffer,
    Capability::ImageQuery,
    Capability::DerivativeControl,
    Capability::StorageImageExtendedFormats,
];
/// The extension a module may declare without its translation: non-semantic instructions,
/// which a driver ignores.
const NON_SEMANTIC_EXTENSION: &str = "SPV_KHR_non_semantic_info";
/// Instruction sets a module may import without its translation.
const CORE_INSTRUCTION_SET: &str = "GLSL.std.450";
const NON_SEMANTIC_SETS: &str = "NonSemantic.";
/// Built-in inputs a module may read without its translation: they need no feature, change no
/// fixed-function behaviour and are defined in every stage that has them.
const FREE_BUILT_IN_INPUTS: [BuiltIn; 15] = [
    BuiltIn::FragCoord,
    BuiltIn::FrontFacing,
    BuiltIn::HelperInvocation,
    BuiltIn::PointCoord,
    BuiltIn::VertexIndex,
    BuiltIn::InstanceIndex,
    BuiltIn::LocalInvocationId,
    BuiltIn::LocalInvocationIndex,
    BuiltIn::GlobalInvocationId,
    BuiltIn::WorkgroupId,
    BuiltIn::NumWorkgroups,
    BuiltIn::SubgroupLocalInvocationId,
    BuiltIn::SubgroupSize,
    BuiltIn::InvocationId,
    BuiltIn::TessCoord,
];
/// Execution modes that shape a stage's work or its fixed-function behaviour: the module must
/// declare the same set as its translation. The local size is compared on its own, since it
/// has several forms.
pub(super) const SHAPE_MODES: [ExecutionMode; 30] = [
    ExecutionMode::Invocations,
    ExecutionMode::SpacingEqual,
    ExecutionMode::SpacingFractionalEven,
    ExecutionMode::SpacingFractionalOdd,
    ExecutionMode::VertexOrderCw,
    ExecutionMode::VertexOrderCcw,
    ExecutionMode::PointMode,
    ExecutionMode::Triangles,
    ExecutionMode::Quads,
    ExecutionMode::Isolines,
    ExecutionMode::InputPoints,
    ExecutionMode::InputLines,
    ExecutionMode::InputLinesAdjacency,
    ExecutionMode::InputTrianglesAdjacency,
    ExecutionMode::OutputVertices,
    ExecutionMode::OutputPoints,
    ExecutionMode::OutputLineStrip,
    ExecutionMode::OutputTriangleStrip,
    ExecutionMode::OutputPrimitivesEXT,
    ExecutionMode::OutputLinesEXT,
    ExecutionMode::OutputTrianglesEXT,
    ExecutionMode::OriginUpperLeft,
    ExecutionMode::OriginLowerLeft,
    ExecutionMode::EarlyFragmentTests,
    ExecutionMode::DepthReplacing,
    ExecutionMode::PixelInterlockOrderedEXT,
    ExecutionMode::PixelInterlockUnorderedEXT,
    ExecutionMode::SampleInterlockOrderedEXT,
    ExecutionMode::SampleInterlockUnorderedEXT,
    ExecutionMode::StencilRefReplacingEXT,
];

/// The float-control execution modes: a module may declare those of its translation or fewer,
/// since they set how its own arithmetic rounds and treats denormals, but no other, which the
/// device may not support for the width.
pub(super) const FLOAT_CONTROL_MODES: [ExecutionMode; 5] = [
    ExecutionMode::DenormPreserve,
    ExecutionMode::DenormFlushToZero,
    ExecutionMode::SignedZeroInfNanPreserve,
    ExecutionMode::RoundingModeRTE,
    ExecutionMode::RoundingModeRTZ,
];

/// Why a module cannot run in place of its stage's translation: the failed check.
#[derive(Debug)]
pub(super) enum Mismatch {
    /// rspirv could not load the module.
    Unreadable(rspirv::binary::ParseState),
    /// The reader cannot classify a global variable of the module.
    Variable {
        id: u32,
        problem: &'static str,
    },
    /// The module writes through a buffer or image pointer the reader cannot trace to its
    /// variable.
    UntracedWrite,
    Version(u8, u8),
    EntryPoints(usize),
    ExecutionModel {
        module: ExecutionModel,
        translation: ExecutionModel,
    },
    EntryPointName(String),
    Capability(Capability),
    Extension(String),
    CooperativeMatrix(&'static str),
    InstructionSet(String),
    Resource {
        set: u32,
        binding: u32,
        problem: &'static str,
    },
    /// The module's workgroup variables, alone or with its task payload, take more bytes than
    /// the device allows the stage.
    WorkgroupMemory {
        bytes: u32,
        limit: u32,
    },
    /// The module uses device addresses, and the translation does not.
    Addresses,
    /// The module stores through a device address of a root the translation's stage does not
    /// write.
    AddressWrite(AddressRoot),
    /// The module writes the buffer or image at a set and binding the translation's stage only
    /// reads.
    DescriptorWrite {
        set: u32,
        binding: u32,
    },
    PushConstants {
        module: Range<u32>,
        translation: Option<Range<u32>>,
    },
    Interface(InterfaceMismatch),
    Modes {
        module: Vec<ExecutionMode>,
        translation: Vec<ExecutionMode>,
    },
    /// A float-control mode, with its width, that the translation does not declare.
    FloatControl(ExecutionMode, Vec<u32>),
    LocalSize {
        module: Option<[u32; 3]>,
        translation: Option<[u32; 3]>,
    },
}
/// How a module's inputs, outputs or task payload differ from its translation's.
#[derive(Debug)]
pub(super) enum InterfaceMismatch {
    Input(Slot),
    BuiltInInput(BuiltIn),
    MissingOutput(Slot),
    DifferentOutput(Slot),
    ExtraOutput(Slot),
    MissingBuiltInOutput(BuiltIn),
    DifferentBuiltInOutput(BuiltIn),
    ExtraBuiltInOutput(BuiltIn),
    Payload,
}
impl fmt::Display for InterfaceMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(slot) => write!(
                formatter,
                "its input {slot} is not an input of the translation with the same type and interpolation"
            ),
            Self::BuiltInInput(built_in) => write!(
                formatter,
                "it reads built-in {built_in:?}, which the translation does not"
            ),
            Self::MissingOutput(slot) => write!(
                formatter,
                "it does not write output {slot}, which the translation writes"
            ),
            Self::DifferentOutput(slot) => write!(
                formatter,
                "its output {slot} has another type or signedness than the translation's"
            ),
            Self::ExtraOutput(slot) => write!(
                formatter,
                "it writes output {slot}, which the translation does not"
            ),
            Self::MissingBuiltInOutput(built_in) => write!(
                formatter,
                "it does not write built-in {built_in:?}, which the translation writes"
            ),
            Self::DifferentBuiltInOutput(built_in) => write!(
                formatter,
                "its built-in output {built_in:?} has another type or array length than the translation's"
            ),
            Self::ExtraBuiltInOutput(built_in) => write!(
                formatter,
                "it writes built-in {built_in:?}, which the translation does not"
            ),
            Self::Payload => write!(formatter, "its task payload differs from the translation's"),
        }
    }
}

impl fmt::Display for Mismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(error) => write!(formatter, "it is not valid SPIR-V: {error}"),
            Self::Variable { id, problem } => write!(formatter, "its variable %{id} {problem}"),
            Self::UntracedWrite => formatter
                .write_str("it writes through a pointer the checks cannot trace to its variable"),
            Self::Version(major, minor) => write!(
                formatter,
                "its SPIR-V version {major}.{minor} is newer than {}.{}",
                NEWEST_VERSION.0, NEWEST_VERSION.1
            ),
            Self::EntryPoints(count) => write!(formatter, "it has {count} entry points, not one"),
            Self::ExecutionModel {
                module,
                translation,
            } => write!(
                formatter,
                "its entry point is a {module:?} stage, the translation's a {translation:?} stage"
            ),
            Self::EntryPointName(name) => {
                write!(
                    formatter,
                    "its entry point is '{name}', not '{ENTRY_POINT}'"
                )
            }
            Self::Capability(capability) => write!(
                formatter,
                "it declares capability {capability:?}, which neither the translation declares nor the device enables for the stage"
            ),
            Self::Extension(extension) => write!(
                formatter,
                "it declares extension {extension}, which neither the translation declares nor the device enables"
            ),
            Self::CooperativeMatrix(problem) => write!(formatter, "it uses {problem}"),
            Self::InstructionSet(set) => write!(
                formatter,
                "it imports instruction set {set}, which the translation does not"
            ),
            Self::Resource {
                set,
                binding,
                problem,
            } => write!(
                formatter,
                "its descriptor set {set} binding {binding} {problem}"
            ),
            Self::WorkgroupMemory { bytes, limit } => write!(
                formatter,
                "its workgroup memory takes {bytes} bytes, more than the {limit} the device allows the stage"
            ),
            Self::Addresses => {
                formatter.write_str("it uses device addresses, which the translation does not")
            }
            Self::AddressWrite(root) => write!(
                formatter,
                "it stores through {root}, which the translation's stage does not write"
            ),
            Self::DescriptorWrite { set, binding } => write!(
                formatter,
                "it writes descriptor set {set} binding {binding}, which the translation does not write"
            ),
            Self::PushConstants {
                module,
                translation,
            } => match translation {
                Some(translation) => write!(
                    formatter,
                    "its push constants span bytes {module:?}, outside the translation's {translation:?}"
                ),
                None => write!(
                    formatter,
                    "its push constants span bytes {module:?}, and the translation has none"
                ),
            },
            Self::Interface(mismatch) => write!(formatter, "{mismatch}"),
            Self::Modes {
                module,
                translation,
            } => write!(
                formatter,
                "its execution modes {module:?} differ from the translation's {translation:?}"
            ),
            Self::FloatControl(mode, width) => write!(
                formatter,
                "it declares float control {mode:?} {width:?}, which the translation does not"
            ),
            Self::LocalSize {
                module,
                translation,
            } => write!(
                formatter,
                "its local size {module:?} differs from the translation's {translation:?}"
            ),
        }
    }
}

/// The opcodes of `OpExecutionMode` and `OpExecutionModeId`.
const EXECUTION_MODE: u32 = 16;
const EXECUTION_MODE_ID: u32 = 331;
/// The words of a module's header.
const HEADER_WORDS: usize = 5;

/// `words` with each `OpExecutionModeId` as an `OpExecutionMode` of the same operands. rspirv's
/// loader places no `OpExecutionModeId`, which compilers emit for a local size given by
/// constants (`LocalSizeId`); its grammar reads the id operands of such a mode either way.
fn execution_mode_ids_as_modes(words: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    let mut words = std::borrow::Cow::Borrowed(words);
    let mut at = HEADER_WORDS;
    while let Some(&first) = words.get(at) {
        if first & 0xffff == EXECUTION_MODE_ID {
            words.to_mut()[at] = first & !0xffff | EXECUTION_MODE;
        }
        at += (first >> 16).max(1) as usize;
    }
    words
}

/// What a module declares to its pipeline, and the memory its code writes.
pub(super) struct Declarations {
    pub(super) version: (u8, u8),
    /// The execution model and name of each entry point.
    pub(super) entry_points: Vec<(ExecutionModel, String)>,
    pub(super) capabilities: BTreeSet<Capability>,
    pub(super) extensions: BTreeSet<String>,
    pub(super) instruction_sets: BTreeSet<String>,
    /// Whether the module addresses `PhysicalStorageBuffer` memory, by its addressing model.
    pub(super) physical_addresses: bool,
    pub(super) resources: BTreeMap<(u32, u32), Resource>,
    /// The bytes the push constant blocks span.
    pub(super) push_constants: Option<Range<u32>>,
    pub(super) inputs: BTreeMap<Slot, Input>,
    /// The user outputs, with integer signedness, which a render target's format fixes.
    pub(super) outputs: BTreeMap<Slot, Shape>,
    pub(super) built_in_inputs: BTreeSet<BuiltIn>,
    /// The built-in outputs with their types and array lengths, which fixed-function stages
    /// read.
    pub(super) built_in_outputs: BTreeMap<BuiltIn, Shape>,
    pub(super) payload: Option<Shape>,
    /// The bytes of its task payload, at least.
    pub(super) payload_bytes: u32,
    /// The bytes of its workgroup variables, at least.
    pub(super) workgroup_bytes: u32,
    pub(super) modes: BTreeSet<(ExecutionMode, Vec<u32>)>,
    /// The float-control modes, each with its width.
    pub(super) float_controls: BTreeSet<(ExecutionMode, Vec<u32>)>,
    pub(super) local_size: Option<[u32; 3]>,
    pub(super) matrices: MatrixUses,
    pub(super) writes: Writes,
    /// The stage indices whose block words the code loads: for a translation, its stage's.
    pub(super) block_stages: BTreeSet<u32>,
}

impl Declarations {
    /// Reads what `words` declares and writes.
    pub(super) fn read(words: &[u32]) -> Result<Self, Mismatch> {
        let words = execution_mode_ids_as_modes(words);
        let module = rspirv::dr::load_words(&*words).map_err(Mismatch::Unreadable)?;
        Reader::new(&module).declarations()
    }

    /// Checks that a module that declares `self` can run in place of the translation that
    /// declares `translation` and has the stage metadata `metadata`, on `device`.
    pub(super) fn check(
        &self,
        translation: &Self,
        metadata: &ShaderMetadata,
        device: &Device,
    ) -> Result<(), Mismatch> {
        if self.version > NEWEST_VERSION {
            return Err(Mismatch::Version(self.version.0, self.version.1));
        }
        let [(model, name)] = self.entry_points.as_slice() else {
            return Err(Mismatch::EntryPoints(self.entry_points.len()));
        };
        let Some((translated_model, _)) = translation.entry_points.first() else {
            return Err(Mismatch::EntryPoints(0));
        };
        if model != translated_model {
            return Err(Mismatch::ExecutionModel {
                module: *model,
                translation: *translated_model,
            });
        }
        if name != ENTRY_POINT {
            return Err(Mismatch::EntryPointName(name.clone()));
        }
        self.check_features(translation, device, device_support::stage(*model))?;
        let limits = device_support::workgroup_limits(device, *model);
        let with_payload = self.workgroup_bytes.saturating_add(self.payload_bytes);
        for (bytes, limit) in [
            (self.workgroup_bytes, limits.shared),
            (with_payload, limits.shared_and_payload),
        ] {
            if bytes > limit {
                return Err(Mismatch::WorkgroupMemory { bytes, limit });
            }
        }
        self.matrices.check(device.cooperative_matrices())?;
        self.check_resources(translation)?;
        self.check_writes(translation, metadata)?;
        self.check_interface(translation)
            .map_err(Mismatch::Interface)?;
        if self.modes != translation.modes {
            let names = |modes: &BTreeSet<(ExecutionMode, Vec<u32>)>| {
                modes.iter().map(|(mode, _)| *mode).collect()
            };
            return Err(Mismatch::Modes {
                module: names(&self.modes),
                translation: names(&translation.modes),
            });
        }
        if let Some((mode, width)) = self
            .float_controls
            .difference(&translation.float_controls)
            .next()
        {
            return Err(Mismatch::FloatControl(*mode, width.clone()));
        }
        if self.local_size != translation.local_size {
            return Err(Mismatch::LocalSize {
                module: self.local_size,
                translation: translation.local_size,
            });
        }
        Ok(())
    }

    /// Checks the capabilities, extensions and instruction sets of a module of `stage`.
    fn check_features(
        &self,
        translation: &Self,
        device: &Device,
        stage: ash::vk::ShaderStageFlags,
    ) -> Result<(), Mismatch> {
        if let Some(&capability) = self.capabilities.iter().find(|&&capability| {
            !translation.capabilities.contains(&capability)
                && !CORE_CAPABILITIES.contains(&capability)
                && !device_support::enables_capability(device, capability, stage)
        }) {
            return Err(Mismatch::Capability(capability));
        }
        if let Some(extension) = self.extensions.iter().find(|extension| {
            !translation.extensions.contains(*extension)
                && *extension != NON_SEMANTIC_EXTENSION
                && !device_support::enables_extension(device, extension)
        }) {
            return Err(Mismatch::Extension(extension.clone()));
        }
        if let Some(set) = self.instruction_sets.iter().find(|set| {
            !translation.instruction_sets.contains(*set)
                && *set != CORE_INSTRUCTION_SET
                && !set.starts_with(NON_SEMANTIC_SETS)
        }) {
            return Err(Mismatch::InstructionSet(set.clone()));
        }
        Ok(())
    }

    fn check_resources(&self, translation: &Self) -> Result<(), Mismatch> {
        for (&(set, binding), resource) in &self.resources {
            let problem = match translation.resources.get(&(set, binding)) {
                None => "is not declared by the translation",
                Some(translated) if translated.kind != resource.kind => {
                    "has another descriptor type than the translation's"
                }
                Some(translated) if translated.count != resource.count => {
                    "has another array length than the translation's"
                }
                Some(translated) if translated.image != resource.image => {
                    "has another image type than the translation's"
                }
                Some(_) => continue,
            };
            return Err(Mismatch::Resource {
                set,
                binding,
                problem,
            });
        }
        if let Some(module) = &self.push_constants {
            let inside = translation
                .push_constants
                .as_ref()
                .is_some_and(|translated| {
                    translated.start <= module.start && module.end <= translated.end
                });
            if !inside {
                return Err(Mismatch::PushConstants {
                    module: module.clone(),
                    translation: translation.push_constants.clone(),
                });
            }
        }
        Ok(())
    }

    /// Checks that the module writes only what the translation's stage writes, by `metadata`,
    /// from which the program's barriers and the host driver's write tracking follow: through
    /// device addresses, a storage buffer the metadata marks written, guest memory where the
    /// stage writes it, or memory the translation itself stores to by the same root; through
    /// descriptors, a buffer or image the metadata marks written.
    fn check_writes(&self, translation: &Self, metadata: &ShaderMetadata) -> Result<(), Mismatch> {
        if self.physical_addresses && !translation.physical_addresses {
            return Err(Mismatch::Addresses);
        }
        let written_storage = |index: u32| match metadata.block.get(index as usize) {
            Some(BlockWord::Storage(buffer)) => metadata
                .storage_buffers
                .get(usize::from(*buffer))
                .is_some_and(|buffer| buffer.write),
            _ => false,
        };
        let writes_root = |root: &AddressRoot| match *root {
            _ if translation.writes.addresses.contains(root) => true,
            AddressRoot::Support => metadata.global_addresses == GlobalAddressUse::Write,
            AddressRoot::BlockWord { stage, index } => {
                translation.block_stages.contains(&stage) && written_storage(index)
            }
            AddressRoot::Pushed(_) | AddressRoot::TaskPayloads => false,
        };
        if let Some(root) = self.writes.addresses.iter().find(|root| !writes_root(root)) {
            return Err(Mismatch::AddressWrite(*root));
        }
        let writes = |set: u32, binding: u32| {
            let at = |at: &jinnxd_shader::Binding| at.set == set && at.binding == binding;
            metadata
                .storage_buffers
                .iter()
                .any(|buffer| at(&buffer.binding) && buffer.write)
                || metadata
                    .generated_resources
                    .iter()
                    .any(|resource| at(&resource.binding) && resource.write)
                || metadata.images.iter().any(|image| {
                    at(&image.binding) && (image.usage.image_store || image.usage.image_atomic)
                })
        };
        match self
            .writes
            .descriptors
            .iter()
            .find(|&&(set, binding)| !writes(set, binding))
        {
            Some(&(set, binding)) => Err(Mismatch::DescriptorWrite { set, binding }),
            None => Ok(()),
        }
    }

    fn check_interface(&self, translation: &Self) -> Result<(), InterfaceMismatch> {
        for (slot, input) in &self.inputs {
            if translation.inputs.get(slot) != Some(input) {
                return Err(InterfaceMismatch::Input(*slot));
            }
        }
        if let Some(&built_in) = self.built_in_inputs.iter().find(|built_in| {
            !translation.built_in_inputs.contains(built_in)
                && !FREE_BUILT_IN_INPUTS.contains(built_in)
        }) {
            return Err(InterfaceMismatch::BuiltInInput(built_in));
        }
        for (slot, shape) in &translation.outputs {
            match self.outputs.get(slot) {
                None => return Err(InterfaceMismatch::MissingOutput(*slot)),
                Some(module) if module != shape => {
                    return Err(InterfaceMismatch::DifferentOutput(*slot));
                }
                Some(_) => {}
            }
        }
        if let Some(slot) = self
            .outputs
            .keys()
            .find(|slot| !translation.outputs.contains_key(slot))
        {
            return Err(InterfaceMismatch::ExtraOutput(*slot));
        }
        for (&built_in, shape) in &translation.built_in_outputs {
            match self.built_in_outputs.get(&built_in) {
                None => return Err(InterfaceMismatch::MissingBuiltInOutput(built_in)),
                Some(module) if module != shape => {
                    return Err(InterfaceMismatch::DifferentBuiltInOutput(built_in));
                }
                Some(_) => {}
            }
        }
        if let Some(&built_in) = self
            .built_in_outputs
            .keys()
            .find(|built_in| !translation.built_in_outputs.contains_key(built_in))
        {
            return Err(InterfaceMismatch::ExtraBuiltInOutput(built_in));
        }
        match (&self.payload, &translation.payload) {
            (Some(module), Some(translated)) if module != translated => {
                Err(InterfaceMismatch::Payload)
            }
            (Some(_), None) => Err(InterfaceMismatch::Payload),
            (None, Some(_))
                if self.entry_points.first().map(|(model, _)| *model)
                    == Some(ExecutionModel::TaskEXT) =>
            {
                Err(InterfaceMismatch::Payload)
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
