use super::{AccessKind, AttributeAccess};
use crate::{ShaderIsa, Stage};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub(crate) input_attributes: u32,
    pub(crate) static_input_attributes: u32,
    pub(crate) input_components: u128,
    pub(crate) output_attributes: u32,
    pub(crate) input_per_patch: BTreeSet<u8>,
    pub(crate) output_per_patch: BTreeSet<u8>,
    /// First discovery order determines the mapped subset on exhaustion.
    pub(crate) input_per_patch_order: Vec<u8>,
    pub(crate) output_per_patch_order: Vec<u8>,
    pub(crate) input_indexed: bool,
    pub(crate) output_indexed: bool,
    /// The user input locations an `IPA` reads at the centroid.
    pub(crate) centroid_inputs: u32,
    pub(crate) clip_distances_written: u8,
    pub(crate) uses_primitive_id: bool,
    pub(crate) features: u32,
}

/// What a stage's instruction set fixes about float arithmetic where SPIR-V leaves the host a
/// choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FloatModel {
    /// A Maxwell program: the host's defaults.
    #[default]
    Host,
    /// An Ampere program. Minimum, maximum and clamp return the number when another operand is
    /// a NaN, signed zeros, infinities and NaNs are kept, a fused multiply-add is exact like
    /// the other arithmetic, and denormals follow the mode the program's instructions agree
    /// on.
    Ampere(Float32Denorm),
}

/// Single-precision denormal mode a stage's instructions agree on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Float32Denorm {
    /// Instructions mix modes or declare none; leave the host's default.
    #[default]
    Default,
    /// Every single-precision instruction sets `.FTZ`.
    FlushToZero,
    /// Every single-precision instruction leaves `.FTZ` clear.
    Preserve,
}

/// Whether another invocation of the same draw or dispatch may write memory
/// while a program runs, which decides whether a strong global load is a
/// volatile load. Writes by other draws and dispatches are not counted: the
/// host orders them only where the guest places a barrier, and an unordered
/// strong load may read each word before or after such a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConcurrentWrites {
    /// No program of the draw or dispatch writes memory, so strong loads are
    /// plain loads.
    Absent,
    /// A program writes memory, so strong loads are volatile loads.
    Possible,
}

impl ConcurrentWrites {
    /// `Possible` when a program of the draw or dispatch writes memory.
    pub(crate) fn of(writes: bool) -> Self {
        if writes { Self::Possible } else { Self::Absent }
    }
}

impl Usage {
    pub(crate) const FRAG_COORD_XY: u32 = 1 << 1;
    pub(crate) const BINDLESS: u32 = 1 << 2;
    pub(crate) const INSTANCE_ID: u32 = 1 << 3;
    pub(crate) const RT_LAYER: u32 = 1 << 5;
    pub(crate) const SHUFFLE: u32 = 1 << 6;
    pub(crate) const VIEWPORT_INDEX: u32 = 1 << 7;
    pub(crate) const VIEWPORT_MASK: u32 = 1 << 8;
    pub(crate) const FIXED_FUNC_ATTR: u32 = 1 << 9;
    pub(crate) const LOCAL_MEMORY: u32 = 1 << 10;
    pub(crate) const SHARED_MEMORY: u32 = 1 << 11;
    /// Global, surface or atomic writes to memory.
    pub(crate) const STORE: u32 = 1 << 12;
    pub(crate) const SUBGROUP: u32 = 1 << 14;
    pub(crate) const TOPOLOGY_CONSTANT: u32 = 1 << 15;
    /// Warp matrix multiply-adds, which a compute stage runs with subgroups
    /// of the warp's width where the host can require them.
    pub(crate) const MATRIX_MULTIPLY_ADD: u32 = 1 << 16;
    pub(crate) const SHADING_RATE_INDEX: u32 = 1 << 17;
    /// Single-precision instructions that set `.FTZ`.
    pub(crate) const FLOAT32_FTZ: u32 = 1 << 18;
    /// Single-precision instructions that leave `.FTZ` clear.
    pub(crate) const FLOAT32_NO_FTZ: u32 = 1 << 19;

    /// The feature of a single-precision instruction whose `.FTZ` bit is `ftz`; none for an
    /// instruction without the bit.
    pub(crate) fn float32_ftz(ftz: Option<bool>) -> u32 {
        match ftz {
            Some(true) => Self::FLOAT32_FTZ,
            Some(false) => Self::FLOAT32_NO_FTZ,
            None => 0,
        }
    }

    /// The float model of a program of `isa` with this usage.
    pub(crate) fn float_model(&self, isa: ShaderIsa) -> FloatModel {
        match isa {
            ShaderIsa::Maxwell => FloatModel::Host,
            ShaderIsa::Ampere => FloatModel::Ampere(self.float32_denorm()),
        }
    }

    /// The single-precision denormal mode when every recorded instruction
    /// agrees on one; [`Float32Denorm::Default`] otherwise.
    fn float32_denorm(&self) -> Float32Denorm {
        let flush = self.features & Self::FLOAT32_FTZ != 0;
        let preserve = self.features & Self::FLOAT32_NO_FTZ != 0;
        match (flush, preserve) {
            (true, false) => Float32Denorm::FlushToZero,
            (false, true) => Float32Denorm::Preserve,
            _ => Float32Denorm::Default,
        }
    }

    /// Records the attributes and built-ins an access reads or writes.
    pub(crate) fn attribute(&mut self, access: AttributeAccess, stage: Stage) {
        let offset = u32::from(access.offset);
        let count = u32::from(access.count);
        let per_patch = access.patch;
        let centroid = matches!(
            access.kind,
            AccessKind::Interpolate(interpolation) if interpolation.centroid
        );
        let store = matches!(
            access.kind,
            AccessKind::Store | AccessKind::Load { output: true }
        );
        if access.index.is_some() {
            if store {
                self.output_attributes |= 0xffff;
                self.output_indexed = true;
            } else {
                if centroid {
                    self.centroid_inputs |= 0xffff;
                }
                self.input_attributes |= 0xffff;
                self.input_components |= u128::from(u64::MAX);
                self.input_indexed = true;
            }
            return;
        }
        for component in 0..count {
            let attr = offset + component * 4;
            if per_patch {
                if (0x18..0x200).contains(&attr) {
                    let location = ((attr - 0x18) / 16) as u8;
                    if store {
                        if self.output_per_patch.insert(location) {
                            self.output_per_patch_order.push(location);
                        }
                    } else if self.input_per_patch.insert(location) {
                        self.input_per_patch_order.push(location);
                    }
                }
            } else if (0x80..0x280).contains(&attr) {
                let location = (attr - 0x80) / 16;
                if store {
                    self.output_attributes |= 1 << location;
                } else {
                    self.input_attributes |= 1 << location;
                    self.static_input_attributes |= 1 << location;
                    if centroid {
                        self.centroid_inputs |= 1 << location;
                    }
                    self.input_components |= 1 << ((attr - 0x80) / 4);
                }
            }
            if !store
                && (attr == 0x2e8
                    || (0x280..0x2c0).contains(&attr)
                    || (0x300..0x3a0).contains(&attr))
            {
                self.features |= Self::FIXED_FUNC_ATTR;
            } else if store {
                self.features |= match attr {
                    0x5c if !per_patch && matches!(access.kind, AccessKind::Store) => {
                        Self::SHADING_RATE_INDEX
                    }
                    0x64 if !matches!(stage, Stage::Compute | Stage::Fragment) => Self::RT_LAYER,
                    0x68 if stage != Stage::Fragment => Self::VIEWPORT_INDEX,
                    0x3a0 if stage != Stage::Fragment => Self::VIEWPORT_MASK,
                    _ => 0,
                };
                if (0x2c0..0x2e0).contains(&attr)
                    && attr.is_multiple_of(4)
                    && !matches!(stage, Stage::Compute | Stage::Fragment)
                {
                    self.clip_distances_written |= 1 << ((attr - 0x2c0) / 4);
                }
            } else {
                if attr == 0x60 && !matches!(stage, Stage::Compute | Stage::Vertex) {
                    self.uses_primitive_id = true;
                }
                self.features |= match attr {
                    0x70 | 0x74 if stage == Stage::Fragment => Self::FRAG_COORD_XY,
                    0x2f8 if stage == Stage::Vertex => Self::INSTANCE_ID,
                    _ => 0,
                };
            }
        }
    }

    /// Records the inputs `access`, an `IPA` indexed by a uniform register,
    /// can read: the components `declared` names, those the fragment
    /// header's input map declares. Its lowering selects among those inputs
    /// only.
    pub(crate) fn uniform_indexed_input(&mut self, access: AttributeAccess, declared: u128) {
        let locations = component_locations(declared);
        self.input_components |= declared;
        self.input_attributes |= locations;
        if matches!(access.kind, AccessKind::Interpolate(interpolation) if interpolation.centroid) {
            self.centroid_inputs |= locations;
        }
    }
}

/// The locations holding a component of `components`, which has bit
/// `4 * location + component` for each.
pub(crate) fn component_locations(components: u128) -> u32 {
    (0..32)
        .filter(|location| (components >> (4 * location)) & 15 != 0)
        .fold(0, |mask, location| mask | 1 << location)
}
