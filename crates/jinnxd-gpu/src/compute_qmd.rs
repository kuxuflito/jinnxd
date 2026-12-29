use crate::{GpuArchitecture, shader_buffers::BufferAddress};
mod v3;
pub(crate) use v3::QmdField;

const CONSTANT_BUFFER_COUNT: usize = 8;
/// The first of the QMD words that hold the group counts: the CTA raster
/// width (word 12), height (the low half of word 13) and depth (the low
/// half of word 14).
pub(crate) const FIRST_GROUP_COUNT_WORD: usize = 12;
/// The QMD words from `FIRST_GROUP_COUNT_WORD` that hold the group counts.
pub(crate) const GROUP_COUNT_WORDS: usize = 3;
const CONSTANT_BUFFER_VALID: usize = 640;
const CONSTANT_BUFFER_ADDRESS_LOW: usize = 928;
const CONSTANT_BUFFER_ADDRESS_HIGH: usize = 960;
const CONSTANT_BUFFER_SIZE: usize = 975;
const CONSTANT_BUFFER_STRIDE: usize = 64;

/// QMD words with the fields compute dispatch and scheduling use. Maxwell
/// reads its fields from the words and retains unused scheduling fields;
/// Ampere decodes the whole QMD 3.0 once and rejects what it does not
/// perform.
pub(super) struct ComputeQmd {
    words: [u32; 64],
    layout: Layout,
}
#[expect(
    clippy::large_enum_variant,
    reason = "a QMD lives on the stack for one launch; boxing it would allocate per launch"
)]
enum Layout {
    Maxwell,
    V3(v3::Qmd3),
}
impl ComputeQmd {
    /// Reads a QMD in the layout of `architecture`'s compute class.
    pub(super) fn from_bytes(
        bytes: &[u8; 256],
        architecture: GpuArchitecture,
    ) -> Result<Self, QmdError> {
        let words = words(bytes);
        let layout = match architecture {
            GpuArchitecture::Maxwell => Layout::Maxwell,
            GpuArchitecture::Ampere => Layout::V3(v3::decode(&words)?),
        };
        let qmd = Self { words, layout };
        if architecture == GpuArchitecture::Ampere {
            qmd.validate_releases()?;
        }
        Ok(qmd)
    }
    fn field(&self, lower: usize, width: usize) -> u32 {
        // Each field read by these accessors fits within one word.
        (self.words[lower / 32] >> (lower % 32)) & (u32::MAX >> (32 - width))
    }
    pub(super) fn program_address(&self, base: u64) -> u64 {
        match &self.layout {
            Layout::Maxwell => base.wrapping_add(u64::from(self.words[8])),
            Layout::V3(qmd) => qmd.program_address,
        }
    }
    pub(super) fn groups(&self) -> [u32; 3] {
        match &self.layout {
            Layout::Maxwell => [GROUP_X.read(self), GROUP_Y.read(self), self.field(432, 16)],
            Layout::V3(qmd) => qmd.groups,
        }
    }
    pub(super) fn local_size(&self) -> [u32; 3] {
        match &self.layout {
            Layout::Maxwell => [
                THREAD_X.read(self),
                THREAD_Y.read(self),
                THREAD_Z.read(self),
            ],
            Layout::V3(qmd) => qmd.local_size,
        }
    }
    pub(super) fn local_memory_bytes(&self) -> u32 {
        match &self.layout {
            Layout::Maxwell => self.field(1440, 24) + self.field(1472, 24),
            Layout::V3(qmd) => qmd.local_memory_bytes,
        }
    }
    pub(super) fn shared_memory_bytes(&self) -> u32 {
        match &self.layout {
            Layout::Maxwell => SHARED_MEMORY.read(self),
            Layout::V3(qmd) => qmd.shared_memory_bytes,
        }
    }
    pub(super) fn sampler_index(&self) -> crate::SamplerIndex {
        match &self.layout {
            Layout::Maxwell if self.field(382, 1) == 0 => crate::SamplerIndex::Independent,
            Layout::Maxwell => crate::SamplerIndex::ViaHeaderIndex,
            Layout::V3(qmd) => qmd.sampler_index,
        }
    }
    pub(super) fn constant_buffers(&self) -> impl Iterator<Item = (usize, BufferAddress)> + '_ {
        (0..CONSTANT_BUFFER_COUNT).filter_map(|index| match &self.layout {
            Layout::Maxwell => {
                let offset = index * CONSTANT_BUFFER_STRIDE;
                (self.field(CONSTANT_BUFFER_VALID + index, 1) != 0).then(|| {
                    (
                        index,
                        BufferAddress {
                            address: u64::from(
                                self.field(CONSTANT_BUFFER_ADDRESS_LOW + offset, 32),
                            ) | (u64::from(
                                self.field(CONSTANT_BUFFER_ADDRESS_HIGH + offset, 8),
                            ) << 32),
                            size: u64::from(self.field(CONSTANT_BUFFER_SIZE + offset, 17)),
                        },
                    )
                })
            }
            Layout::V3(qmd) => qmd.constant_buffers[index].map(|binding| (index, binding)),
        })
    }
}

/// Whether the QMD 3.0 in `bytes` waits for a scheduling PCAS.
pub(crate) fn requires_scheduling_pcas(bytes: &[u8; 256]) -> bool {
    v3::requires_scheduling_pcas(&words(bytes))
}
fn words(bytes: &[u8; 256]) -> [u32; 64] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

/// What a completed QMD does to a dependent QMD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DependentAction {
    Schedule,
    DecrementDependence,
}

/// The three release slots: address low word, then a word with the address
/// high byte and the release's fields, then the payload's low and high
/// words.
const RELEASE_SLOTS: [usize; 3] = [24, 28, 52];
const RELEASE_ADDRESS_HIGH: u32 = 0xff;
const RELEASE_REDUCTION_SHIFT: u32 = 20;
/// `MEMBAR_TYPE` in NVIDIA's header; NVN2 sets it on maximum releases.
const RELEASE_MAXIMUM: u32 = 1 << 19;
const RELEASE_ENABLE: u32 = 1 << 23;
const RELEASE_FORMAT_SHIFT: u32 = 24;
const RELEASE_REDUCTION_ENABLE: u32 = 1 << 26;
const RELEASE_TRAP: u32 = 3 << 27;
const RELEASE_PAYLOAD64: u32 = 1 << 29;
const RELEASE_STRUCTURE_SHIFT: u32 = 30;
/// The structure size field: four, one or two words; 3 is undefined.
const STRUCTURE_FOUR_WORDS: u32 = 0;
const STRUCTURE_ONE_WORD: u32 = 1;
const STRUCTURE_TWO_WORDS: u32 = 2;
impl ComputeQmd {
    /// Dependences the QMD waits for once scheduled.
    pub(crate) fn dependence_counter(&self) -> u32 {
        self.v3().dependence_counter
    }
    /// Whether `bytes` hold no QMD: the version byte is zero.
    pub(crate) fn is_unwritten(bytes: &[u8; 256]) -> bool {
        bytes[VERSION_BYTE] == 0
    }
    /// Whether the grid has no workgroups, so that the QMD only completes.
    pub(crate) fn is_empty_grid(&self) -> bool {
        self.groups().contains(&0)
    }
    /// The enabled releases, in slot order. Admission checked them.
    pub(crate) fn releases(&self) -> impl Iterator<Item = crate::semaphore::SemaphoreRelease> + '_ {
        RELEASE_SLOTS.into_iter().filter_map(|word| {
            self.release(word)
                .expect("an admitted QMD has supported releases")
        })
    }
    /// The release at slot `word` when it is enabled, with the class
    /// reduction enumeration and formats.
    fn release(
        &self,
        word: usize,
    ) -> Result<Option<crate::semaphore::SemaphoreRelease>, crate::semaphore::Unsupported> {
        use crate::report_semaphore::Structure;
        use crate::semaphore::{ReleaseOperation, Unsupported, Width};
        let fields = self.words[word + 1];
        if fields & RELEASE_ENABLE == 0 {
            return Ok(None);
        }
        if fields & RELEASE_TRAP != 0 {
            return Err(Unsupported::Trap);
        }
        let operation = if fields & RELEASE_REDUCTION_ENABLE == 0 {
            // With bit 19 the release keeps the larger of the old word and
            // the payload. The guest's completion words only grow, so a
            // smaller payload written over a larger one would hold back a
            // `GEQ` acquire of that word.
            if fields & RELEASE_MAXIMUM != 0 {
                ReleaseOperation::Reduce(
                    crate::semaphore::Reduction::Maximum,
                    crate::semaphore::Signedness::Unsigned,
                )
            } else {
                ReleaseOperation::Write
            }
        } else {
            crate::report_semaphore::class_reduction(
                (fields >> RELEASE_REDUCTION_SHIFT) & 7,
                (fields >> RELEASE_FORMAT_SHIFT) & 3,
            )?
        };
        let structure = match fields >> RELEASE_STRUCTURE_SHIFT {
            STRUCTURE_ONE_WORD => Structure::OneWord,
            STRUCTURE_TWO_WORDS => Structure::TwoWords,
            STRUCTURE_FOUR_WORDS => Structure::FourWords,
            _ => return Err(Unsupported::Structure),
        };
        let width = if fields & RELEASE_PAYLOAD64 == 0 {
            Width::Four
        } else {
            Width::Eight
        };
        structure
            .release(
                u64::from(fields & RELEASE_ADDRESS_HIGH) << 32 | u64::from(self.words[word]),
                u64::from(self.words[word + 3]) << 32 | u64::from(self.words[word + 2]),
                width,
                operation,
            )
            .map(Some)
    }
    /// Dependent QMD 0 and its action, when enabled.
    pub(crate) fn dependent(&self) -> Option<(u64, DependentAction)> {
        self.v3().dependent
    }
    /// Whether only a scheduling PCAS may schedule the QMD.
    pub(crate) fn requires_scheduling_pcas(&self) -> bool {
        self.v3().requires_scheduling_pcas
    }
    /// The QMD 3.0 decode; scheduling runs only on Ampere.
    fn v3(&self) -> &v3::Qmd3 {
        match &self.layout {
            Layout::V3(qmd) => qmd,
            Layout::Maxwell => unreachable!("only Ampere QMDs are scheduled"),
        }
    }
}
impl ComputeQmd {
    /// Rejects the releases jinnxd does not perform.
    fn validate_releases(&self) -> Result<(), QmdError> {
        for word in RELEASE_SLOTS {
            let fields = self.words[word + 1];
            if let Err(reason) = self.release(word) {
                return Err(QmdError::UnsupportedRelease {
                    word,
                    fields,
                    reason,
                });
            }
        }
        Ok(())
    }
}
/// The byte that holds the QMD 3.0 version, zero in an unwritten slot.
const VERSION_BYTE: usize = 72;

/// A single-word field of the Maxwell layout.
#[derive(Clone, Copy)]
struct Field {
    lower: usize,
    width: usize,
}
impl Field {
    fn read(self, qmd: &ComputeQmd) -> u32 {
        qmd.field(self.lower, self.width)
    }
}
const GROUP_X: Field = Field {
    lower: 384,
    width: 32,
};
const GROUP_Y: Field = Field {
    lower: 416,
    width: 16,
};
const SHARED_MEMORY: Field = Field {
    lower: 544,
    width: 18,
};
const THREAD_X: Field = Field {
    lower: 592,
    width: 16,
};
const THREAD_Y: Field = Field {
    lower: 608,
    width: 16,
};
const THREAD_Z: Field = Field {
    lower: 624,
    width: 16,
};

#[derive(Debug)]
pub(crate) enum QmdError {
    /// A version other than 3.0, as major and minor nibbles.
    Version(u32),
    /// A field whose effect jinnxd does not perform, or reserved bits, set
    /// to `value`.
    Unsupported { field: QmdField, value: u32 },
    /// A field above the hardware's limit.
    Limit {
        field: QmdField,
        value: u32,
        maximum: u32,
    },
    /// Shared memory beyond the largest SM configuration the QMD allows.
    SharedMemoryConfiguration { requested: u32, configured: u32 },
    /// An enabled release jinnxd does not perform, at its first word, with
    /// its fields word and the reason.
    UnsupportedRelease {
        word: usize,
        fields: u32,
        reason: crate::semaphore::Unsupported,
    },
}
impl std::fmt::Display for QmdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Version(version) => write!(f, "unsupported Ampere QMD version {version:#x}"),
            Self::Unsupported { field, value } => {
                write!(f, "unsupported Ampere QMD field {field:?} value {value:#x}")
            }
            Self::Limit {
                field,
                value,
                maximum,
            } => write!(
                f,
                "Ampere QMD field {field:?} value {value} exceeds {maximum}"
            ),
            Self::SharedMemoryConfiguration {
                requested,
                configured,
            } => write!(
                f,
                "Ampere QMD shared memory {requested} exceeds its configuration {configured}"
            ),
            Self::UnsupportedRelease {
                word,
                fields,
                reason,
            } => {
                write!(
                    f,
                    "unsupported Ampere QMD release {fields:#x} at word {word}: {reason:?}"
                )
            }
        }
    }
}
impl std::error::Error for QmdError {}
