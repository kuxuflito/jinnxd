//! The QMD 3.0 layout of the C7C0 compute class. One table names every field
//! of NVIDIA's `clc7c0qmd.h` in header order, with its bits and how the
//! decode treats it; unnamed bits between fields appear as `Gap` entries
//! named after their first bit. A compile-time check proves the table covers
//! all 2048 bits once.
use super::{DependentAction, QmdError};
use crate::{SamplerIndex, shader_buffers::BufferAddress};

/// How the decode treats a field.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Treatment {
    /// Read into the launch, its bounds or its scheduling.
    Decoded,
    /// A performance hint, a field only queue QMDs or enabled counters read,
    /// or state the hardware keeps for itself: accepted with no effect.
    NoEffect,
    /// An effect jinnxd does not perform: the field must be zero.
    Unperformed,
    /// Bits the header reserves or leaves unnamed: they must be zero.
    Reserved,
    /// A release slot's field, which the release decode checks.
    Release,
}

#[derive(Clone, Copy)]
struct Entry {
    field: QmdField,
    lower: usize,
    width: usize,
    /// Copies of the field, `stride` bits apart: one per constant buffer.
    count: usize,
    stride: usize,
    treatment: Treatment,
}

macro_rules! qmd_fields {
    ($($name:ident: $lower:literal ..= $upper:literal $([$count:literal by $stride:literal])?, $treatment:ident;)*) => {
        /// A QMD 3.0 field, named as in the header.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum QmdField {
            $($name,)*
        }
        const FIELDS: &[Entry] = &[$(Entry {
            field: QmdField::$name,
            lower: $lower,
            width: $upper - $lower + 1,
            count: 1 $(* $count)?,
            stride: 0 $(+ $stride)?,
            treatment: Treatment::$treatment,
        },)*];
    };
}

qmd_fields! {
    // Queue state: only queue QMDs read it, and IS_QUEUE fails.
    OuterPut: 0..=30, NoEffect;
    OuterOverflow: 31..=31, NoEffect;
    OuterGet: 32..=62, NoEffect;
    OuterStickyOverflow: 63..=63, NoEffect;
    InnerGet: 64..=94, NoEffect;
    InnerOverflow: 95..=95, NoEffect;
    InnerPut: 96..=126, NoEffect;
    InnerStickyOverflow: 127..=127, NoEffect;
    // The group and its list position order QMDs that are ready together;
    // jinnxd runs a QMD when it becomes ready, one order the hardware allows.
    QmdGroupId: 128..=133, NoEffect;
    SmGlobalCachingEnable: 134..=134, NoEffect;
    RunCtaInOneSmPartition: 135..=135, NoEffect;
    // A queue QMD runs workgroups for entries a put pointer adds; the
    // headers do not describe how a program reads its entry.
    IsQueue: 136..=136, Unperformed;
    AddToHeadOfQmdGroupLinkedList: 137..=137, NoEffect;
    QmdReserved04A: 138..=139, Reserved;
    RequireSchedulingPcas: 140..=140, Decoded;
    QmdReserved04B: 141..=141, Reserved;
    DependenceCounter: 142..=157, Decoded;
    // Copies the hardware's QMD state back to memory, in no documented form.
    SelfCopyOnCompletion: 158..=158, Unperformed;
    QmdReserved04C: 159..=159, Reserved;
    CircularQueueSize: 160..=184, NoEffect;
    DemoteL2EvictLast: 185..=185, NoEffect;
    // jinnxd reads constant buffers, textures, samplers and code from guest
    // memory at each launch, so it keeps none of these caches.
    InvalidateTextureHeaderCache: 186..=186, NoEffect;
    InvalidateTextureSamplerCache: 187..=187, NoEffect;
    InvalidateTextureDataCache: 188..=188, NoEffect;
    InvalidateShaderDataCache: 189..=189, NoEffect;
    InvalidateInstructionCache: 190..=190, NoEffect;
    InvalidateShaderConstantCache: 191..=191, NoEffect;
    // The workgroup a preempted grid resumes from; a launch from the middle
    // of a grid is not performed.
    CtaRasterWidthResume: 192..=223, Unperformed;
    CtaRasterHeightResume: 224..=239, Unperformed;
    CtaRasterDepthResume: 240..=255, Unperformed;
    ProgramPrefetchAddrLowerShifted: 256..=287, NoEffect;
    CircularQueueAddrLower: 288..=319, NoEffect;
    CircularQueueAddrUpper: 320..=327, NoEffect;
    Gap328: 328..=335, Reserved;
    CircularQueueEntrySize: 336..=351, NoEffect;
    // The work distributor's reference counters limit how many QMDs run
    // at once; only the enable bits give the counter and delta an effect.
    CwdReferenceCountId: 352..=357, NoEffect;
    CwdReferenceCountDeltaMinusOne: 358..=365, NoEffect;
    QmdReserved11A: 366..=366, Reserved;
    CwdReferenceCountIncrEnable: 367..=367, Unperformed;
    CwdMembarType: 368..=369, Decoded;
    // Workgroups one at a time in order; host dispatches give no order.
    SequentiallyRunCtas: 370..=370, Unperformed;
    CwdReferenceCountDecrEnable: 371..=371, Unperformed;
    QmdReserved11B: 372..=377, Reserved;
    // The call depth check traps only programs that exceed it.
    ApiVisibleCallLimit: 378..=378, NoEffect;
    QmdReserved11C: 379..=381, Reserved;
    SamplerIndex: 382..=382, Decoded;
    DisableAutoInvalidate: 383..=383, NoEffect;
    CtaRasterWidth: 384..=415, Decoded;
    CtaRasterHeight: 416..=431, Decoded;
    Gap432: 432..=447, Reserved;
    CtaRasterDepth: 448..=463, Decoded;
    Gap464: 464..=479, Reserved;
    DependentQmd0Pointer: 480..=511, Decoded;
    DependentQmd0Enable: 512..=512, Decoded;
    DependentQmd0Action: 513..=515, Decoded;
    DependentQmd0Prefetch: 516..=516, NoEffect;
    // The header gives dependent QMD 1 no address field.
    DependentQmd1Enable: 517..=517, Unperformed;
    DependentQmd1Action: 518..=520, NoEffect;
    DependentQmd1Prefetch: 521..=521, NoEffect;
    CoalesceWaitingPeriod: 522..=529, NoEffect;
    QueueEntriesPerCtaLog2: 530..=534, NoEffect;
    OccupancyThresholdSharedMem: 535..=542, NoEffect;
    // Undescribed, among the scheduling and occupancy hints; Mesa leaves it
    // clear and Mario Kart World sets it on dispatches that run.
    CtaLaunchQueue: 543..=543, NoEffect;
    SharedMemorySize: 544..=561, Decoded;
    // The SM shared memory configurations, in units of 4 KiB plus one:
    // the largest bounds the shared memory, the others tune occupancy.
    MinSmConfigSharedMemSize: 562..=567, NoEffect;
    QmdReserved17A: 568..=568, Reserved;
    MaxSmConfigSharedMemSize: 569..=574, Decoded;
    QmdReserved17B: 575..=575, Reserved;
    QmdVersion: 576..=579, Decoded;
    QmdMajorVersion: 580..=583, Decoded;
    OccupancyMaxSharedMem: 584..=591, NoEffect;
    CtaThreadDimension0: 592..=607, Decoded;
    CtaThreadDimension1: 608..=623, Decoded;
    CtaThreadDimension2: 624..=639, Decoded;
    ConstantBufferValid: 640..=647, Decoded;
    RegisterCountV: 648..=656, Decoded;
    TargetSmConfigSharedMemSize: 657..=662, NoEffect;
    // The header names this bit without describing it.
    SharedAllocationEnable: 663..=663, Unperformed;
    FreeCtaSlotsEmptySm: 664..=671, NoEffect;
    // Which SMs may run the grid's workgroups.
    SmDisableMaskLower: 672..=703, NoEffect;
    SmDisableMaskUpper: 704..=735, NoEffect;
    ShaderLocalMemoryLowSize: 736..=759, Decoded;
    Gap760: 760..=762, Reserved;
    BarrierCount: 763..=767, Decoded;
    Release0AddressLower: 768..=799, Release;
    Release0AddressUpper: 800..=807, Release;
    SemaphoreReserved25A: 808..=818, Reserved;
    // A release's memory barrier type bit makes a plain release keep the
    // larger of the old word and the payload; jinnxd orders every release
    // after all earlier work, so it needs no barrier.
    Release0MembarType: 819..=819, Release;
    Release0ReductionOp: 820..=822, Release;
    Release0Enable: 823..=823, Release;
    Release0ReductionFormat: 824..=825, Release;
    Release0ReductionEnable: 826..=826, Release;
    Release0TrapType: 827..=828, Release;
    Release0Payload64b: 829..=829, Release;
    Release0StructureSize: 830..=831, Release;
    Release0PayloadLower: 832..=863, Release;
    Release0PayloadUpper: 864..=895, Release;
    Release1AddressLower: 896..=927, Release;
    Release1AddressUpper: 928..=935, Release;
    SemaphoreReserved29A: 936..=946, Reserved;
    Release1MembarType: 947..=947, Release;
    Release1ReductionOp: 948..=950, Release;
    Release1Enable: 951..=951, Release;
    Release1ReductionFormat: 952..=953, Release;
    Release1ReductionEnable: 954..=954, Release;
    Release1TrapType: 955..=956, Release;
    Release1Payload64b: 957..=957, Release;
    Release1StructureSize: 958..=959, Release;
    Release1PayloadLower: 960..=991, Release;
    Release1PayloadUpper: 992..=1023, Release;
    ConstantBufferAddrLower: 1024..=1055 [8 by 64], Decoded;
    ConstantBufferAddrUpper: 1056..=1072 [8 by 64], Decoded;
    ConstantBufferPrefetchPost: 1073..=1073 [8 by 64], NoEffect;
    ConstantBufferInvalidate: 1074..=1074 [8 by 64], NoEffect;
    ConstantBufferSizeShifted4: 1075..=1087 [8 by 64], Decoded;
    ProgramAddressLower: 1536..=1567, Decoded;
    ProgramAddressUpper: 1568..=1584, Decoded;
    Gap1585: 1585..=1599, Reserved;
    ShaderLocalMemoryHighSize: 1600..=1623, Decoded;
    Gap1624: 1624..=1631, Reserved;
    ProgramPrefetchAddrUpperShifted: 1632..=1640, NoEffect;
    ProgramPrefetchSize: 1641..=1649, NoEffect;
    ProgramPrefetchType: 1650..=1651, NoEffect;
    Gap1652: 1652..=1655, Reserved;
    SassVersion: 1656..=1663, NoEffect;
    Release2AddressLower: 1664..=1695, Release;
    Release2AddressUpper: 1696..=1703, Release;
    SemaphoreReserved53A: 1704..=1714, Reserved;
    Release2MembarType: 1715..=1715, Release;
    Release2ReductionOp: 1716..=1718, Release;
    Release2Enable: 1719..=1719, Release;
    Release2ReductionFormat: 1720..=1721, Release;
    Release2ReductionEnable: 1722..=1722, Release;
    Release2TrapType: 1723..=1724, Release;
    Release2Payload64b: 1725..=1725, Release;
    Release2StructureSize: 1726..=1727, Release;
    Release2PayloadLower: 1728..=1759, Release;
    Release2PayloadUpper: 1760..=1791, Release;
    OccupancyThresholdWarp: 1792..=1799, NoEffect;
    OccupancyMaxWarp: 1800..=1807, NoEffect;
    OccupancyThresholdRegister: 1808..=1815, NoEffect;
    OccupancyMaxRegister: 1816..=1823, NoEffect;
    // The hardware's own scheduling state, which it sets when it takes the
    // QMD; jinnxd keeps that state in its scheduler.
    HwOnlyInnerGet: 1824..=1854, NoEffect;
    HwOnlyRequireSchedulingPcas: 1855..=1855, NoEffect;
    HwOnlyInnerPut: 1856..=1886, NoEffect;
    Gap1887: 1887..=1887, Reserved;
    HwOnlySpanListHeadIndex: 1888..=1917, NoEffect;
    Gap1918: 1918..=1918, Reserved;
    HwOnlySpanListHeadIndexValid: 1919..=1919, NoEffect;
    HwOnlySkedNextQmdPointer: 1920..=1951, NoEffect;
    HwOnlyDependenceCounter: 1952..=1967, NoEffect;
    Gap1968: 1968..=1983, Reserved;
    DebugIdUpper: 1984..=2015, NoEffect;
    DebugIdLower: 2016..=2047, NoEffect;
}

/// The table covers every bit once, lists the fields in `QmdField` order,
/// and every field fits in one word.
const _: () = {
    let mut covered = [0u32; 64];
    let mut index = 0;
    while index < FIELDS.len() {
        let entry = FIELDS[index];
        assert!(entry.field as usize == index, "QMD fields out of order");
        assert!(
            entry.lower / 32 == (entry.lower + entry.width - 1) / 32,
            "a QMD field spans two words"
        );
        let mut copy = 0;
        while copy < entry.count {
            let mut bit = entry.lower + copy * entry.stride;
            while bit < entry.lower + copy * entry.stride + entry.width {
                assert!(
                    covered[bit / 32] & 1 << (bit % 32) == 0,
                    "QMD fields overlap"
                );
                covered[bit / 32] |= 1 << (bit % 32);
                bit += 1;
            }
            copy += 1;
        }
        index += 1;
    }
    let mut word = 0;
    while word < covered.len() {
        assert!(covered[word] == u32::MAX, "QMD bits without a field");
        word += 1;
    }
};

const VERSION_MAJOR: u32 = 3;
const VERSION_MINOR: u32 = 0;
const CONSTANT_BUFFER_COUNT: usize = 8;
/// Constant buffer sizes are in units of 16 bytes.
const CONSTANT_BUFFER_SIZE_SHIFT: u32 = 4;
/// The SM shared memory configurations encode their size over 4 KiB, plus
/// one; zero leaves the configuration unset.
const SM_CONFIG_UNIT: u32 = 4096;
/// `CWD_MEMBAR_TYPE` values the header defines: none, a system barrier
/// and a memory barrier. jinnxd orders a QMD's completion after all its
/// work, so each needs no action.
const CWD_MEMBAR_TYPES: [u32; 3] = [0, 1, 3];
const DEPENDENT_SCHEDULE: u32 = 1;
const DEPENDENT_INVALIDATE_COPY_SCHEDULE: u32 = 3;
const DEPENDENT_DECREMENT: u32 = 4;
/// Most registers an Ampere thread can address, R0 to R254.
const MAXIMUM_REGISTERS: u32 = 255;
/// Named barriers per workgroup on Ampere.
const MAXIMUM_BARRIERS: u32 = 16;

/// A QMD 3.0 normalized into what a launch and its scheduling use.
pub(super) struct Qmd3 {
    pub(super) program_address: u64,
    pub(super) groups: [u32; 3],
    pub(super) local_size: [u32; 3],
    pub(super) shared_memory_bytes: u32,
    /// The low and high local memory sizes together, in bytes per thread.
    pub(super) local_memory_bytes: u32,
    pub(super) sampler_index: SamplerIndex,
    pub(super) constant_buffers: [Option<BufferAddress>; CONSTANT_BUFFER_COUNT],
    pub(super) dependence_counter: u32,
    pub(super) dependent: Option<(u64, DependentAction)>,
    /// Whether only a scheduling PCAS may schedule the QMD.
    pub(super) requires_scheduling_pcas: bool,
}

fn read(words: &[u32; 64], field: QmdField) -> u32 {
    read_copy(words, field, 0)
}
fn read_copy(words: &[u32; 64], field: QmdField, copy: usize) -> u32 {
    let entry = FIELDS[field as usize];
    let lower = entry.lower + copy * entry.stride;
    (words[lower / 32] >> (lower % 32)) & (u32::MAX >> (32 - entry.width))
}

/// Whether the QMD in `words` waits for a scheduling PCAS, which an
/// inline load does not send unless the class asks for it.
pub(super) fn requires_scheduling_pcas(words: &[u32; 64]) -> bool {
    read(words, QmdField::RequireSchedulingPcas) != 0
}

/// Decodes and admits a QMD 3.0. Releases are checked by the release
/// decode.
pub(super) fn decode(words: &[u32; 64]) -> Result<Qmd3, QmdError> {
    let major = read(words, QmdField::QmdMajorVersion);
    let minor = read(words, QmdField::QmdVersion);
    if (major, minor) != (VERSION_MAJOR, VERSION_MINOR) {
        return Err(QmdError::Version(major << 4 | minor));
    }
    for entry in FIELDS {
        if matches!(
            entry.treatment,
            Treatment::Unperformed | Treatment::Reserved
        ) {
            let value = read(words, entry.field);
            if value != 0 {
                return Err(QmdError::Unsupported {
                    field: entry.field,
                    value,
                });
            }
        }
    }
    let membar = read(words, QmdField::CwdMembarType);
    if !CWD_MEMBAR_TYPES.contains(&membar) {
        return Err(QmdError::Unsupported {
            field: QmdField::CwdMembarType,
            value: membar,
        });
    }
    limit(words, QmdField::RegisterCountV, MAXIMUM_REGISTERS)?;
    limit(words, QmdField::BarrierCount, MAXIMUM_BARRIERS)?;
    let shared_memory_bytes = read(words, QmdField::SharedMemorySize);
    let configuration = read(words, QmdField::MaxSmConfigSharedMemSize);
    if configuration != 0 && shared_memory_bytes > (configuration - 1) * SM_CONFIG_UNIT {
        return Err(QmdError::SharedMemoryConfiguration {
            requested: shared_memory_bytes,
            configured: (configuration - 1) * SM_CONFIG_UNIT,
        });
    }
    Ok(Qmd3 {
        program_address: u64::from(read(words, QmdField::ProgramAddressLower))
            | u64::from(read(words, QmdField::ProgramAddressUpper)) << 32,
        groups: [
            read(words, QmdField::CtaRasterWidth),
            read(words, QmdField::CtaRasterHeight),
            read(words, QmdField::CtaRasterDepth),
        ],
        local_size: [
            read(words, QmdField::CtaThreadDimension0),
            read(words, QmdField::CtaThreadDimension1),
            read(words, QmdField::CtaThreadDimension2),
        ],
        shared_memory_bytes,
        local_memory_bytes: read(words, QmdField::ShaderLocalMemoryLowSize)
            + read(words, QmdField::ShaderLocalMemoryHighSize),
        sampler_index: if read(words, QmdField::SamplerIndex) == 0 {
            SamplerIndex::Independent
        } else {
            SamplerIndex::ViaHeaderIndex
        },
        constant_buffers: constant_buffers(words),
        dependence_counter: read(words, QmdField::DependenceCounter),
        dependent: dependent(words)?,
        requires_scheduling_pcas: requires_scheduling_pcas(words),
    })
}

fn limit(words: &[u32; 64], field: QmdField, maximum: u32) -> Result<(), QmdError> {
    let value = read(words, field);
    if value > maximum {
        return Err(QmdError::Limit {
            field,
            value,
            maximum,
        });
    }
    Ok(())
}

/// The valid constant buffers. Each launch reads them anew, so their
/// invalidate bits need no action.
fn constant_buffers(words: &[u32; 64]) -> [Option<BufferAddress>; CONSTANT_BUFFER_COUNT] {
    let valid = read(words, QmdField::ConstantBufferValid);
    std::array::from_fn(|index| {
        (valid & 1 << index != 0).then(|| BufferAddress {
            address: u64::from(read_copy(words, QmdField::ConstantBufferAddrLower, index))
                | u64::from(read_copy(words, QmdField::ConstantBufferAddrUpper, index)) << 32,
            size: u64::from(read_copy(
                words,
                QmdField::ConstantBufferSizeShifted4,
                index,
            )) << CONSTANT_BUFFER_SIZE_SHIFT,
        })
    })
}

/// Dependent QMD 0 and its action, when enabled. `INCREMENT_PUT` feeds a
/// queue QMD, which jinnxd does not run.
fn dependent(words: &[u32; 64]) -> Result<Option<(u64, DependentAction)>, QmdError> {
    if read(words, QmdField::DependentQmd0Enable) == 0 {
        return Ok(None);
    }
    let action = match read(words, QmdField::DependentQmd0Action) {
        DEPENDENT_SCHEDULE | DEPENDENT_INVALIDATE_COPY_SCHEDULE => DependentAction::Schedule,
        DEPENDENT_DECREMENT => DependentAction::DecrementDependence,
        value => {
            return Err(QmdError::Unsupported {
                field: QmdField::DependentQmd0Action,
                value,
            });
        }
    };
    let pointer = read(words, QmdField::DependentQmd0Pointer);
    Ok(Some((u64::from(pointer) << 8, action)))
}
