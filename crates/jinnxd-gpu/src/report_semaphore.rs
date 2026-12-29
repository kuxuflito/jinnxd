//! The class report semaphores and the 3D report reset
//! (`CLEAR_REPORT_VALUE`, 0x1530), decoded with the field layouts and report
//! numbering of NVIDIA's published classes: `SET_REPORT_SEMAPHORE_D`
//! (0x1b0c) of the Maxwell B and Ampere B 3D classes (`clb197.h`,
//! `clc797.h`) and the Ampere compute class (`clc7c0.h`), and the Ampere
//! classes' `REPORT_SEMAPHORE_EXECUTE` (0x168).
use crate::semaphore::{
    Reduction, ReleaseOperation, SemaphoreRelease, Signedness, Unsupported, Width,
};
use jinnxd_vulkan::graphics::CounterKind;

/// Value written for a report no host counter measures. The value is chosen,
/// not measured from the console; it is nonzero.
pub(crate) const UNCOUNTED_VALUE: u64 = 1;

/// Report numbers (bits 27:23) whose value has a host source.
const PAYLOAD: u32 = 0x00;
const ZPASS_PIXEL_CNT: u32 = 0x02;
const STREAMING_PRIMITIVES_SUCCEEDED: u32 = 0x0b;
const VTG_PRIMITIVES_OUT: u32 = 0x12;
const ZPASS_PIXEL_CNT64: u32 = 0x15;
const STREAMING_BYTE_COUNT: u32 = 0x1a;

/// `CLEAR_REPORT_VALUE` types that reset a host counter.
const CLEAR_ZPASS_PIXEL_CNT: u32 = 0x01;
const CLEAR_STREAMING_PRIMITIVES_SUCCEEDED: u32 = 0x10;
const CLEAR_VTG_PRIMITIVES_OUT: u32 = 0x1f;

/// The host counter that a `CLEAR_REPORT_VALUE` write resets.
pub(crate) fn reset_counter(value: u32) -> Option<CounterKind> {
    match value {
        CLEAR_ZPASS_PIXEL_CNT => Some(CounterKind::SamplesPassed),
        CLEAR_STREAMING_PRIMITIVES_SUCCEEDED => {
            Some(CounterKind::TransformFeedbackPrimitivesWritten)
        }
        CLEAR_VTG_PRIMITIVES_OUT => Some(CounterKind::PrimitivesGenerated),
        _ => None,
    }
}

/// A report's 64-bit value followed by its 64-bit timestamp, as a four-word
/// structure stores them; a one-word structure keeps the first four bytes.
pub(crate) fn report_bytes(value: u64, timestamp: u64) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&value.to_le_bytes());
    bytes[8..].copy_from_slice(&timestamp.to_le_bytes());
    bytes
}

/// The method's operation field (bits 1:0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    /// Writes or reduces the payload, ordered after preceding work.
    Release,
    /// Waits until memory matches the payload.
    Acquire,
    /// Writes the selected report's value.
    ReportOnly,
    Trap,
}

/// How much a release or report writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Structure {
    /// The 64-bit value followed by the 64-bit timestamp.
    FourWords,
    /// The 64-bit value.
    TwoWords,
    /// The low 32 bits of the value only.
    OneWord,
}
impl Structure {
    /// Leading bytes of [`report_bytes`] that this structure writes.
    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::FourWords => 16,
            Self::TwoWords => 8,
            Self::OneWord => 4,
        }
    }
    /// The release of `payload` at `address` in this structure, with a
    /// payload of `width`. A four-word structure holds the value and the
    /// timestamp; a two-word structure holds a 64-bit value, and a written
    /// 32-bit payload is zero-extended to it; a one-word structure holds a
    /// 32-bit value.
    pub(crate) fn release(
        self,
        address: u64,
        payload: u64,
        width: Width,
        operation: ReleaseOperation,
    ) -> Result<SemaphoreRelease, Unsupported> {
        let (width, timestamp) = match (self, width) {
            (Self::FourWords, width) => (width, true),
            (Self::TwoWords, Width::Eight) => (Width::Eight, false),
            (Self::TwoWords, Width::Four) if operation == ReleaseOperation::Write => {
                (Width::Eight, false)
            }
            (Self::OneWord, Width::Four) => (Width::Four, false),
            _ => return Err(Unsupported::Structure),
        };
        SemaphoreRelease {
            address,
            payload: payload & width.mask(),
            width,
            operation,
            timestamp,
        }
        .validated()
    }
}

/// The source of a report's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The method's payload register.
    Payload,
    /// A host counter, written when its result arrives.
    Counter(CounterKind),
    /// A value no host counter measures, written in order: [`UNCOUNTED_VALUE`],
    /// or zero for a count that stays zero.
    Constant(u64),
}

/// The class that receives a report semaphore method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SemaphoreClass {
    Threed,
    Compute,
}

/// A field of a report semaphore method: its lowest bit and width.
#[derive(Clone, Copy)]
struct Field(u32, u32);
impl Field {
    fn read(self, value: u32) -> u32 {
        (value >> self.0) & self.width_mask()
    }
    fn mask(self) -> u32 {
        self.width_mask() << self.0
    }
    /// The field's bits at bit 0; none for an empty field.
    fn width_mask(self) -> u32 {
        u32::MAX.checked_shr(32 - self.1).unwrap_or(0)
    }
}

/// The fields of one method layout. Fields a layout lacks are empty.
struct Layout {
    operation: Field,
    structure: Field,
    report: Field,
    sub_report: Field,
    reduction_enable: Field,
    reduction: Field,
    format: Field,
    payload_size64: Field,
    trap: Field,
    /// Fields with no effect on jinnxd: pipeline location, flush controls,
    /// wake-ups and the legacy release and acquire orderings. jinnxd orders
    /// every release after all earlier work, and nothing consumes the
    /// interrupt a wake-up raises.
    ordering: u32,
}
const EMPTY: Field = Field(0, 0);
/// `SET_REPORT_SEMAPHORE_D` of the 3D classes. Its four-word structure is
/// bit 28 clear, its one-word structure bit 28 set.
const LEGACY_THREED: Layout = Layout {
    operation: Field(0, 2),
    structure: Field(28, 1),
    report: Field(23, 5),
    sub_report: Field(5, 3),
    reduction_enable: Field(3, 1),
    reduction: Field(9, 3),
    format: Field(17, 2),
    payload_size64: EMPTY,
    trap: Field(19, 1),
    // Flush disable, release and acquire orderings, pipeline location,
    // the acquire comparison and wake-up. jinnxd does not select the
    // report's word number (bit 21).
    ordering: 1 << 2 | 1 << 4 | 1 << 8 | 0xf << 12 | 1 << 16 | 1 << 20,
};
/// `SET_REPORT_SEMAPHORE_D` of the compute class, which has no report.
const LEGACY_COMPUTE: Layout = Layout {
    report: EMPTY,
    sub_report: EMPTY,
    // Flush disable and wake-up.
    ordering: 1 << 2 | 1 << 20,
    ..LEGACY_THREED
};
/// `REPORT_SEMAPHORE_EXECUTE` of the Ampere B 3D class.
const EXECUTE_THREED: Layout = Layout {
    operation: Field(0, 2),
    structure: Field(13, 2),
    report: Field(7, 5),
    sub_report: Field(15, 3),
    reduction_enable: Field(20, 1),
    reduction: Field(21, 3),
    format: Field(24, 2),
    payload_size64: Field(27, 1),
    trap: Field(28, 2),
    // Pipeline location, wake-up, ROP flush disable and flush disable.
    ordering: 0xf << 2 | 1 << 6 | 1 << 18 | 1 << 19,
};
/// `REPORT_SEMAPHORE_EXECUTE` of the Ampere compute class.
const EXECUTE_COMPUTE: Layout = Layout {
    operation: Field(0, 2),
    structure: Field(3, 2),
    report: EMPTY,
    sub_report: EMPTY,
    reduction_enable: Field(6, 1),
    reduction: Field(7, 3),
    format: Field(10, 2),
    payload_size64: Field(12, 1),
    trap: Field(13, 2),
    // Wake-up and flush disable.
    ordering: 1 << 2 | 1 << 5,
};

/// One decoded write to a report semaphore method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReportSemaphore {
    pub(crate) operation: Operation,
    pub(crate) structure: Structure,
    /// The report number.
    report: u32,
    /// Selects the stream or buffer of streaming reports.
    sub_report: u8,
    /// The payload's size: 64 bits only through `REPORT_SEMAPHORE_EXECUTE`.
    width: Width,
    /// The reduction field and its format, when the reduction is enabled.
    reduction: Option<(u32, u32)>,
    /// A trap is requested.
    trap: bool,
    /// Bits the layout does not define are set.
    undefined: bool,
}
impl ReportSemaphore {
    /// Decodes the 3D classes' `SET_REPORT_SEMAPHORE_D`.
    pub(crate) fn decode(value: u32) -> Self {
        Self::with_layout(value, &LEGACY_THREED, true)
    }
    /// Decodes the compute class's `SET_REPORT_SEMAPHORE_D`, which only
    /// releases and traps.
    pub(crate) fn decode_compute(value: u32) -> Self {
        let mut semaphore = Self::with_layout(value, &LEGACY_COMPUTE, true);
        semaphore.undefined |= matches!(
            semaphore.operation,
            Operation::Acquire | Operation::ReportOnly
        );
        semaphore
    }
    /// Decodes `REPORT_SEMAPHORE_EXECUTE` of the Ampere `class`. Its
    /// structure field also encodes the two-word structure.
    pub(crate) fn decode_execute(value: u32, class: SemaphoreClass) -> Self {
        let layout = match class {
            SemaphoreClass::Threed => &EXECUTE_THREED,
            SemaphoreClass::Compute => &EXECUTE_COMPUTE,
        };
        Self::with_layout(value, layout, false)
    }
    fn with_layout(value: u32, layout: &Layout, legacy: bool) -> Self {
        let defined = [
            layout.operation,
            layout.structure,
            layout.report,
            layout.sub_report,
            layout.reduction_enable,
            layout.reduction,
            layout.format,
            layout.payload_size64,
            layout.trap,
        ]
        .iter()
        .fold(layout.ordering, |mask, field| mask | field.mask());
        let structure = match (legacy, layout.structure.read(value)) {
            (true, 0) | (false, 0) => Some(Structure::FourWords),
            (true, _) | (false, 1) => Some(Structure::OneWord),
            (false, 2) => Some(Structure::TwoWords),
            _ => None,
        };
        Self {
            operation: match layout.operation.read(value) {
                0 => Operation::Release,
                1 => Operation::Acquire,
                2 => Operation::ReportOnly,
                _ => Operation::Trap,
            },
            structure: structure.unwrap_or(Structure::FourWords),
            report: layout.report.read(value),
            sub_report: layout.sub_report.read(value) as u8,
            width: if layout.payload_size64.read(value) == 0 {
                Width::Four
            } else {
                Width::Eight
            },
            reduction: (layout.reduction_enable.read(value) != 0)
                .then(|| (layout.reduction.read(value), layout.format.read(value))),
            trap: layout.trap.read(value) != 0,
            undefined: value & !defined != 0 || structure.is_none(),
        }
    }
    /// Where the value of the report comes from.
    pub(crate) fn source(self) -> Source {
        match self.report {
            PAYLOAD => Source::Payload,
            ZPASS_PIXEL_CNT | ZPASS_PIXEL_CNT64 => Source::Counter(CounterKind::SamplesPassed),
            VTG_PRIMITIVES_OUT => Source::Counter(CounterKind::PrimitivesGenerated),
            // Captures write stream 0 only, so the other streams count
            // nothing. Switch 2 programs output to stream 0 alone (the shader
            // translator refuses `OUT` to another stream). Switch 1 programs
            // merge their streams into stream 0 (the translator ignores
            // `OUT`'s stream operand): primitives the console counts under
            // streams 1 to 3 count under stream 0.
            STREAMING_PRIMITIVES_SUCCEEDED if self.sub_report == 0 => {
                Source::Counter(CounterKind::TransformFeedbackPrimitivesWritten)
            }
            STREAMING_PRIMITIVES_SUCCEEDED => Source::Constant(0),
            STREAMING_BYTE_COUNT => Source::Counter(CounterKind::StreamingByteCount {
                buffer: self.sub_report,
            }),
            _ => Source::Constant(UNCOUNTED_VALUE),
        }
    }
    /// Why a Switch 2 GPU does not perform the method, when it does not: a
    /// trap, an acquire, fields the layout leaves undefined, or a report
    /// with a reduction or a 64-bit payload.
    pub(crate) fn unsupported(self) -> Option<Unsupported> {
        if self.undefined {
            return Some(Unsupported::UndefinedFields);
        }
        match self.operation {
            Operation::Trap => Some(Unsupported::Trap),
            _ if self.trap => Some(Unsupported::Trap),
            Operation::Acquire => Some(Unsupported::ClassAcquire),
            Operation::ReportOnly if self.reduction.is_some() || self.width == Width::Eight => {
                Some(Unsupported::Structure)
            }
            _ => None,
        }
    }
    /// The release of `payload` at `address`, written or reduced.
    pub(crate) fn release(
        self,
        address: u64,
        payload: u64,
    ) -> Result<SemaphoreRelease, Unsupported> {
        let operation = match self.reduction {
            None => ReleaseOperation::Write,
            Some((reduction, format)) => class_reduction(reduction, format)?,
        };
        self.structure
            .release(address, payload, self.width, operation)
    }
    /// The Switch 1 release of `payload` at `address`, which never fails, as
    /// the Switch 1 Host's: a four-byte value, with the timestamp in the
    /// four-word structure, and every reduction the method encodes performed
    /// at 32 bits, signed or unsigned. A format the class leaves undefined,
    /// or a reduction at an address the value is not aligned to, writes the
    /// payload.
    pub(crate) fn maxwell_release(self, address: u64, payload: u64) -> SemaphoreRelease {
        let operation = match self.reduction {
            Some((reduction, format)) if address.is_multiple_of(4) => {
                class_reduction(reduction, format).unwrap_or(ReleaseOperation::Write)
            }
            _ => ReleaseOperation::Write,
        };
        SemaphoreRelease {
            address,
            payload: payload & Width::Four.mask(),
            width: Width::Four,
            operation,
            timestamp: self.structure == Structure::FourWords,
        }
    }
}

/// The reduction of the class enumeration, which QMD releases share, with
/// its format: 0 for unsigned and 1 for signed values.
pub(crate) fn class_reduction(
    reduction: u32,
    format: u32,
) -> Result<ReleaseOperation, Unsupported> {
    let reduction = match reduction {
        0 => Reduction::Add,
        1 => Reduction::Minimum,
        2 => Reduction::Maximum,
        3 => Reduction::Increment,
        4 => Reduction::Decrement,
        5 => Reduction::And,
        6 => Reduction::Or,
        7 => Reduction::Xor,
        _ => return Err(Unsupported::Reduction),
    };
    let signedness = match format {
        0 => Signedness::Unsigned,
        1 => Signedness::Signed,
        _ => return Err(Unsupported::Reduction),
    };
    Ok(ReleaseOperation::Reduce(reduction, signedness))
}
