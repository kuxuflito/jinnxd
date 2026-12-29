//! The C7C0 compute class's methods on Switch 2: which ones jinnxd admits,
//! and the action each admitted one takes.
use super::{ComputeError, ComputeMethod};
use crate::{
    compute_qmd::GROUP_COUNT_WORDS, compute_schedule::QmdAction, registers::RegisterState,
    threed_registers::render_enable_override,
};

pub(super) const SEND_SIGNALING_PCAS_B: u32 = 0x2bc;
pub(super) const SEND_SIGNALING_PCAS2_B: u32 = 0x2c0;
pub(super) const LAUNCH_DMA: u32 = 0x1b0;
/// The inline-to-memory data method, at the same offset in the 3D class.
pub(crate) const LOAD_INLINE_DATA: u32 = 0x1b4;
const REPORT_SEMAPHORE_EXECUTE: u32 = 0x168;
const SET_REPORT_SEMAPHORE_D: u32 = 0x1b0c;
const SET_GLOBAL_RENDER_ENABLE_C: u32 = 0x138;
const SET_QMD_VIRTUALIZATION_CONTROL: u32 = 0x29c;
const SET_INLINE_QMD_ADDRESS_A: u32 = 0x318;
const SET_INLINE_QMD_ADDRESS_B: u32 = 0x31c;
pub(crate) const LOAD_INLINE_QMD_DATA: u32 = 0x320;
/// The last `LOAD_INLINE_QMD_DATA` word, whose write completes the QMD.
pub(super) const LOAD_INLINE_QMD_LAST: u32 = LOAD_INLINE_QMD_DATA + 63 * 4;
const SET_RENDER_ENABLE_C: u32 = 0x1558;
const SET_RENDER_ENABLE_OVERRIDE: u32 = 0x1944;
/// LAUNCH_DMA fields of an inline transfer jinnxd does not perform: a
/// reduction, a semaphore release on completion and an interrupt.
const LAUNCH_DMA_UNPERFORMED: u32 = 1 << 1 | 1 << 5 | 3 << 8;
/// The render enable mode that always renders. Compute launches do not
/// evaluate render conditions, so the enables must leave them on.
const RENDER_ENABLE_TRUE: u32 = 1;
/// `SET_QMD_VIRTUALIZATION_CONTROL`'s `SEND_PCAS_ENABLE`: an inline QMD
/// load schedules the QMD. The other fields relocate QMD addresses by
/// `SET_QMD_VIRTUALIZATION_BASE` in a way the header does not describe.
const SEND_PCAS_ENABLE: u32 = 1 << 24;
/// SEND_SIGNALING_PCAS_B's fields: drop a cached QMD copy, then schedule.
const PCAS_INVALIDATE: u32 = 1;
const PCAS_SCHEDULE: u32 = 2;
/// SEND_SIGNALING_PCAS2_B's fields: the action in bits 3:0, a select in
/// 13:8 and an offset minus one in 23:14.
const PCAS2_ACTION: u32 = 0xf;
const PCAS2_SELECT_SHIFT: u32 = 8;
const PCAS2_SELECT: u32 = 0x3f;
const PCAS2_OFFSET_SHIFT: u32 = 14;
const PCAS2_OFFSET: u32 = 0x3ff;
const PCAS2_FIELDS: u32 = (1 << 24) - 1;
const PCAS2_NOP: u32 = 0;
const PCAS2_INVALIDATE: u32 = 1;
const PCAS2_SCHEDULE: u32 = 2;
const PCAS2_INVALIDATE_COPY_SCHEDULE: u32 = 3;
const PCAS2_DECREMENT_DEPENDENCE: u32 = 7;
const PCAS2_PREFETCH: u32 = 8;
const PCAS2_PREFETCH_SCHEDULE: u32 = 9;
const PCAS2_INVALIDATE_PREFETCH_COPY_SCHEDULE: u32 = 10;
const PCAS2_INCREMENT_DEPENDENCE: u32 = 12;
/// C7C0 methods with an action jinnxd does not perform:
/// - NOTIFY, whose notifier structure the class definitions do not describe;
/// - PERFMON_TRANSFER and the shader performance counter actions, which
///   drive performance monitors jinnxd does not have;
/// - SEND_PCAS_B, whose `FROM` and `DELTA` fields add entries to a queue
///   QMD, which jinnxd does not run.
///
/// WAIT_FOR_IDLE goes to the FIFO class, from the decoder and from the
/// front's macro device. SET_MME_SHADOW_RAM_CONTROL selects the class's
/// shadow RAM mode through the register file, as the 3D class's does.
/// PM_TRIGGER, PM_TRIGGER_WFI and the instrumentation methods mark points
/// for performance monitors and profilers and are stored: nothing the guest
/// reads depends on them. Other methods store state, run through the PCAS,
/// inline QMD, inline transfer and report semaphore paths, or only order,
/// tune or invalidate caches jinnxd does not keep.
/// CHECK_COMPUTE_CLASS_VERSION and CHECK_QMD_VERSION assert the encodings
/// the driver uses, as the 3D class's checks do; the QMD decode validates
/// each QMD's version itself. Offsets the class leaves undefined are
/// stored, as on Switch 1. The macro memory methods (0x550 to 0x574 and
/// 0xdec) run in the front's macro engine, which fails the ones it does not
/// perform, before the class stores them. Front-end atomic sequences keep a
/// channel's methods from being interleaved with another channel's; the
/// front processes each channel's methods in order already.
const UNSUPPORTED_ACTIONS: [std::ops::Range<u32>; 5] = [
    0x10c..0x110,
    0x210..0x214,
    0x2b8..0x2bc,
    0x3334..0x333c,
    0x33e0..0x33e8,
];

/// Admits a method write and classifies its action, before the class
/// stores it.
pub(super) fn method(offset: u32, value: u32) -> Result<ComputeMethod, ComputeError> {
    let unsupported = Err(ComputeError::UnsupportedMethod { offset, value });
    Ok(match offset {
        SEND_SIGNALING_PCAS_B if value & !(PCAS_INVALIDATE | PCAS_SCHEDULE) == 0 => {
            if value & PCAS_SCHEDULE == 0 {
                // jinnxd keeps no QMD copy for INVALIDATE to drop.
                ComputeMethod::State
            } else {
                ComputeMethod::Qmd(QmdAction::Schedule)
            }
        }
        SEND_SIGNALING_PCAS2_B => match pcas2(value) {
            Some(Some(action)) => ComputeMethod::Qmd(action),
            Some(None) => ComputeMethod::State,
            None => return unsupported,
        },
        LAUNCH_DMA if value & LAUNCH_DMA_UNPERFORMED == 0 => ComputeMethod::InlineDma(value),
        LOAD_INLINE_DATA => ComputeMethod::InlineData(value),
        REPORT_SEMAPHORE_EXECUTE => ComputeMethod::ReportSemaphoreExecute(value),
        SET_REPORT_SEMAPHORE_D => ComputeMethod::ReportSemaphore(value),
        LOAD_INLINE_QMD_LAST => ComputeMethod::InlineQmd,
        SET_QMD_VIRTUALIZATION_CONTROL if value & !SEND_PCAS_ENABLE == 0 => ComputeMethod::State,
        SET_GLOBAL_RENDER_ENABLE_C | SET_RENDER_ENABLE_C if value == RENDER_ENABLE_TRUE => {
            ComputeMethod::State
        }
        SET_RENDER_ENABLE_OVERRIDE if render_enable_override::renders_unconditioned(value) => {
            ComputeMethod::State
        }
        SEND_SIGNALING_PCAS_B
        | LAUNCH_DMA
        | SET_QMD_VIRTUALIZATION_CONTROL
        | SET_GLOBAL_RENDER_ENABLE_C
        | SET_RENDER_ENABLE_C
        | SET_RENDER_ENABLE_OVERRIDE => return unsupported,
        _ if UNSUPPORTED_ACTIONS
            .iter()
            .any(|range| range.contains(&offset)) =>
        {
            return unsupported;
        }
        _ => ComputeMethod::State,
    })
}

/// The scheduling action of a SEND_SIGNALING_PCAS2_B value: none for an
/// action with no effect on jinnxd, which keeps no QMD copies to drop or
/// prefetch, and `None` outright for a value jinnxd does not perform.
///
/// The dependence actions change the counter by the offset field plus one;
/// the header names the field only. Other actions need zero offsets, and
/// every action a zero select, whose meaning no source gives.
/// `INCREMENT_PUT` feeds queue QMDs, which jinnxd does not run;
/// `INVALIDATE_PREFETCH_COPY_FORCE_REQUIRE_SCHEDULING` sets QMD state the
/// header does not describe; `INCREMENT_CWD_REF_COUNTER` changes the work
/// distributor's counters, which jinnxd does not keep.
fn pcas2(value: u32) -> Option<Option<QmdAction>> {
    let select = (value >> PCAS2_SELECT_SHIFT) & PCAS2_SELECT;
    if value & !PCAS2_FIELDS != 0 || select != 0 {
        return None;
    }
    let offset = (value >> PCAS2_OFFSET_SHIFT) & PCAS2_OFFSET;
    let count = offset + 1;
    match value & PCAS2_ACTION {
        PCAS2_DECREMENT_DEPENDENCE => Some(Some(QmdAction::DecrementDependence(count))),
        PCAS2_INCREMENT_DEPENDENCE => Some(Some(QmdAction::IncrementDependence(count))),
        _ if offset != 0 => None,
        PCAS2_NOP | PCAS2_INVALIDATE | PCAS2_PREFETCH => Some(None),
        PCAS2_SCHEDULE
        | PCAS2_INVALIDATE_COPY_SCHEDULE
        | PCAS2_PREFETCH_SCHEDULE
        | PCAS2_INVALIDATE_PREFETCH_COPY_SCHEDULE => Some(Some(QmdAction::Schedule)),
        _ => None,
    }
}

/// A QMD the class loaded inline: where it goes and whether the load
/// schedules it.
pub(crate) struct InlineQmd {
    pub(crate) address: u64,
    pub(crate) bytes: [u8; 256],
    pub(crate) schedule: bool,
    /// For each group count word, the home in the macro value buffer that
    /// holds its value when it is symbolic; `bytes` hold zero for it.
    pub(crate) homes: [Option<crate::macro_values::Home>; GROUP_COUNT_WORDS],
}

/// The QMD in `registers`' `LOAD_INLINE_QMD_DATA` words, for the address
/// in `SET_INLINE_QMD_ADDRESS_A` and `_B`. The load schedules the QMD when
/// the virtualization control asks for it or the QMD does not wait for a
/// scheduling PCAS.
pub(super) fn inline_qmd(registers: &RegisterState) -> InlineQmd {
    let read = |offset| {
        registers
            .read(offset)
            .expect("the inline QMD methods are inside the class's register file")
    };
    let mut bytes = [0; 256];
    for (index, word) in bytes.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&read(LOAD_INLINE_QMD_DATA + index as u32 * 4).to_le_bytes());
    }
    let address = (u64::from(read(SET_INLINE_QMD_ADDRESS_A)) << 32
        | u64::from(read(SET_INLINE_QMD_ADDRESS_B)))
        << 8;
    let schedule = read(SET_QMD_VIRTUALIZATION_CONTROL) & SEND_PCAS_ENABLE != 0
        || !crate::compute_qmd::requires_scheduling_pcas(&bytes);
    InlineQmd {
        address,
        bytes,
        schedule,
        homes: [None; GROUP_COUNT_WORDS],
    }
}
