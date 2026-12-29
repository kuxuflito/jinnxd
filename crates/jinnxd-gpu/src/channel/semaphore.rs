//! Host semaphore methods: their decoding, and the records of their
//! releases.
//!
//! Switch 1 channels keep the B06F `SEMAPHORED` interpretation and its
//! writer. Switch 2 channels decode `SEMAPHORED` and `SEM_EXECUTE` into the
//! shared semaphore operations.
use super::{ChannelContext, ChannelError};
use crate::semaphore::{
    Condition, ReleaseOperation, SemaphoreAcquire, SemaphoreRelease, Signedness, Unsupported, Width,
};
use crate::{GpuAddressSpace, GpuArchitecture, MapError};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_vulkan::GpuQueue;
use std::sync::atomic::{AtomicBool, Ordering};

/// The order of semaphore writes between the renderer's graphics and compute
/// queues: which queues' channels ever released or reported each semaphore,
/// and the renderer, which marks where each write stands among its queue's
/// work. A channel whose acquire met a semaphore a channel of the other queue
/// wrote follows that queue's work up to its last write. The back owns it and
/// gives it to its channel contexts when the renderer has a compute queue.
///
/// The writers sit in a fixed table indexed by a hash of the semaphore's CPU
/// address, so it stays a few KiB however many semaphores the guest uses and
/// a write is one atomic store. Marks are never cleared: two addresses
/// sharing a slot, or a queue that wrote a semaphore long ago, only make an
/// acquire follow the other queue's last release, which costs nothing once
/// that release's work completed.
pub(crate) struct ReleaseOrder {
    renderer: jinnxd_vulkan::gal::ThreadedRenderer,
    /// Per slot, whether a channel of each queue wrote a semaphore of the
    /// slot, indexed by [`GpuQueue::index`].
    writers: Box<[[AtomicBool; 2]]>,
}
/// The slots of the writer table, a power of two.
const WRITER_SLOTS: usize = 1024;
impl ReleaseOrder {
    pub(crate) fn new(renderer: jinnxd_vulkan::gal::ThreadedRenderer) -> Self {
        Self {
            renderer,
            writers: (0..WRITER_SLOTS).map(|_| Default::default()).collect(),
        }
    }
    /// A channel of `queue` wrote the semaphore at CPU address `address`,
    /// after the work it sent the renderer so far.
    pub(super) fn written(&self, address: u64, queue: GpuQueue) -> jinnxd_vulkan::Result<()> {
        self.writers[slot(address)][queue.index()].store(true, Ordering::Relaxed);
        self.renderer.semaphore_released()
    }
    /// Whether a channel of `queue` may have written the semaphore at CPU
    /// address `address`.
    pub(crate) fn written_by(&self, address: u64, queue: GpuQueue) -> bool {
        self.writers[slot(address)][queue.index()].load(Ordering::Relaxed)
    }
}
/// The writer-table slot of CPU address `address`. Semaphores are at least
/// four-byte aligned; the multiplicative hash spreads the remaining bits.
fn slot(address: u64) -> usize {
    ((address >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - WRITER_SLOTS.trailing_zeros()))
        as usize
}

pub(super) const SEMAPHORE_A: u32 = 0x10;
pub(super) const SEMAPHORE_B: u32 = 0x14;
pub(super) const SEMAPHORE_C: u32 = 0x18;
pub(super) const SEMAPHORE_D: u32 = 0x1c;
pub(super) const SEM_EXECUTE: u32 = 0x6c;
const SEM_ADDR_LO: u32 = 0x5c;
const SEM_ADDR_HI: u32 = 0x60;
const SEM_PAYLOAD_LO: u32 = 0x64;
const SEM_PAYLOAD_HI: u32 = 0x68;
/// The address bits above 32 that the address methods hold.
const ADDRESS_HIGH_MASK: u32 = 0xff;
/// The address bits below 32 that the address methods hold: both keep bits
/// 1:0 clear.
const ADDRESS_LOW_MASK: u32 = !3;

/// `SEM_EXECUTE` fields (C56F).
mod execute {
    pub(super) const OPERATION: u32 = 7;
    pub(super) const ACQUIRE: u32 = 0;
    pub(super) const RELEASE: u32 = 1;
    pub(super) const ACQ_STRICT_GEQ: u32 = 2;
    pub(super) const ACQ_CIRC_GEQ: u32 = 3;
    pub(super) const ACQ_AND: u32 = 4;
    pub(super) const ACQ_NOR: u32 = 5;
    pub(super) const REDUCTION: u32 = 6;
    pub(super) const ACQUIRE_SWITCH_TSG: u32 = 1 << 12;
    pub(super) const RELEASE_WFI: u32 = 1 << 20;
    pub(super) const PAYLOAD_SIZE_64BIT: u32 = 1 << 24;
    pub(super) const RELEASE_TIMESTAMP: u32 = 1 << 25;
    pub(super) const REDUCTION_SHIFT: u32 = 27;
    pub(super) const REDUCTION_FIELD: u32 = 0xf << REDUCTION_SHIFT;
    pub(super) const REDUCTION_FORMAT_UNSIGNED: u32 = 1 << 31;
}

/// `SEMAPHORED` fields (B06F and C56F).
mod legacy {
    pub(super) const OPERATION: u32 = 0x1f;
    pub(super) const ACQUIRE: u32 = 1;
    pub(super) const RELEASE: u32 = 2;
    pub(super) const ACQ_GEQ: u32 = 4;
    pub(super) const ACQ_AND: u32 = 8;
    pub(super) const REDUCTION: u32 = 0x10;
    pub(super) const ACQUIRE_SWITCH: u32 = 1 << 12;
    /// Set: the release does not wait for the engine to idle first.
    pub(super) const RELEASE_WFI_DISABLED: u32 = 1 << 20;
    /// Set: a four-byte release; clear: the 16-byte structure with the
    /// timestamp.
    pub(super) const RELEASE_SIZE_4BYTE: u32 = 1 << 24;
    pub(super) const REDUCTION_SHIFT: u32 = 27;
    pub(super) const REDUCTION_FIELD: u32 = 0xf << REDUCTION_SHIFT;
    pub(super) const FORMAT_UNSIGNED: u32 = 1 << 31;
}

/// The reduction a Host method's 4-bit reduction field selects: the
/// enumeration of the memory system's translator, which `Reduction` keeps.
fn host_reduction(field: u32) -> Option<crate::semaphore::Reduction> {
    crate::semaphore::Reduction::ALL
        .get(field as usize)
        .copied()
}

/// A Host semaphore method's register values.
fn registers_at(registers: &[u32; 0x60], method: u32) -> u32 {
    registers[(method / 4) as usize]
}

/// A Switch 2 Host semaphore operation, decoded and validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostSemaphore {
    Acquire(SemaphoreAcquire),
    Release(FifoSemaphore),
}
impl HostSemaphore {
    /// Decodes `SEM_EXECUTE` with the address and payload methods' values.
    /// Fields the operation leaves undefined must be zero; the acquire
    /// switch field and, for acquires, the release fields may take either
    /// value, as the manual's table of legal combinations allows.
    pub(super) fn execute(registers: &[u32; 0x60], value: u32) -> Result<Self, ChannelError> {
        use execute::*;
        let address = u64::from(registers_at(registers, SEM_ADDR_LO) & ADDRESS_LOW_MASK)
            | u64::from(registers_at(registers, SEM_ADDR_HI)) << 32;
        let payload = u64::from(registers_at(registers, SEM_PAYLOAD_LO))
            | u64::from(registers_at(registers, SEM_PAYLOAD_HI)) << 32;
        let unsupported = |reason| ChannelError::UnsupportedSemaphore {
            address,
            operation: value,
            reason,
        };
        let width = if value & PAYLOAD_SIZE_64BIT == 0 {
            Width::Four
        } else {
            Width::Eight
        };
        let operation = value & OPERATION;
        let mut defined = OPERATION | ACQUIRE_SWITCH_TSG | PAYLOAD_SIZE_64BIT;
        let condition = match operation {
            ACQUIRE => Some(Condition::Equal),
            ACQ_STRICT_GEQ => Some(Condition::StrictGreaterOrEqual),
            ACQ_CIRC_GEQ => Some(Condition::CircularGreaterOrEqual),
            ACQ_AND => Some(Condition::And),
            ACQ_NOR => Some(Condition::Nor),
            _ => None,
        };
        if condition.is_some() || matches!(operation, RELEASE | REDUCTION) {
            defined |= RELEASE_WFI | RELEASE_TIMESTAMP;
        }
        if operation == REDUCTION {
            defined |= REDUCTION_FIELD | REDUCTION_FORMAT_UNSIGNED;
        }
        if value & !defined != 0 || registers_at(registers, SEM_ADDR_HI) & !ADDRESS_HIGH_MASK != 0 {
            return Err(unsupported(Unsupported::UndefinedFields));
        }
        if let Some(condition) = condition {
            return SemaphoreAcquire::new(
                address,
                payload,
                width,
                condition,
                GpuArchitecture::Ampere,
            )
            .map(Self::Acquire)
            .map_err(unsupported);
        }
        let operation = match operation {
            RELEASE => ReleaseOperation::Write,
            REDUCTION => ReleaseOperation::Reduce(
                host_reduction((value & REDUCTION_FIELD) >> REDUCTION_SHIFT)
                    .ok_or(unsupported(Unsupported::Reduction))?,
                if value & REDUCTION_FORMAT_UNSIGNED == 0 {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
            ),
            _ => return Err(unsupported(Unsupported::UndefinedFields)),
        };
        let release = SemaphoreRelease {
            address,
            payload: payload & width.mask(),
            width,
            operation,
            timestamp: value & RELEASE_TIMESTAMP != 0,
        };
        Self::release(release, value & RELEASE_WFI != 0).map_err(unsupported)
    }
    /// Decodes `SEMAPHORED` with the values of `SEMAPHOREA` to `C`: a
    /// four-byte payload, a release of four bytes or of the 16-byte
    /// structure, and the legacy acquire forms, of which `ACQ_GEQ` is the
    /// circular comparison.
    pub(super) fn legacy(registers: &[u32; 0x60], value: u32) -> Result<Self, ChannelError> {
        use legacy::*;
        let address = legacy_address(registers);
        let payload = u64::from(registers_at(registers, SEMAPHORE_C));
        let unsupported = |reason| ChannelError::UnsupportedSemaphore {
            address,
            operation: value,
            reason,
        };
        let operation = value & OPERATION;
        let mut defined = OPERATION | ACQUIRE_SWITCH;
        let condition = match operation {
            ACQUIRE => Some(Condition::Equal),
            ACQ_GEQ => Some(Condition::CircularGreaterOrEqual),
            ACQ_AND => Some(Condition::And),
            _ => None,
        };
        if matches!(operation, RELEASE | REDUCTION) {
            defined |= RELEASE_WFI_DISABLED | RELEASE_SIZE_4BYTE;
        }
        if operation == REDUCTION {
            defined |= REDUCTION_FIELD | FORMAT_UNSIGNED;
        }
        if value & !defined != 0 || registers_at(registers, SEMAPHORE_A) & !ADDRESS_HIGH_MASK != 0 {
            return Err(unsupported(Unsupported::UndefinedFields));
        }
        if let Some(condition) = condition {
            return SemaphoreAcquire::new(
                address,
                payload,
                Width::Four,
                condition,
                GpuArchitecture::Ampere,
            )
            .map(Self::Acquire)
            .map_err(unsupported);
        }
        let operation = match operation {
            RELEASE => ReleaseOperation::Write,
            REDUCTION => ReleaseOperation::Reduce(
                host_reduction((value & REDUCTION_FIELD) >> REDUCTION_SHIFT)
                    .ok_or(unsupported(Unsupported::Reduction))?,
                if value & FORMAT_UNSIGNED == 0 {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
            ),
            _ => return Err(unsupported(Unsupported::UndefinedFields)),
        };
        let release = SemaphoreRelease {
            address,
            payload,
            width: Width::Four,
            operation,
            timestamp: value & RELEASE_SIZE_4BYTE == 0,
        };
        Self::release(release, value & RELEASE_WFI_DISABLED == 0).map_err(unsupported)
    }
    /// A validated release; one with a timestamp needs a 16-byte aligned
    /// address and the others the payload's alignment.
    fn release(release: SemaphoreRelease, wait_for_idle: bool) -> Result<Self, Unsupported> {
        let release = release.validated()?;
        if !release.address.is_multiple_of(release.size()) {
            return Err(Unsupported::Unaligned);
        }
        Ok(Self::Release(FifoSemaphore::Release {
            release,
            wait_for_idle,
        }))
    }
}

/// The address the `SEMAPHOREA` and `SEMAPHOREB` methods hold.
fn legacy_address(registers: &[u32; 0x60]) -> u64 {
    u64::from(registers_at(registers, SEMAPHORE_B) & ADDRESS_LOW_MASK)
        | u64::from(registers_at(registers, SEMAPHORE_A) & ADDRESS_HIGH_MASK) << 32
}

/// A Host semaphore operation the back performs, in stream order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FifoSemaphore {
    /// A Switch 1 `SEMAPHORED` operation with its four-byte payload.
    Legacy {
        address: u64,
        payload: u32,
        operation: u32,
    },
    /// A Switch 2 release, which waits for the engine to idle first when
    /// `wait_for_idle` is set.
    Release {
        release: SemaphoreRelease,
        wait_for_idle: bool,
    },
}
impl FifoSemaphore {
    /// The Switch 1 `SEMAPHORED` operation with the values of `SEMAPHOREA`
    /// to `C`.
    pub(super) fn legacy(registers: &[u32; 0x60], operation: u32) -> Self {
        Self::Legacy {
            address: legacy_address(registers),
            payload: registers_at(registers, SEMAPHORE_C),
            operation,
        }
    }
    /// The GPU address the operation writes.
    pub(crate) fn address(&self) -> u64 {
        match *self {
            Self::Legacy { address, .. } => address,
            Self::Release { release, .. } => release.address,
        }
    }
    /// Whether the operation writes the semaphore's payload: a release or a
    /// reduction.
    fn writes_payload(&self) -> bool {
        match *self {
            Self::Legacy { operation, .. } => matches!(
                operation & legacy::OPERATION,
                legacy::RELEASE | legacy::REDUCTION
            ),
            Self::Release { .. } => true,
        }
    }
    /// Whether the Host waits until the engine work before the operation
    /// ends before it writes.
    pub(crate) fn waits_for_idle(&self) -> bool {
        match *self {
            Self::Legacy { operation, .. } => {
                matches!(
                    operation & legacy::OPERATION,
                    legacy::RELEASE | legacy::REDUCTION
                ) && operation & legacy::RELEASE_WFI_DISABLED == 0
            }
            Self::Release { wait_for_idle, .. } => wait_for_idle,
        }
    }
}

/// Publishes a Host operation. The caller completes a Switch 2 release's
/// wait for idle before calling; such a release does not wait on counter
/// reports. A Switch 1 operation keeps counter ordering, and writes the
/// timestamp of a 16-byte structure for acquires too. Returns whether the
/// write is held behind counter reports.
pub(crate) fn run_semaphore(
    context: &ChannelContext,
    semaphore: FifoSemaphore,
) -> Result<bool, ChannelError> {
    // A Switch 1 acquire writes only the timestamp of its structure, never
    // the payload other acquires compare, so it orders no acquire.
    if semaphore.writes_payload() {
        context.semaphore_written(&context.read_view(), semaphore.address());
    }
    let (address, payload, value) = match semaphore {
        FifoSemaphore::Release { release, .. } => {
            crate::semaphore::publish(
                release,
                context.timestamp(),
                &context.memory,
                &context.read_view(),
                Some(&context.wait_event),
            )?;
            return Ok(false);
        }
        FifoSemaphore::Legacy {
            address,
            payload,
            operation,
        } => (address, payload, operation),
    };
    let sixteen = value & legacy::RELEASE_SIZE_4BYTE == 0;
    let space = context.read_view();
    let write = SemaphoreWrite {
        address,
        payload,
        operation: value & legacy::OPERATION,
        sixteen,
        signedness: if value & legacy::FORMAT_UNSIGNED == 0 {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
        reduction: (value & legacy::REDUCTION_FIELD) >> legacy::REDUCTION_SHIFT,
        timestamp: if sixteen { context.timestamp() } else { 0 },
    };
    if !context.counters.must_order() {
        write_semaphore(&context.memory, &space, write).map_err(ChannelError::Memory)?;
        return Ok(false);
    }
    let memory = context.memory.clone();
    let errors = context.errors.clone();
    let held = context.counters.signal(move || {
        if let Err(error) = write_semaphore(&memory, &space, write) {
            *errors.lock().unwrap() = Some(ChannelError::Memory(error));
        }
    });
    // A semaphore written now ends this buffer on failure; a held one ends
    // the next dispatch pass.
    if !held && let Some(error) = context.errors.lock().unwrap().take() {
        return Err(error);
    }
    Ok(held)
}
struct SemaphoreWrite {
    address: u64,
    payload: u32,
    operation: u32,
    sixteen: bool,
    signedness: Signedness,
    reduction: u32,
    timestamp: u64,
}
/// The Switch 1 `SEMAPHORED` writer. A reduction field outside the
/// translator's enumeration writes the payload.
fn write_semaphore(
    memory: &RetainedProcessMemory,
    space: &GpuAddressSpace,
    write: SemaphoreWrite,
) -> Result<(), MapError> {
    let SemaphoreWrite {
        address,
        mut payload,
        operation,
        sixteen,
        signedness,
        reduction,
        timestamp,
    } = write;
    let view = memory.device_view();
    if sixteen {
        space.write(
            &view,
            address.checked_add(4).ok_or(MapError::OutOfRange)?,
            &[0; 4],
        )?;
        space.write(
            &view,
            address.checked_add(8).ok_or(MapError::OutOfRange)?,
            &timestamp.to_le_bytes(),
        )?;
    }
    if operation == legacy::REDUCTION
        && let Some(reduction) = host_reduction(reduction)
    {
        let mut bytes = [0; 4];
        space.read_tracked(&view, address, &mut bytes)?;
        payload = reduction.reduce_four(signedness, u32::from_le_bytes(bytes), payload);
    }
    if matches!(operation, legacy::RELEASE | legacy::REDUCTION) {
        space.write(&view, address, &payload.to_le_bytes())?;
    }
    Ok(())
}
