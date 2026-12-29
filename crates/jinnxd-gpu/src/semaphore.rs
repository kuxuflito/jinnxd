//! Semaphore operations shared by Host methods, class report semaphores and
//! QMD releases: payload widths, reductions and acquire conditions, and the
//! one writer that publishes every release in guest memory.
//!
//! The reduction and acquire semantics are those of NVIDIA's PBDMA manual
//! (`manuals/ampere/ga100/dev_pbdma.ref.txt`, `SEM_EXECUTE`). The memory
//! system performs every reduction, so the manual's table of the widths and
//! signedness it supports applies to class and QMD reductions too.
use crate::channel::{ChannelError, PublishedValue, WaitEvent};
use crate::{GpuAddressSpace, MAX_SYNCPOINTS, MapError, SyncpointManager};
use jinnxd_kernel::{DeviceMemoryView, RetainedProcessMemory};
use std::fmt;

/// Bytes between two syncpoints in the read-only syncpoint shim of a Switch
/// 2 address space.
pub const SYNCPOINT_SHIM_STRIDE: u64 = 0x1_0000;
/// The shim's GPU address: the top of the 40-bit address space, above every
/// range the Switch 2 graphics driver maps. A Host acquire of the four bytes
/// at `SYNCPOINT_SHIM + id * SYNCPOINT_SHIM_STRIDE` reads syncpoint `id`.
pub const SYNCPOINT_SHIM: u64 = (1 << 40) - SYNCPOINT_SHIM_STRIDE * MAX_SYNCPOINTS as u64;

/// The size of a semaphore payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Width {
    Four,
    Eight,
}
impl Width {
    pub(crate) fn bytes(self) -> u8 {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
        }
    }
    pub(crate) fn mask(self) -> u64 {
        match self {
            Self::Four => u64::from(u32::MAX),
            Self::Eight => u64::MAX,
        }
    }
    /// The value as a two's complement integer of this width.
    fn signed(self, value: u64) -> i64 {
        match self {
            Self::Four => i64::from(value as u32 as i32),
            Self::Eight => value as i64,
        }
    }
}

/// How a reduction reads its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Signedness {
    Signed,
    Unsigned,
}

/// A reduction of the semaphore value `v` with the payload `p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reduction {
    /// The smaller of `v` and `p`.
    Minimum,
    /// The larger of `v` and `p`.
    Maximum,
    Xor,
    And,
    Or,
    /// `v + p`, wrapping.
    Add,
    /// `v + 1`, or 0 once `v` reaches `p`.
    Increment,
    /// `v - 1`, or `p` once `v` is 0 or above `p`.
    Decrement,
}
impl Reduction {
    /// Every reduction, at the position of its discriminant.
    pub(crate) const ALL: [Reduction; 8] = [
        Self::Minimum,
        Self::Maximum,
        Self::Xor,
        Self::And,
        Self::Or,
        Self::Add,
        Self::Increment,
        Self::Decrement,
    ];
    /// Whether the memory system performs the reduction at this width and
    /// signedness: no 64-bit increment or decrement, no signed 64-bit add,
    /// and no signed increment or decrement.
    fn is_performed(self, width: Width, signedness: Signedness) -> bool {
        match self {
            Self::Minimum | Self::Maximum | Self::Xor | Self::And | Self::Or => true,
            Self::Add => width == Width::Four || signedness == Signedness::Unsigned,
            Self::Increment | Self::Decrement => {
                width == Width::Four && signedness == Signedness::Unsigned
            }
        }
    }
    /// The Switch 1 `SEMAPHORED` reduction of a four-byte value, which
    /// performs every form the field encodes.
    pub(crate) fn reduce_four(self, signedness: Signedness, value: u32, payload: u32) -> u32 {
        self.apply(signedness, Width::Four, value.into(), payload.into()) as u32
    }
    fn apply(self, signedness: Signedness, width: Width, value: u64, payload: u64) -> u64 {
        let (value, payload) = (value & width.mask(), payload & width.mask());
        let less = match signedness {
            Signedness::Signed => width.signed(value) < width.signed(payload),
            Signedness::Unsigned => value < payload,
        };
        let result = match self {
            Self::Minimum => {
                if less {
                    value
                } else {
                    payload
                }
            }
            Self::Maximum => {
                if less {
                    payload
                } else {
                    value
                }
            }
            Self::Xor => value ^ payload,
            Self::And => value & payload,
            Self::Or => value | payload,
            Self::Add => value.wrapping_add(payload),
            Self::Increment => {
                if value >= payload {
                    0
                } else {
                    value + 1
                }
            }
            Self::Decrement => {
                if value == 0 || value > payload {
                    payload
                } else {
                    value - 1
                }
            }
        };
        result & width.mask()
    }
}

const _: () = {
    let mut index = 0;
    while index < Reduction::ALL.len() {
        assert!(Reduction::ALL[index] as usize == index);
        index += 1;
    }
};

/// What a release does to the semaphore value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReleaseOperation {
    Write,
    Reduce(Reduction, Signedness),
}

/// A semaphore release: the payload, written or reduced into the value at
/// `address`. With `timestamp`, the release writes the 16-byte structure:
/// the value, zeros up to byte 8 after a four-byte value, and the GPU timer
/// at byte 8, written before the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemaphoreRelease {
    pub(crate) address: u64,
    pub(crate) payload: u64,
    pub(crate) width: Width,
    pub(crate) operation: ReleaseOperation,
    pub(crate) timestamp: bool,
}
impl SemaphoreRelease {
    /// Checks that the memory system performs the reduction.
    pub(crate) fn validated(self) -> Result<Self, Unsupported> {
        if let ReleaseOperation::Reduce(reduction, signedness) = self.operation
            && !reduction.is_performed(self.width, signedness)
        {
            return Err(Unsupported::Reduction);
        }
        Ok(self)
    }
    /// The bytes the release may write from `address`.
    pub(crate) fn size(self) -> u64 {
        if self.timestamp {
            STRUCTURE_WITH_TIMESTAMP
        } else {
            u64::from(self.width.bytes())
        }
    }
}

/// The bytes of a release with a timestamp.
const STRUCTURE_WITH_TIMESTAMP: u64 = 16;
/// Where a release with a timestamp writes it.
const TIMESTAMP_OFFSET: u64 = 8;

/// Why a semaphore operation is not performed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// The method sets fields its operation leaves undefined.
    UndefinedFields,
    /// The memory system performs no such reduction at this width and
    /// signedness.
    Reduction,
    /// The address is not aligned to the structure.
    Unaligned,
    /// A class acquire: the class definitions give no condition for it, and
    /// jinnxd parks a channel only at Host methods.
    ClassAcquire,
    /// A trap, which raises an interrupt for the kernel driver.
    Trap,
    /// A structure or report the class definitions do not describe.
    Structure,
}

/// A class or QMD semaphore operation jinnxd does not perform: the method
/// (the QMD's release word for a QMD), its value and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemaphoreError {
    pub(crate) method: u32,
    pub(crate) value: u32,
    pub(crate) reason: Unsupported,
}
impl fmt::Display for SemaphoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported semaphore operation {:#x} at method {:#x}: {:?}",
            self.value, self.method, self.reason
        )
    }
}
impl std::error::Error for SemaphoreError {}

/// Publishes `release` in the memory `space` maps, with `timestamp` as the
/// GPU timer, then passes the value it replaced and wrote to `released`, the
/// wait event of a Switch 2 queue, which checks its watched acquires and
/// wakes the owner to read parked ones again; a Switch 1 queue parks no
/// acquire of memory and passes none. A naturally aligned value is stored
/// or reduced atomically; a class release carries no alignment rule, so an
/// unaligned written value is copied, and an unaligned reduction fails.
pub(crate) fn publish(
    release: SemaphoreRelease,
    timestamp: u64,
    memory: &RetainedProcessMemory,
    space: &GpuAddressSpace,
    released: Option<&WaitEvent>,
) -> Result<(), MapError> {
    let view = memory.device_view();
    let address = release.address;
    if release.timestamp {
        let padding = address.checked_add(4).ok_or(MapError::OutOfRange)?;
        if release.width == Width::Four {
            store(space, &view, padding, Width::Four, 0)?;
        }
        let at = address
            .checked_add(TIMESTAMP_OFFSET)
            .ok_or(MapError::OutOfRange)?;
        store(space, &view, at, Width::Eight, timestamp)?;
    }
    let value = match release.operation {
        ReleaseOperation::Write => store(space, &view, address, release.width, release.payload)?,
        ReleaseOperation::Reduce(reduction, signedness) => {
            if !address.is_multiple_of(u64::from(release.width.bytes())) {
                return Err(MapError::Unaligned);
            }
            let reduce = |value| reduction.apply(signedness, release.width, value, release.payload);
            let at = space.translate(address)?;
            let replaced = view
                .atomic_update(at, release.width.bytes(), reduce)
                .map_err(MapError::Backing)?;
            Some(PublishedValue {
                address: at,
                width: release.width,
                replaced,
                written: reduce(replaced),
            })
        }
    };
    if let Some(released) = released {
        released.published(value);
    }
    Ok(())
}

/// Stores the low `width` bytes of `value` at `address`, atomically when
/// they are naturally aligned, and returns that value with the one it
/// replaced; `None` for an unaligned value, which is copied.
fn store(
    space: &GpuAddressSpace,
    view: &DeviceMemoryView<'_>,
    address: u64,
    width: Width,
    value: u64,
) -> Result<Option<PublishedValue>, MapError> {
    let bytes = width.bytes();
    if !address.is_multiple_of(u64::from(bytes)) {
        space.write(view, address, &value.to_le_bytes()[..usize::from(bytes)])?;
        return Ok(None);
    }
    // An aligned value lies in one GPU page.
    let at = space.translate(address)?;
    let replaced = view
        .atomic_update(at, bytes, |_| value)
        .map_err(MapError::Backing)?;
    Ok(Some(PublishedValue {
        address: at,
        width,
        replaced,
        written: value & width.mask(),
    }))
}

/// When an acquire succeeds, for the semaphore value `v` and the payload `p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Condition {
    /// `v == p`.
    Equal,
    /// `v >= p`, unsigned.
    StrictGreaterOrEqual,
    /// `v - p` is not negative as a signed value of the width: `v` lies in
    /// the half of the value range that starts at `p`.
    CircularGreaterOrEqual,
    /// `v & p` is not zero.
    And,
    /// `!(v | p)` is not zero.
    Nor,
}
impl Condition {
    pub(crate) fn is_met(self, width: Width, value: u64, payload: u64) -> bool {
        let (value, payload) = (value & width.mask(), payload & width.mask());
        match self {
            Self::Equal => value == payload,
            Self::StrictGreaterOrEqual => value >= payload,
            Self::CircularGreaterOrEqual => width.signed(value.wrapping_sub(payload)) >= 0,
            Self::And => value & payload != 0,
            Self::Nor => !(value | payload) & width.mask() != 0,
        }
    }
}

/// What an acquire reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AcquireTarget {
    /// The value at a GPU address.
    Memory(u64),
    /// A syncpoint, read through the syncpoint shim.
    Syncpoint(u32),
}

/// A Host semaphore acquire: the channel waits until the value it reads
/// meets the condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemaphoreAcquire {
    pub(crate) target: AcquireTarget,
    pub(crate) payload: u64,
    pub(crate) width: Width,
    pub(crate) condition: Condition,
}
impl SemaphoreAcquire {
    /// An acquire of the value at `address`. On a Switch 2 GPU an address
    /// in the syncpoint shim reads the syncpoint; only the four bytes at the
    /// start of a syncpoint's stride hold its value.
    pub(crate) fn new(
        address: u64,
        payload: u64,
        width: Width,
        condition: Condition,
        architecture: crate::GpuArchitecture,
    ) -> Result<Self, Unsupported> {
        if !address.is_multiple_of(u64::from(width.bytes())) {
            return Err(Unsupported::Unaligned);
        }
        let target = match address.checked_sub(SYNCPOINT_SHIM) {
            Some(offset) if architecture == crate::GpuArchitecture::Ampere => {
                if width != Width::Four || !offset.is_multiple_of(SYNCPOINT_SHIM_STRIDE) {
                    return Err(Unsupported::Structure);
                }
                AcquireTarget::Syncpoint((offset / SYNCPOINT_SHIM_STRIDE) as u32)
            }
            _ => AcquireTarget::Memory(address),
        };
        Ok(Self {
            target,
            payload,
            width,
            condition,
        })
    }
    /// The GPU address and size of the value in memory, when it is there.
    pub(crate) fn memory_range(&self) -> Option<(u64, u64)> {
        match self.target {
            AcquireTarget::Memory(address) => Some((address, u64::from(self.width.bytes()))),
            AcquireTarget::Syncpoint(_) => None,
        }
    }
    /// Whether the value meets the condition now. A memory value is read
    /// atomically, with read tracking, through `space`.
    pub(crate) fn is_met(
        &self,
        memory: &RetainedProcessMemory,
        space: &GpuAddressSpace,
        syncpoints: &SyncpointManager,
    ) -> Result<bool, ChannelError> {
        let value = match self.target {
            AcquireTarget::Memory(address) => memory
                .device_view()
                .atomic_read(space.translate(address)?, self.width.bytes())
                .map_err(MapError::Backing)?,
            AcquireTarget::Syncpoint(id) => u64::from(syncpoints.value(id)?),
        };
        Ok(self.condition.is_met(self.width, value, self.payload))
    }
}
