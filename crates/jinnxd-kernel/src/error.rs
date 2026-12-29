use jinnxd_memory::GuestMemoryError;
use std::{collections::TryReserveError, fmt};

/// Descriptions from Horizon's kernel result module (module 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum KernelError {
    SessionCountExceeded = 7,
    InvalidCapability = 14,
    ThreadNotStarted = 57,
    ThreadTerminating = 59,
    InvalidSize = 101,
    InvalidAddress = 102,
    OutOfResource = 103,
    OutOfMemory = 104,
    HandleTableFull = 105,
    InvalidMemoryState = 106,
    InvalidPermission = 108,
    InvalidMemoryRange = 110,
    InvalidPriority = 112,
    InvalidCpuCore = 113,
    InvalidHandle = 114,
    UserCopyFailed = 115,
    InvalidCombination = 116,
    TimedOut = 117,
    Cancelled = 118,
    MaximumExceeded = 119,
    InvalidEnumValue = 120,
    NotFound = 121,
    InvalidThread = 122,
    PortRemoteClosed = 123,
    InvalidState = 125,
    ReservedValue = 126,
    PortClosed = 131,
    ResourceLimitExceeded = 132,
    ReceiveListBroken = 258,
    OutOfAddressSpace = 259,
    CommandBufferTooSmall = 260,
}

impl KernelError {
    pub fn result_code(self) -> u32 {
        1 | ((self as u32) << 9)
    }
}

#[derive(Debug)]
pub enum PreparationError {
    ResourceWait(Box<crate::ProcessError>),
    Kernel(KernelError),
    UnsupportedLayout,
    /// This permission transition faults the process.
    PermissionTransitionFault,
    AddressSpaceFlags {
        flags: u32,
    },
    ContextIdBounds {
        hint: usize,
    },
    MissingMemoryOwner,
    MissingMemoryBlock {
        address: u64,
    },
    IpcReferenceCount {
        address: u64,
        count: i32,
        restoring: bool,
    },
    EmptyImages,
    LimitExceeded,
    SizeOverflow,
    Allocation(TryReserveError),
    Memory(GuestMemoryError),
}

impl fmt::Display for PreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResourceWait(error) => error.fmt(f),
            Self::Kernel(error) => {
                write!(f, "kernel validation returned {:#x}", error.result_code())
            }
            Self::UnsupportedLayout => f.write_str("executable permission layout is not supported"),
            Self::PermissionTransitionFault => f.write_str("permission transition faults"),
            Self::AddressSpaceFlags { flags } => {
                write!(
                    f,
                    "address-space initialization rejects process flags {flags:#x}"
                )
            }
            Self::ContextIdBounds { hint } => {
                write!(f, "context-ID hint {hint} is outside its bitset")
            }
            Self::MissingMemoryOwner => f.write_str("memory destruction accesses a missing owner"),
            Self::MissingMemoryBlock { address } => {
                write!(f, "memory policy accesses a missing block at {address:#x}")
            }
            Self::IpcReferenceCount {
                address,
                count,
                restoring,
            } => write!(
                f,
                "IPC counter fault at {address:#x}: count {count}, restoring {restoring}"
            ),
            Self::EmptyImages => f.write_str("application has no executable pages"),
            Self::LimitExceeded => f.write_str("process preparation exceeds a host resource limit"),
            Self::SizeOverflow => f.write_str("process range arithmetic overflow"),
            Self::Allocation(error) => write!(f, "process metadata allocation failed: {error}"),
            Self::Memory(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for PreparationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Memory(error) => Some(error),
            _ => None,
        }
    }
}
impl From<KernelError> for PreparationError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<GuestMemoryError> for PreparationError {
    fn from(error: GuestMemoryError) -> Self {
        Self::Memory(error)
    }
}
impl From<TryReserveError> for PreparationError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

impl From<crate::ProcessError> for PreparationError {
    fn from(error: crate::ProcessError) -> Self {
        match error {
            crate::ProcessError::Kernel(error) => Self::Kernel(error),
            error => Self::ResourceWait(Box::new(error)),
        }
    }
}
