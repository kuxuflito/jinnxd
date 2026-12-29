//! The guest process a cheat tampers with.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::LOG_TARGET;
use crate::program::Width;

/// The kernel process behind a cheat.
///
/// The tamper machine calls it from its own thread while the guest runs.
pub trait TamperedProcess: Send + Sync {
    /// The kernel process id; processes below the first user id are refused.
    fn pid(&self) -> u64;

    /// Whether cheats keep running: false once the process has crashed, is
    /// exiting or has exited.
    fn is_valid(&self) -> bool;

    /// Whether the page holding `address` is mapped.
    fn is_mapped(&self, address: u64) -> bool;

    /// Whether `size` bytes from `address` are mapped.
    fn is_range_mapped(&self, address: u64, size: u64) -> bool;

    /// The code region; writes inside it are reported as code tampering.
    fn code_region(&self) -> Range<u64>;

    /// Reads guest memory the caller has checked with `is_mapped` and
    /// `is_range_mapped`. The guest can unmap the range between the check and
    /// the read; that fails this run of the cheat.
    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault>;

    /// Writes guest memory, signalling write tracking, after the same checks;
    /// fails like [`TamperedProcess::read`].
    fn write(&self, address: u64, data: &[u8]) -> Result<(), MemoryFault>;

    /// Cheat opcode 0xFF0. Guest threads are not paused; this logs a warning.
    fn pause_process(&self) {
        log::warn!(target: LOG_TARGET, "PauseProcess: Process pausing is not supported!");
    }

    /// Cheat opcode 0xFF1. Guest threads are not resumed; this logs a warning.
    fn resume_process(&self) {
        log::warn!(target: LOG_TARGET, "ResumeProcess: Process resuming is not supported!");
    }
}

/// A guest access that found an unmapped page after the mapping check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFault {
    /// The start address of the access.
    pub address: u64,
    /// The size of the access in bytes.
    pub size: u64,
}

impl fmt::Display for MemoryFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Unmapped memory access of {} bytes at 0x{:016X}",
            self.size, self.address
        )
    }
}

/// Base addresses of the memory regions cheat addresses are relative to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegionBases {
    /// The executable (NSO) whose build id matches the cheat.
    pub exe: u64,
    pub heap: u64,
    pub alias: u64,
    /// The code region with address space layout randomization applied.
    pub aslr: u64,
}

/// A failure that aborts one run of a cheat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExecError {
    /// An access outside mapped memory.
    Unmapped { size: u64, address: u64 },
    /// A 32- or 64-bit shift, which fails every run of the cheat; the message
    /// is worded as in the recorded reference logs.
    Shift {
        operator: &'static str,
        width: Width,
    },
    /// The access found an unmapped page after the mapping check.
    Memory(MemoryFault),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmapped { size, address } => {
                write!(
                    f,
                    "Unmapped memory access of {size} bytes at 0x{address:016X}"
                )
            }
            Self::Shift { operator, width } => {
                let name = width.type_name();
                write!(
                    f,
                    "Operator '{operator}' cannot be applied to operands of type '{name}' and '{name}'"
                )
            }
            Self::Memory(fault) => fault.fmt(f),
        }
    }
}

/// One cheat's view of its process: the mapping checks and the cheat's own
/// code-tampering flag.
pub(crate) struct ProcessAccess {
    process: Arc<dyn TamperedProcess>,
    tampered_code_memory: AtomicBool,
}

impl ProcessAccess {
    pub(crate) fn new(process: Arc<dyn TamperedProcess>) -> Self {
        Self {
            process,
            tampered_code_memory: AtomicBool::new(false),
        }
    }

    pub(crate) fn process(&self) -> &dyn TamperedProcess {
        &*self.process
    }

    pub(crate) fn tampered_code_memory(&self) -> bool {
        self.tampered_code_memory.load(Ordering::Relaxed)
    }

    pub(crate) fn set_tampered_code_memory(&self, value: bool) {
        self.tampered_code_memory.store(value, Ordering::Relaxed);
    }

    fn assert_region(&self, address: u64, width: Width, write: bool) -> Result<(), ExecError> {
        let size = width.bytes() as u64;
        // Both checks: the range check alone can report some unmapped addresses
        // near the top of the address space as mapped.
        if !self.process.is_mapped(address) || !self.process.is_range_mapped(address, size) {
            return Err(ExecError::Unmapped { size, address });
        }
        if write {
            // The JIT does not invalidate code it has translated, so a write to
            // code may have no effect; the machine warns about it once.
            let code = self.process.code_region();
            if address >= code.start && address.wrapping_add(size) <= code.end {
                self.set_tampered_code_memory(true);
            }
        }
        Ok(())
    }

    pub(crate) fn read(&self, address: u64, width: Width) -> Result<u64, ExecError> {
        self.assert_region(address, width, false)?;
        let mut bytes = [0; 8];
        self.process
            .read(address, &mut bytes[..width.bytes()])
            .map_err(ExecError::Memory)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn write(&self, address: u64, width: Width, value: u64) -> Result<(), ExecError> {
        self.assert_region(address, width, true)?;
        self.process
            .write(address, &value.to_le_bytes()[..width.bytes()])
            .map_err(ExecError::Memory)
    }
}
