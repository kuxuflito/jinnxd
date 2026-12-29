//! The Switch 2 Host methods: the C56F class below method 0x100, with the
//! semantics of NVIDIA's GA100 PBDMA manual (`dev_pbdma.ref.txt`, "HOST
//! METHODS"). `SET_REF` (0x50) and the methods from 0x100 go to the classes.
//! A method the manual gives no user channel operation for fails, as the
//! Host raises its method interrupt for it.
use super::semaphore::{self, HostSemaphore};
use super::{ChannelError, FifoClass, FifoClasses, HOST_WAIT_FOR_IDLE, SYNCPOINT_A, SYNCPOINT_B};
use crate::command::Flow;

const NOP: u32 = 0x08;
const NON_STALL_INTERRUPT: u32 = 0x20;
const FB_FLUSH: u32 = 0x24;
const MEM_OP_A: u32 = 0x28;
const MEM_OP_B: u32 = 0x2c;
const MEM_OP_C: u32 = 0x30;
const MEM_OP_D: u32 = 0x34;
const SEM_ADDR_LO: u32 = 0x5c;
const SEM_ADDR_HI: u32 = 0x60;
const SEM_PAYLOAD_LO: u32 = 0x64;
const SEM_PAYLOAD_HI: u32 = 0x68;
const WFI_SCOPE_ALL: u32 = 1;
const YIELD: u32 = 0x80;
/// `YIELD_OP` values: NOP, NOP1, the runlist timeslice and the TSG.
const YIELD_OPERATION: u32 = 3;

/// `MEM_OP_D_OPERATION` (bits 31:27).
const MEM_OP_SHIFT: u32 = 27;
const MEMBAR: u32 = 0x05;
const L2_PEERMEM_INVALIDATE: u32 = 0x0d;
const L2_SYSMEM_INVALIDATE: u32 = 0x0e;
const L2_CLEAN_COMPTAGS: u32 = 0x0f;
const L2_FLUSH_DIRTY: u32 = 0x10;
const L2_WAIT_FOR_SYS_PENDING_READS: u32 = 0x15;

impl<C: FifoClasses> FifoClass<'_, C> {
    /// Runs a Switch 2 Host method whose value is stored.
    pub(super) fn write_ampere_host(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<Flow, ChannelError> {
        let unsupported = || ChannelError::UnsupportedHostMethod {
            method: offset,
            value,
        };
        match offset {
            NOP
            | semaphore::SEMAPHORE_A
            | semaphore::SEMAPHORE_B
            | semaphore::SEMAPHORE_C
            | MEM_OP_A
            | MEM_OP_B
            | MEM_OP_C
            | SEM_ADDR_LO
            | SEM_ADDR_HI
            | SEM_PAYLOAD_LO
            | SEM_PAYLOAD_HI => {}
            // jinnxd's driver words; C56F leaves the offsets undefined.
            SYNCPOINT_A if self.host_words => {}
            SYNCPOINT_B if self.host_words => return self.syncpoint(value),
            // The interrupt lets the kernel driver evaluate its waits on
            // semaphores. jinnxd evaluates parked acquires at each release,
            // and the guest waits on syncpoints, so nothing consumes it.
            NON_STALL_INTERRUPT => {}
            // Flushes and barriers make earlier writes visible to the CPU.
            // jinnxd's guest memory holds every Host write once the back has
            // applied it, and a tracked read of memory an engine wrote waits
            // for that work, so they need no action.
            FB_FLUSH => {}
            MEM_OP_D => match value >> MEM_OP_SHIFT {
                MEMBAR | L2_FLUSH_DIRTY | L2_WAIT_FOR_SYS_PENDING_READS => {}
                // jinnxd keeps no GPU copy of guest memory that a CPU write
                // does not invalidate, and no compression tags.
                L2_PEERMEM_INVALIDATE | L2_SYSMEM_INVALIDATE | L2_CLEAN_COMPTAGS => {}
                // TLB invalidates and access counter clears are privileged.
                _ => return Err(unsupported()),
            },
            semaphore::SEMAPHORE_D => {
                return self.host_semaphore(HostSemaphore::legacy(self.registers, value)?);
            }
            semaphore::SEM_EXECUTE => {
                return self.host_semaphore(HostSemaphore::execute(self.registers, value)?);
            }
            // Both scopes wait for the channel's work on its engines.
            HOST_WAIT_FOR_IDLE if value & !WFI_SCOPE_ALL == 0 => self.classes.host_wait_for_idle(),
            // Every yield changes only which runnable channel goes next;
            // jinnxd switches channels at buffer boundaries.
            YIELD if value & !YIELD_OPERATION == 0 => {}
            // ILLEGAL, CLEAR_FAULTED, which jinnxd keeps no fault state for,
            // and the offsets the class leaves undefined.
            _ => return Err(unsupported()),
        }
        Ok(Flow::Continue)
    }
    fn host_semaphore(&mut self, semaphore: HostSemaphore) -> Result<Flow, ChannelError> {
        match semaphore {
            HostSemaphore::Acquire(acquire) => self.acquire(acquire),
            HostSemaphore::Release(release) => {
                self.classes.semaphore(release)?;
                Ok(Flow::Continue)
            }
        }
    }
}
