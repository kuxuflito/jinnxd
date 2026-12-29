use super::SvcReply;
use crate::{KernelError, PreparationError};
use jinnxd_memory::GuestMemoryError;

#[derive(Debug)]
pub enum SvcFault {
    Memory(GuestMemoryError),
    Preparation(PreparationError),
    Process(crate::ProcessError),
    Scheduler(crate::SchedulerError),
    Ipc(crate::ipc::IpcFault),
    KernelRetirement(crate::KernelRetirementFault),
    GuestBreak { reason: u64 },
    MemoryRetirement(crate::MemoryRetirementFault),
    ThreadRetirement(crate::ThreadRetirementFault),
    CodeMemoryUninitializedOwner,
}

#[derive(Debug)]
pub(crate) enum SvcOutcome {
    Returned(SvcReply),
    ExitThread,
    Stopped,
    Halt(SvcFault),
}
impl From<Result<SvcReply, OperationError>> for SvcOutcome {
    fn from(result: Result<SvcReply, OperationError>) -> Self {
        match result {
            Ok(reply) => Self::Returned(reply),
            Err(OperationError::Kernel(error)) => Self::Returned(SvcReply::error(error)),
            Err(OperationError::Fault(fault)) => Self::Halt(fault),
        }
    }
}

pub(super) enum OperationError {
    Kernel(KernelError),
    Fault(SvcFault),
}
impl From<KernelError> for OperationError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<PreparationError> for OperationError {
    fn from(error: PreparationError) -> Self {
        match error {
            PreparationError::Kernel(error) => Self::Kernel(error),
            PreparationError::ResourceWait(error) => (*error).into(),
            error => Self::Fault(SvcFault::Preparation(error)),
        }
    }
}
impl From<GuestMemoryError> for OperationError {
    fn from(error: GuestMemoryError) -> Self {
        Self::Fault(SvcFault::Memory(error))
    }
}

impl From<crate::ProcessError> for OperationError {
    fn from(error: crate::ProcessError) -> Self {
        match error {
            crate::ProcessError::Kernel(error) => Self::Kernel(error),
            crate::ProcessError::Memory(error) => Self::Fault(SvcFault::Memory(error)),
            crate::ProcessError::Scheduler(error) => error.into(),
            crate::ProcessError::Retirement(fault) => (*fault).into(),
            error => Self::Fault(SvcFault::Process(error)),
        }
    }
}

impl From<crate::scheduler::SchedulerError> for OperationError {
    fn from(error: crate::scheduler::SchedulerError) -> Self {
        match error {
            crate::scheduler::SchedulerError::Kernel(error) => Self::Kernel(error),
            error => Self::Fault(SvcFault::Scheduler(error)),
        }
    }
}

impl From<crate::ipc::IpcError> for OperationError {
    fn from(error: crate::ipc::IpcError) -> Self {
        match error {
            crate::ipc::IpcError::ResourceWait(error) => (*error).into(),
            crate::ipc::IpcError::Kernel(error) => Self::Kernel(error),
            crate::ipc::IpcError::Fault(fault) => Self::Fault(SvcFault::Ipc(fault)),
            crate::ipc::IpcError::Retirement(fault) => (*fault).into(),
        }
    }
}

impl From<crate::KernelRetirementFault> for OperationError {
    fn from(fault: crate::KernelRetirementFault) -> Self {
        Self::Fault(match fault {
            crate::KernelRetirementFault::Memory(fault) => SvcFault::MemoryRetirement(fault),
            crate::KernelRetirementFault::Thread(fault) => SvcFault::ThreadRetirement(fault),
            fault => SvcFault::KernelRetirement(fault),
        })
    }
}
