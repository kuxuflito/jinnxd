use super::{SvcOutcome, SvcReply, outcome::OperationError};
use crate::{Process, references::OwnedObject};

impl Process {
    pub(super) fn release_svc_owners(
        &self,
        owners: impl IntoIterator<Item = OwnedObject>,
        reply: SvcReply,
    ) -> SvcOutcome {
        for owner in owners {
            let context = self.owner_retirement_context();
            if let Err(fault) = owner.release(&context) {
                // Later owners keep their backing but receive no kernel reference
                // decrement.
                return self.release_fault(fault);
            }
        }
        SvcOutcome::Returned(reply)
    }
    pub(super) fn svc_cleanup(&self, owner: OwnedObject, original: OperationError) -> SvcOutcome {
        let context = self.owner_retirement_context();
        match owner.release(&context) {
            Ok(()) => SvcOutcome::from(Err(original)),
            Err(fault) => self.release_fault(fault),
        }
    }
    fn release_fault(&self, fault: crate::KernelRetirementFault) -> SvcOutcome {
        if self.execution_stopping()
            && matches!(
                &fault,
                crate::KernelRetirementFault::Process(crate::ProcessError::Kernel(
                    crate::KernelError::ThreadTerminating
                ))
            )
        {
            SvcOutcome::Stopped
        } else {
            SvcOutcome::from(Err(fault.into()))
        }
    }
}
