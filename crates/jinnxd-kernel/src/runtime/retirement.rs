use super::*;
use crate::{
    references::{RetirementContext, RetirementResult},
    svc::{Signature, SvcOutcome},
};
#[cfg(test)]
#[path = "retirement_tests.rs"]
mod tests;

pub(super) struct ThreadRetirementTail {
    charge: Option<Arc<crate::ResourceReservation>>,
    owner: Option<crate::KernelReference>,
}
impl ThreadRetirementTail {
    pub(super) fn new(
        charge: Option<Arc<crate::ResourceReservation>>,
        owner: Option<crate::KernelReference>,
    ) -> Self {
        Self { charge, owner }
    }
    pub(super) fn finish(mut self, context: &RetirementContext) -> RetirementResult {
        // Freeing the thread's resources must finish nested Terminate before Destroy releases its
        // thread charge and creator reference.
        drop(self.charge.take());
        match self.owner.take() {
            Some(owner) => owner.release(context),
            None => Ok(()),
        }
    }
    pub(super) fn abandon(mut self) {
        if let Some(charge) = self.charge.take() {
            charge.detach_charge();
        }
        if let Some(owner) = self.owner.take() {
            owner.abandon();
        }
    }
}
impl Drop for ThreadRetirementTail {
    fn drop(&mut self) {
        if let Some(charge) = self.charge.take() {
            charge.detach_charge();
        }
        if let Some(owner) = self.owner.take() {
            owner.abandon();
        }
    }
}

impl Process {
    pub(crate) fn owner_retirement_context(&self) -> RetirementContext {
        match super::current::current() {
            Some(caller) => RetirementContext::guest(crate::RetirementCaller {
                core: caller
                    .slot
                    .identity
                    .scheduling
                    .current_core
                    .load(Ordering::Acquire),
                thread: caller.slot.clone(),
                process: caller.process.identity.clone(),
            }),
            None => RetirementContext::native(),
        }
    }
    pub(crate) fn svc_reply(
        &self,
        current: &Thread,
        outcome: SvcOutcome,
    ) -> Option<crate::SvcReply> {
        match outcome {
            SvcOutcome::Stopped => None,
            SvcOutcome::Returned(reply) => Some(reply),
            SvcOutcome::ExitThread => {
                self.exit_thread_with_identity(current.id, Some(current.identity.clone()));
                (!self.halt.is_present()).then_some(crate::SvcReply::default())
            }
            SvcOutcome::Halt(fault) => {
                if let crate::SvcFault::Process(ProcessError::Termination(halt)) = &fault
                    && self
                        .halt()
                        .as_ref()
                        .is_some_and(|old| Arc::ptr_eq(old, halt))
                {
                    return None;
                }
                drop(self.halt.replace(Arc::new(ProcessHalt::Svc(fault))));
                None
            }
        }
    }
    #[expect(
        unsafe_code,
        reason = "the native SVC caller owns architectural ABI stores until dispatch returns"
    )]
    pub(crate) fn complete_svc(&self, current: &Thread, signature: Signature, outcome: SvcOutcome) {
        if let Some(reply) = self.svc_reply(current, outcome) {
            // SAFETY: Native dispatch owns this record. ABI stores finish
            // before generated code reloads or another callback can run.
            unsafe {
                current
                    .context
                    .with(|context| crate::svc::complete(&mut context.state, signature, reply))
            };
        }
    }
}
