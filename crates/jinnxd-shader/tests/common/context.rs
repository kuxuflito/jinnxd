use crate::{HostCapabilities, StageCapture, stage_program::InstructionContext};

pub fn instruction_context<'a>(
    stage: &'a StageCapture,
    host: &'a HostCapabilities,
) -> InstructionContext<'a> {
    InstructionContext::with_resources(stage, host, stage.resources())
}
