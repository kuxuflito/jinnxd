use super::*;

type FixtureBody = (
    Vec<u8>,
    Vec<unwind::Epilogue>,
    Vec<jinnxd_memory::NativeMemoryAccess>,
);

pub(in crate::x86_64::compiler::graph) fn encode_with_epilogues(
    plan: &Plan,
    abi: Abi,
    mode: ExecutionMode,
) -> Result<(Vec<u8>, Vec<unwind::Epilogue>), CompileError> {
    let (bytes, epilogues, _) = encode_with_metadata(plan, abi, mode)?;
    Ok((bytes, epilogues))
}

/// Publication fixtures retain regenerated access spans alongside their new body.
pub(in crate::x86_64::compiler::graph) fn encode_with_metadata(
    plan: &Plan,
    abi: Abi,
    mode: ExecutionMode,
) -> Result<FixtureBody, CompileError> {
    let mut accesses = Vec::new();
    let (bytes, epilogues) = encode_body(plan, abi, mode, None, &mut accesses)?;
    Ok((bytes, epilogues, accesses))
}
