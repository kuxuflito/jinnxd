use super::*;
pub(in crate::x86_64::compiler) fn observed(
    original: &CompiledGraph,
) -> Result<CompiledGraph, CompileError> {
    assert!(
        !original.plan.blocks.is_empty(),
        "native metadata is not allocated IR"
    );
    let mut plan = original.plan.clone();
    let mut epilogues = Vec::new();
    let mut accesses = Vec::new();
    let mut image = super::super::artifact::collect(|| {
        let (bytes, ranges, sites) =
            emit::tests::encode_with_metadata(&plan, original.abi, original.mode)?;
        epilogues = ranges;
        accesses = sites;
        Ok(bytes)
    })?;
    plan.epilogues = epilogues;
    plan.accesses = accesses;
    super::super::tests_helpers::rebind(&mut image, original.abi)?;
    let mut result = CompiledGraph::publish(
        original.entry,
        original.mode,
        original.abi,
        original.events.clone(),
        plan,
        image,
        Some(original.host_entry.clone()),
    )?;
    result.source = original.source.clone();
    Ok(result)
}
