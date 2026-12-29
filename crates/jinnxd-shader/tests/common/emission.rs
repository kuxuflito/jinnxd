use crate::{
    CompilationInput, HelperFunctionManager, ResourceRegistry,
    context::FunctionRegisters,
    spirv::{ComputeShader, ShaderError, prepare_compute_program},
    ssa::SsaGraph,
};

pub fn compute(
    graphs: &[SsaGraph],
    registers: &[FunctionRegisters],
    registry: ResourceRegistry,
    input: &CompilationInput,
) -> Result<ComputeShader, ShaderError> {
    let stage = input.stages()[0].stage();
    let program = HelperFunctionManager::new(
        graphs.len(),
        stage,
        crate::ampere::FragmentMovement::Shuffle,
    )
    .finish(graphs.to_vec(), registers.to_vec(), input.host())?;
    prepare_compute_program(
        program,
        registry,
        input,
        crate::ampere::SubgroupWidth::Reported,
        crate::stage_program::FloatModel::Host,
    )
    .and_then(|p| p.generate())
}
