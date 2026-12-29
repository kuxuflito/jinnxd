//! Program stages shared by guest functions and generated IR functions.
use super::*;

impl ShaderIrProgram {
    pub(super) fn graphs(&self) -> impl Iterator<Item = &SsaGraph> + Clone {
        self.functions.iter().map(|function| &function.graph)
    }
    pub(super) fn structure(
        &self,
        host: &HostCapabilities,
        workgroup: exited_invocations::Workgroup,
    ) -> Result<Vec<structured_program::StructuredFunction>, ShaderError> {
        self.functions
            .iter()
            .enumerate()
            .map(|(index, function)| {
                let graph = &function.graph;
                let locals: Vec<_> = graph
                    .graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .flat_map(|operation| &operation.destinations)
                    .filter_map(|value| {
                        if let Value::Local(local) = value {
                            Some(*local)
                        } else {
                            None
                        }
                    })
                    .chain(graph.phis.iter().flatten().map(|phi| phi.destination))
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let types = double::local_types(graph, &locals, index, host.shader_float64)?;
                structured_program::structure(
                    graph,
                    types.into_iter().collect(),
                    &self.functions,
                    index,
                    workgroup,
                )
                .ok_or(ShaderError::UnsupportedControl(
                    "invalid structured program",
                ))
            })
            .collect()
    }
}
