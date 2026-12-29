use super::*;

pub(super) fn declare<'a>(
    b: &mut Builder,
    function: u32,
    graphs: impl Iterator<Item = &'a SsaGraph>,
    enabled: bool,
) -> bool {
    let used = enabled
        && graphs
            .flat_map(|graph| &graph.graph.blocks)
            .flat_map(|block| &block.operations)
            .any(|operation| {
                matches!(
                    operation.opcode,
                    Opcode::InterlockBegin | Opcode::InterlockEnd
                )
            });
    if used {
        b.capability(spv::Capability::FragmentShaderPixelInterlockEXT);
        b.extension("SPV_EXT_fragment_shader_interlock");
        b.execution_mode(function, spv::ExecutionMode::PixelInterlockOrderedEXT, []);
    }
    used
}

pub(super) fn emit(b: &mut Builder, opcode: Opcode, enabled: bool) {
    if enabled {
        if opcode == Opcode::InterlockBegin {
            b.begin_invocation_interlock_ext().unwrap();
        } else {
            b.end_invocation_interlock_ext().unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::{Block, ControlFlowGraph};
    use crate::ir::Operation;

    #[test]
    fn ordered_fragment_region_follows_the_captured_host_policy() {
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: [Opcode::InterlockBegin, Opcode::InterlockEnd]
                        .into_iter()
                        .map(|opcode| Operation {
                            opcode,
                            sources: Box::new([]),
                            destinations: Box::new([]),
                        })
                        .collect(),
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        for enabled in [false, true] {
            let mut b = Builder::new();
            b.set_version(1, 3);
            b.capability(spv::Capability::Shader);
            b.memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
            let void = b.type_void();
            let ty = b.type_function(void, []);
            let function = b.id();
            assert_eq!(
                declare(&mut b, function, std::iter::once(&graph), enabled),
                enabled
            );
            b.begin_function(void, Some(function), spv::FunctionControl::NONE, ty)
                .unwrap();
            b.begin_block(None).unwrap();
            for operation in &graph.graph.blocks[0].operations {
                emit(&mut b, operation.opcode, enabled);
            }
            b.ret().unwrap();
            b.end_function().unwrap();
            b.entry_point(spv::ExecutionModel::Fragment, function, "main", []);
            b.execution_mode(function, spv::ExecutionMode::OriginUpperLeft, []);
            let module = b.module();
            let operations: Vec<_> = module
                .all_inst_iter()
                .map(|instruction| instruction.class.opcode)
                .collect();
            assert_eq!(
                operations
                    .iter()
                    .filter(|&&op| op == spv::Op::BeginInvocationInterlockEXT)
                    .count(),
                usize::from(enabled)
            );
            assert_eq!(
                operations
                    .iter()
                    .filter(|&&op| op == spv::Op::EndInvocationInterlockEXT)
                    .count(),
                usize::from(enabled)
            );
            assert_eq!(module.extensions.len(), usize::from(enabled));
            assert_eq!(module.execution_modes.len(), 1 + usize::from(enabled));
            if let Some(validator) = std::env::var_os("SPIRV_VAL") {
                let path = std::env::temp_dir()
                    .join(format!("interlock-{}-{enabled}.spv", std::process::id()));
                let bytes: Vec<_> = module
                    .assemble()
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                std::fs::write(&path, bytes).unwrap();
                let output = std::process::Command::new(validator)
                    .arg("--target-env")
                    .arg("vulkan1.1")
                    .arg(&path)
                    .output()
                    .unwrap();
                std::fs::remove_file(path).unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
    }
}
