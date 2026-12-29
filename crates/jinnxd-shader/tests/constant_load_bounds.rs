use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as capture;
use crate::{
    BindingAllocator, CompilationInput, CompileOptions, ComputeState, ResourceRegistry, Stage,
    StageCapture, spirv::compile_compute,
};
use rspirv::{
    dr::Operand,
    spirv::{Decoration, Op},
};
use std::collections::BTreeMap;

fn constant_load(size: u64, offset: u16, stored: u64) -> CompilationInput {
    constant_load_program(size, offset, stored, 0, 1)
}

/// An LDC from slot 7, indexed when `mode` is 2 or 3, under the bound
/// constant buffers `mask`.
fn constant_load_program(
    size: u64,
    offset: u16,
    stored: u64,
    mode: u64,
    mask: u32,
) -> CompilationInput {
    // Keep the selected LDC result live through a real shared-memory store.
    let load = 0xef90_0000_0000_0000
        | (size << 48)
        | 4
        | (255 << 8)
        | (7 << 16)
        | (u64::from(offset) << 20)
        | (mode << 44);
    let store = (0x3bd6u64 << 50) | (4 << 48) | stored | (255 << 8) | (7 << 16);
    let words = [0, load, store, 0xe300_0000_0007_000f];
    CompilationInput::compute(
        StageCapture::compute(
            crate::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 4,
            },
            constant::resources(mask),
        )
        .unwrap(),
        capture::host(32),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap()
}

/// A cached program compares a stage's constant buffer use only when an
/// indexed load read it during translation.
#[test]
fn indexed_constant_load_specializes_bound_buffers() {
    for (mode, queried) in [(0, false), (2, true)] {
        let input = constant_load_program(4, 0, 4, mode, 1 << 7);
        let other = constant_load_program(4, 0, 4, mode, 1 << 7 | 1);
        let shader = compile_compute(&input).unwrap();
        assert_eq!(shader.metadata().queries_constant_buffer_use, queried);
        let canonical = input.specialization_only(&shader);
        assert_eq!(
            canonical == other.specialization_only(&shader),
            !queried,
            "mode {mode}"
        );
        assert_eq!(
            input
                .successful_specialization(&shader)
                .unwrap()
                .matches(&other),
            !queried,
            "mode {mode}"
        );
        assert_eq!(
            canonical.stages()[0]
                .resources()
                .matches_constant_buffer_use(1),
            !queried,
            "mode {mode}"
        );
    }
}

/// An Ampere `LDC.IS` chooses its bank among the bound ones, so its
/// translation is specialized for their mask and not reused under another.
#[test]
fn ampere_segmented_constant_load_specializes_bound_buffers() {
    // `LDC.IS R2, c[0x0][R0]` and `EXIT`, as nvdisasm 12.9 reads them.
    let words = [
        0x0000_0000_0002_7b82,
        0x0032_1e00_0000_8800,
        0x0000_0000_0000_794d,
        0x000f_c800_0380_0000,
    ];
    let program = |mask| {
        CompilationInput::compute(
            StageCapture::compute(
                crate::ShaderIsa::Ampere,
                &words,
                &[],
                ComputeState {
                    local_size: [1; 3],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 0,
                },
                constant::resources(mask),
            )
            .unwrap(),
            capture::host(32),
            constant::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: crate::blocks::BufferForm::Descriptors,
                address_translation: crate::AddressTranslation::Tables,
                task_stage: crate::TaskStage::Native,
            },
        )
        .unwrap()
    };
    let input = program(1 << 7);
    let shader = compile_compute(&input).unwrap();
    assert!(shader.metadata().queries_constant_buffer_use);
    assert!(
        !input
            .successful_specialization(&shader)
            .unwrap()
            .matches(&program(1 << 7 | 1))
    );
}

#[test]
fn negative_ldc_offset_keeps_a_compilable_packed_constant_load() {
    let shader = compile_compute(&constant_load(4, 0xfffc, 4)).unwrap();
    assert!(
        shader
            .metadata()
            .constant_buffers
            .iter()
            .any(|cb| cb.slot == 7)
    );
    spirv_val::validate("negative-ldc-packed-slot", shader.words());
    let descriptor = shader
        .metadata()
        .constant_buffers
        .iter()
        .find(|cb| cb.slot == 7)
        .unwrap();
    let module = rspirv::dr::load_words(shader.words()).unwrap();
    let constants = module
        .types_global_values
        .iter()
        .filter_map(|instruction| {
            if instruction.class.opcode == Op::Constant
                && let [Operand::LiteralBit32(value)] = instruction.operands.as_slice()
            {
                Some((instruction.result_id.unwrap(), *value))
            } else {
                None
            }
        })
        .collect::<BTreeMap<_, _>>();
    let decorated = |decoration, value| {
        module
            .annotations
            .iter()
            .filter_map(|instruction| match instruction.operands.as_slice() {
                [
                    Operand::IdRef(variable),
                    Operand::Decoration(kind),
                    Operand::LiteralBit32(actual),
                ] if instruction.class.opcode == Op::Decorate
                    && *kind == decoration
                    && *actual == value =>
                {
                    Some(*variable)
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let set = decorated(Decoration::DescriptorSet, descriptor.binding.set);
    let binding = decorated(Decoration::Binding, descriptor.binding.binding);
    let chain = module
        .all_inst_iter()
        .find(|instruction| {
            if instruction.class.opcode != Op::AccessChain {
                return false;
            }
            let [Operand::IdRef(base), indices @ ..] = instruction.operands.as_slice() else {
                return false;
            };
            set.contains(base)
                && binding.contains(base)
                && indices
                    .iter()
                    .map(|index| constants.get(&index.unwrap_id_ref()).copied())
                    .collect::<Vec<_>>()
                    == [Some(0), Some(33_554_431), Some(3)]
        })
        .expect("the folded offset must remain a direct access to CB7");
    assert!(
        module
            .all_inst_iter()
            .any(|instruction| instruction.class.opcode == Op::Load
                && instruction.operands.first() == Some(&Operand::IdRef(chain.result_id.unwrap())))
    );
}

#[test]
fn negative_paired_ldc_keeps_upper_word_in_next_slot() {
    let shader = compile_compute(&constant_load(5, 0xfffc, 5)).unwrap();
    assert!(
        shader
            .metadata()
            .constant_buffers
            .iter()
            .any(|cb| cb.slot == 8)
    );
    spirv_val::validate("paired-negative-ldc-upper", shader.words());
}

#[test]
fn in_range_ldc_keeps_its_original_slot() {
    let shader = compile_compute(&constant_load(4, 0, 4)).unwrap();
    assert!(
        shader
            .metadata()
            .constant_buffers
            .iter()
            .any(|cb| cb.slot == 0)
    );
    spirv_val::validate("in-range-ldc-control", shader.words());
}

#[test]
fn constant_operands_check_declarations_and_packing() {
    use crate::{
        cfg::{Block, ControlFlowGraph, Terminator},
        context::FunctionRegisters,
        ir::{MemorySpace, MemoryWidth, Opcode, Operation, Value},
        spirv::ShaderError,
        ssa::SsaGraph,
    };
    for (declared, word) in [(false, 0), (true, 0x0800_0000)] {
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![Operation {
                        opcode: Opcode::StoreMemory {
                            space: MemorySpace::Shared,
                            width: MemoryWidth::Word,
                        },
                        destinations: Box::new([]),
                        sources: Box::new([
                            Value::Constant(0),
                            Value::ConstantBuffer { slot: 7, word },
                        ]),
                    }],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        if declared {
            registry
                .constant_buffer(&mut BindingAllocator::new(constant::policy()), 7)
                .unwrap();
        }
        let result = emission::compute(
            &[graph],
            &[FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry,
            &constant_load(4, 0, 4),
        );
        assert!(
            matches!(
                result,
                Err(ShaderError::InvalidSsa {
                    reason: "undeclared or out-of-range constant buffer",
                    ..
                })
            ),
            "declared={declared}, word={word:#x}: {result:?}"
        );
    }
}
