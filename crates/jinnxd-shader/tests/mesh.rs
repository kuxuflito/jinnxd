//! Task and mesh programs through graphics translation.
use crate::MeshStage;
use crate::tests::common::mesh_graphics::*;
use crate::tests::common::{graphics_capture, spirv_val, system_capture};

/// The generic locations of `module`'s variables in `class`, each with
/// whether it is per primitive, in location order.
fn generic_interface(
    module: &rspirv::dr::Module,
    class: rspirv::spirv::StorageClass,
) -> Vec<(u32, bool)> {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Decoration, Op};
    let decoration = |id: u32, decoration: Decoration| {
        module.annotations.iter().find(|annotation| {
            annotation.operands[0].id_ref_any() == Some(id)
                && annotation.operands[1] == Operand::Decoration(decoration)
        })
    };
    let mut interface: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|global| {
            global.class.opcode == Op::Variable
                && global.operands[0] == Operand::StorageClass(class)
        })
        .filter_map(|variable| {
            let id = variable.result_id?;
            let location = decoration(id, Decoration::Location)?.operands[2].unwrap_literal_bit32();
            let per_primitive = decoration(id, Decoration::PerPrimitiveEXT).is_some();
            Some((location, per_primitive))
        })
        .collect();
    interface.sort_unstable();
    interface
}

/// A task program launching two mesh workgroups, each writing a triangle
/// with a position, its vertex indices, generic vector 2 per vertex and
/// generic vector 5 per primitive, translates to valid modules with and
/// without the task stage. The fragment stage reads its inputs 0 and 1, and
/// the mesh outputs take those locations, the second per primitive in both
/// stages.
#[test]
fn task_and_mesh_programs_reach_the_fragment_stage() {
    use rspirv::spirv::StorageClass;
    let state = mesh_state(graphics_capture::state(), 3, 32);
    let task = stage(
        &[TASK_HEADER],
        &[mov(0, 2), write(4, 0, WORD | ATTRIBUTES), EXIT],
        Some(MeshStage::Task),
        state.clone(),
    );
    // The output map enables generic vector 2's x component after the
    // position, and the pass-through header generic vector 5's.
    let vertex_outputs = POSITION_OUTPUTS | (1 << 56);
    let mut primitive_header = [0; crate::GRAPHICS_HEADER_WORDS];
    primitive_header[7] = 1 << 4;
    let mesh = |header: u64| {
        stage(
            &[header, 0, 0, 0, 0, 0, vertex_outputs],
            &[
                // ISBERD R1, [RZ]: the workgroup index.
                [
                    0x7923 | (1 << 16) | (0xff << 24),
                    SCHEDULE | WORD | ATTRIBUTES,
                ],
                write(0, 1, WORD | ATTRIBUTES),
                mov(0, 1f32.to_bits()),
                write(0x180, 0, WORD | ATTRIBUTES),
                // Vertex 0's generic line, then primitive 0's, after the
                // vertex groups.
                write(0x200, 0, WORD | ATTRIBUTES),
                write(0x280, 0, WORD | ATTRIBUTES),
                mov(2, 1),
                write(3, 2, WORD),
                write(5, 2, 0),
                mov(2, 2),
                write(6, 2, 0),
                EXIT,
            ],
            Some(MeshStage::Mesh {
                primitive_header: Some(primitive_header),
            }),
            state.clone(),
        )
    };
    // IPA R0, a[0x80] and IPA R1, a[0x90] into color target 0, the second
    // interpolated flat.
    let interpolate = |register: u64, offset: u64| {
        [
            0x0000_00ff_0000_7326 | (register << 16),
            SCHEDULE | 0x000e_0000 | (offset / 4),
        ]
    };
    let mut fragment_header = [0; 10];
    fragment_header[0] = (5 << 10) | (4 << 5) | 2;
    fragment_header[3] = 2 | (1 << 8);
    fragment_header[9] = 3;
    let fragment = || {
        stage(
            &fragment_header,
            &[interpolate(0, 0x80), interpolate(1, 0x90), EXIT],
            None,
            state.clone(),
        )
    };
    for (stages, compute_task) in [
        (vec![task.clone(), mesh(MESH_HEADER), fragment()], false),
        (vec![task, mesh(MESH_HEADER), fragment()], true),
        (vec![mesh(ALONE_MESH_HEADER), fragment()], false),
    ] {
        let input = if compute_task {
            compute_task_group(stages)
        } else {
            group(stages, system_capture::host(32), graphics_capture::policy())
        };
        let program = crate::spirv::compile_graphics(&input).unwrap();
        if let Some(task_compute) = program.task_as_compute() {
            spirv_val::validate("mesh-TaskAsCompute", task_compute.words());
        }
        for shader in program.stages() {
            spirv_val::validate(&format!("mesh-{:?}", shader.stage()), shader.words());
        }
        let [.., mesh, fragment] = program.stages() else {
            unreachable!();
        };
        let interface = |words: &[u32], class| {
            generic_interface(&rspirv::dr::load_words(words).unwrap(), class)
        };
        let linked = [(0, false), (1, true)];
        assert_eq!(interface(mesh.words(), StorageClass::Output), linked);
        assert_eq!(interface(fragment.words(), StorageClass::Input), linked);
    }
}

fn compute_task_group(stages: Vec<crate::StageCapture>) -> crate::CompilationInput {
    crate::CompilationInput::graphics(
        stages,
        None,
        system_capture::host(32),
        graphics_capture::policy(),
        crate::CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: Some(2),
            buffers: crate::blocks::BufferForm::Blocks(crate::blocks::PoolHeaps::within(
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
            )),
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Compute,
        },
    )
    .unwrap()
}

/// Translating a task+mesh pipeline with `TaskStage::Compute` emits a `GLCompute` task companion
/// and a mesh shader declaring `DrawParameters` and `BuiltIn::DrawIndex` for stored payloads.
#[test]
fn compute_task_stage_emits_compute_task_and_draw_index_mesh() {
    use rspirv::dr::Operand;
    use rspirv::spirv::{BuiltIn, Capability, Decoration, ExecutionModel, Op};
    let state = mesh_state(graphics_capture::state(), 3, 32);
    let task = stage(
        &[TASK_HEADER],
        &[mov(0, 2), write(4, 0, WORD | ATTRIBUTES), EXIT],
        Some(MeshStage::Task),
        state.clone(),
    );
    let mesh = stage(
        &[MESH_HEADER, 0, 0, 0, 0, 0, POSITION_OUTPUTS],
        &[EXIT],
        Some(MeshStage::Mesh {
            primitive_header: None,
        }),
        state.clone(),
    );
    let input = compute_task_group(vec![task, mesh, red_fragment(state)]);
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let task_compute = program
        .task_as_compute()
        .expect("compute task companion emitted");
    let task_module = rspirv::dr::load_words(task_compute.words()).unwrap();
    assert_eq!(
        task_module.entry_points[0].operands[0],
        Operand::ExecutionModel(ExecutionModel::GLCompute)
    );
    let mesh_shader = program
        .stages()
        .iter()
        .find(|shader| shader.stage() == crate::Stage::Mesh)
        .expect("mesh stage emitted");
    let mesh_module = rspirv::dr::load_words(mesh_shader.words()).unwrap();
    let has_draw_parameters = mesh_module.capabilities.iter().any(|inst| {
        inst.class.opcode == Op::Capability
            && inst.operands == [Operand::Capability(Capability::DrawParameters)]
    });
    assert!(
        has_draw_parameters,
        "mesh stage with stored task payloads must declare DrawParameters"
    );
    let has_draw_index = mesh_module.annotations.iter().any(|ann| {
        ann.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && ann.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::DrawIndex))
    });
    assert!(
        has_draw_index,
        "mesh stage with stored task payloads must declare BuiltIn::DrawIndex"
    );
}

/// A task program starts by storing a zero mesh workgroup count and
/// synchronizing the workgroup, before its own write of the count, so a
/// workgroup that returns without writing the count launches no mesh
/// workgroups.
#[test]
fn task_program_starts_with_no_mesh_workgroups() {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Op, StorageClass};
    let state = mesh_state(graphics_capture::state(), 3, 32);
    let task = stage(
        &[TASK_HEADER],
        &[mov(0, 2), write(4, 0, WORD | ATTRIBUTES), EXIT],
        Some(MeshStage::Task),
        state.clone(),
    );
    let mesh = stage(
        &[MESH_HEADER, 0, 0, 0, 0, 0, POSITION_OUTPUTS],
        &[EXIT],
        Some(MeshStage::Mesh {
            primitive_header: None,
        }),
        state.clone(),
    );
    let stages = vec![task, mesh, red_fragment(state)];
    let input = group(stages, system_capture::host(32), graphics_capture::policy());
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let task = rspirv::dr::load_words(program.stages()[0].words()).unwrap();
    let global = |id: &Operand| {
        let defines = |global: &&rspirv::dr::Instruction| global.result_id == id.id_ref_any();
        &task
            .types_global_values
            .iter()
            .find(defines)
            .unwrap()
            .operands
    };
    let entry = task.entry_points[0].operands[1].id_ref_any();
    let entry = task
        .functions
        .iter()
        .find(|function| function.def_id() == entry);
    let instructions: Vec<_> = entry
        .unwrap()
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .collect();
    let is_store = |instruction: &&rspirv::dr::Instruction| instruction.class.opcode == Op::Store;
    let first_store = instructions.iter().position(is_store).unwrap();
    let store = &instructions[first_store];
    let chain = instructions
        .iter()
        .find(|instruction| instruction.result_id == store.operands[0].id_ref_any());
    let chain = &chain.unwrap().operands;
    let payload = Operand::StorageClass(StorageClass::TaskPayloadWorkgroupEXT);
    assert_eq!(global(&chain[0])[0], payload);
    assert_eq!(global(&chain[1])[..], [Operand::LiteralBit32(1)]);
    assert_eq!(global(&store.operands[1])[..], [Operand::LiteralBit32(0)]);
    let mut later = instructions[first_store + 1..]
        .iter()
        .map(|instruction| instruction.class.opcode);
    let next = later.find(|opcode| matches!(opcode, Op::Store | Op::ControlBarrier));
    assert_eq!(next, Some(Op::ControlBarrier));
}

#[test]
fn task_program_reads_its_output_payload() {
    use crate::Stage;
    use crate::ampere::{Context, Program, StageContext};
    use crate::ir::{Guard, InstructionBody, MemorySpace, MemoryWidth, Opcode};
    use crate::stage_program::ConcurrentWrites;
    use crate::tests::common::{context, scalar};

    const PAYLOAD: u32 = 0x1234_5678;
    let task = stage(
        &[TASK_HEADER],
        &[
            mov(4, PAYLOAD),
            [0x0000_1004_ff00_7927, 0x000f_e800_0000_b800], // ISBEWR.O [0x10], R4
            [0x0000_1000_ff05_7923, 0x000e_2200_0000_b800], // ISBERD.O R5, [0x10]
            EXIT,
        ],
        Some(MeshStage::Task),
        mesh_state(graphics_capture::state(), 3, 32),
    );
    let host = system_capture::host(32);
    let discovery = Context {
        host: &host,
        resources: &task,
        stage: StageContext::Discovery,
    };
    let context = context::instruction_context(&task, &host);
    let assembled = Program::discover(&task, discovery, Stage::Task, 0)
        .unwrap()
        .assemble(Context {
            stage: StageContext::Graphics {
                context: &context,
                writes: ConcurrentWrites::Absent,
            },
            ..discovery
        })
        .unwrap();
    let body = InstructionBody {
        address: 0,
        guard: Guard::Always,
        operations: assembled.functions[0].graph.blocks[0].operations.clone(),
        warnings: Vec::new(),
    };
    let mut registers = [0; 266];
    let mut payload = 0;
    scalar::evaluate_with_memory(&body, &mut registers, |opcode, operands| match opcode {
        Opcode::StoreMemory {
            space: MemorySpace::TaskPayload,
            width: MemoryWidth::Word,
        } => {
            assert_eq!(operands[0], 4);
            payload = operands[1];
            0
        }
        Opcode::LoadMemory {
            space: MemorySpace::TaskPayload,
        } => {
            assert_eq!(operands, [4]);
            payload
        }
        _ => unreachable!(),
    });
    assert_eq!(registers[5], PAYLOAD);
}

#[test]
fn point_mesh_output_validates_as_points() {
    use rspirv::dr::Operand;
    use rspirv::spirv::ExecutionMode;

    let mut state = mesh_state(graphics_capture::state(), 32, 1);
    state.mesh.as_mut().unwrap().shader_a = 0x0004_0200;
    let mesh = stage(
        &[ALONE_MESH_HEADER, 0, 0, 0, 0, 0, POSITION_OUTPUTS],
        &[
            mov(0, 1),
            write(3, 0, WORD),
            write(4, 0xff, 0),
            write(0, 0xff, WORD | ATTRIBUTES),
            write(0x80, 0xff, WORD | ATTRIBUTES),
            write(0x100, 0xff, WORD | ATTRIBUTES),
            mov(1, 1f32.to_bits()),
            write(0x180, 1, WORD | ATTRIBUTES),
            EXIT,
        ],
        Some(MeshStage::Mesh {
            primitive_header: None,
        }),
        state,
    );
    let input = group(
        vec![mesh],
        system_capture::host(32),
        graphics_capture::policy(),
    );
    let compiled = crate::spirv::compile_graphics(&input).unwrap();
    let words = compiled.stages()[0].words();
    spirv_val::validate("mesh-points", words);
    let module = rspirv::dr::load_words(words).unwrap();
    assert!(module.execution_modes.iter().any(|mode| {
        mode.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::OutputPoints))
    }));
}

/// A mesh program whose threads store their vertex's position at
/// `(v >> 5) * 512 + ((v << 2) & 124)` plus the line, as titles compute it,
/// stores the outputs directly and has no attribute region in workgroup
/// memory; with the thread index alone as the address it keeps the staged
/// region. Both validate.
#[test]
fn mesh_attribute_stores_write_outputs_directly() {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Op, StorageClass};
    // ISBEWR [Raddress + offset], Rdata, a word in the attribute region.
    let write_at = |address: u64, offset: u64, data: u64| {
        [
            0x7927 | (address << 24) | (data << 32) | (offset << 40),
            SCHEDULE | (1 << 15) | WORD | ATTRIBUTES,
        ]
    };
    let ends = [
        mov(5, 1),
        write(3, 5, WORD),
        write(4, 0xff, 0),
        write(5, 5, 0),
        mov(5, 2),
        write(6, 5, 0),
        EXIT,
    ];
    let computed = [
        [0x0000_0000_0000_7919, 0x000e_2200_0000_2100], // S2R R0, SR_TID.X
        [0x0000_0005_ff01_7819, SCHEDULE | 0x0001_1600], // SHF.R.U32.HI R1, RZ, 0x5, R0
        [0x0000_0002_0002_7819, SCHEDULE | 0x06ff],     // SHF.L.U32 R2, R0, 0x2, RZ
        [0x0000_007c_0202_7812, SCHEDULE | 0x078e_c0ff], // LOP3.LUT R2, R2, 0x7c, RZ, 0xc0
        [0x0000_0200_0103_7824, SCHEDULE | 0x078e_0002], // IMAD R3, R1, 0x200, R2
    ];
    let workgroup_variables = |address: u64| {
        let mut code = computed.to_vec();
        code.push(mov(4, 1f32.to_bits()));
        code.extend([0, 0x80, 0x100, 0x180].map(|offset| write_at(address, offset, 4)));
        code.extend(ends);
        let state = mesh_state(graphics_capture::state(), 32, 32);
        let mesh = stage(
            &[ALONE_MESH_HEADER, 0, 0, 0, 0, 0, POSITION_OUTPUTS],
            &code,
            Some(MeshStage::Mesh {
                primitive_header: None,
            }),
            state.clone(),
        );
        let stages = vec![mesh, red_fragment(state)];
        let input = group(stages, system_capture::host(32), graphics_capture::policy());
        let program = crate::spirv::compile_graphics(&input).unwrap();
        let words = program.stages()[0].words();
        spirv_val::validate("mesh-attribute-stores", words);
        let module = rspirv::dr::load_words(words).unwrap();
        let workgroup = Operand::StorageClass(StorageClass::Workgroup);
        module
            .types_global_values
            .iter()
            .filter(|global| global.class.opcode == Op::Variable && global.operands[0] == workgroup)
            .count()
    };
    // The map region and the primitive count, then also the attribute region.
    assert_eq!(workgroup_variables(3), 2);
    assert_eq!(workgroup_variables(0), 3);
}
