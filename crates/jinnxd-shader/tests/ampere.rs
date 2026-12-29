use crate::tests::common::{ampere_capture as capture, system_capture};
use crate::{
    DiscoveryError, ShaderIsa,
    spirv::{ShaderError, compile_compute},
};

#[test]
fn ampere_rejects_unsupported_fields_and_partial_code() {
    let input = |words: &[u64]| capture::input(system_capture::host(32), ShaderIsa::Ampere, words);
    let mut words = capture::STORE;
    // Strong memory ordering is unsupported.
    words[7] |= 1 << 13;
    assert!(
        matches!(compile_compute(&input(&words)), Err(ShaderError::UnsupportedInstruction {
        isa: ShaderIsa::Ampere, address: 48, words: rejected,
    }) if rejected == [words[6], words[7]])
    );
    let mut scheduling = capture::STORE;
    scheduling[1] |= 31 << 41;
    assert!(matches!(
        compile_compute(&input(&scheduling)),
        Err(ShaderError::UnsupportedInstruction { address: 0, words, .. })
            if words == [scheduling[0], scheduling[1]]
    ));
    // F2F.F16.F64 R4, R4 would round twice through single precision.
    let mut narrowing = capture::STORE;
    narrowing[..2].copy_from_slice(&[0x0000_0004_0004_7310, 0x000e_2400_0030_0800]);
    assert!(matches!(
        compile_compute(&input(&narrowing)),
        Err(ShaderError::UnsupportedInstruction { address: 0, words, .. })
            if words == [narrowing[0], narrowing[1]]
    ));
    assert!(matches!(
        compile_compute(&input(&capture::STORE[..9])),
        Err(ShaderError::Discovery(DiscoveryError::MissingCode(72)))
    ));
}

#[test]
fn ampere_root_tables_bind_after_constant_buffers() {
    use crate::tests::common::graphics_capture;
    use crate::{BindingPolicy, ReservedBindings, ResourceCapture, Stage, StageCapture};
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    let stage = |dword0: u64, code: &[[u64; 2]]| {
        let mut words = vec![0; 16];
        words[0] = dword0;
        words.extend(code.iter().flatten());
        let feedback = crate::TransformFeedback::Disabled;
        let resources = ResourceCapture::capture(0, false, &[None; 18], 0, 0, &[], feedback);
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            &[],
            graphics_capture::state(),
            resources.unwrap(),
        )
        .unwrap()
    };
    // MOV R0, c[0x19][0x8]; AST a[0x70], R0: root table 1 to Position.x.
    let vertex = stage(
        (4 << 5) | (1 << 10) | 1,
        &[
            [(0x19 << 54) | (8 << 38) | 0x7a02, SCHEDULE | 0xf00],
            [0x0000_7000_ff00_7322, SCHEDULE | 0xff],
            EXIT,
        ],
    );
    let fragment = stage((5 << 10) | (4 << 5) | 2, &[EXIT]);
    let host = system_capture::host(32);
    let input = graphics_capture::group(host, vertex, fragment);
    let translated = crate::spirv::compile_graphics(&input).unwrap();
    let policy: BindingPolicy = graphics_capture::policy();
    let expected = policy
        .root_table(ReservedBindings::new(false, false), Stage::Vertex, 1)
        .unwrap();
    let buffers = &translated.stages()[0].metadata().constant_buffers;
    assert!(
        buffers
            .iter()
            .any(|buffer| buffer.slot == 25 && buffer.binding == expected),
        "{buffers:?}"
    );
}

/// Mario Kart World's graphics stages load their jump tables from bank 1,
/// bounded by `IMNMX.U32`. A conditional exit can fall through to the branch,
/// which keeps the bound and table load reachable.
#[test]
fn ampere_conditional_exit_keeps_jump_table_discovery() {
    use crate::tests::common::graphics_capture;
    use crate::{ResourceCapture, StageCapture};
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    let stage = |dword0: u64, code: &[[u64; 2]], table: &[u8]| {
        let mut words = vec![0; 16];
        words[0] = dword0;
        words.extend(code.iter().flatten());
        let feedback = crate::TransformFeedback::Disabled;
        // The game binds bank 1, which the table load reads.
        let mut lengths = [None; 18];
        lengths[1] = Some(0x1_0000);
        let resources = ResourceCapture::capture(0b10, false, &lengths, 0, 0, &[], feedback);
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            table,
            graphics_capture::state(),
            resources.unwrap(),
        )
        .unwrap()
    };
    let table: Vec<u8> = [0x60u32, 0x70]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let vertex = stage(
        (4 << 5) | (1 << 10) | 1,
        &[
            [0x0000_0002_ff07_7424, SCHEDULE | 0x078e_00ff], // IMAD.MOV.U32 R7, RZ, RZ, 0x2
            [0x0000_0001_0700_7817, SCHEDULE | 0x0380_0000], // IMNMX.U32 R0, R7, 0x1, PT
            [0x0000_0002_0005_7819, SCHEDULE | 0x06ff],      // SHF.L.U32 R5, R0, 0x2, RZ
            [0x0040_0000_0500_7b82, 0x000e_2200_0000_0800],  // LDC R0, c[0x1][R5]
            // LDG.E.STRONG.GPU R2, [R10.64+URZ], which discovery lowers to
            // find its destination; the unused result is dropped later.
            [0x0000_003f_0a02_7981, 0x000f_c800_0c1e_a900],
            [0x794d, 0x000f_ea00_0080_0000],                // EXIT P1
            [0xffff_ffa0_0000_7949, 0x000f_ea00_0383_ffff], // BRX R0 -0x60
            EXIT,
            EXIT,
        ],
        &table,
    );
    let fragment = stage((5 << 10) | (4 << 5) | 2, &[EXIT], &[]);
    let input = graphics_capture::group(system_capture::host(32), vertex, fragment);
    crate::spirv::compile_graphics(&input).unwrap();
}

/// Donkey Kong Bananza's effect fragment programs load the jump table
/// register before an `if` that rejoins ahead of the `BRX`. A jump into that
/// stretch from before the load would bypass it, and a write to the high
/// register of the pair other than the sign extension changes the target.
/// Other fragment programs of the game write the high register with an
/// `FMUL` between the load and the sign extension, which overwrites it.
#[test]
fn ampere_jump_table_load_reaches_branch_across_a_join() {
    use crate::tests::common::graphics_capture;
    use crate::{ResourceCapture, StageCapture};
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    const BOUND: [[u64; 2]; 3] = [
        [0x0000_0002_ff07_7424, SCHEDULE | 0x078e_00ff], // IMAD.MOV.U32 R7, RZ, RZ, 0x2
        [0x0000_0001_0700_7817, SCHEDULE | 0x0380_0000], // IMNMX.U32 R0, R7, 0x1, PT
        [0x0000_0002_0005_7819, SCHEDULE | 0x06ff],      // SHF.L.U32 R5, R0, 0x2, RZ
    ];
    const LOAD: [u64; 2] = [0x0040_0000_0500_7b82, 0x000e_2200_0000_0800]; // LDC R0, c[0x1][R5]
    const SKIP: [u64; 2] = [0x0000_0010_0000_1947, 0x000f_ea00_0380_0000]; // @P1 BRA +0x10
    const MOVE: [u64; 2] = [0x0000_0050_0002_7802, 0x000f_c800_0000_0f00]; // MOV R2, 0x50
    const SIGN: [u64; 2] = [0x0000_001f_ff01_7819, 0x001f_c800_0001_1400]; // SHF.R.S32.HI R1, RZ, 0x1f, R0
    const HIGH: [u64; 2] = [0x0000_0050_0001_7802, 0x000f_c800_0000_0f00]; // MOV R1, 0x50
    const BRANCH: [u64; 2] = [0xffff_ff90_0000_7949, 0x000f_ea00_0383_ffff]; // BRX R0 -0x70
    let stage = |dword0: u64, code: &[[u64; 2]], table: &[u8]| {
        let mut words = vec![0; 16];
        words[0] = dword0;
        words.extend(code.iter().flatten());
        let mut lengths = [None; 18];
        lengths[1] = Some(0x1_0000);
        let feedback = crate::TransformFeedback::Disabled;
        let resources = ResourceCapture::capture(0b10, false, &lengths, 0, 0, &[], feedback);
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            table,
            graphics_capture::state(),
            resources.unwrap(),
        )
        .unwrap()
    };
    let table: Vec<u8> = [0x70u32, 0x80]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let compile = |middle: &[[u64; 2]]| {
        let mut code = BOUND.to_vec();
        code.extend_from_slice(middle);
        code.extend([BRANCH, EXIT, EXIT]);
        let vertex = stage((4 << 5) | (1 << 10) | 1, &code, &table);
        let fragment = stage((5 << 10) | (4 << 5) | 2, &[EXIT], &[]);
        let host = system_capture::host(32);
        crate::spirv::compile_graphics(&graphics_capture::group(host, vertex, fragment))
    };
    compile(&[LOAD, SKIP, MOVE]).unwrap();
    compile(&[LOAD, SKIP, SIGN]).unwrap();
    compile(&[LOAD, HIGH, SIGN]).unwrap();
    let rejected: [&[[u64; 2]]; 3] = [
        &[SKIP, LOAD, MOVE],
        &[LOAD, SKIP, HIGH],
        &[LOAD, HIGH, SKIP, SIGN],
    ];
    for middle in rejected {
        let branch = 0x10 * (BOUND.len() + middle.len()) as u64;
        assert!(matches!(
            compile(middle),
            Err(ShaderError::UnsupportedInstruction { address, words, .. })
                if address == branch && words == BRANCH
        ));
    }
}

#[test]
fn ampere_guarded_call_leaves_loop_before_returning_call() {
    use crate::StageParameters;
    use crate::cfg::Terminator;
    use crate::ir::Value;

    let words = [
        [0x0000_0010_0000_0944, 0x000f_e200_03c0_0000], // @P0 CALL.REL.NOINC 0x20
        [0xffff_ffe0_0000_7947, 0x000f_ea00_0383_ffff], // BRA 0x00
        [0xffff_ffd0_0000_1947, 0x000f_ea00_0383_ffff], // @P1 BRA 0x00
        [0x0000_0050_0018_7802, 0x000f_c800_0000_0f00], // MOV R24, 0x50
        [0x0000_0010_0000_7944, 0x000f_e200_03c0_0000], // CALL.REL.NOINC 0x60
        [0x0000_0000_0000_794d, 0x000f_c800_0380_0000], // EXIT
        [0xffff_ff90_1800_7950, 0x000f_e200_03c3_ffff], // RET.REL.NODEC R24
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    let input = capture::input(system_capture::host(32), ShaderIsa::Ampere, &words);
    let stage = &input.stages()[0];
    let StageParameters::Compute(state) = stage.parameters() else {
        unreachable!();
    };
    let read = std::cell::Cell::new(false);
    let (assembled, ..) = crate::ampere::assemble(stage, input.host(), state, &read).unwrap();
    let blocks = &assembled.functions[0].graph.blocks;
    let Terminator::Branch {
        condition,
        when_true,
        when_false,
    } = blocks[0].terminator
    else {
        panic!("the guarded call leaves the loop through a branch");
    };
    assert_eq!(condition, Value::predicate(0));
    assert_eq!(blocks[when_false].terminator, Terminator::Jump(0));
    assert!(matches!(
        blocks[when_true].terminator,
        Terminator::Branch { condition, when_true: 0, .. } if condition == Value::predicate(1)
    ));
}

/// Mario Kart World's vertex stages store the variable pixel rate shading
/// table index at a[0x5c] for the rasterizer.
#[test]
fn ampere_vertex_palette_distinguishes_literals_from_uniforms() {
    use crate::tests::common::graphics_capture;
    use crate::{ResourceCapture, StageCapture};
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    let stage = |dword0: u64, code: &[[u64; 2]]| {
        let mut words = vec![0; 16];
        words[0] = dword0;
        words.extend(code.iter().flatten());
        let feedback = crate::TransformFeedback::Disabled;
        let resources = ResourceCapture::capture(0, false, &[None; 18], 0, 0, &[], feedback);
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            &[],
            graphics_capture::state(),
            resources.unwrap(),
        )
        .unwrap()
    };
    // IMAD.MOV.U32 R10, RZ, RZ, 4 and MOV R10, c[16][0x30].
    let literal = [0x0000_0004_ff0a_7424, SCHEDULE | 0x078e_00ff];
    let uniform = [
        (16 << 54) | (0x30 << 38) | (10 << 16) | 0x7a02,
        SCHEDULE | 0xf00,
    ];
    let store = [0x0000_5c0a_ff00_7322, 0x000f_e600_0000_00ff];
    for (source, expected) in [(literal, Some(4)), (uniform, None)] {
        let vertex = stage((4 << 5) | (1 << 10) | 1, &[source, store, EXIT]);
        let fragment = stage((5 << 10) | (4 << 5) | 2, &[EXIT]);
        let input = graphics_capture::group(system_capture::host(32), vertex, fragment);
        let program = crate::spirv::compile_graphics(&input).unwrap();
        let metadata = program.stages()[0].metadata();
        assert!(metadata.writes_shading_rate_index);
        assert_eq!(metadata.constant_shading_rate_index, expected);
    }
}

#[test]
fn ampere_shading_rate_phi_leaves_space_for_global_access() {
    use crate::tests::common::{constant_capture, graphics_capture};
    use crate::{CompilationInput, CompileOptions, StageCapture};

    let mut words = vec![
        0x000c_0481,
        0,
        0,
        0,
        0,
        0xc000_0000,
        0x0001_f080_0000_0000,
        0x70f0_3f00,
    ];
    words.resize(16, 0);
    words.extend(
        [
            [0x0000_8000_0000_7a11, 0x001f_c800_0780_20ff], // LEA R0, P0, R0, c[0][0x200], 4
            [0x0000_0000_0000_7381, 0x000e_a200_001e_a900], // LDG.E.STRONG.SM R0, [R0]
            [0x40a0_0000_010a_0820, 0x000f_e200_0041_0000], // @P0 FMUL.FTZ R10, R1, 5
            [0x0000_7008_ff00_0322, 0x0001_e200_0000_08ff], // @P0 AST.96 a[0x70], R8
            [0x0000_0002_0006_0802, 0x000f_e200_0000_0f00], // @P0 MOV R6, 2
            [0x0000_7000_ff00_7322, 0x0001_e800_0000_0cff], // AST.128 a[0x70], R0
            [0x0000_5c06_ff00_0322, 0x0001_e800_0000_00ff], // @P0 AST a[0x5c], R6
            [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
        ]
        .into_iter()
        .flatten(),
    );
    let vertex = StageCapture::graphics(
        ShaderIsa::Ampere,
        &words,
        &[],
        graphics_capture::state(),
        constant_capture::resources(1),
    )
    .unwrap();
    let input = CompilationInput::graphics(
        vec![vertex],
        None,
        system_capture::host(32),
        graphics_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: Some(2),
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let metadata = program.stages()[0].metadata();
    assert!(metadata.writes_shading_rate_index);
    assert_eq!(metadata.storage_buffers.len(), 1);
}

/// A strong global load races only with writes by its own draw: it is one
/// volatile word load when another stage stores to memory and a plain load
/// when no stage does.
#[test]
fn ampere_strong_loads_are_volatile_only_beside_a_writing_stage() {
    use crate::tests::common::{constant_capture, graphics_capture};
    use crate::{Stage, StageCapture};
    const EXIT: [u64; 2] = [0x794d, 0x000f_c800_0380_0000];
    // MOV R0, c[0][0]; MOV R1, c[0][4]
    const ADDRESS: [[u64; 2]; 2] = [
        [0x0000_0000_0000_7a02, 0x000f_c800_0000_0f00],
        [0x0000_0100_0001_7a02, 0x000f_c800_0000_0f00],
    ];
    // MOV R2, 0x12345678; STG.E [R0.64+URZ], R2
    const STORE: [[u64; 2]; 2] = [
        [0x1234_5678_0002_7802, 0x000f_c800_0000_0f00],
        [0x0000_0002_0000_7986, 0x000f_c800_0c10_093f],
    ];
    // LDG.E.STRONG.GPU R2, [R0.64+URZ]
    const STRONG_LOAD: [u64; 2] = [0x0000_003f_0002_7981, 0x000f_c800_0c1e_a900];
    // Header word 0 holds the version (bits 5..10), the stage (10..14) and
    // the kind (0..5); word 9 maps R0..R3 to the first color target.
    const VERSION: u64 = 4 << 5;
    const COLOR_TARGET_0: u64 = 0xf;
    let stage = |stage: Stage, code: &[[u64; 2]]| {
        let mut words = vec![0; 16];
        words[0] = VERSION
            | match stage {
                Stage::Vertex => (1 << 10) | 1,
                _ => (5 << 10) | 2,
            };
        if stage == Stage::Fragment {
            words[9] = COLOR_TARGET_0;
        }
        words.extend(code.iter().flatten());
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            &[],
            graphics_capture::state(),
            constant_capture::resources(1),
        )
        .unwrap()
    };
    let fragment = [ADDRESS[0], ADDRESS[1], STRONG_LOAD, EXIT];
    let fragment_volatile_loads = |vertex: &[[u64; 2]]| {
        let input = graphics_capture::group(
            system_capture::host(32),
            stage(Stage::Vertex, vertex),
            stage(Stage::Fragment, &fragment),
        );
        let program = crate::spirv::compile_graphics(&input).unwrap();
        let fragment = program
            .stages()
            .iter()
            .find(|stage| stage.stage() == Stage::Fragment)
            .unwrap();
        let [buffer] = fragment.metadata().storage_buffers.as_slice() else {
            panic!("the strong load reads one storage buffer");
        };
        assert!(!buffer.write);
        let module = rspirv::dr::load_words(fragment.words()).unwrap();
        assert!(
            module
                .all_inst_iter()
                .all(|instruction| instruction.class.opcode != rspirv::spirv::Op::AtomicLoad)
        );
        module
            .all_inst_iter()
            .filter(|instruction| {
                instruction.class.opcode == rspirv::spirv::Op::Load
                    && instruction.operands.iter().any(|operand| {
                        matches!(
                            operand,
                            rspirv::dr::Operand::MemoryAccess(access)
                                if access.contains(rspirv::spirv::MemoryAccess::VOLATILE)
                        )
                    })
            })
            .count()
    };
    assert_eq!(fragment_volatile_loads(&[EXIT]), 0);
    assert_eq!(
        fragment_volatile_loads(&[ADDRESS[0], ADDRESS[1], STORE[0], STORE[1], EXIT]),
        1
    );
}

/// The operations of a compute program of `instruction` and `EXIT`, in
/// block order: the path through them when every atomic attempt succeeds.
fn translate_one(instruction: [u64; 2]) -> Result<crate::ir::InstructionBody, ShaderError> {
    use crate::tests::common::constant_capture as constant;
    use crate::{ComputeState, StageCapture};
    const EXIT: [u64; 2] = [0x0000_0000_0000_794d, 0x000f_c800_0380_0000];
    let words = [instruction[0], instruction[1], EXIT[0], EXIT[1]];
    let state = ComputeState {
        local_size: [1; 3],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let capture = StageCapture::compute(
        ShaderIsa::Ampere,
        &words,
        &[],
        state,
        constant::resources(1),
    )
    .unwrap();
    let read = std::cell::Cell::new(false);
    let (program, ..) =
        crate::ampere::assemble(&capture, &system_capture::host(32), &state, &read)?;
    let operations = program.functions[0]
        .graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter().cloned())
        .collect();
    Ok(crate::ir::InstructionBody {
        address: 0,
        guard: crate::ir::Guard::Always,
        operations,
        warnings: Vec::new(),
    })
}

#[test]
fn ampere_uniform_constant_load_extends_the_selected_field() {
    use crate::ir::{Register, Value};
    use crate::tests::common::scalar;

    // ULDC.U8 UR6, c[0x4][0x3c + byte]; bits 73..76 select the size.
    const LOAD: [u64; 2] = [0x0100_0f00_0006_7ab9, 0x000f_e200_0000_0000];
    let [u8_size, s8_size, u16_size, s16_size] = [0u64, 1, 2, 3];
    let word = 0xefcd_ab89_u32;
    for (size, byte, expected) in [
        (u8_size, 0, 0x89),
        (u8_size, 1, 0xab),
        (u8_size, 2, 0xcd),
        (u8_size, 3, 0xef),
        (s8_size, 1, 0xffff_ffab),
        (u16_size, 2, 0xefcd),
        (s16_size, 0, 0xffff_ab89),
    ] {
        let mut body = translate_one([LOAD[0] | (byte << 38), LOAD[1] | (size << 9)]).unwrap();
        // Give the scalar evaluator an ordinary register slot for the uniform result.
        for destination in body
            .operations
            .iter_mut()
            .flat_map(|operation| operation.destinations.iter_mut())
        {
            if *destination == Value::Register(Register::Uniform(6)) {
                *destination = Value::gpr(6);
            }
        }
        let mut registers = [u32::MAX; 266];
        scalar::evaluate(&body, &mut registers, |slot, word_index| {
            assert_eq!((slot, word_index), (4, 0x3c / 4));
            word
        });
        assert_eq!(registers[6], expected, "size {size}, byte {byte}");
    }
}

#[test]
fn ampere_float_to_byte_pack_saturates_and_merges() {
    use crate::tests::common::scalar;
    const OPERATION: u64 = 0x0000_0027_2829_7243;
    // F2IP.U8.F32.NTZ R41, R40, R39, RZ, as Ocarina of Time encodes it;
    // the signed forms merge R38.
    const PACK: u64 = 0x000f_c400_0000_04ff;
    const SIGNED_TRUNCATE_HIGH: u64 = 0x000f_c400_0000_d526;
    const SIGNED_RECTIFIED: u64 = 0x000f_c400_0000_1c26;
    let cases = [
        (PACK, 300.0, 2.5, 0, 0x0000_ff02),
        (PACK, f32::NAN, 3.5, 0, 0x0000_0004),
        (PACK, -7.0, 254.5, 0, 0x0000_00fe),
        (SIGNED_TRUNCATE_HIGH, -1.9, 200.0, 0xabcd_1234, 0xabcd_ff7f),
        (SIGNED_RECTIFIED, -5.0, 100.7, 0xabcd_1234, 0x1234_0065),
    ];
    for (high, a, b, c, expected) in cases {
        let Ok(body) = translate_one([OPERATION, high]) else {
            panic!("F2IP {high:#x} is not translated");
        };
        let mut registers = [0; 266];
        registers[38] = c;
        registers[39] = f32::to_bits(b);
        registers[40] = f32::to_bits(a);
        scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
        assert_eq!(registers[41], expected, "F2IP {high:#x} of {a} and {b}");
    }
}

#[test]
fn ampere_cosine_of_many_revolutions_keeps_its_angle() {
    use crate::tests::common::scalar;
    // MUFU.COS R54, R2
    const COSINE: [u64; 2] = [0x0000_0002_0036_7308, 0x000f_e600_0000_0000];
    let body = translate_one(COSINE).unwrap();
    for (revolutions, expected) in [
        (800_000.25_f32, 0.0_f32),
        (-800_000.5, -1.0),
        (0.125, 0.5_f32.sqrt()),
    ] {
        let mut registers = [u32::MAX; 266];
        registers[2] = revolutions.to_bits();
        scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
        let cosine = f32::from_bits(registers[54]);
        assert!((cosine - expected).abs() < 1e-6, "{revolutions}: {cosine}");
    }
}

#[test]
fn ampere_float_atomic_add_flushes_denormals() {
    use crate::ir::Opcode;
    use crate::tests::common::scalar;
    // RED.E.ADD.F32.FTZ.RN.STRONG.GPU [UR4], R9, as Ocarina of Time
    // encodes it.
    const REDUCTION: [u64; 2] = [0x0000_0009_ff00_798e, 0x0021_e800_0c10_e704];
    // `ptxas` 12.9 output: RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R2.64+0x10], R6
    // and ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, R9, [R2.64+0x14], R6.
    const REGISTER_REDUCTION: [u64; 2] = [0x0000_1006_0200_798e, 0x0041_e800_0c10_e784];
    const ATOMIC: [u64; 2] = [0x0000_1406_0209_79a8, 0x000e_a200_081e_e7c4];
    assert!(translate_one(REDUCTION).is_ok());
    let cases = [
        (1.5f32.to_bits(), 2.25f32.to_bits(), 3.75f32.to_bits()),
        // A tie rounds to even.
        (1.0f32.to_bits(), 0x3380_0000, 1.0f32.to_bits()),
        // Denormal inputs are zero.
        (0x0040_0000, 0x0040_0000, 0),
        // A denormal result is zero of its sign.
        (0x8080_0001, 0x0080_0000, 0x8000_0000),
    ];
    for instruction in [REGISTER_REDUCTION, ATOMIC] {
        let body = translate_one(instruction).unwrap();
        for (old, operand, expected) in cases {
            let mut registers = [0; 266];
            registers[6] = operand;
            let mut stored = None;
            scalar::evaluate_with_memory(&body, &mut registers, |opcode, operands| match opcode {
                Opcode::AtomicGlobal { .. } => old,
                Opcode::CompareExchangeGlobal => {
                    assert_eq!(operands[2], old);
                    stored = Some(operands[3]);
                    old
                }
                _ => panic!("uncaptured memory {opcode:?}"),
            });
            assert_eq!(stored, Some(expected), "{old:#x} plus {operand:#x}");
            if instruction == ATOMIC {
                assert_eq!(registers[9], old);
            }
        }
    }
}

#[test]
fn ampere_jump_tables_find_bounds_past_thirty_two_instructions() {
    const NOP: [u64; 2] = [0x7918, 0x000f_c800_0000_0000];
    // The unsigned minimum with which Ocarina of Time's compute programs bound
    // a uniform index, and which `ptxas` 12.9 emits for `min.u32`.
    let uniform = [
        // UISETP.LT.U32.AND UP0, UPT, UR4, 0x6, UPT
        [0x0000_0006_0400_788c, 0x000f_c800_0bf0_1070],
        [0x0000_0006_0404_7887, 0x000f_c800_0800_0000], // USEL UR4, UR4, 0x6, UP0
        [0x0000_0002_0404_7899, 0x000f_d800_0800_063f], // USHF.L.U32 UR4, UR4, 2, URZ
        [0x0040_0000_0404_7abb, 0x000f_e200_0800_0800], // ULDC UR4, c[0x1][UR4]
        [0x0000_001f_3f05_7899, 0x000f_e200_0801_1404], // USHF.R.S32.HI UR5, URZ, 0x1f, UR4
    ];
    let ordinary = [
        [0x0000_0002_0405_7817, 0x000f_e200_0380_0000], // IMNMX.U32 R5, R4, 2, PT
        [0x0000_0002_0508_7819, 0x000f_e400_0000_06ff], // SHF.L.U32 R8, R5, 2, RZ
        [0x0040_0000_0802_7b82, 0x000e_2600_0000_0800], // LDC R2, c[0x1][R8]
        [0x0000_001f_ff03_7819, 0x001f_e200_0001_1402], // SHF.R.S32.HI R3, RZ, 0x1f, R2
    ];
    for (prefix, branch, entries) in [
        (
            &uniform[..],
            [0xffff_fde0_0400_7958, 0x000f_ea00_0b83_ffff],
            7,
        ),
        (
            &ordinary[..],
            [0xffff_fde0_0200_7949, 0x000f_ea00_0383_ffff],
            3,
        ),
    ] {
        let mut code = prefix.to_vec();
        code.resize(33, NOP);
        code.push(branch);
        assert_ampere_jump_table(&code, entries);
    }
}

#[test]
fn ampere_uniform_register_minimum_bounds_jump_table() {
    let code = [
        [0x0000_0004_0020_7882, 0x000f_c800_0000_0000], // UMOV UR32, 4
        [0x0140_af00_0021_7ab9, 0x000f_e200_0000_0800], // ULDC UR33, c[0x5][0x2bc]
        // UISETP.LT.U32.AND UP3, UPT, UR32, UR33, UPT
        [0x0000_0021_2000_728c, 0x000f_c800_0bf6_1070],
        [0x0000_0021_2020_7287, 0x000f_c800_0980_0000], // USEL UR32, UR32, UR33, UP3
        [0x0000_0002_2020_7899, 0x000f_d800_0800_063f], // USHF.L.U32 UR32, UR32, 2, URZ
        [0x0040_0000_2020_7abb, 0x000f_e200_0800_0800], // ULDC UR32, c[0x1][UR32]
        // USHF.R.S32.HI UR33, URZ, 0x1f, UR32
        [0x0000_001f_3f21_7899, 0x000f_e200_0801_1420],
        [0xffff_ff80_2000_7958, 0x000f_ea00_0b83_ffff], // BRXU UR32 -0x80
    ];
    assert_ampere_jump_table(&code, 5);
}

fn assert_ampere_jump_table(code: &[[u64; 2]], entries: u32) {
    use crate::ir::{Opcode, Value};
    use crate::tests::common::constant_capture as constant;
    use crate::{ComputeState, StageCapture};
    const EXIT: [u64; 2] = [0x794d, 0x000f_c800_0380_0000];
    let first_target = code.len() as u32 * 0x10;
    let targets: Vec<u32> = (0..entries)
        .map(|entry| first_target + entry * 0x10)
        .collect();
    let words: Vec<u64> = code
        .iter()
        .copied()
        .chain(std::iter::repeat_n(EXIT, entries as usize))
        .flatten()
        .collect();
    let table: Vec<u8> = targets
        .iter()
        .flat_map(|target| target.to_le_bytes())
        .collect();
    let state = ComputeState {
        local_size: [1; 3],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let capture = StageCapture::compute(
        ShaderIsa::Ampere,
        &words,
        &table,
        state,
        constant::resources(0b10_0010),
    )
    .unwrap();
    let read = std::cell::Cell::new(false);
    let (assembled, program, _) =
        crate::ampere::assemble(&capture, &system_capture::host(32), &state, &read).unwrap();
    let offsets: Vec<u32> = (0..entries).map(|entry| entry * 4).collect();
    assert_eq!(program.compiler_constant_offsets(), offsets);
    let selected: Vec<u32> = assembled.functions[0]
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(
            |operation| match (operation.opcode, operation.sources.as_ref()) {
                (Opcode::CompareEqual, [Value::Register(_), Value::Constant(target)]) => {
                    Some(*target)
                }
                _ => None,
            },
        )
        .collect();
    assert_eq!(selected, targets);
}

#[test]
fn ampere_half_multifunction_reads_and_packs_scalar_results() {
    use crate::tests::common::scalar;

    const LOG_HIGH: [u64; 2] = [0x5000_0002_0036_7308, 0x000f_e600_0000_0e00];
    const LOG_LOW: [u64; 2] = [0x4000_0003_0003_7308, 0x000e_3000_0000_0e00];
    const EXP_LOW: [u64; 2] = [0x0000_000b_003a_7308, 0x000f_e600_0000_0a00];
    const EXP_HIGH: [u64; 2] = [0x1000_000b_003a_7308, 0x000f_e600_0000_0a00];
    for (words, source, input, destination, expected) in [
        // LG2.F16 computes log2 of the absolute value of -8.0 and -0.5.
        (LOG_HIGH, 2, 0xc800_4000, 54, 0x4200),
        (LOG_LOW, 3, 0x4000_b800, 3, 0xbc00),
        // EX2.F16 raises two to -2.0 and 0.5.
        (EXP_LOW, 11, 0x3c00_c000, 58, 0x3400),
        (EXP_HIGH, 11, 0x3800_4000, 58, 0x3da8),
    ] {
        let body = translate_one(words).unwrap();
        let mut registers = [u32::MAX; 266];
        registers[source] = input;
        scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
        assert_eq!(registers[destination], expected);
    }
}

#[test]
fn ampere_half_predicate_set_reads_its_combine_field() {
    use crate::tests::common::scalar;
    // HSETP2.GT.OR P2, PT, R15.H0_H0, 0.1, 0.1, P1, as Ocarina of Time
    // encodes it: the OR combine sits in bits 64..72.
    const SET: [u64; 2] = [0x2e66_2e66_0f00_7434, 0x000f_da00_00f4_4820];
    const PREDICATE: usize = 255;
    let Ok(body) = translate_one(SET) else {
        panic!("HSETP2 with an OR combine is not translated");
    };
    // The high half is -1.0 and is ignored by the H0_H0 swizzle.
    for (low, accumulator, expected) in [
        (0x3800, 0, true),
        (0x0000, 0, false),
        (0x0000, u32::MAX, true),
    ] {
        let mut registers = [0; 266];
        registers[15] = 0xbc00_0000 | low;
        registers[PREDICATE + 1] = accumulator;
        scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
        let set = registers[PREDICATE + 2] != 0;
        assert_eq!(set, expected, "{low:#x} > 0.1 or P1 {accumulator:#x}");
    }
}

#[test]
fn ampere_dnz_zeroes_product_against_inf_and_nan() {
    use crate::tests::common::scalar;
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    // FMUL.DNZ R0, R1, R2 (base 0x020, form 1 -> 0x220, bit 76 = DNZ, scale 4 at bits 84..87).
    const FMUL_DNZ: [u64; 2] = [0x0000_0002_0100_7220, SCHEDULE | (4 << 20) | (1 << 12)];
    // FFMA.DNZ R0, R1, R2, R3 (base 0x023, form 1 -> 0x223, bit 76 = DNZ).
    const FFMA_DNZ: [u64; 2] = [0x0000_0002_0100_7223, SCHEDULE | (1 << 12) | 3];
    // HMUL2.DNZ R0, R1, R2 (base 0x032, form 1 -> 0x232, bit 76 = DNZ).
    const HMUL2_DNZ: [u64; 2] = [0x0000_0002_0100_7232, SCHEDULE | (1 << 12)];
    // HFMA2.DNZ R0, R1, R2, R3 (base 0x031, form 1 -> 0x231, bit 76 = DNZ).
    const HFMA2_DNZ: [u64; 2] = [0x0000_0002_0100_7231, SCHEDULE | (1 << 12) | 3];

    let fmul = translate_one(FMUL_DNZ).unwrap();
    for (a, b) in [
        (0.0f32.to_bits(), f32::INFINITY.to_bits()),
        ((-0.0f32).to_bits(), f32::NAN.to_bits()),
        (1u32, f32::NEG_INFINITY.to_bits()),
    ] {
        let mut registers = [0; 266];
        registers[1] = a;
        registers[2] = b;
        scalar::evaluate(&fmul, &mut registers, |_, _| unreachable!());
        assert_eq!(registers[0], 0);
    }

    let ffma = translate_one(FFMA_DNZ).unwrap();
    let mut registers = [0; 266];
    registers[1] = 0.0f32.to_bits();
    registers[2] = f32::INFINITY.to_bits();
    registers[3] = 3.5f32.to_bits();
    scalar::evaluate(&ffma, &mut registers, |_, _| unreachable!());
    assert_eq!(registers[0], 3.5f32.to_bits());

    // Half-precision: the low lane is zero or the smallest denormal times
    // +Inf, the high lane 2.0 * 3.0.
    let hmul = translate_one(HMUL2_DNZ).unwrap();
    for low in [0x0000, 0x0001] {
        let mut registers = [0; 266];
        registers[1] = 0x4000_0000 | low;
        registers[2] = 0x4200_7c00; // (+Inf, 3.0)
        scalar::evaluate(&hmul, &mut registers, |_, _| unreachable!());
        assert_eq!(registers[0], 0x4600_0000, "{low:#x}"); // (0.0, 6.0)
    }

    let hfma = translate_one(HFMA2_DNZ).unwrap();
    let mut registers = [0; 266];
    registers[1] = 0x4000_0000; // (0.0, 2.0)
    registers[2] = 0x4200_7e00; // (NaN, 3.0)
    registers[3] = 0x3c00_3c00; // (1.0, 1.0)
    scalar::evaluate(&hfma, &mut registers, |_, _| unreachable!());
    assert_eq!(registers[0], 0x4700_3c00); // (1.0, 7.0)
}

#[test]
fn ampere_stage_declares_its_agreed_denormal_mode() {
    use crate::tests::common::spirv_val;
    use rspirv::dr::Operand;
    use rspirv::spirv::ExecutionMode;

    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    // FADD.FTZ.SAT R2, R0, R1 (bit 80 = FTZ, bit 77 = SAT)
    const FADD_FTZ_SAT: [u64; 2] = [0x0000_0001_0002_7221, SCHEDULE | (1 << 16) | (1 << 13)];
    // FADD R2, R0, R1 (no FTZ)
    const FADD_NO_FTZ: [u64; 2] = [0x0000_0001_0002_7221, SCHEDULE];
    // FMNMX.FTZ R2, R2, R1, PT
    const FMNMX_FTZ: [u64; 2] = [0x0000_0001_0202_7209, SCHEDULE | (7 << 23) | (1 << 16)];
    // FFMA.FTZ R2, R0, R1, R2
    const FFMA_FTZ: [u64; 2] = [0x0000_0001_0002_7223, SCHEDULE | (1 << 16) | 2];

    let mut host = system_capture::host(32);
    host.float32_denorm_flush = true;
    host.float32_denorm_preserve = true;
    host.float32_signed_zero_inf_nan_preserve = true;

    let modes = |ops: &[[u64; 2]]| {
        let mut words = capture::STORE[..6].to_vec();
        words.extend(ops.iter().flatten().copied());
        words.extend_from_slice(&capture::STORE[6..]);
        let shader = compile_compute(&capture::input(host, ShaderIsa::Ampere, &words)).unwrap();
        spirv_val::validate("float32-controls", shader.words());
        let module = rspirv::dr::load_words(shader.words()).unwrap();
        [
            ExecutionMode::DenormFlushToZero,
            ExecutionMode::DenormPreserve,
            ExecutionMode::SignedZeroInfNanPreserve,
        ]
        .map(|mode| {
            module.execution_modes.iter().any(|inst| {
                inst.operands.get(1) == Some(&Operand::ExecutionMode(mode))
                    && inst.operands.get(2) == Some(&Operand::LiteralBit32(32))
            })
        })
    };
    // Flush, preserve, and signed zero, infinity and NaN preservation.
    assert_eq!(
        modes(&[FADD_FTZ_SAT, FMNMX_FTZ, FFMA_FTZ]),
        [true, false, true]
    );
    assert_eq!(modes(&[FADD_NO_FTZ]), [false, true, true]);
    assert_eq!(modes(&[FADD_FTZ_SAT, FADD_NO_FTZ]), [false, false, true]);
}

/// `@P0 EXIT; BAR.SYNC 0; STG; EXIT`: the console counts the exited
/// invocations as arrived at the barrier. The translation keeps every
/// invocation on the path to the barrier with one return after it, and skips
/// the store for the exited ones.
#[test]
fn exit_before_barrier_reaches_the_barrier() {
    use crate::tests::common::{spirv_depth, spirv_val};
    use rspirv::spirv::Op;
    // `@P0 EXIT` and `BAR.SYNC 0` with their scheduling words.
    const EXIT_IF_P0: [u64; 2] = [0x0000_0000_0000_094d, 0x000f_ea00_0380_0000];
    const BARRIER: [u64; 2] = [0x0000_0000_0000_7b1d, 0x000f_ec00_0000_0000];
    let mut words = capture::STORE[..6].to_vec();
    words.extend(EXIT_IF_P0);
    words.extend(BARRIER);
    words.extend_from_slice(&capture::STORE[6..]);
    let shader = compile_compute(&capture::input(
        system_capture::host(32),
        ShaderIsa::Ampere,
        &words,
    ))
    .unwrap();
    spirv_val::validate("exit-before-barrier", shader.words());
    let depths =
        spirv_depth::depths_of(shader.words(), &[Op::ControlBarrier, Op::Return, Op::Store]);
    let barrier = depths
        .iter()
        .position(|&(op, _)| op == Op::ControlBarrier)
        .unwrap();
    assert_eq!(depths[barrier].1, 0);
    assert_eq!(
        depths
            .iter()
            .filter(|&&(op, _)| op == Op::Return)
            .collect::<Vec<_>>(),
        [&(Op::Return, 0)]
    );
    assert!(depths[barrier..].iter().any(|&(op, _)| op == Op::Store));
    assert!(
        depths[barrier..]
            .iter()
            .all(|&(op, depth)| op != Op::Store || depth > 0),
        "{depths:?}"
    );
}
