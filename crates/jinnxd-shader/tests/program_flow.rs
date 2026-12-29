use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::{
    CompilationInput, CompileOptions, ComputeState, ResourceCapture, ShaderIsa, StageCapture,
    spirv::{compile_compute, compile_graphics},
};
use rspirv::{dr::load_words, spirv as spv};

#[test]
fn forward_brx_jump_table_emits_no_loops() {
    // 5-way forward BRX switch whose cases converge at an exit block.
    // Scheduling words sit at 32-byte boundaries (every 4th u64 word).
    let brx_addr = 40u64;
    let base = brx_addr + 8;
    let mov = |reg: u8, val: u32| 0x0100_0000_0007_f000 | (u64::from(val) << 20) | u64::from(reg);
    let bra = |addr: u64, target: u64| {
        0xe240_0000_0007_000f | ((target.wrapping_sub(addr + 8) & 0xff_ffff) << 20)
    };
    let exit = 0xe300_0000_0007_000f;
    // Cases start at 48, 72, 88, 112, and 136; case 2 spans packet 2 (88) into
    // packet 3 (104), and packet 5 ends at EXIT (176).
    let merge = 168u64;
    let words = [
        // 0..32: setup index in R0 and branch via CB1[16..36]
        0,
        0x3820_0380_0047_0000, // IMNMX.I32 R0, R2, 4 -> clamp to 0..=4 (5 cases)
        0x3848_0000_0027_0000, // SHL R0, R0, 2
        0xef90_0010_0107_0000, // LDC R0, c[0x1][R0 + 0x10]
        // 32..64
        0,
        0xe250_0000_0007_000f, // BRX R0 + 0 (addr 40, base = 48)
        mov(1, 1),             // case 0 @ 48
        bra(56, merge),        // -> merge @ 168
        // 64..96
        0,
        mov(1, 2),      // case 1 @ 72
        bra(80, merge), // -> merge @ 168
        mov(1, 3),      // case 2 @ 88
        // 96..128
        0,
        bra(104, merge), // -> merge @ 168
        mov(1, 4),       // case 3 @ 112
        bra(120, merge), // -> merge @ 168
        // 128..160
        0,
        mov(1, 5),             // case 4 @ 136
        bra(144, merge),       // -> merge @ 168
        0x50b0_0000_0007_0f00, // NOP
        // 160..192
        0,
        mov(2, 99), // merge @ 168
        exit,       // @ 176
    ];
    let mut cb1 = vec![0u8; 36];
    for (i, target) in [48u64, 72, 88, 112, 136].into_iter().enumerate() {
        let rel = (target - base) as u32;
        cb1[16 + i * 4..20 + i * 4].copy_from_slice(&rel.to_le_bytes());
    }
    let stage = StageCapture::compute(
        ShaderIsa::Maxwell,
        &words,
        &cb1,
        ComputeState {
            local_size: [1, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        ResourceCapture::static_prewarm(false),
    )
    .unwrap();
    let input = CompilationInput::compute(
        stage,
        system::host(32),
        crate::tests::common::constant_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let shader = compile_compute(&input).unwrap();
    let module = load_words(shader.words()).unwrap();
    let loops = module
        .all_inst_iter()
        .filter(|inst| inst.class.opcode == spv::Op::LoopMerge)
        .count();
    assert_eq!(loops, 0, "forward BRX table produced loop merges");
}

#[test]
fn multi_target_reconvergence_and_branch_tables_compile() {
    compile_records(
        "SHADER_FLOW_REFERENCE",
        "shader-program-flow-spirv.jsonl",
        8,
    );
}

#[test]
fn push_pop_predication_and_coherent_table_fallback_compile() {
    compile_records(
        "SHADER_FLOW_REVIEW_REFERENCE",
        "shader-program-flow-review-spirv.jsonl",
        13,
    );
}

fn compile_records(environment: &str, fixture: &str, expected_count: usize) {
    let path = std::env::var_os(environment).map_or_else(
        || {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(fixture)
        },
        std::path::PathBuf::from,
    );
    let records = std::fs::read_to_string(path).unwrap();
    let mut count = 0;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        assert!(
            record["error"].is_null(),
            "{id}: recorded translation failed"
        );
        let captured = capture::recorded(input, system::host(32));
        let unchanged = captured.clone();
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(captured, unchanged, "{id}: capture changed");
        assert_eq!(
            program.stages().len(),
            record["stages"].as_array().unwrap().len(),
            "{id}: stage count"
        );
        for (actual, recorded) in program
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            let buffers: Vec<_> = actual
                .metadata()
                .constant_buffers
                .iter()
                .map(|buffer| {
                    serde_json::json!({"set":buffer.binding.set,"binding":buffer.binding.binding,"slot":buffer.slot})
                })
                .collect();
            assert_eq!(
                serde_json::json!(buffers),
                recorded["constant_buffers"],
                "{id}"
            );
            let storage: Vec<_> = actual
                .metadata()
                .storage_buffers
                .iter()
                .map(|buffer| {
                    serde_json::json!({"set":buffer.binding.set,"binding":buffer.binding.binding,
                    "slot":buffer.slot,"constant_buffer_slot":buffer.constant_buffer_slot,
                    "constant_buffer_offset":buffer.constant_buffer_offset,"write":buffer.write})
                })
                .collect();
            assert_eq!(
                serde_json::json!(storage),
                recorded["storage_buffers"],
                "{id}: storage registration"
            );
        }
        count += 1;
    }
    assert_eq!(count, expected_count);
}
