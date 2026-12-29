#[path = "../../jinnxd-shader/tests/common/ampere_capture.rs"]
mod ampere;
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/system_capture.rs"]
mod capture;
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/constant_capture.rs"]
mod constant;
#[path = "../../jinnxd-shader/tests/common/native_compute.rs"]
mod execution;
#[path = "../../jinnxd-shader/tests/common/float64_capture.rs"]
mod float64;
use execution::*;
use jinnxd_shader as shader;
use jinnxd_shader::spirv;
use jinnxd_shader::{CompilationInput, CompileOptions, ComputeState, StageCapture};
use jinnxd_vulkan::{Device, Instance, compute::*};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
const EXIT: u64 = 0xe300_0000_0007_000f;

fn movc(register: u8, word: u16) -> u64 {
    (0x1326 << 50) | u64::from(register) | (7 << 16) | (u64::from(word) << 20)
}
fn global(prefix: u64, size: u64, data: u8, address: u8, offset: u32) -> u64 {
    (prefix << 50)
        | (size << 48)
        | u64::from(data)
        | (u64::from(address) << 8)
        | (7 << 16)
        | (u64::from(offset) << 20)
}

fn assert_recorded_workgroup_layout_gap(words: &[u32]) {
    use rspirv::{dr::Operand, spirv::*};
    let module = rspirv::dr::load_words(words).unwrap();
    assert!(!module.capabilities.iter().any(|instruction| {
        instruction.operands
            == [Operand::Capability(
                Capability::WorkgroupMemoryExplicitLayoutKHR,
            )]
    }));
    // Vulkan forbids this explicit Workgroup layout without its capability.
    // Decode the violation directly; validator versions differ in coverage.
    assert!(module.types_global_values.iter().any(|variable| {
        if variable.class.opcode != Op::Variable
            || variable.operands.first() != Some(&Operand::StorageClass(StorageClass::Workgroup))
        {
            return false;
        }
        let pointer = module
            .types_global_values
            .iter()
            .find(|instruction| instruction.result_id == variable.result_type)
            .unwrap();
        let Operand::IdRef(array) = pointer.operands[1] else {
            return false;
        };
        module.annotations.iter().any(|annotation| {
            annotation.class.opcode == Op::Decorate
                && annotation.operands.first() == Some(&Operand::IdRef(array))
                && annotation.operands.get(1) == Some(&Operand::Decoration(Decoration::ArrayStride))
        })
    }));
}

fn emitted_source(input: CompilationInput, storage_bytes: u64) -> HostComputeSource {
    let emitted = spirv::compile_compute(&input).unwrap();
    validate(emitted.words());
    let metadata = emitted.metadata();
    let mut bindings: Vec<_> = metadata
        .constant_buffers
        .iter()
        .map(|descriptor| BufferDeclaration {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            min_size: 65_536,
            kind: BufferKind::Uniform,
            access: BufferAccess::Read,
        })
        .chain(
            metadata
                .storage_buffers
                .iter()
                .map(|descriptor| BufferDeclaration {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    min_size: storage_bytes,
                    kind: BufferKind::Storage,
                    access: if descriptor.write {
                        BufferAccess::ReadWrite
                    } else {
                        BufferAccess::Read
                    },
                }),
        )
        .collect();
    bindings.sort_by_key(|binding| (binding.set, binding.binding));
    assert!(
        metadata.textures.is_empty()
            && metadata.images.is_empty()
            && metadata.support_buffer.is_none()
    );
    let shader::StageParameters::Compute(state) = input.stages()[0].parameters() else {
        panic!("compute capture required");
    };
    // SAFETY: validated emission uses the captured local size and these buffer
    // declarations; each fixture supplies the ranges its shader accesses.
    unsafe {
        HostComputeSource::new(
            emitted.words().into(),
            state.local_size,
            ComputeLayout::new(bindings).unwrap(),
        )
    }
    .unwrap()
}

fn execute_source(
    device: Arc<Device>,
    queue: &mut jinnxd_vulkan::Queue,
    source: HostComputeSource,
    constants: &[(u32, u32)],
    storage: &[(u32, u32)],
    initial: &[u8],
    constant_bytes: &[u8],
) -> Vec<u32> {
    let mut consumer = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let output = consumer.create_buffer(initial).unwrap();
    let cb = consumer.create_buffer(constant_bytes).unwrap();
    let mut bindings: Vec<_> = constants
        .iter()
        .map(|&(set, binding)| BufferBinding {
            set,
            binding,
            buffer: cb.clone(),
            offset: 0,
            size: cb.size(),
        })
        .chain(storage.iter().map(|&(set, binding)| BufferBinding {
            set,
            binding,
            buffer: output.clone(),
            offset: 0,
            size: output.size(),
        }))
        .collect();
    bindings.sort_by_key(|binding| (binding.set, binding.binding));
    consumer
        .try_push(dispatch(source, bindings, output))
        .unwrap();
    let result = drain(&mut consumer, queue, 1).pop().unwrap();
    consumer.shutdown(queue).unwrap();
    result
}
fn record_bindings(record: &serde_json::Value, kind: &str) -> Vec<(u32, u32)> {
    record[kind]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            (
                d["set"].as_u64().unwrap() as u32,
                d["binding"].as_u64().unwrap() as u32,
            )
        })
        .collect()
}
fn reference_layout(record: &serde_json::Value) -> ComputeLayout {
    let mut declarations: Vec<_> = ["constant_buffers", "storage_buffers"]
        .into_iter()
        .flat_map(|kind| {
            record[kind]
                .as_array()
                .unwrap()
                .iter()
                .map(move |d| BufferDeclaration {
                    set: d["set"].as_u64().unwrap() as u32,
                    binding: d["binding"].as_u64().unwrap() as u32,
                    kind: if kind == "constant_buffers" {
                        BufferKind::Uniform
                    } else {
                        BufferKind::Storage
                    },
                    access: if d["write"].as_bool().unwrap_or(false) {
                        BufferAccess::ReadWrite
                    } else {
                        BufferAccess::Read
                    },
                    min_size: if kind == "constant_buffers" {
                        65_536
                    } else {
                        4
                    },
                })
        })
        .collect();
    declarations.sort_by_key(|d| (d.set, d.binding));
    ComputeLayout::new(declarations).unwrap()
}

/// The adapted form translates without Float64, so the device runs both forms.
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn native_and_adapted_fp64_match_recorded_bits() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    assert!(device.capabilities().shader_float64);
    let mut compared = 0;
    for native in [true, false] {
        let host = shader::HostCapabilities {
            shader_float64: native,
            ..device.capabilities().shader_host()
        };
        for record in float64::records()
            .filter(float64::valid)
            .filter(|record| record["input"]["shader_float64"].as_bool().unwrap() == native)
        {
            let captured = &record["input"];
            let name = captured["id"].as_str().unwrap();
            let input = float64::input(&record, host, constant::policy());
            let production =
                spirv::compile_compute(&input).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(production.metadata().uses_float64, native, "{name}");
            assert!(native || !declares_float64(production.words()), "{name}");
            validate(production.words());
            let reference: Vec<_> = record["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            validate(&reference);
            // The recorded module and descriptor declarations are validated; the
            // maintained dispatch supplies the captured CB and bounded storage.
            let reference = unsafe {
                HostComputeSource::new(reference.into(), [1; 3], reference_layout(&record))
            }
            .unwrap();
            let count = captured["storage_words"].as_u64().unwrap() as usize;
            let mut initial = vec![0xdeadbeefu32; count];
            initial[0] = 0x11223344;
            initial[count - 1] = 0x55667788;
            let initial: Vec<_> = initial.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut constants = vec![0; 65_536];
            for (index, word) in captured["cb_words"].as_array().unwrap().iter().enumerate() {
                constants[index * 4..index * 4 + 4]
                    .copy_from_slice(&(word.as_u64().unwrap() as u32).to_le_bytes());
            }
            if name == "fp64-fallback-finite-arithmetic-debug" {
                // Supply a nonzero addend for the finite-arithmetic case.
                constants[24..28].copy_from_slice(&0u32.to_le_bytes());
                constants[28..32].copy_from_slice(&0xbfe00000u32.to_le_bytes());
            }
            let rust = execute_source(
                device.clone(),
                &mut queue,
                emitted_source(input, initial.len() as u64),
                &production
                    .metadata()
                    .constant_buffers
                    .iter()
                    .map(|d| (d.binding.set, d.binding.binding))
                    .collect::<Vec<_>>(),
                &production
                    .metadata()
                    .storage_buffers
                    .iter()
                    .map(|d| (d.binding.set, d.binding.binding))
                    .collect::<Vec<_>>(),
                &initial,
                &constants,
            );
            let reference = execute_source(
                device.clone(),
                &mut queue,
                reference,
                &record_bindings(&record, "constant_buffers"),
                &record_bindings(&record, "storage_buffers"),
                &initial,
                &constants,
            );
            for (index, (&rust, &reference)) in rust.iter().zip(&reference).enumerate() {
                let undefined = match name {
                    "fp64-fallback-zero-debug" => (1..=4).contains(&index),
                    "fp64-fallback-subnormal-debug" => (1..=2).contains(&index),
                    _ => false,
                };
                if !undefined {
                    assert_eq!(rust, reference, "{name} word{index}");
                }
            }
            assert_eq!(
                (rust[0], rust[count - 1]),
                (0x11223344, 0x55667788),
                "{name} neighbors"
            );
            if name == "fp64-native-arithmetic" {
                let a = f64::from_bits(0x3ff0000000000001);
                let b = f64::from_bits(0x3feffffffffffffe);
                let fused = a.mul_add(b, -1.0).to_bits();
                let separate = (a * b - 1.0).to_bits();
                assert_ne!(fused, separate);
                // GLSL Fma does not require the CPU's single-round IEEE result.
                // Its output remains covered by the recorded-module comparison.
                assert_eq!(&rust[7..9], &[separate as u32, (separate >> 32) as u32]);
            }
            if name == "fp64-fallback-zero-debug" {
                assert_eq!(&rust[5..7], &[0, 0x80000000]);
            }
            compared += 1;
        }
    }
    assert_eq!(compared, 20);
    drop((queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

fn ldc(register: u8, offset: i16) -> u64 {
    // LDC.32 R<register>, c[0x0][RZ + offset]
    (0b1_1101_1111_0010 << 51)
        | (4 << 48)
        | (u64::from(offset as u16) << 20)
        | (7 << 16)
        | (255 << 8)
        | u64::from(register)
}
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn constant_cb_offsets_index_directly_without_range_checks() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let capture = input(
        device.capabilities().shader_host(),
        &[
            movc(2, 0),
            ldc(3, 8),
            ldc(4, 0x7ffc),
            global(0x3bb6, 4, 3, 2, 0),
            global(0x3bb6, 4, 4, 2, 4),
            EXIT,
        ],
        [1; 3],
        0,
    );
    let emitted = jinnxd_shader::spirv::compile_compute(&capture).unwrap();
    validate(emitted.words());
    // Both offsets are constants inside the 64 KiB block: their uniform
    // access chains take constant indices, with no range check before them.
    let module = rspirv::dr::load_words(emitted.words()).unwrap();
    let declared = |op| {
        module
            .types_global_values
            .iter()
            .filter(move |i| i.class.opcode == op)
    };
    let constants: Vec<_> = declared(rspirv::spirv::Op::Constant)
        .map(|i| i.result_id.unwrap())
        .collect();
    let uniform_pointers: Vec<_> = declared(rspirv::spirv::Op::TypePointer)
        .filter(|i| {
            i.operands[0] == rspirv::dr::Operand::StorageClass(rspirv::spirv::StorageClass::Uniform)
        })
        .map(|i| i.result_id.unwrap())
        .collect();
    let chains: Vec<_> = module
        .all_inst_iter()
        .filter(|i| {
            i.class.opcode == rspirv::spirv::Op::AccessChain
                && uniform_pointers.contains(&i.result_type.unwrap())
        })
        .collect();
    assert_eq!(chains.len(), 2);
    for chain in chains {
        assert!(
            chain.operands[1..]
                .iter()
                .all(|index| constants.contains(&index.unwrap_id_ref()))
        );
    }
    // No load is guarded by a comparison with the block length in words.
    let length = declared(rspirv::spirv::Op::Constant)
        .find(|i| i.operands[0] == rspirv::dr::Operand::LiteralBit32(16_384))
        .and_then(|i| i.result_id);
    assert!(!module.all_inst_iter().any(|i| {
        i.class.opcode == rspirv::spirv::Op::ULessThan
            && length.is_some_and(|length| i.operands[1] == rspirv::dr::Operand::IdRef(length))
    }));
    let source = emitted_source(capture, 16);
    let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let output = c.create_buffer(&[0xff; 16]).unwrap();
    let mut bytes = vec![0; 65_536];
    bytes[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&16u32.to_le_bytes());
    bytes[0x7ffc..0x8000].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let cb = c.create_buffer(&bytes).unwrap();
    let bindings = vec![
        BufferBinding {
            set: 0,
            binding: 1,
            buffer: cb,
            offset: 0,
            size: 65_536,
        },
        BufferBinding {
            set: 1,
            binding: 0,
            buffer: output.clone(),
            offset: 0,
            size: 16,
        },
    ];
    c.try_push(dispatch(source, bindings, output)).unwrap();
    assert_eq!(
        drain(&mut c, &mut queue, 1),
        vec![vec![16, 0x1234_5678, u32::MAX, u32::MAX]]
    );
    c.shutdown(&mut queue).unwrap();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn recorded_modules_and_production_maxwell_have_equal_readbacks() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let records = include_str!("../../../tests/fixtures/shader-production-spirv-reference.jsonl");
    let mut compared = std::collections::BTreeSet::new();
    let mut recording_gaps = Vec::new();
    let mut invalid_recording = Vec::new();
    for line in records
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-control-compute-spirv.jsonl").lines())
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let captured = &record["input"];
        let name = captured["id"].as_str().unwrap();
        let words: Vec<_> = captured["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| u64::from_str_radix(w.as_str().unwrap(), 16).unwrap())
            .collect();
        let memory = captured["local_memory_bytes"].as_u64().unwrap_or(0) as u32;
        let local = std::array::from_fn(|i| captured["local_size"][i].as_u64().unwrap() as u32);
        let capture = CompilationInput::compute(
            StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size: local,
                    local_memory_bytes: memory,
                    shared_memory_bytes: captured["shared_memory_bytes"].as_u64().unwrap_or(0)
                        as u32,
                },
                constant::resources(1),
            )
            .unwrap(),
            device.capabilities().shader_host(),
            constant::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let production = jinnxd_shader::spirv::compile_compute(&capture)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        validate(production.words());
        let expected = match name {
            "fp32-cb-storage" => 6.25f32.to_bits(),
            "integer-wrapping" => 1,
            "diamond-0" => 11,
            "diamond-1" => 22,
            "loop" => 3,
            "ordinary-call" => 11,
            "local-memory" | "shared-memory" => 17,
            "storage-subword-cas" => 0xbbccaa44,
            "control-nested-selection" | "control-returning-helper-barrier" => 11,
            "control-zero-trip-0" => 0,
            "control-zero-trip-3" => 3,
            "control-latch-exit" => 2,
            "control-shared-barrier" | "control-shared-barrier-36" => 22,
            _ => panic!("unknown case"),
        };
        let mut sources = vec![(
            emitted_source(capture, 8usize.max(local[0] as usize * 4) as u64),
            production
                .metadata()
                .constant_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding))
                .collect::<Vec<_>>(),
            production
                .metadata()
                .storage_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding))
                .collect::<Vec<_>>(),
        )];
        if name == "control-shared-barrier" {
            let reference: Vec<_> = record["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            assert_recorded_workgroup_layout_gap(&reference);
            invalid_recording.push(name.to_string());
        } else if record.get("error").is_none() {
            let reference: Vec<_> = record["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_u64().unwrap() as u32)
                .collect();
            validate(&reference);
            let constants = record_bindings(&record, "constant_buffers");
            let storage = record_bindings(&record, "storage_buffers");
            // These recorded modules are validated above, with explicit
            // captured descriptor declarations and maintained memory bounds.
            let reference = unsafe {
                HostComputeSource::new(reference.into(), local, reference_layout(&record))
            }
            .unwrap();
            sources.push((reference, constants, storage));
            compared.insert(name.to_string());
        } else {
            recording_gaps.push(name.to_string());
        }
        let mut outputs = Vec::new();
        for (source, constants, storage) in sources {
            let mut initial = vec![0; 8usize.max(local[0] as usize * 4)];
            initial[..4].copy_from_slice(&0x11223344u32.to_le_bytes());
            let mut bytes = vec![0; 65_536];
            bytes[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
            bytes[8..12].copy_from_slice(&2.5f32.to_bits().to_le_bytes());
            outputs.push(execute_source(
                device.clone(),
                &mut queue,
                source,
                &constants,
                &storage,
                &initial,
                &bytes,
            ));
        }
        assert_eq!(
            outputs[0][if name == "storage-subword-cas" { 1 } else { 0 }],
            expected,
            "{name}"
        );
        let expected_words: Option<&[u32]> = match name {
            "control-nested-selection" => Some(&[11, 22, 33, 22, 11, 22, 33, 22]),
            "control-shared-barrier" | "control-shared-barrier-36" => {
                Some(&[22, 11, 22, 11, 22, 11, 22, 11])
            }
            "control-returning-helper-barrier" => Some(&[11, 22, 11, 22, 11, 22, 11, 22]),
            "control-zero-trip-0" => Some(&[0, 0]),
            "control-zero-trip-3" => Some(&[3, 0]),
            "control-latch-exit" => Some(&[2, 3]),
            _ => None,
        };
        if let Some(expected) = expected_words {
            assert_eq!(
                outputs[0],
                expected,
                "{name} all invocation/edge values; reference {:?}",
                outputs.get(1)
            );
        }
        if outputs.len() == 2 {
            assert_eq!(outputs[0], outputs[1], "reference comparison {name}");
        }
    }
    for required in [
        "fp32-cb-storage",
        "integer-wrapping",
        "diamond-0",
        "diamond-1",
        "loop",
        "local-memory",
        "shared-memory",
        "control-nested-selection",
        "control-zero-trip-0",
        "control-zero-trip-3",
        "control-latch-exit",
        "control-shared-barrier-36",
    ] {
        assert!(
            compared.contains(required),
            "missing reference GPU behavior {required}"
        );
    }
    assert_eq!(
        recording_gaps,
        [
            "ordinary-call",
            "storage-subword-cas",
            "control-returning-helper-barrier"
        ]
    );
    assert_eq!(invalid_recording, ["control-shared-barrier"]);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn global_atomics_and_warp_ops_match_recorded_buffers() {
    let path = std::env::var_os("SHADER_INSTRUCTION_SPIRV_REFERENCE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/shader-instruction-spirv.jsonl")
        });
    let records = std::fs::read_to_string(path).expect("instruction reference recording");
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let mut compared = 0;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let captured = &record["input"];
        let name = captured["id"].as_str().unwrap();
        assert!(
            record.get("error").is_none(),
            "{name}: recorded instruction translation failed"
        );
        let words: Vec<_> = captured["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        let local =
            std::array::from_fn(|axis| captured["local_size"][axis].as_u64().unwrap() as u32);
        let input = CompilationInput::compute(
            StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size: local,
                    local_memory_bytes: captured["local_memory_bytes"].as_u64().unwrap_or(0) as u32,
                    shared_memory_bytes: captured["shared_memory_bytes"].as_u64().unwrap_or(0)
                        as u32,
                },
                constant::resources(1),
            )
            .unwrap(),
            host,
            constant::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let shader =
            spirv::compile_compute(&input).unwrap_or_else(|error| panic!("{name}: {error}"));
        let used_constant_buffers = shader
            .metadata()
            .constant_buffers
            .iter()
            .map(|d| (d.binding.set, d.binding.binding, d.slot))
            .collect::<Vec<_>>();
        let recorded_constant_buffers = record["constant_buffers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| {
                (
                    d["set"].as_u64().unwrap() as u32,
                    d["binding"].as_u64().unwrap() as u32,
                    u8::try_from(d["slot"].as_u64().unwrap()).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            used_constant_buffers, recorded_constant_buffers,
            "{name}: constant-buffer registration survives final AST omission"
        );
        validate(shader.words());
        assert!(shader.metadata().warnings.is_empty(), "{name}");
        let reference: Vec<_> = record["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect();
        validate(&reference);
        let reference =
            unsafe { HostComputeSource::new(reference.into(), local, reference_layout(&record)) }
                .unwrap();
        let mut expected = vec![0xdead_beef; 128];
        expected[0] = 0x8000_0000;
        let initial: Vec<_> = expected
            .iter()
            .flat_map(|word: &u32| word.to_le_bytes())
            .collect();
        let mut constants = vec![0; 65_536];
        if name.starts_with("atom-unused-cb-operands") {
            constants[32..36].copy_from_slice(&7u32.to_le_bytes());
        }
        let rust = execute_source(
            device.clone(),
            &mut queue,
            emitted_source(input, initial.len() as u64),
            &shader
                .metadata()
                .constant_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding))
                .collect::<Vec<_>>(),
            &shader
                .metadata()
                .storage_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding))
                .collect::<Vec<_>>(),
            &initial,
            &constants,
        );
        let reference = execute_source(
            device.clone(),
            &mut queue,
            reference,
            &record_bindings(&record, "constant_buffers"),
            &record_bindings(&record, "storage_buffers"),
            &initial,
            &constants,
        );
        assert_eq!(
            rust, reference,
            "{name}: complete Rust/reference storage readback"
        );
        if name.starts_with("atom-unused-cb-operands") {
            expected[0] = 0x8000_0007;
            expected[1] = 111;
            assert_eq!(
                rust, expected,
                "{name}: unused atomic result, CB data, and untouched words"
            );
        }
        if name.starts_with("shared-unused-atomic") {
            expected[0] = 44;
            assert_eq!(
                rust, expected,
                "{name}: initialized shared storage and untouched output words"
            );
        }
        if name.starts_with("atomic-") || name.starts_with("reduction-") {
            let fields: Vec<_> = name.split('-').collect();
            let operation: u32 = fields[1].parse().unwrap();
            let signed = fields.get(2) == Some(&"signed");
            expected[0] = match operation {
                0 | 6 | 7 => 0x8000_0001,
                1 if signed => 0x8000_0000,
                1 | 8 => 1,
                2 if signed => 1,
                2 => 0x8000_0000,
                5 => 0,
                _ => unreachable!(),
            };
            if name.starts_with("atomic-") {
                expected[1] = 0x8000_0000;
            }
            assert_eq!(
                rust, expected,
                "{name}: update, returned old word and untouched neighbors"
            );
        }
        if name.starts_with("warp-") {
            let size = host.subgroup_size;
            let full_mask = if size >= 32 {
                u32::MAX
            } else {
                (1u32 << size) - 1
            };
            for local in 0..32u32 {
                let lane = local % size;
                if name.starts_with("warp-vote-") {
                    expected[local as usize * 2] = full_mask;
                    expected[local as usize * 2 + 1] = 111;
                } else if let Some(special) = name.strip_prefix("warp-s2r-") {
                    let less = (1u32 << lane) - 1;
                    let equal = 1u32 << lane;
                    expected[local as usize] = match special.parse::<u32>().unwrap() {
                        0 => lane,
                        56 => equal,
                        57 => less,
                        58 => less | equal,
                        59 => full_mask & !(less | equal),
                        60 => full_mask & !less,
                        _ => unreachable!(),
                    };
                } else if let Some(mode) = name.strip_prefix("warp-shuffle-") {
                    let mode = mode.split('-').next().unwrap().parse::<u32>().unwrap();
                    expected[local as usize * 2] = match mode {
                        0 => local - lane + 1,
                        1 if lane != 0 => local - 1,
                        2 if lane < 3 => local + 1,
                        3 if lane <= 3 => local ^ 1,
                        _ => local,
                    };
                    let valid = match mode {
                        0 => true,
                        1 => lane != 0,
                        2 => lane < 3,
                        _ => lane <= 3,
                    };
                    expected[local as usize * 2 + 1] = if valid { 111 } else { 222 };
                } else if let Some(mask) = name.strip_prefix("warp-swizzle-") {
                    let mask = u32::from_str_radix(mask, 16).unwrap();
                    let index = (mask >> ((lane & 3) * 2)) & 3;
                    expected[local as usize] = [7f32, 3f32, -3f32, 5f32][index as usize].to_bits();
                }
            }
            assert_eq!(
                rust, expected,
                "{name}: lane result and untouched complete buffer"
            );
        }
        compared += 1;
    }
    let minimum = std::env::var("SHADER_INSTRUCTION_MIN_CASES")
        .map(|value| value.parse::<usize>().unwrap())
        .unwrap_or(40);
    assert!(compared >= minimum, "instruction corpus coverage");
    drop(queue);
    drop(device);
    drop(instance);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires carried-address recording, native shader objects and SPIRV_VAL"]
fn carried_global_bases_select_targets_and_preserve_buffers() {
    let path = std::env::var_os("SHADER_CARRIED_SPIRV_REFERENCE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/shader-carried-address-spirv.jsonl")
        });
    let records = std::fs::read_to_string(path).unwrap();
    let selected = std::env::var("SHADER_CARRIED_CASE").ok();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let mut compared = 0;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let captured = &record["input"];
        let id = captured["id"].as_str().unwrap();
        if selected.as_deref().is_some_and(|name| name != id) {
            continue;
        }
        assert!(record.get("error").is_none(), "{id}");
        let words = captured["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect::<Vec<_>>();
        let local =
            std::array::from_fn(|axis| captured["local_size"][axis].as_u64().unwrap() as u32);
        let input = CompilationInput::compute(
            StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size: local,
                    local_memory_bytes: captured["local_memory_bytes"].as_u64().unwrap_or(0) as u32,
                    shared_memory_bytes: captured["shared_memory_bytes"].as_u64().unwrap_or(0)
                        as u32,
                },
                constant::resources(1),
            )
            .unwrap(),
            device.capabilities().shader_host(),
            constant::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let shader = spirv::compile_compute(&input).unwrap_or_else(|error| panic!("{id}: {error}"));
        let recorded_warnings = record["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|warning| warning.as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            shader.metadata().warnings,
            recorded_warnings,
            "{id}: warnings"
        );
        validate(shader.words());
        let descriptors = shader
            .metadata()
            .storage_buffers
            .iter()
            .map(|d| {
                (
                    d.binding.set,
                    d.binding.binding,
                    d.constant_buffer_offset,
                    d.write,
                )
            })
            .collect::<Vec<_>>();
        let recorded_descriptors = record["storage_buffers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| {
                (
                    d["set"].as_u64().unwrap() as u32,
                    d["binding"].as_u64().unwrap() as u32,
                    u16::try_from(d["constant_buffer_offset"].as_u64().unwrap()).unwrap(),
                    d["write"].as_bool().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            descriptors, recorded_descriptors,
            "{id}: actual target registrations"
        );
        let constants = shader
            .metadata()
            .constant_buffers
            .iter()
            .map(|d| (d.binding.set, d.binding.binding))
            .collect::<Vec<_>>();
        let reference = record["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        validate(&reference);
        let reference_source =
            unsafe { HostComputeSource::new(reference.into(), local, reference_layout(&record)) }
                .unwrap();
        let mut cb = vec![0u8; 65_536];
        for (word, base) in [(0, 0x1000u32), (4, 0x1800u32), (8, 0x2000u32)] {
            cb[word * 4..word * 4 + 4].copy_from_slice(&base.to_le_bytes());
            cb[word * 4 + 8..word * 4 + 12].copy_from_slice(&512u32.to_le_bytes());
        }
        let atomic = id.contains("-atom-") || id.contains("-red-");
        let context = id.contains("repeated-condition") || id.contains("sole-defined");
        if context {
            cb[16..20].copy_from_slice(&0x1000u32.to_le_bytes());
            cb[8..12].copy_from_slice(&0u32.to_le_bytes());
        }
        let initial = descriptors
            .iter()
            .map(|&(_, _, word, _)| {
                let output = word == 8;
                let mut buffer = vec![
                    if output {
                        0xdead_beef
                    } else {
                        0xbad0_0000 | word as u32
                    };
                    128
                ];
                if !output {
                    buffer[0] = if atomic {
                        if word == 0 { 37 } else { 91 }
                    } else if word == 0 {
                        0x1122_3344
                    } else {
                        0xaabb_ccdd
                    };
                }
                buffer
            })
            .collect::<Vec<_>>();
        let execute = |source: HostComputeSource, queue: &mut jinnxd_vulkan::Queue, cb: &[u8]| {
            let mut consumer =
                ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
            let cb_buffer = consumer.create_buffer(cb).unwrap();
            let buffers = initial
                .iter()
                .map(|words| {
                    consumer
                        .create_buffer(
                            &words
                                .iter()
                                .flat_map(|word| word.to_le_bytes())
                                .collect::<Vec<_>>(),
                        )
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut bindings =
                constants
                    .iter()
                    .map(|&(set, binding)| BufferBinding {
                        set,
                        binding,
                        buffer: cb_buffer.clone(),
                        offset: 0,
                        size: cb_buffer.size(),
                    })
                    .chain(descriptors.iter().zip(&buffers).map(
                        |(&(set, binding, _, _), buffer)| BufferBinding {
                            set,
                            binding,
                            buffer: buffer.clone(),
                            offset: 0,
                            size: buffer.size(),
                        },
                    ))
                    .collect::<Vec<_>>();
            bindings.sort_by_key(|binding| (binding.set, binding.binding));
            let readbacks = buffers
                .iter()
                .map(|buffer| ReadbackRange {
                    size: buffer.size(),
                    offset: 0,
                    buffer: buffer.clone(),
                })
                .collect();
            consumer
                .try_push(ComputeOp::Dispatch(
                    Dispatch::new(source, [1; 3], bindings, readbacks).unwrap(),
                ))
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(20);
            let result = loop {
                consumer.poll(queue).unwrap();
                if let Some(result) = consumer.take_completed() {
                    break result;
                }
                assert!(
                    Instant::now() < deadline,
                    "carried-address completion watchdog"
                );
                std::thread::yield_now();
            };
            assert!(
                matches!(result.status, OperationStatus::Complete),
                "{id}: {:?}",
                result.status
            );
            let result = result
                .readbacks
                .iter()
                .map(|bytes| {
                    bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            consumer.shutdown(queue).unwrap();
            result
        };
        let reference = execute(reference_source.clone(), &mut queue, &cb);
        let rust = execute(emitted_source(input.clone(), 512), &mut queue, &cb);
        assert_eq!(rust, reference, "{id}: every input/output word");
        let mut expected = initial.clone();
        for ((_, _, word, _), buffer) in descriptors.iter().zip(&mut expected) {
            if *word == 8 {
                if id.contains("unused-marker") {
                    for (word, address) in [(0, 0x1000), (4, 0x1800)] {
                        buffer[word] = 111;
                        buffer[word + 1] = address;
                        buffer[word + 2] = 0;
                    }
                } else if id.contains("-store-fixed-") {
                    buffer[0] = 111;
                    buffer[1] = 111;
                } else if atomic {
                    let returning = id.contains("atom-returning");
                    buffer[0] = if returning { 37 } else { 44 };
                    buffer[1] = if returning { 91 } else { 98 };
                } else {
                    buffer[0] = 0x1122_3344;
                    if id.contains("local-ambiguous") {
                        buffer[1] = 0xbad0_0000;
                    } else if id.contains("shared") || id.contains("sole-defined") {
                        buffer[1] = 0x1122_3344;
                    } else if id.contains("phi") && !id.contains("repeated-condition") {
                        buffer[1] = 0xaabb_ccdd;
                    }
                }
            } else if id.contains("-store-fixed-") {
                let first = if *word == 0 { 0 } else { 4 };
                if id.contains("-byte-") {
                    buffer[first] = (buffer[first] & !0xff00) | 0xd400;
                } else if id.contains("-half-") {
                    buffer[first] = (buffer[first] & 0xffff) | 0xc3d4_0000;
                } else {
                    buffer[first + 1] = 0xa1b2_c3d4;
                }
            } else if atomic {
                buffer[0] += 7;
            }
        }
        assert_eq!(
            rust, expected,
            "{id}: distinct selected targets and untouched words"
        );
        compared += 1;
    }
    assert!(compared > 0);
    drop(queue);
    drop(device);
    drop(instance);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, numeric recording and SPIRV_VAL"]
fn numeric_ops_match_recorded_outputs_and_defined_expectations() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let mut compared = 0;
    let mut excluded = 0;
    for line in include_str!("../../../tests/fixtures/shader-numeric-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let captured = &record["input"];
        let id = captured["id"].as_str().unwrap();
        assert!(record.get("error").is_none(), "{id}");
        let reference = record["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        validate(&reference);
        if captured["classification"] == "undefined-bitfield-range" {
            assert_eq!(id, "numeric-bitfield-undefined-range");
            excluded += 1;
            continue;
        }
        let words = captured["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect::<Vec<_>>();
        let input = CompilationInput::compute(
            StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size: [1; 3],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 0,
                },
                constant::resources(1),
            )
            .unwrap(),
            device.capabilities().shader_host(),
            constant::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let artifact =
            spirv::compile_compute(&input).unwrap_or_else(|error| panic!("{id}: {error}"));
        validate(artifact.words());
        assert!(artifact.metadata().warnings.is_empty(), "{id}");
        assert!(!artifact.metadata().uses_float64, "{id}");
        let constants = artifact
            .metadata()
            .constant_buffers
            .iter()
            .map(|d| (d.binding.set, d.binding.binding))
            .collect::<Vec<_>>();
        let storage = artifact
            .metadata()
            .storage_buffers
            .iter()
            .map(|d| (d.binding.set, d.binding.binding))
            .collect::<Vec<_>>();
        assert_eq!(
            constants,
            record_bindings(&record, "constant_buffers"),
            "{id}: CB declarations"
        );
        assert_eq!(
            storage,
            record_bindings(&record, "storage_buffers"),
            "{id}: storage declarations"
        );
        assert!(
            artifact
                .metadata()
                .storage_buffers
                .iter()
                .all(|d| d.write && d.constant_buffer_slot == 0 && d.constant_buffer_offset == 0)
        );
        let count = captured["storage_words"].as_u64().unwrap() as usize;
        let mut initial = vec![0xdead_beefu32; count];
        initial[0] = 0x1122_3344;
        initial[count - 1] = 0x5566_7788;
        let initial_bytes = initial
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        let mut cb = vec![0; 65_536];
        for (index, word) in captured["cb_words"].as_array().unwrap().iter().enumerate() {
            cb[index * 4..index * 4 + 4]
                .copy_from_slice(&(word.as_u64().unwrap() as u32).to_le_bytes());
        }
        // Validated words and recorded declarations define the trusted
        // module; bounded buffers carry the captured runtime CB values.
        let reference =
            unsafe { HostComputeSource::new(reference.into(), [1; 3], reference_layout(&record)) }
                .unwrap();
        let recorded = execute_source(
            device.clone(),
            &mut queue,
            reference,
            &record_bindings(&record, "constant_buffers"),
            &record_bindings(&record, "storage_buffers"),
            &initial_bytes,
            &cb,
        );
        if let Some(expected) = captured["expected_words"].as_array() {
            let expected = expected
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            assert_eq!(
                &recorded[1..count - 1],
                expected,
                "{id}: defined numeric expectation"
            );
        } else {
            assert_eq!(id, "numeric-mufu-finite");
            assert!(
                recorded[1..count - 1]
                    .iter()
                    .all(|word| f32::from_bits(*word).is_finite())
            );
        }
        let actual = execute_source(
            device.clone(),
            &mut queue,
            emitted_source(input, initial_bytes.len() as u64),
            &constants,
            &storage,
            &initial_bytes,
            &cb,
        );
        assert_eq!(actual, recorded, "{id}: all output words");
        assert_eq!(
            (actual[0], actual[count - 1]),
            (initial[0], initial[count - 1]),
            "{id}: canaries"
        );
        compared += 1;
    }
    assert_eq!((compared, excluded), (9, 1));
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn paired_negative_ldc_reads_the_defined_upper_word_from_cb8() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let load_pair = (ldc(4, -4) & !(7 << 48)) | (5 << 48);
    let capture = input(
        device.capabilities().shader_host(),
        &[movc(2, 0), load_pair, global(0x3bb6, 4, 5, 2, 0), EXIT],
        [1; 3],
        0,
    );
    let shader = jinnxd_shader::spirv::compile_compute(&capture).unwrap();
    validate(shader.words());
    let descriptors = &shader.metadata().constant_buffers;
    assert!(descriptors.iter().any(|d| d.slot == 8));
    assert!(
        descriptors.iter().all(|d| matches!(d.slot, 0 | 8)),
        "the dead lower result must not leave an out-of-range CB7 read"
    );
    let mut consumer = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let output = consumer.create_buffer(&[0x5a; 16]).unwrap();
    let mut address = vec![0; 65_536];
    address[..4].copy_from_slice(&0x1000u32.to_le_bytes());
    address[8..12].copy_from_slice(&16u32.to_le_bytes());
    let address = consumer.create_buffer(&address).unwrap();
    let mut values = vec![0; 65_536];
    values[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let values = consumer.create_buffer(&values).unwrap();
    let mut bindings = descriptors
        .iter()
        .map(|descriptor| BufferBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            buffer: if descriptor.slot == 8 {
                values.clone()
            } else {
                address.clone()
            },
            offset: 0,
            size: 65_536,
        })
        .collect::<Vec<_>>();
    let storage = shader.metadata().storage_buffers[0];
    bindings.push(BufferBinding {
        set: storage.binding.set,
        binding: storage.binding.binding,
        buffer: output.clone(),
        offset: 0,
        size: 16,
    });
    consumer
        .try_push(dispatch(emitted_source(capture, 16), bindings, output))
        .unwrap();
    assert_eq!(
        drain(&mut consumer, &mut queue, 1),
        vec![vec![0x1234_5678, 0x5a5a_5a5a, 0x5a5a_5a5a, 0x5a5a_5a5a]]
    );
    consumer.shutdown(&mut queue).unwrap();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_integer_executes_with_distinct_instruction_set_caches() {
    use jinnxd_shader::{ShaderIsa, Stage};
    use jinnxd_vulkan::{
        gal::{
            Binding, BufferAccess as GalBufferAccess, BufferRange, DescriptorBinding,
            ThreadedRenderer,
        },
        graphics::{AllocationSettings, MemoryAllocationDomain, MemoryPoolClass},
    };
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut code = ampere::STORE.to_vec();
    // IMAD.MOV.U32 loads the first captured address pair from constant buffer zero.
    code[..4].copy_from_slice(&[
        0x0000_0000_ff00_7624,
        0x000f_c800_000e_00ff,
        0x0000_0100_ff01_7624,
        0x000f_c800_000e_00ff,
    ]);
    // Integer arithmetic, bit operations and shifts use four captured addresses.
    // NVIDIA nvdisasm accepts these instruction encodings in SM87 mode.
    code.splice(
        4..8,
        [
            0x0000_1000_0002_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1100_0003_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1200_0004_7a02,
            0x000f_c800_0000_0f00,
            0xfedc_ba98_0202_7810,
            0x000f_c800_0791_e0ff,
            0x0000_00ff_ff05_7210,
            0x000f_c800_007f_24ff,
            0x0000_0003_0202_7210,
            0x000f_c800_0791_e004,
            0x0000_00ff_0505_0210,
            0x000f_c800_0010_24ff,
            0x0000_0005_0202_7210,
            0x000f_c800_047f_24ff,
            0x0000_0003_0302_0210,
            0x000f_c800_0791_e004,
            0xdead_beef_0000_f802,
            0x000f_c800_0000_0f00,
            0x0000_0002_0000_9986,
            0x000f_c800_0c10_093f,
            0x0000_00ff_0000_0986,
            0x000f_c800_0c10_093f,
            0x0000_0000_0000_094d,
            0x000f_c800_0380_0000,
            0x0000_0400_0000_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0500_0001_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1000_0002_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1200_0205_7624,
            0x000f_c800_000e_0003,
            0x0000_0005_0005_7301,
            0x000f_c800_0000_0000,
            0x0000_1100_0006_7b09,
            0x000f_c800_0000_0000,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_0005_0000_7986,
            0x000f_c800_0c10_093f,
            0x0000_0800_0000_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0900_0001_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1100_0202_7a12,
            0x000f_c800_078e_ca04,
            0x0000_0002_0000_7986,
            0x000f_c800_0c10_093f,
            0x0000_0c00_0000_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0d00_0001_7a02,
            0x000f_c800_0000_0f00,
            0x0000_1000_0002_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0021_0205_7819,
            0x000f_c800_0001_0203,
            0x0000_0040_0206_7819,
            0x000f_c800_0001_1003,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_0000_0206_7819,
            0x000f_c800_0001_1403,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_1100_0206_7a19,
            0x000f_c800_0000_1604,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_0040_0206_7819,
            0x000f_c800_0000_0a03,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_1300_0007_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0007_0206_7219,
            0x000f_c800_0000_1e04,
            0x0000_0006_0505_7210,
            0x000f_c800_07ff_e0ff,
            0x0000_00ff_0200_720c,
            0x000f_c800_03f4_1270,
            0x0000_0000_0200_780c,
            0x000f_c800_03f6_1070,
            0x0000_0000_0005_a802,
            0x000f_c800_0000_0f00,
            0x0000_0000_0005_3802,
            0x000f_c800_0000_0f00,
            0x0000_1000_0200_7a0c,
            0x000f_c800_0574_2530,
            0x0000_0000_0005_2802,
            0x000f_c800_0000_0f00,
            0x0000_0005_0000_7986,
            0x000f_c800_0c10_093f,
            0x0000_0000_0000_894d,
            0x000f_c800_0380_0000,
            0x0000_0000_0005_7802,
            0x000f_c800_0000_0f00,
            0x0000_0005_0000_7986,
            0x000f_c800_0c10_093f,
        ],
    );
    let input = ampere::input(
        device.capabilities().shader_host(),
        ShaderIsa::Ampere,
        &code,
    );
    let emitted = spirv::compile_compute(&input).unwrap();
    validate(emitted.words());
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let mut executable = None;
    for isa in [ShaderIsa::Ampere, ShaderIsa::Maxwell, ShaderIsa::Ampere] {
        let source = ProgramSource::guest(ampere::input(
            device.capabilities().shader_host(),
            isa,
            &code,
        ))
        .unwrap();
        let ticket = compiler
            .try_prepare_program(source, Priority::Demand)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match ticket.poll() {
                ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
                ProgramStatus::Ready(program) if isa == ShaderIsa::Ampere => {
                    assert_eq!(
                        program
                            .guest_metadata(Stage::Compute)
                            .unwrap()
                            .source_code_bytes,
                        std::mem::size_of_val(code.as_slice()) as u64
                    );
                    executable = Some(ticket);
                    break;
                }
                ProgramStatus::Failed(_) if isa == ShaderIsa::Maxwell => break,
                status => panic!("{isa:?}: {status:?}"),
            }
        }
    }
    let settings = AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(&device, &settings);
    let domain = |class| {
        Arc::new(MemoryAllocationDomain::new_profiled(
            device.clone(),
            class,
            settings.clone(),
            profile.clone(),
        ))
    };
    let (renderer, mut consumer) = ThreadedRenderer::with_domains(
        queue,
        compiler.clone(),
        domain(MemoryPoolClass::OptimalImage),
        domain(MemoryPoolClass::Buffer),
    )
    .unwrap();
    let ProgramSelection::Linked(program) = renderer.select_program(&executable.unwrap()).unwrap()
    else {
        panic!("Ampere program not linked");
    };
    let outputs = [(); 4].map(|()| {
        renderer
            .create_buffer(16, GalBufferAccess::HOST_MEMORY)
            .unwrap()
    });
    let constants = renderer
        .create_buffer(65_536, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    for output in outputs {
        renderer.set_buffer_data(output, 0, &[0x5a; 16]).unwrap();
    }
    let mut bytes = vec![0u8; 65_536];
    // Four captured addresses above 4 GiB, each with a 16-byte storage range.
    for (index, word) in [
        0x1000u32,
        1,
        16,
        0,
        0x2000,
        1,
        16,
        0,
        0x3000,
        1,
        16,
        0,
        0x4000,
        1,
        16,
        0,
        0xf0f0_f0f0,
        0xcccc_cccc,
        0xaaaa_aaaa,
        33,
    ]
    .iter()
    .enumerate()
    {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    renderer.set_buffer_data(constants, 0, &bytes).unwrap();
    let metadata = program.metadata().guest_metadata(Stage::Compute).unwrap();
    let mut bindings: Vec<_> = metadata
        .constant_buffers
        .iter()
        .map(|descriptor| DescriptorBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(constants, 0, 65_536))],
        })
        .chain(
            metadata
                .storage_buffers
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange {
                        write: descriptor.write,
                        ..BufferRange::new(
                            outputs[usize::from(descriptor.constant_buffer_offset) / 4],
                            0,
                            16
                        )
                    })],
                }),
        )
        .collect();
    let pipeline = renderer.pipeline();
    pipeline.set_program(program.program()).unwrap();
    pipeline.update_bindings(&mut bindings).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    for (output, expected) in
        outputs
            .into_iter()
            .zip([0x6745_2304u32, 0x5797_97a7, 0xcaca_caca, 0xc2c2_c2bd])
    {
        let mut actual = [0; 16];
        renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
        assert_eq!(actual[..4], expected.to_le_bytes());
        assert_eq!(actual[4..], [0x5a; 12]);
    }
    drop((program, consumer, renderer, compiler, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_invocation_coordinates_select_distinct_stores() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    // Each invocation combines private words with its partner's shared and global
    // words.
    // NVIDIA nvdisasm accepts this 1,296-byte program in SM87 mode.
    let mut code = vec![
        0x0000_0000_0002_7919,
        0x000f_c800_0000_2100,
        0x0000_0000_0003_7919,
        0x000f_c800_0000_2600,
        0x0000_0002_0302_7824,
        0x000f_c800_000e_0002,
        0x0000_0002_ff00_7987,
        0x000f_c800_0810_083f,
        0x0000_0064_0206_7810,
        0x000f_c800_07ff_e0ff,
        0x0000_0406_ff00_7987,
        0x000f_c800_0810_083f,
        0x0000_0000_0005_7919,
        0x000f_c800_0000_2100,
        0x0000_0004_0505_7824,
        0x000f_c800_000e_00ff,
        0x0000_0002_0500_7988,
        0x000f_c800_0800_083f,
    ];
    let store_phase = |code: &mut Vec<u64>, data: u64| {
        for index in 0..4u64 {
            code.extend([
                0x7a02 | ((index * 16) << 38),
                0x000f_c800_0000_0f00,
                0x0001_7a02 | ((index * 16 + 4) << 38),
                0x000f_c800_0000_0f00,
                0x0200_780c | (index << 32),
                0x000f_c800_03f0_2070,
                0x0986 | (data << 32),
                0x000f_c800_0c10_093f,
            ]);
        }
    };
    store_phase(&mut code, 2);
    code.extend([
        0x7b1d,
        0x000f_c800_0000_0000,
        0x0000_003f_0506_7983,
        0x000f_c800_0810_0800,
        0x0000_0004_0505_7812,
        0x000f_c800_078e_3cff,
        0x0000_003f_0507_7984,
        0x000f_c800_0800_0800,
        0x0000_0010_0707_7824,
        0x000f_c800_000e_00ff,
    ]);
    for index in 0..4u64 {
        let partner = index ^ 1;
        code.extend([
            0x7a02 | ((partner * 16) << 38),
            0x000f_c800_0000_0f00,
            0x0001_7a02 | ((partner * 16 + 4) << 38),
            0x000f_c800_0000_0f00,
            0x0200_780c | (index << 32),
            0x000f_c800_03f0_2070,
            0x0000_003f_0000_0981,
            0x000f_c800_0c1e_0900,
            0x0000_0400_0004_0824,
            0x000f_c800_000e_0006,
            0x0000_0007_0404_0210,
            0x000f_c800_07ff_e0ff,
        ]);
    }
    // Every partner read completes before a final store overwrites its source.
    code.extend([0x7b1d, 0x000f_c800_0000_0000]);
    // Loop counts differ within each workgroup; only index zero adds ten.
    code.extend([
        0x7918,
        0x000f_c800_0000_0000,
        0x0000_0001_0208_7810,
        0x000f_c800_07ff_e0ff,
        0x0000_0001_0404_7810,
        0x000f_c800_07ff_e0ff,
        0xffff_ffff_0808_7810,
        0x000f_c800_07ff_e0ff,
        0x0000_0000_0800_780c,
        0x000f_c800_03f2_5070,
        0xffff_ffc0_0000_1947,
        0x000f_c800_0383_ffff,
        0x0000_0000_0200_780c,
        0x000f_c800_03f2_2070,
        0x0000_0010_0000_9947,
        0x000f_c800_0380_0000,
        0x0000_000a_0404_7810,
        0x000f_c800_07ff_e0ff,
    ]);
    store_phase(&mut code, 4);
    code.extend([0x794d, 0x000f_c800_0380_0000]);
    // Read/write dependencies serialize variable-latency effects; fixed-latency
    // instructions have a full delay. Workgroup ordering stays with BAR.SYNC.
    for instruction in code.chunks_exact_mut(2) {
        let controls = match instruction[0] & 0xfff {
            0x919 | 0x981 | 0x983 | 0x984 => 0x0032_2400_0000_0000,
            0x986..=0x988 => 0x0033_de00_0000_0000,
            0x947 | 0x94d | 0x918 => 0x03ff_e400_0000_0000,
            0xb1d => 0x03ff_ec00_0000_0000,
            _ => 0x0032_1e00_0000_0000,
        };
        instruction[1] = (instruction[1] & !0x03ff_fe00_0000_0000) | controls;
    }
    code[1] &= !(0x3f << 52);
    let host = device.capabilities().shader_host();
    let stride = usize::try_from(host.storage_buffer_offset_alignment.max(16)).unwrap();
    let input = CompilationInput::compute(
        StageCapture::compute(
            shader::ShaderIsa::Ampere,
            &code,
            &[],
            ComputeState {
                local_size: [2, 1, 1],
                local_memory_bytes: 8,
                shared_memory_bytes: 8,
            },
            constant::resources(1),
        )
        .unwrap(),
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let emitted = spirv::compile_compute(&input).unwrap();
    let source = emitted_source(input, 16);
    let mut consumer = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let output = consumer.create_buffer(&vec![0x5a; stride * 4]).unwrap();
    let mut bytes = vec![0; 65_536];
    for index in 0..4usize {
        let address = 0x1_0000_1000u64 + index as u64 * 0x1000;
        bytes[index * 16..index * 16 + 8].copy_from_slice(&address.to_le_bytes());
        bytes[index * 16 + 8..index * 16 + 12].copy_from_slice(&16u32.to_le_bytes());
    }
    let constants = consumer.create_buffer(&bytes).unwrap();
    let mut bindings: Vec<_> = emitted
        .metadata()
        .constant_buffers
        .iter()
        .map(|descriptor| BufferBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            buffer: constants.clone(),
            offset: 0,
            size: constants.size(),
        })
        .chain(emitted.metadata().storage_buffers.iter().map(|descriptor| {
            let index = usize::from(descriptor.constant_buffer_offset) / 4;
            BufferBinding {
                set: descriptor.binding.set,
                binding: descriptor.binding.binding,
                buffer: output.clone(),
                offset: (index * stride) as u64,
                size: 16,
            }
        }))
        .collect();
    bindings.sort_by_key(|binding| (binding.set, binding.binding));
    consumer
        .try_push(ComputeOp::Dispatch(
            Dispatch::new(
                source,
                [1, 2, 1],
                bindings,
                vec![ReadbackRange {
                    size: output.size(),
                    offset: 0,
                    buffer: output,
                }],
            )
            .unwrap(),
        ))
        .unwrap();
    let result = drain(&mut consumer, &mut queue, 1).pop().unwrap();
    assert_eq!(result.len(), stride);
    for (range, expected) in result.chunks_exact(stride / 4).zip([1051, 103, 3125, 2187]) {
        assert_eq!(range[0], expected);
        assert!(range[1..].iter().all(|&word| word == 0x5a5a_5a5a));
    }
    consumer.shutdown(&mut queue).unwrap();
    drop((constants, consumer, queue, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The bytes of the output buffer an Ampere program writes: 128 for each
/// invocation of a 128-invocation workgroup.
const AMPERE_OUTPUT_BYTES: usize = 16 * 1024;

/// Runs Ampere `code` in one workgroup with every constant bank reading
/// `constants`, through the program compiler and renderer that run guest
/// dispatches, and returns the output buffer it writes through the address
/// at c[0][0x160]. Bank 0 also holds the local stack top at 0x28 and 4096 at
/// 0x168. The device is created with validation, so its matrix
/// multiply-adds are fused multiply-adds, and `SPIRV_VAL` checks the program.
fn run_ampere(code: &[u64], state: ComputeState, banks: u32, constants: Vec<u8>) -> Vec<u32> {
    run_ampere_with_validation(true, code, state, constant::resources(banks), constants)
}

/// [`run_ampere`] on a device created with validation where `validated`. Without
/// it neither the layer nor `SPIRV_VAL` checks the program, which may then
/// use the mixed dot product that neither knows. Every image the program
/// binds is one 16x16 `R32_UINT` surface.
fn run_ampere_with_validation(
    validated: bool,
    code: &[u64],
    state: ComputeState,
    resources: jinnxd_shader::ResourceCapture,
    mut constants: Vec<u8>,
) -> Vec<u32> {
    use ash::vk;
    use jinnxd_shader::Stage;
    use jinnxd_vulkan::{
        Format,
        gal::{
            Binding, BufferAccess as GalBufferAccess, BufferRange, DescriptorBinding, TextureInfo,
            ThreadedRenderer,
        },
        graphics::{
            AllocationSettings, ImageInfo, MemoryAllocationDomain, MemoryPoolClass, ViewInfo,
        },
    };
    let instance = Instance::new(&[], validated).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    // Every bank reads the constants, the compiler constant bank included.
    let input = CompilationInput::compute(
        StageCapture::compute(
            shader::ShaderIsa::Ampere,
            code,
            &constants,
            state,
            resources,
        )
        .unwrap(),
        device.capabilities().shader_host(),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let program = spirv::compile_compute(&input).unwrap();
    if validated {
        validate(program.words());
    }
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while matches!(ticket.poll(), ProgramStatus::Pending) && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let settings = AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(&device, &settings);
    let domain = |class| {
        Arc::new(MemoryAllocationDomain::new_profiled(
            device.clone(),
            class,
            settings.clone(),
            profile.clone(),
        ))
    };
    let (renderer, mut consumer) = ThreadedRenderer::with_domains(
        queue,
        compiler.clone(),
        domain(MemoryPoolClass::OptimalImage),
        domain(MemoryPoolClass::Buffer),
    )
    .unwrap();
    let ProgramSelection::Linked(program) = renderer.select_program(&ticket).unwrap() else {
        panic!("Ampere program not linked");
    };
    let output = renderer
        .create_buffer(AMPERE_OUTPUT_BYTES as i32, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    renderer
        .set_buffer_data(output, 0, &[0x5a; AMPERE_OUTPUT_BYTES])
        .unwrap();
    constants.resize(65_536, 0);
    constants[0x28..0x2c].copy_from_slice(&state.local_memory_bytes.to_le_bytes());
    constants[0x160..0x168].copy_from_slice(&0x1_0000_1000u64.to_le_bytes());
    constants[0x168..0x16c].copy_from_slice(&4096u32.to_le_bytes());
    let constant_buffer = renderer
        .create_buffer(65_536, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    renderer
        .set_buffer_data(constant_buffer, 0, &constants)
        .unwrap();
    let texture = renderer
        .create_texture_with_view_formats(
            TextureInfo {
                image: ImageInfo {
                    format: vk::Format::R32_UINT,
                    usage: vk::ImageUsageFlags::STORAGE,
                    ..ImageInfo::color([16; 2])
                },
                format: Format::R32Uint,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    let surface = renderer
        .create_texture_view(
            texture,
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap();
    let metadata = program.metadata().guest_metadata(Stage::Compute).unwrap();
    let mut bindings: Vec<_> = metadata
        .constant_buffers
        .iter()
        .map(|descriptor| DescriptorBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                constant_buffer,
                0,
                65_536
            ))],
        })
        .chain(
            metadata
                .storage_buffers
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange {
                        write: descriptor.write,
                        ..BufferRange::new(output, 0, AMPERE_OUTPUT_BYTES as i32)
                    })],
                }),
        )
        .chain(metadata.images.iter().map(|descriptor| DescriptorBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            elements: smallvec::smallvec![Binding::Image {
                view: surface.id(),
                sampler: None,
            }],
        }))
        .collect();
    let pipeline = renderer.pipeline();
    pipeline.set_program(program.program()).unwrap();
    pipeline.update_bindings(&mut bindings).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut bytes = vec![0; AMPERE_OUTPUT_BYTES];
    renderer.get_buffer_data(&output, 0, &mut bytes).unwrap();
    drop((program, consumer, renderer, compiler, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

/// The words of a ptxas `sm_86` fixture.
fn ampere_fixture(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_uniform_predicate_lut_keeps_its_guard() {
    // @UP1 UPLOP3 writes UP0 only in the second phase. PLOP3
    // copies UP0 to P0, which selects the value observed by each store.
    let code = [
        0x0000_5800_0000_7a02,
        0x000f_c800_0000_0f00,
        0x0000_5900_0001_7a02,
        0x000f_c800_0000_0f00,
        0x789c,
        0x000f_c800_03f0_e070,
        0x789c,
        0x000f_c800_03f2_e070,
        0x189c,
        0x000f_e400_03f0_f070,
        0x781c,
        0x000f_c800_03f0_f50a,
        0x0000_0011_0002_7802,
        0x000f_c800_0000_0f00,
        0x0000_0022_0002_0802,
        0x000f_c800_0000_0f00,
        0x0000_0002_0000_7986,
        0x000f_c800_0c10_093f,
        0x789c,
        0x000f_c800_03f2_ff77,
        0x189c,
        0x000f_e400_03f0_f070,
        0x781c,
        0x000f_c800_03f0_f50a,
        0x0000_0011_0002_7802,
        0x000f_c800_0000_0f00,
        0x0000_0022_0002_0802,
        0x000f_c800_0000_0f00,
        0x0000_0402_0000_7986,
        0x000f_c800_0c10_093f,
        0x794d,
        0x000f_c800_0380_0000,
    ];
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [1; 3],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        1,
        Vec::new(),
    );
    assert_eq!(result[..2], [0x11, 0x22]);
    assert!(result[2..].iter().all(|&word| word == 0x5a5a_5a5a));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_exit_requires_its_guard_and_condition() {
    // P0 holds for lane zero and P1 holds except for lane two.
    // @!P0 EXIT P1 leaves lanes one and three before their output stores.
    let code = [
        0x7919,
        0x000f_c800_0000_2100,
        0x0000_0004_0003_7802,
        0x000f_c800_0000_0f00,
        0x0000_5800_0002_7625,
        0x000f_c800_078e_0003,
        0x0000_00ff_0000_720c,
        0x000f_c800_03f0_2070,
        0x0000_0002_0000_780c,
        0x000f_c800_03f2_5070,
        0x894d,
        0x000f_ea00_0080_0000,
        0x1234_5678_0005_7802,
        0x000f_c800_0000_0f00,
        0x0000_0005_0200_7986,
        0x000f_c800_0c10_093f,
        0x794d,
        0x000f_c800_0380_0000,
    ];
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [4, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        1,
        Vec::new(),
    );
    assert_eq!(
        result[..4],
        [0x1234_5678, 0x5a5a_5a5a, 0x1234_5678, 0x5a5a_5a5a]
    );
    assert!(result[4..].iter().all(|&word| word == 0x5a5a_5a5a));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_compiler_output_executes_instruction_families() {
    // NVIDIA ptxas 12.9 output for `data/ampere_families.ptx` at sm_86, cut
    // after its EXIT. Every bank reads the constants: the f64 constant at
    // c[2][0], the local stack top and the output address.
    let code = ampere_fixture(include_bytes!("data/ampere_families.sm86"));
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 16,
            shared_memory_bytes: 260,
        },
        0b101,
        0.1f64.to_le_bytes().to_vec(),
    );
    // Exact half-precision bits of a normal value with few mantissa bits.
    let half = |value: f32| {
        let bits = value.to_bits();
        ((bits >> 16) & 0x8000) | ((((bits >> 23) & 0xff) - 112) << 10) | ((bits >> 13) & 0x3ff)
    };
    for lane in 0..32u32 {
        let f = lane as f32 * 0.5 + 1.25;
        let sum = ((u64::from(lane.wrapping_mul(0x0800_0000).wrapping_add(0xf000_0000)) << 4)
            + 0x1_2345_6789)
            >> 32;
        let expected = [
            f.mul_add(f, -3.0).to_bits(),
            f.clamp(2.0, 7.0).to_bits(),
            (f * -3.3) as i32 as u32,
            (f * 1.7).floor().to_bits(),
            half(2.0 * f) * 0x1_0001,
            (f64::from(f).mul_add(f64::from(f), 0.1) as f32).to_bits(),
            sum as u32,
            (lane ^ 1) * 3,
            ((lane + 5) & 31) * 7,
            0xaaaa_aaaa,
            u32::MAX,
            496,
            -16i32 as u32,
            (31 - lane) * (31 - lane),
            528,
            lane * 11,
        ];
        let start = lane as usize * 16;
        assert_eq!(result[start..start + 16], expected, "lane {lane}");
    }
    assert_eq!(result[512..514], [0x5a5a_5a5a + 496, -7i32 as u32]);
    assert!(result[514..546].iter().copied().eq(0..32));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_output_calls_and_loops_with_barriers() {
    // NVIDIA ptxas 12.9 output for `data/ampere_calls.ptx` at sm_86: a
    // function placed after the entry's EXIT, called by every lane and again
    // by odd lanes, which itself calls a second function, then a reduction
    // loop with a barrier in each iteration.
    check_ampere_calls(&ampere_fixture(include_bytes!("data/ampere_calls.sm86")));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_stack_calls_return_to_their_call_sites() {
    // The calls of `data/ampere_calls.ptx` in their stack forms: `CALL.REL`
    // and `RET.REL` with the `.NOINC` and `.NODEC` bit 86 cleared.
    const STACK_FREE: u64 = 1 << (86 - 64);
    let mut code = ampere_fixture(include_bytes!("data/ampere_calls.sm86"));
    for pair in code.chunks_exact_mut(2) {
        if matches!(pair[0] & 0xfff, 0x944 | 0x950) {
            pair[1] &= !STACK_FREE;
        }
    }
    check_ampere_calls(&code);
}

/// Runs a program built from `data/ampere_calls.ptx` and checks its call
/// results and reduction.
fn check_ampere_calls(code: &[u64]) {
    let result = run_ampere(
        code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 128,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32u32 {
        let scale = |a: u32, b: u32| a.wrapping_mul(b).wrapping_add(a ^ 0x55);
        let first = scale(lane, 3);
        let second = if lane & 1 != 0 { scale(first, lane) } else { 0 };
        let start = lane as usize * 2;
        assert_eq!(result[start..start + 2], [first, second], "lane {lane}");
    }
    assert_eq!(result[64..96], [496; 32]);
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_matrix_fragments_follow_the_warp_layout() {
    // NVIDIA ptxas 12.9 output for `data/ampere_matrix.ptx` at sm_86, cut
    // after the last return of its functions: HMMA.1688.F16,
    // HMMA.16816.F16, the first again with RZ for C and the second with sums
    // that overflow or round to subnormal halves, LDSM.16 of one, two and
    // four matrices, one with an immediate offset, LDSM.16.MT88.2 and
    // MOVM.16.MT88. Workgroups of two and four warps share the multiply-adds'
    // fragment exchange: invocation t builds its fragments from t / 4, so
    // warp w multiplies other matrices than warp 0, and stores at word 32 t.
    // The tile holds 16 bytes per invocation. Shared memory that fills the
    // host's limit leaves no room for the exchange, so the last workgroup's
    // multiply-adds use shuffles. The validated device runs them as fused
    // multiply-adds; where the device without validation enables the mixed
    // dot product, the program runs there again, unchecked by the layer and
    // `SPIRV_VAL`, which do not know it.
    let fixture = ampere_fixture(include_bytes!("data/ampere_matrix.sm86"));
    let (full, mixed_dot_product) = {
        let instance = Instance::new(&[], false).unwrap();
        let (device, _) = Device::headless(&instance).unwrap();
        (
            device.limits().max_compute_shared_memory_size,
            device.capabilities().shader_host().mixed_dot_product,
        )
    };
    let validations: &[bool] = if mixed_dot_product {
        &[true, false]
    } else {
        &[true]
    };
    for (warps, shared_memory_bytes) in [(1, 512), (2, 1024), (4, 2048), (1, full)] {
        let state = ComputeState {
            local_size: [32 * warps, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes,
        };
        for &validated in validations {
            let result = run_ampere_with_validation(
                validated,
                &fixture,
                state,
                constant::resources(0b1),
                Vec::new(),
            );
            for warp in 0..warps {
                check_matrix_warp(&result, warp);
            }
        }
    }
}

/// Checks the words warp `warp` of `data/ampere_matrix.ptx` writes. A
/// multiply-add's half equals the hardware's bit for bit (see
/// [`hardware_multiply_add`]) where every single-precision order of each
/// block's additions gives it. Elsewhere it is within one unit per rounding
/// to half precision, a bound that holds for this fixture's inputs, whose
/// products do not cancel strongly; where they do, a single-precision sum
/// can differ by more.
fn check_matrix_warp(result: &[u32], warp: u32) {
    let element = |x: u32, y: u32, [p, q, base]: [u32; 3]| {
        half::f16::from_bits(((base + ((x * p + y * q) & 0x3ff)) | (((x + y) & 1) << 15)) as u16)
    };
    // Warp w's A rows and B columns start at element 8w.
    let shift = 8 * warp;
    let ordinary = |row: u32, column: u32, k: u32| {
        [
            element(row + shift, k, [37, 11, 0x3c00]),
            element(k, column + shift, [23, 101, 0x3800]),
            element(row + shift, column, [59, 7, 0x4000]),
        ]
    };
    let zero_c = |row: u32, column: u32, k: u32| {
        let [a, b, _] = ordinary(row, column, k);
        [a, b, half::f16::ZERO]
    };
    // Rows 0..7 of A and columns 0..3 of warp 0's B in [128, 256), the
    // others in [2^-12, 2^-11), and C subnormal.
    let extreme = |row: u32, column: u32, k: u32| {
        let base = |near: bool| if near { 0x5800 } else { 0x0c00 };
        [
            element(row + shift, k, [37, 11, base(row < 8)]),
            element(k, column + shift, [23, 101, base(column + shift < 4)]),
            element(row + shift, column, [59, 7, 0]),
        ]
    };
    let product = |elements: &dyn Fn(u32, u32, u32) -> [half::f16; 3], row, column, depth| {
        let terms: Vec<_> = (0..depth)
            .map(|k| {
                let [a, b, _] = elements(row, column, k);
                (a.to_bits(), b.to_bits())
            })
            .collect();
        hardware_multiply_add(&terms, elements(row, column, 0)[2].to_bits())
    };
    let pack = |low: u32, high: u32| low | high << 16;
    // Lane l addresses tile row (3l + 5) % 32, whose halfwords hold their
    // index.
    let row = |lane: u32| ((3 * lane + 5) % 32) * 8;
    // The offset load's lane l addresses tile row (3l + 5) % 16 + 4.
    let offset_row = |lane: u32| ((3 * lane + 5) % 16 + 4) * 8;
    for lane in 0..32u32 {
        let (group, column) = (lane / 4, lane % 4 * 2);
        let invocation = 32 * warp + lane;
        let rows = |matrix: u32| {
            pack(
                row(matrix * 8 + group) + column,
                row(matrix * 8 + group) + column + 1,
            )
        };
        let transposed = |matrix: u32| {
            pack(
                row(matrix * 8 + column) + group,
                row(matrix * 8 + column + 1) + group,
            )
        };
        // A multiply-add's two halves, each with the units it may differ
        // by; other words' halves with none.
        let fragment = |elements: &dyn Fn(u32, u32, u32) -> [half::f16; 3], depth, offset| {
            [column, column + 1].map(|column| product(elements, group + offset, column, depth))
        };
        let moved = |word: u32| {
            [(word & 0xffff, 0), (word >> 16, 0)].map(|(half, units)| HardwareHalf {
                bits: half as u16,
                units,
            })
        };
        let expected = [
            fragment(&ordinary, 8, 0),
            fragment(&ordinary, 8, 8),
            fragment(&ordinary, 16, 0),
            fragment(&ordinary, 16, 8),
            moved(rows(0)),
            moved(rows(0)),
            moved(rows(1)),
            moved(transposed(0)),
            moved(rows(0)),
            moved(rows(1)),
            moved(rows(2)),
            moved(rows(3)),
            moved(transposed(1)),
            moved(pack(
                8 * column + group + 64 * warp,
                8 * (column + 1) + group + 64 * warp,
            )),
            fragment(&extreme, 16, 0),
            fragment(&extreme, 16, 8),
            moved(pack(
                offset_row(group) + column,
                offset_row(group) + column + 1,
            )),
            fragment(&zero_c, 8, 0),
            fragment(&zero_c, 8, 8),
        ];
        let start = invocation as usize * 32;
        for (index, (&word, halves)) in result[start..start + 19].iter().zip(expected).enumerate() {
            for (half, expected) in [word as u16, (word >> 16) as u16].into_iter().zip(halves) {
                // Where no difference is allowed the bits match, so a zero
                // has the hardware's sign.
                let within = if expected.units == 0 {
                    half == expected.bits
                } else {
                    half_distance(half, expected.bits) <= expected.units
                };
                assert!(
                    within,
                    "warp {warp} lane {lane} word {index}: {half:#06x}, hardware {:#06x}",
                    expected.bits
                );
            }
        }
    }
}

/// A half-precision result of [`hardware_multiply_add`] and the units a
/// translation may differ from it by.
#[derive(Clone, Copy)]
struct HardwareHalf {
    bits: u16,
    units: u32,
}

/// One element of an `HMMA` with half-precision accumulators as the tensor
/// cores compute it: `terms` holds the element's A and B halves by column, `c`
/// its C. Each block of eight columns truncates its products and its running
/// value, C or the previous block's half, toward zero to 24 fractional bits
/// below the largest exponent the inputs name, adds them exactly and rounds
/// the sum to half precision, nearest even; a zero result is +0. Where a
/// block's terms lose no bits to the truncation and every single-precision
/// order of their sum rounds to the same half, the result allows no
/// difference; elsewhere one unit per block, which holds for inputs whose
/// products do not cancel strongly. Inputs are finite.
fn hardware_multiply_add(terms: &[(u16, u16)], c: u16) -> HardwareHalf {
    // Values are multiples of 2^-48: half products are multiples of 2^-48
    // and at most 2^32.
    const SCALE: i32 = 48;
    let nominal_exponent = |half: u16| (i32::from(half >> 10 & 0x1f) - 15).max(-14);
    let significand = |half: u16| {
        let fraction = i128::from(half & 0x3ff);
        if half & 0x7c00 == 0 {
            fraction
        } else {
            fraction | 0x400
        }
    };
    let signed = |half: u16, value: i128| if half & 0x8000 != 0 { -value } else { value };
    let value = |half: u16| {
        signed(
            half,
            significand(half) << (nominal_exponent(half) - 10 + SCALE),
        )
    };
    let is_zero = |half: u16| half & 0x7fff == 0;
    let mut running = c;
    let mut units = 0;
    let mut ordered = true;
    for block in terms.chunks(8) {
        if running & 0x7c00 == 0x7c00 {
            break;
        }
        let products: Vec<_> = block
            .iter()
            .filter(|&&(a, b)| !is_zero(a) && !is_zero(b))
            .map(|&(a, b)| {
                let magnitude = (significand(a) * significand(b))
                    << (nominal_exponent(a) + nominal_exponent(b) - 20 + SCALE);
                (
                    nominal_exponent(a) + nominal_exponent(b),
                    signed(a ^ b, magnitude),
                )
            })
            .collect();
        let exponent = products
            .iter()
            .map(|&(exponent, _)| exponent)
            .chain((!is_zero(running)).then(|| nominal_exponent(running)))
            .max();
        let terms: Vec<_> = products
            .iter()
            .map(|&(_, product)| product)
            .chain([value(running)])
            .collect();
        let step = exponent.map_or(1, |exponent| 1i128 << (exponent - 24 + SCALE).max(0));
        let truncated: i128 = terms.iter().map(|term| term / step * step).sum();
        let exact: i128 = terms.iter().sum();
        // A single-precision sum of n terms in any order is within
        // n 2^-24 of the sum of their magnitudes.
        let bound =
            ((terms.len() as i128 * terms.iter().map(|term| term.abs()).sum::<i128>()) >> 24) + 1;
        ordered &= truncated == exact
            && round_to_half(exact - bound, SCALE) == round_to_half(exact + bound, SCALE);
        running = round_to_half(truncated, SCALE);
        units += 1;
    }
    HardwareHalf {
        bits: running,
        units: if ordered { 0 } else { units },
    }
}

/// `value` 2^-`scale` rounded to half precision, nearest even; zero is +0
/// and magnitudes of 65520 or more are infinities.
fn round_to_half(value: i128, scale: i32) -> u16 {
    if value == 0 {
        return 0;
    }
    let sign = if value < 0 { 0x8000 } else { 0 };
    let magnitude = value.unsigned_abs();
    let top = 127 - magnitude.leading_zeros() as i32 - scale;
    // The unit in the last place: 2^-24 for subnormals, else 2^(top - 10).
    let unit = (top.max(-14) - 10 + scale) as u32;
    let mut quotient = magnitude >> unit;
    let remainder = magnitude & ((1u128 << unit) - 1);
    let half_unit = 1u128 << unit >> 1;
    if remainder > half_unit || (remainder == half_unit && quotient & 1 == 1) {
        quotient += 1;
    }
    // A quotient of 2^11 carries into the next exponent.
    let bits = if top < -14 || (top == -14 && quotient < 0x400) {
        quotient as u16
    } else {
        let (top, quotient) = if quotient == 0x800 {
            (top.max(-14) + 1, 0x400)
        } else {
            (top.max(-14), quotient)
        };
        if top + 15 >= 31 {
            0x7c00
        } else {
            ((top + 15) as u16) << 10 | (quotient as u16 & 0x3ff)
        }
    };
    if bits == 0 { 0 } else { sign | bits }
}

/// The half-precision values from `a` to `b`, in either direction.
fn half_distance(a: u16, b: u16) -> u32 {
    let order = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 != 0 {
            -magnitude
        } else {
            magnitude
        }
    };
    order(a).abs_diff(order(b))
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_convergence_branches_follow_the_active_lanes() {
    // NVIDIA ptxas 12.9 output for `data/ampere_convergence.ptx` at sm_86,
    // with the call's result replaced by a marker, `MOV R5, 0x2`: invocations
    // 8..31 take `BRA.CONV` to the inline shuffle when every lane of the
    // mask is active. The second run replaces the mask, the active lanes'
    // `VOTE.ANY`, with all 32 lanes, so the branch falls through to the call.
    const MOVE: u64 = 0x7802;
    let fixture = ampere_fixture(include_bytes!("data/ampere_convergence.sm86"));
    let position = |opcode: u64| {
        fixture
            .chunks_exact(2)
            .position(|pair| pair[0] & 0xfff == opcode)
            .unwrap()
            * 2
    };
    let move_high = fixture[position(0x802) + 1];
    let mut marked = fixture.clone();
    let call_result = position(0x944) + 2;
    marked[call_result..call_result + 2]
        .copy_from_slice(&[MOVE | (5 << 16) | (2 << 32), move_high]);
    let mut whole = marked.clone();
    let vote = position(0x806);
    whole[vote..vote + 2].copy_from_slice(&[MOVE | (u64::from(u32::MAX) << 32), move_high]);
    let state = ComputeState {
        local_size: [32, 1, 1],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let active = run_ampere(&marked, state, 0b1, Vec::new());
    let whole = run_ampere(&whole, state, 0b1, Vec::new());
    for lane in 0..32u32 {
        let skipped = lane < 8;
        let index = lane as usize;
        assert_eq!(
            active[index],
            if skipped { 0 } else { lane ^ 1 },
            "lane {lane}"
        );
        assert_eq!(whole[index], if skipped { 0 } else { 2 }, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_exits_run_the_installed_at_exit_handler() {
    // NVIDIA ptxas 12.9 output for `data/ampere_at_exit.ptx` at sm_86 after
    // the guest compiler's at-exit prologue, which installs a handler placed
    // after the program: it stores R5 at word 64+t, clears the handler and
    // exits. Odd invocations reach it from their guarded EXIT with 100+t in
    // R5, even ones from the last EXIT with 7.
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const UNGUARDED: u64 = 0x7000;
    const OFFSET: u64 = ((1 << 24) - 1) << 40;
    let body = ampere_fixture(include_bytes!("data/ampere_at_exit.sm86"));
    let handler = (5 + body.len() as u64 / 2) * 16;
    // LEPC R250; MOV R249, handler; IADD3 R250, P0, R250, R249, RZ;
    // IADD3.X R251, R251, RZ, RZ, P0, !PT; BMOV.64 ATEXIT_PC, R250.
    let mut code = vec![
        UNGUARDED | 0x34e | (250 << 16),
        SCHEDULE,
        UNGUARDED | 0x802 | (249 << 16) | (handler << 32),
        SCHEDULE | 0xf00,
        UNGUARDED | 0x210 | (250 << 16) | (250 << 24) | (249 << 32),
        SCHEDULE | 0x07f1_e0ff,
        UNGUARDED | 0x210 | (251 << 16) | (251 << 24) | (0xff << 32),
        SCHEDULE | 0x007f_e4ff,
        UNGUARDED | 0x357 | (250 << 32),
        SCHEDULE,
    ];
    code.extend(&body);
    let store = body
        .chunks_exact(2)
        .find(|pair| pair[0] & 0xfff == 0x986)
        .unwrap();
    let exit = &body[body.len() - 2..];
    code.extend([
        (store[0] & !OFFSET) | (0x100 << 40),
        store[1],
        UNGUARDED | 0x957,
        SCHEDULE,
        exit[0],
        exit[1],
    ]);
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32u32 {
        let odd = lane & 1 != 0;
        let index = lane as usize;
        assert_eq!(result[index], 100 + lane, "lane {lane}");
        assert_eq!(
            result[64 + index],
            if odd { 100 + lane } else { 7 },
            "lane {lane}"
        );
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_output_carries_wide_integer_arithmetic() {
    // NVIDIA ptxas 12.9 output for `data/ampere_arithmetic.ptx` at sm_86, cut
    // after its EXIT: `IMAD.HI` with a register-pair addend and `IMAD.X`
    // with an inverted addend among them.
    let code = ampere_fixture(include_bytes!("data/ampere_arithmetic.sm86"));
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    let initial = u64::from_le_bytes([0x5a; 8]);
    for lane in 0..32u32 {
        let a = lane.wrapping_mul(0x9e37_79b9).wrapping_add(0x7f4a_7c15);
        let b = lane.wrapping_mul(0x85eb_ca6b).wrapping_add(0xc2b2_ae35);
        let c = a ^ b;
        let unsigned_high = ((u64::from(a) * u64::from(b)) >> 32) as u32;
        let signed_high = ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32;
        let negated = (u64::from(b) << 32 | u64::from(a)).wrapping_neg();
        let (difference, borrow) = a.overflowing_sub(c);
        let (sum, carry) = (lane * 3).overflowing_add(0xffff_ff00);
        let expected = [
            unsigned_high.wrapping_add(c),
            signed_high.wrapping_add(c),
            negated as u32,
            (negated >> 32) as u32,
            difference,
            b.wrapping_sub(lane).wrapping_sub(u32::from(borrow)),
            initial.wrapping_neg() as u32,
            (initial.wrapping_neg() >> 32) as u32,
            sum,
            lane * 5 + 7 + u32::from(carry),
        ];
        let start = lane as usize * 16;
        assert_eq!(result[start..start + 10], expected, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_swizzle_add_and_lea_forms_compute_lane_results() {
    // Authored encodings, each checked with NVIDIA nvdisasm 12.9 at SM86.
    // Lane t stores at words 4t..4t+4: the output address plus (t - 16) * 4
    // through `LEA` and `LEA.HI.X.SX32`, `FSWZADD` of t and 4t with the
    // operations add, a - b, b - a and b by quad lane, and `LEA.HI` of
    // (16:t) << 5 added to t - 16 with the addend in the register field.
    let code = [
        [0x0000_0000_0007_7919, 0x000e_2200_0000_2100], // S2R R7, SR_TID.X
        [0x0000_0010_ff02_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R2, RZ, RZ, 0x10
        [0x0000_4600_0004_7ab9, 0x000f_e200_0000_0a00], // ULDC.64 UR4, c[0x0][0x118]
        [0xffff_fff0_0700_7810, 0x041f_e400_07ff_e0ff], // IADD3 R0, R7, -0x10, RZ
        [0x0000_5800_0702_7625, 0x040f_e200_078e_0002], // IMAD.WIDE.U32 R2, R7, R2, c[0x0][0x160]
        [0x0000_0007_0005_7245, 0x000f_e400_0020_1000], // I2FP.F32.U32 R5, R7
        [0x4040_0000_0506_7823, 0x000f_c600_0000_0005], // FFMA R6, R5, 3, R5
        [0x0000_001b_0508_7822, 0x000f_e200_0000_0006], // FSWZADD R8, R5, R6, PPPNNPZP
        [0x0000_0010_0709_7411, 0x000f_e200_078f_2800], // LEA.HI R9, R7, R0, 0x10, 0x5
        [0x0000_0002_000a_7211, 0x000f_e200_0780_10ff], // LEA R10, P0, R0, R2, 0x2
        [0x0000_0003_000b_7211, 0x000f_e400_000f_16ff], // LEA.HI.X.SX32 R11, R0, R3, 0x2, P0
        [0x0000_000a_0200_7986, 0x000f_e800_0c10_1b04], // STG.E.64 [R2.64], R10
        [0x0000_0808_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64+0x8], R8
        [0x0000_0c09_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64+0xc], R9
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let result = run_ampere(
        code.as_flattened(),
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32u32 {
        let index = lane as i32 - 16;
        let address =
            (0x1_0000_1000u64 + u64::from(lane) * 16).wrapping_add_signed(i64::from(index) * 4);
        let (a, b) = (lane as f32, 4.0 * lane as f32);
        let swizzled = [a + b, a - b, b - a, b][lane as usize % 4];
        let expected = [
            address as u32,
            (address >> 32) as u32,
            swizzled.to_bits(),
            index.wrapping_add(0x200) as u32,
        ];
        let start = lane as usize * 4;
        assert_eq!(result[start..start + 4], expected, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_shuffles_follow_rows_beside_a_surface_store() {
    // Each invocation of a 16x16 workgroup stores the local invocation index that the lane
    // before it holds, at the word of its own index and at its texel. A host may run the lanes of
    // a program with images down columns.
    let code = [
        [0x0000_0000_0000_7919, 0x000e_2200_0000_2100], // S2R R0, SR_TID.X
        [0x0000_0000_0009_7919, 0x000e_2200_0000_2200], // S2R R9, SR_TID.Y
        [0x0000_0004_0008_7824, 0x000f_e200_078e_00ff], // IMAD R8, R0, 0x4, RZ
        [0x0000_0010_0902_7824, 0x000f_e200_078e_0000], // IMAD R2, R9, 0x10, R0
        [0x0420_0000_0203_7f89, 0x000f_e200_000e_0000], // SHFL.UP PT, R3, R2, 0x1, 0x0
        [0x0000_0004_ff06_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R6, RZ, RZ, 0x4
        [0x0000_4600_0004_7ab9, 0x000f_e200_0000_0a00], // ULDC.64 UR4, c[0x0][0x118]
        [0x0000_5800_0204_7625, 0x040f_e200_078e_0006], // IMAD.WIDE.U32 R4, R2, R6, c[0x0][0x160]
        [0x0000_0003_0400_7986, 0x000f_e800_0c10_1904], // STG.E [R4.64], R3
        [0x7000_5c03_0800_7b9d, 0x0007_e400_0010_a900], // SUST.D.BA.2D.B32.TRAP [R8], R3, 0x5c
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let surface = (
        jinnxd_shader::TextureKey {
            constant_buffer_slot: 0,
            handle: 0x5c,
        },
        jinnxd_shader::TextureState {
            dimension: rspirv::spirv::Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: rspirv::spirv::ImageFormat::R32ui,
            normalized_coordinates: true,
        },
    );
    let resources = jinnxd_shader::ResourceCapture::capture(
        0b1,
        false,
        &[None; 18],
        0,
        0,
        &[surface],
        jinnxd_shader::TransformFeedback::Disabled,
    )
    .unwrap();
    let result = run_ampere_with_validation(
        true,
        code.as_flattened(),
        ComputeState {
            local_size: [16, 16, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        resources,
        Vec::new(),
    );
    for index in 0..256u32 {
        // The first lane of a warp has none before it and keeps its own value.
        let expected = if index % 32 == 0 { index } else { index - 1 };
        assert_eq!(result[index as usize], expected, "invocation {index}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_ballots_under_shared_conditions_see_active_lanes() {
    // Every lane but lane 5 exits. Lane 5 stores at its own word the number of lanes in a ballot
    // of a condition read from a constant, plus 0x100 for a vote of all lanes under that same
    // condition. ANV's compiler for Xe2 and Xe3 can set the bits of the exited lanes in the
    // ballot, and in the mask of active lanes that the vote compares with.
    let code = [
        [0x0000_0000_0002_7919, 0x000e_2400_0000_2100], // S2R R2, SR_TID.X
        [0x0000_001f_0200_7812, 0x001f_c800_078e_c0ff], // LOP3.LUT R0, R2, 0x1f, RZ, 0xc0, !PT
        [0x0000_0005_0000_780c, 0x000f_d800_03f0_5070], // ISETP.NE.U32.AND P0, PT, R0, 0x5, PT
        [0x0000_0000_0000_094d, 0x000f_ea00_0380_0000], // @P0 EXIT
        [0x0000_0004_ff03_7424, 0x000f_c800_078e_00ff], // IMAD.MOV.U32 R3, RZ, RZ, 0x4
        [0x0000_5800_0202_7625, 0x000f_d000_078e_0003], // IMAD.WIDE.U32 R2, R2, R3, c[0x0][0x160]
        [0x0000_0000_0204_7381, 0x000e_a200_001e_e900], // LDG.E.SYS R4, [R2]
        [0x0000_5a00_ff00_7a0c, 0x000f_e200_03f2_5070], // ISETP.NE.U32.AND P1, PT, RZ, c[0x0][0x168], PT
        [0x0000_00ff_ff05_7224, 0x000f_d600_078e_00ff], // IMAD.MOV.U32 R5, RZ, RZ, RZ
        [0x0000_0000_0000_7806, 0x000f_cc00_008e_0100], // VOTE.ANY R0, PT, P1
        [0x0000_0000_0000_7309, 0x000e_2200_0000_0000], // POPC R0, R0
        [0x0000_0003_0400_780c, 0x004f_d800_03f0_4070], // ISETP.GT.U32.AND P0, PT, R4, 0x3, PT
        [0x0000_0000_00ff_1806, 0x000f_c800_0000_0000], // @P1 VOTE.ALL P0, P0
        [0x0000_0100_ff05_1807, 0x000f_ca00_0400_0000], // @P1 SEL R5, RZ, 0x100, !P0
        [0x0000_0001_0005_7824, 0x001f_d000_078e_0205], // IMAD.IADD R5, R0, 0x1, R5
        [0x0000_0005_0200_7386, 0x000f_e200_0010_e900], // STG.E.SYS [R2], R5
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let state = ComputeState {
        local_size: [32, 1, 1],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let result = run_ampere(code.as_flattened(), state, 0b1, Vec::new());
    assert_eq!(result[5], 0x101);
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_scaled_products_and_narrow_conversions_saturate() {
    // Authored encodings, each checked with NVIDIA nvdisasm 12.9 at SM86,
    // in the forms Mario Kart World's compute programs use. Lane t stores
    // at words 4t..4t+4: `FMUL.M2` and `FMUL.D4` of t and 4t, then
    // `F2I.U16` of 4000t and `F2I.S16` of 4000t - 60000, which saturate to
    // the 16-bit ranges and fill the register zero- or sign-extended.
    let code = [
        [0x0000_0000_0007_7919, 0x000e_2200_0000_2100], // S2R R7, SR_TID.X
        [0x0000_0010_ff02_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R2, RZ, RZ, 0x10
        [0x0000_4600_0004_7ab9, 0x000f_e200_0000_0a00], // ULDC.64 UR4, c[0x0][0x118]
        [0x0000_5800_0702_7625, 0x040f_e200_078e_0002], // IMAD.WIDE.U32 R2, R7, R2, c[0x0][0x160]
        [0x0000_0007_0005_7245, 0x000f_e400_0020_1000], // I2FP.F32.U32 R5, R7
        [0x4040_0000_0506_7823, 0x000f_c600_0000_0005], // FFMA R6, R5, 3, R5
        [0x0000_0006_0508_7220, 0x000f_e200_0050_0000], // FMUL.M2 R8, R5, R6
        [0x0000_0006_0509_7220, 0x000f_e200_0020_0000], // FMUL.D4 R9, R5, R6
        [0x447a_0000_060c_7820, 0x000f_e200_0040_0000], // FMUL R12, R6, 1000
        [0xc76a_6000_ff0e_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R14, RZ, RZ, -60000.0
        [0x447a_0000_060d_7823, 0x000f_e200_0000_000e], // FFMA R13, R6, 1000, R14
        [0x0000_000c_000a_7305, 0x000f_e200_0020_e800], // F2I.U16.TRUNC.NTZ R10, R12
        [0x0000_000d_000b_7305, 0x000f_e200_0020_e900], // F2I.S16.TRUNC.NTZ R11, R13
        [0x0000_0008_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64], R8
        [0x0000_0409_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64+0x4], R9
        [0x0000_080a_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64+0x8], R10
        [0x0000_0c0b_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64+0xc], R11
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let result = run_ampere(
        code.as_flattened(),
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32i32 {
        let product = (lane * 4 * lane) as f32;
        let expected = [
            (2.0 * product).to_bits(),
            (product / 4.0).to_bits(),
            (4000 * lane).min(0xffff) as u32,
            (4000 * lane - 60000).clamp(-0x8000, 0x7fff) as u32,
        ];
        let start = lane as usize * 4;
        assert_eq!(result[start..start + 4], expected, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_loop_exit_calls_without_return_are_jumps() {
    // Authored encodings, each checked with NVIDIA nvdisasm 12.9 at SM86.
    // Mario Kart World leaves loops with `@P CALL.REL.NOINC` to the code
    // after the loop, which leads back into an outer loop and its call and
    // never returns: three outer iterations add five inner ones each.
    let code = [
        [0x0000_0000_0007_7919, 0x000e_2200_0000_2100], // S2R R7, SR_TID.X
        [0x0000_0010_ff02_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R2, RZ, RZ, 0x10
        [0x0000_4600_0004_7ab9, 0x000f_e200_0000_0a00], // ULDC.64 UR4, c[0x0][0x118]
        [0x0000_5800_0702_7625, 0x040f_e200_078e_0002], // IMAD.WIDE.U32 R2, R7, R2, c[0x0][0x160]
        [0x0000_0000_ff01_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R1, RZ, RZ, 0x0
        [0x0000_0000_ff04_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R4, RZ, RZ, 0x0
        [0x0000_0001_0101_7810, 0x000f_e200_07ff_e0ff], // IADD3 R1, R1, 0x1, RZ
        [0x0000_0000_ff00_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R0, RZ, RZ, 0x0
        [0x0000_0001_0000_7810, 0x000f_e200_07ff_e0ff], // IADD3 R0, R0, 0x1, RZ
        [0x0000_0005_0000_780c, 0x000f_e200_03f0_6270], // ISETP.GE.AND P0, PT, R0, 0x5, PT
        [0x0000_0010_0000_0944, 0x000f_e200_03c0_0000], // @P0 CALL.REL.NOINC 0xc0
        [0xffff_ffc0_0000_7947, 0x000f_ea00_0383_ffff], // BRA 0x80
        [0x0000_0000_0404_7210, 0x000f_e200_07ff_e0ff], // IADD3 R4, R4, R0, RZ
        [0x0000_0003_0100_780c, 0x000f_e200_03f2_6270], // ISETP.GE.AND P1, PT, R1, 0x3, PT
        [0x0000_0010_0000_1944, 0x000f_e200_03c0_0000], // @P1 CALL.REL.NOINC 0x100
        [0xffff_ff60_0000_7947, 0x000f_ea00_0383_ffff], // BRA 0x60
        [0x0000_0004_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64], R4
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let result = run_ampere(
        code.as_flattened(),
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32 {
        assert_eq!(result[lane * 4], 15, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_jump_table_bounded_by_unsigned_minimum() {
    // Authored encodings, each checked with NVIDIA nvdisasm 12.9 at SM86,
    // in the form of Mario Kart World's jump tables: the index is
    // `IMNMX.U32` of the lane and 3, the table of program offsets is at
    // the start of the compiler constant bank c[1], and `SHF.R.S32.HI`
    // fills the pair's high register.
    let code = [
        [0x0000_0000_0007_7919, 0x000e_2200_0000_2100], // S2R R7, SR_TID.X
        [0x0000_0010_ff02_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R2, RZ, RZ, 0x10
        [0x0000_4600_0004_7ab9, 0x000f_e200_0000_0a00], // ULDC.64 UR4, c[0x0][0x118]
        [0x0000_5800_0702_7625, 0x040f_e200_078e_0002], // IMAD.WIDE.U32 R2, R7, R2, c[0x0][0x160]
        [0x0000_0003_0700_7817, 0x000f_e200_0380_0000], // IMNMX.U32 R0, R7, 0x3, PT
        [0x0000_0002_0005_7819, 0x000f_e200_0000_06ff], // SHF.L.U32 R5, R0, 0x2, RZ
        [0x0040_0000_0500_7b82, 0x000e_2200_0000_0800], // LDC R0, c[0x1][R5]
        [0x0000_001f_ff01_7819, 0x000f_e200_0001_1400], // SHF.R.S32.HI R1, RZ, 0x1f, R0
        [0xffff_ff70_0000_7949, 0x000f_ea00_0383_ffff], // BRX R0 -0x90
        [0x0000_000a_ff04_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R4, RZ, RZ, 0xa
        [0x0000_0050_0000_7947, 0x000f_ea00_0380_0000], // BRA 0x100
        [0x0000_0014_ff04_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R4, RZ, RZ, 0x14
        [0x0000_0030_0000_7947, 0x000f_ea00_0380_0000], // BRA 0x100
        [0x0000_001e_ff04_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R4, RZ, RZ, 0x1e
        [0x0000_0010_0000_7947, 0x000f_ea00_0380_0000], // BRA 0x100
        [0x0000_0028_ff04_7424, 0x000f_e200_078e_00ff], // IMAD.MOV.U32 R4, RZ, RZ, 0x28
        [0x0000_0004_0200_7986, 0x000f_e800_0c10_1904], // STG.E [R2.64], R4
        [0x0000_0000_0000_794d, 0x000f_ea00_0380_0000], // EXIT
    ];
    let table: [u32; 4] = [0x90, 0xb0, 0xd0, 0xf0];
    let result = run_ampere(
        code.as_flattened(),
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b11,
        table.iter().flat_map(|word| word.to_le_bytes()).collect(),
    );
    for lane in 0..32 {
        assert_eq!(
            result[lane * 4],
            10 * (lane.min(3) as u32 + 1),
            "lane {lane}"
        );
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_output_takes_masked_and_bounded_jump_tables() {
    // NVIDIA ptxas 12.9 output for `data/ampere_jumps.ptx` at sm_86, cut
    // after its EXIT. ptxas loads the jump tables from c[2]; the console's
    // compiler keeps them in the compiler constant bank c[1], which
    // translation reads, so the table loads are moved to c[1].
    let mut code = ampere_fixture(include_bytes!("data/ampere_jumps.sm86"));
    for word in code.iter_mut().step_by(2) {
        if *word & 0xfff == 0xb82 && (*word >> 54) & 0x1f == 2 {
            *word = *word & !(0x1f << 54) | 1 << 54;
        }
    }
    let tables: [u32; 9] = [0xb0, 0xd0, 0xf0, 0x110, 0x1c0, 0x1e0, 0x200, 0x220, 0x240];
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b11,
        tables.iter().flat_map(|word| word.to_le_bytes()).collect(),
    );
    for lane in 0..32u32 {
        let masked = 10 * (lane % 4 + 1);
        let bounded = if lane % 8 > 4 {
            99
        } else {
            50 + 10 * (lane % 8)
        };
        let words = [result[lane as usize], result[32 + lane as usize]];
        assert_eq!(words, [masked, bounded], "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_uniform_jump_tables_branch_through_brxu() {
    // NVIDIA ptxas 12.9 output for `data/ampere_uniform_jumps.ptx` at sm_86,
    // with its first table's sequence moved to the uniform datapath:
    // `ULDC UR8, c[0][0x170]` (sel), `ULOP3.LUT UR8, UR8, 0x3, URZ, 0xc0`,
    // `USHF.L.U32 UR8, UR8, 0x2, URZ`, `ULDC UR10, c[1][UR8]` and
    // `BRXU UR10`, and the second table's `LDC` moved to c[1], the
    // compiler constant bank translation reads.
    const UNIFORM_FLAG: u64 = 1 << (91 - 64);
    let mut code = ampere_fixture(include_bytes!("data/ampere_uniform_jumps.sm86"));
    let [branch, high] = [code[20], code[21]];
    let mut put =
        |index: usize, pair: [u64; 2]| code[2 * index..2 * index + 2].copy_from_slice(&pair);
    put(
        5,
        [0x7ab9 | (8 << 16) | (0x170 << 38), 0x000f_e200_0000_0800],
    );
    put(
        6,
        [
            0x7892 | (8 << 16) | (8 << 24) | (3 << 32),
            0x000f_c800_0f8e_c03f,
        ],
    );
    put(
        7,
        [
            0x7899 | (8 << 16) | (8 << 24) | (2 << 32),
            0x000f_c800_0800_063f,
        ],
    );
    put(
        9,
        [
            0x7abb | (10 << 16) | (8 << 24) | (1 << 54),
            0x000e_6200_0800_0800,
        ],
    );
    put(
        10,
        [
            (branch & !(0xfff | (0xff << 24))) | 0x958 | (10 << 24),
            high | UNIFORM_FLAG,
        ],
    );
    for word in code.iter_mut().step_by(2) {
        if *word & 0xfff == 0xb82 && (*word >> 54) & 0x1f == 2 {
            *word = *word & !(0x1f << 54) | 1 << 54;
        }
    }
    let tables: [u32; 9] = [0xb0, 0xd0, 0xf0, 0x110, 0x190, 0x1b0, 0x1d0, 0x1f0, 0x210];
    for (sel, masked, bounded) in [(2u32, 30, 70), (6, 30, 99)] {
        let mut constants: Vec<u8> = tables.iter().flat_map(|word| word.to_le_bytes()).collect();
        constants.resize(0x174, 0);
        constants[0x170..].copy_from_slice(&sel.to_le_bytes());
        let result = run_ampere(
            &code,
            ComputeState {
                local_size: [32, 1, 1],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            0b11,
            constants,
        );
        assert_eq!(result[..32], [masked; 32], "sel {sel}");
        assert_eq!(result[32..64], [bounded; 32], "sel {sel}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_conversions_round_select_parts_and_modifiers() {
    // NVIDIA ptxas 12.9 output for `data/ampere_conversions.ptx` at sm_86,
    // cut after its EXIT: `I2FP.F32.U32.RZ`, `I2F.U16 R7, R4.H1` and `FSEL`
    // with a negated register operand, the forms Mario Kart World uses.
    let code = ampere_fixture(include_bytes!("data/ampere_conversions.sm86"));
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1,
        Vec::new(),
    );
    for lane in 0..32u32 {
        let index = lane as usize;
        let x = lane as f32 + 0.5;
        let selected = if lane % 2 == 1 { -x } else { x };
        let constant = if lane % 2 == 1 { -x } else { 1.0 };
        let words = [
            result[index],
            result[32 + index],
            result[64 + index],
            result[96 + index],
        ];
        let expected = [(0x80_0000 + lane) as f32, lane as f32, selected, constant];
        assert_eq!(words, expected.map(f32::to_bits), "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_output_orders_strong_and_bounded_atomics() {
    check_ampere_ordering(&ampere_ordering_fixture());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_volta_form_reductions_address_a_register_pair() {
    // Mario Kart World's `RED` has the Volta form: bit 91 clear, no uniform
    // register, and bit 72 making the register address 64 bits wide. The
    // fixture's `RED` is rewritten from the uniform descriptor form.
    const VOLTA_FORM_CLEAR: u64 = 0xff | (1 << (90 - 64)) | (1 << (91 - 64));
    let mut code = ampere_ordering_fixture();
    let red = (0..code.len())
        .step_by(2)
        .find(|&index| code[index] & 0xfff == 0x98e)
        .expect("the fixture reduces with RED");
    code[red + 1] &= !VOLTA_FORM_CLEAR;
    check_ampere_ordering(&code);
}

/// NVIDIA ptxas 12.9 output for `data/ampere_ordering.ptx` at sm_86, cut
/// after its last EXIT.
fn ampere_ordering_fixture() -> Vec<u64> {
    ampere_fixture(include_bytes!("data/ampere_ordering.sm86"))
}

/// Runs the ordering fixture's code, whose counters are output words 0..4.
fn check_ampere_ordering(code: &[u64]) {
    let result = run_ampere(
        code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 4,
        },
        0b1,
        Vec::new(),
    );
    let increment = |old: u32, bound: u32| if old >= bound { 0 } else { old + 1 };
    let decrement = |old: u32, bound: u32| {
        if old == 0 || old > bound {
            bound
        } else {
            old - 1
        }
    };
    // Every order of 32 atomics returns the same old values and final value.
    let olds = |start: u32, step: &dyn Fn(u32) -> u32| {
        let mut value = start;
        let mut olds: Vec<_> = (0..32)
            .map(|_| {
                let old = value;
                value = step(old);
                old
            })
            .collect();
        olds.sort_unstable();
        (olds, value)
    };
    let sorted = |range: std::ops::Range<usize>| {
        let mut words = result[range].to_vec();
        words.sort_unstable();
        words
    };
    for lane in 0..32u32 {
        let lane_word = lane as usize;
        assert_eq!(result[64 + lane_word], 0x5a5a_5a5a + lane, "lane {lane}");
        assert_eq!(result[96 + lane_word], 2 * lane, "lane {lane}");
        assert_eq!(result[128 + lane_word], 2 * lane + 1, "lane {lane}");
    }
    let (global, global_final) = olds(0, &|old| increment(old, 9));
    let (down, down_final) = olds(3, &|old| decrement(old, 5));
    let (shared, shared_final) = olds(0, &|old| increment(old, 7));
    let (_, reduced_final) = olds(0, &|old| increment(old, 4));
    assert_eq!(sorted(160..192), global);
    assert_eq!(sorted(192..224), down);
    assert_eq!(sorted(224..256), shared);
    assert_eq!(
        result[..4],
        [global_final, down_final, shared_final, reduced_final]
    );
}

/// The Ampere texture bindings of `data/ampere_textures.ptx` with a bound
/// handle opcode: `TEX`, `TLD4`, `TLD`, `TMML`, `TXD`, `TXQ`, `SUATOM`,
/// `SUATOM.CAS`, `SURED`, `SULD` and `SUST`.
const AMPERE_BOUND_HANDLES: [u64; 13] = [
    0xb60, 0xb63, 0xb66, 0xb69, 0xb6c, 0xb6f, 0x593, 0x595, 0x59f, 0xb97, 0xb99, 0xb9b, 0xb9d,
];

/// The NVIDIA ptxas 12.9 output for `data/ampere_textures.ptx` at sm_86, cut
/// after its EXIT.
fn ampere_texture_fixture() -> Vec<u64> {
    ampere_fixture(include_bytes!("data/ampere_textures.sm86"))
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_strong_widths_and_wide_matches_keep_values() {
    // NVIDIA ptxas 12.9 output for `data/ampere_strong.ptx` at sm_86, cut
    // after its EXIT: strong 64-bit and 128-bit stores and loads, strong byte
    // and halfword stores, a strong signed halfword load and `MATCH.ALL.U64`.
    let code = ampere_fixture(include_bytes!("data/ampere_strong.sm86"));
    let mut constants = vec![0; 16_388];
    // The table word the parameter at 0x168 (4096) selects in bank 3.
    constants[16_384..].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1001,
        constants,
    );
    for lane in 0..32u32 {
        let word = |byte: u32| result[(byte + 16 * lane) as usize / 4];
        assert_eq!([word(0), word(4)], [lane, lane + 1], "lane {lane}");
        assert_eq!(
            [word(512), word(516), word(520), word(524)],
            [lane, lane + 1, lane + 2, lane + 3],
            "lane {lane}"
        );
        assert_eq!([word(1024), word(1028)], [2 * lane + 1, 4 * lane + 6]);
        // The high words differ, so the 64-bit values do not all match.
        assert_eq!([word(1032), word(1036)], [0, 0], "lane {lane}");
        let narrow = lane.wrapping_sub(16);
        assert_eq!(
            word(1536),
            (narrow & 0xff) | 0x5a00 | (narrow & 0xffff) << 16,
            "lane {lane}"
        );
        assert_eq!(word(1540), narrow, "lane {lane}");
        assert_eq!([word(1544), word(1548)], [u32::MAX, 1], "lane {lane}");
        assert_eq!(word(2048), 0x1234_5678, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_branch_conditions_and_indexed_constants() {
    // NVIDIA ptxas 12.9 `-O0` output for `data/ampere_conditions.ptx` at
    // sm_86, cut after its EXIT, with nine instructions replaced; nvdisasm
    // 12.9 reads them as `MOV R0, 0x30008` and `LDC.IS R11,
    // c[0x0][R0+0x160]` at 0x90 and 0xa0, `ULDC UR4, c[0x0][0x168]`, `ULDC
    // UR5, c[0x3][UR4]` and `MOV R0, UR5` at 0xb0 to 0xd0, `IADD3 R0, R0,
    // R11, RZ` at 0x180, `ISETP.GE.U32.AND P1, PT, R5, 0x1040, PT` at 0x1c0,
    // `@P0 BRA P1, 0x210` at 0x1e0 and `MEMBAR.SC.VC` at 0x290. R5 is the low
    // word of the lane's output address, so P1 holds for lanes 16 and up and
    // P0 for odd lanes. `LDC.IS` reads bank 3 at 0x168, the parameter.
    let code = ampere_fixture(include_bytes!("data/ampere_conditions.sm86"));
    let mut constants = vec![0; 4100];
    // The bank 3 word at the byte offset the parameter at 0x168 (4096) holds.
    constants[4096..].copy_from_slice(&33u32.to_le_bytes());
    let result = run_ampere(
        &code,
        ComputeState {
            local_size: [32, 1, 1],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        0b1001,
        constants,
    );
    for lane in 0..32usize {
        let taken = lane % 2 == 1 && lane >= 16;
        assert_eq!(result[lane], if taken { 1 } else { 2 }, "lane {lane}");
        assert_eq!(result[32 + lane], 33 + 4096, "lane {lane}");
    }
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_compiler_output_samples_and_writes_images() {
    check_ampere_textures(&ampere_texture_fixture());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_uniform_handles_sample_and_write_images() {
    // The fixture with every bound handle moved to a uniform register that
    // `ULDC UR60+i, c[bank][word]` fills ahead of the program, and each
    // texture and surface instruction in its uniform-handle form (operand
    // form 7 with bit 91, the register at bits 40..46).
    const ULDC_SCHEDULE: u64 = 0x000f_e200_0000_0800;
    const UNIFORM_FORM: u64 = 7 << 9;
    const UNIFORM_FLAG: u64 = 1 << (91 - 64);
    const HANDLE_FIELD: u64 = ((1 << 20) - 1) << 40;
    let code = ampere_texture_fixture();
    let mut handles = Vec::new();
    let mut body = Vec::new();
    for pair in code.chunks_exact(2) {
        let [mut low, mut high] = [pair[0], pair[1]];
        if AMPERE_BOUND_HANDLES.contains(&(low & 0xfff)) {
            let reference = (low & HANDLE_FIELD) >> 40;
            let index = handles
                .iter()
                .position(|&handle| handle == reference)
                .unwrap_or_else(|| {
                    handles.push(reference);
                    handles.len() - 1
                });
            low = (low & !(HANDLE_FIELD | 0xe00)) | UNIFORM_FORM | ((60 + index as u64) << 40);
            high |= UNIFORM_FLAG;
        }
        body.extend([low, high]);
    }
    let mut uniform = Vec::new();
    for (index, reference) in handles.into_iter().enumerate() {
        let (word, bank) = (reference & 0x3fff, reference >> 14);
        let register = 60 + index as u64;
        uniform.extend([
            0x7ab9 | (register << 16) | ((word * 4) << 38) | (bank << 54),
            ULDC_SCHEDULE,
        ]);
    }
    uniform.extend(body);
    check_ampere_textures(&uniform);
}

/// Runs a texture program over four invocations and checks its results:
/// words t*16.. hold the fetches, samples, gathers, queries and surface
/// accesses of `data/ampere_textures.ptx`, words 64+4t.. its half-precision
/// and clamped fetches.
fn check_ampere_textures(code: &[u64]) {
    use ash::vk;
    use jinnxd_shader::{
        ResourceCapture, ShaderIsa, Stage, TextureKey, TextureState, TransformFeedback,
    };
    use jinnxd_vulkan::{
        Format,
        gal::{
            Binding, BufferAccess as GalBufferAccess, BufferRange, DescriptorBinding, TextureInfo,
            ThreadedRenderer,
        },
        graphics::{
            AllocationSettings, ImageInfo, MemoryAllocationDomain, MemoryPoolClass, SamplerInfo,
            ViewInfo,
        },
    };
    let state = |format| TextureState {
        dimension: rspirv::spirv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format,
        normalized_coordinates: true,
    };
    // The texture, surface and 1x4 texture handles are the parameter words
    // at 0x168, 0x170 and 0x178.
    let key = |word| TextureKey {
        constant_buffer_slot: 0,
        handle: word,
    };
    let resources = ResourceCapture::capture(
        1,
        false,
        &[None; 18],
        0,
        0,
        &[
            (key(0x5a), state(rspirv::spirv::ImageFormat::Unknown)),
            (key(0x5c), state(rspirv::spirv::ImageFormat::R32ui)),
            (key(0x5e), state(rspirv::spirv::ImageFormat::Unknown)),
        ],
        TransformFeedback::Disabled,
    )
    .unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let input = CompilationInput::compute(
        StageCapture::compute(
            ShaderIsa::Ampere,
            code,
            &[],
            ComputeState {
                local_size: [4, 1, 1],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            resources,
        )
        .unwrap(),
        device.capabilities().shader_host(),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    validate(spirv::compile_compute(&input).unwrap().words());
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while matches!(ticket.poll(), ProgramStatus::Pending) && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let settings = AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(&device, &settings);
    let domain = |class| {
        Arc::new(MemoryAllocationDomain::new_profiled(
            device.clone(),
            class,
            settings.clone(),
            profile.clone(),
        ))
    };
    let (renderer, mut consumer) = ThreadedRenderer::with_domains(
        queue,
        compiler.clone(),
        domain(MemoryPoolClass::OptimalImage),
        domain(MemoryPoolClass::Buffer),
    )
    .unwrap();
    let ProgramSelection::Linked(program) = renderer.select_program(&ticket).unwrap() else {
        panic!("Ampere program not linked");
    };
    // An image of `levels` levels, a view of every level and, for a mip
    // chain, a view of each level.
    let image = |extent: [u32; 2], levels: u32, format, vk_format, usage| {
        let texture = renderer
            .create_texture_with_view_formats(
                TextureInfo {
                    image: ImageInfo {
                        format: vk_format,
                        usage: usage
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST,
                        mip_levels: levels,
                        ..ImageInfo::color(extent)
                    },
                    format,
                    samples: 1,
                },
                &[],
                false,
            )
            .unwrap();
        let view = |mips| {
            renderer
                .create_texture_view(
                    texture.clone(),
                    ViewInfo {
                        kind: vk::ImageViewType::TYPE_2D,
                        aspect: vk::ImageAspectFlags::COLOR,
                        mips,
                        layers: 0..1,
                        components: vk::ComponentMapping::default(),
                    },
                )
                .unwrap()
        };
        let levels_views: Vec<_> = if levels > 1 {
            (0..levels).map(|level| view(level..level + 1)).collect()
        } else {
            Vec::new()
        };
        (view(0..levels), levels_views)
    };
    let words = |values: &[u32]| -> Box<[u8]> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    // Texel i of the 2x2 texture holds 4i+1..4i+4 as floats; every texel of
    // level i of the 1x4 texture holds 200+10i+1..200+10i+4; surface (x, y)
    // holds 100+x+3y.
    let (texture, _) = image(
        [2, 2],
        1,
        Format::R32G32B32A32Float,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED,
    );
    let texels: Vec<u32> = (1..=16).map(|value| (value as f32).to_bits()).collect();
    renderer
        .set_texture_data(texture.id(), words(&texels).into())
        .unwrap();
    let (tall, tall_levels) = image(
        [1, 4],
        3,
        Format::R32G32B32A32Float,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED,
    );
    for (level, view) in tall_levels.iter().enumerate() {
        let texel = (1..=4).map(|component| ((200 + 10 * level + component) as f32).to_bits());
        let texels: Vec<u32> = texel.cycle().take(16 >> level).collect();
        renderer
            .set_texture_data(view.id(), words(&texels).into())
            .unwrap();
    }
    let (surface, _) = image(
        [3, 2],
        1,
        Format::R32Uint,
        vk::Format::R32_UINT,
        vk::ImageUsageFlags::STORAGE,
    );
    let initial: Vec<u32> = (100..106).collect();
    renderer
        .set_texture_data(surface.id(), words(&initial).into())
        .unwrap();
    let sampler = renderer.create_sampler(SamplerInfo::default()).unwrap();
    let output = renderer
        .create_buffer(4096, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(output, 0, &[0x5a; 4096]).unwrap();
    let constants = renderer
        .create_buffer(65_536, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    let mut bytes = vec![0u8; 65_536];
    bytes[0x160..0x168].copy_from_slice(&0x1_0000_1000u64.to_le_bytes());
    renderer.set_buffer_data(constants, 0, &bytes).unwrap();
    // The texture size query reads its render scale, 1.0 here, from the
    // support buffer, whose entries are 16 bytes apart from byte 192.
    let support_bytes = jinnxd_shader::spirv::SUPPORT_BUFFER_BYTES;
    let support = renderer
        .create_buffer(support_bytes as i32, GalBufferAccess::HOST_MEMORY)
        .unwrap();
    let mut scales = vec![0u8; support_bytes as usize];
    for entry in scales[192..].chunks_exact_mut(16) {
        entry[..4].copy_from_slice(&1f32.to_le_bytes());
    }
    renderer.set_buffer_data(support, 0, &scales).unwrap();
    let metadata = program.metadata().guest_metadata(Stage::Compute).unwrap();
    let mut bindings: Vec<_> = metadata
        .support_buffer
        .iter()
        .map(|binding| DescriptorBinding {
            set: binding.set,
            binding: binding.binding,
            elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                support,
                0,
                support_bytes as i32,
            ))],
        })
        .chain(
            metadata
                .constant_buffers
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                        constants, 0, 65_536
                    ))],
                }),
        )
        .chain(
            metadata
                .storage_buffers
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange {
                        write: descriptor.write,
                        ..BufferRange::new(output, 0, 4096)
                    })],
                }),
        )
        .chain(
            metadata
                .textures
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Image {
                        view: if descriptor.key == key(0x5e) {
                            tall.id()
                        } else {
                            texture.id()
                        },
                        sampler: Some(sampler.id()),
                    }],
                }),
        )
        .chain(metadata.images.iter().map(|descriptor| DescriptorBinding {
            set: descriptor.binding.set,
            binding: descriptor.binding.binding,
            elements: smallvec::smallvec![Binding::Image {
                view: surface.id(),
                sampler: None,
            }],
        }))
        .collect();
    let pipeline = renderer.pipeline();
    pipeline.set_program(program.program()).unwrap();
    pipeline.update_bindings(&mut bindings).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.close();
    while consumer.poll(&mut NoWindow).unwrap() {}
    let mut actual = vec![0; 4096];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    let image = renderer
        .with_texture_data(&surface, None, |bytes| bytes.to_vec())
        .unwrap();
    let words: Vec<u32> = actual
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    for lane in 0..4u32 {
        let texel =
            |index: u32| [1, 2, 3, 4].map(|component| ((4 * index + component) as f32).to_bits());
        let [x, y] = [lane & 1, lane >> 1];
        let fetched = texel(lane);
        let expected = [
            fetched[0],
            fetched[1],
            fetched[2],
            fetched[3],
            fetched[0],
            fetched[3],
            212f32.to_bits(),
            texel(1 + 2 * y)[2],
            texel(2)[0],
            texel(3)[0],
            texel(1)[0],
            texel(0)[0],
            2,
            2,
            100 + x + 3 * y,
            0x5a5a_5a5a,
        ];
        let start = lane as usize * 16;
        assert_eq!(words[start..start + 16], expected, "lane {lane}");
        // Exact half-precision bits of the texel's small integer components,
        // two to a word with the first in the low half.
        let half = |component: u32| {
            let bits = ((4 * lane + component) as f32).to_bits();
            (((bits >> 23) & 0xff) - 112) << 10 | ((bits >> 13) & 0x3ff)
        };
        let pairs = [1, 3].map(|first| half(first) | half(first + 1) << 16);
        let start = 64 + lane as usize * 4;
        assert_eq!(
            words[start..start + 4],
            [pairs[0], pairs[1], pairs[0], 222f32.to_bits()],
            "lane {lane}"
        );
    }
    let image: Vec<u32> = image
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(image, [1, 11, 112, 21, 31, 105]);
    drop((program, consumer, renderer, compiler, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

struct NoWindow;
impl jinnxd_vulkan::gal::WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }
    fn present(
        &mut self,
        _: &mut jinnxd_vulkan::Queue,
        _: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        _: Arc<jinnxd_vulkan::graphics::ImageView>,
        _: jinnxd_vulkan::gal::ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        unreachable!("compute dispatches do not present")
    }
}
