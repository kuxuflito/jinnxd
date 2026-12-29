#[path = "../common/mod.rs"]
mod common;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::{ComputeClass, ComputeExecutor, HostSyncFlags, MappingKind};
use jinnxd_memory::GuestMemory;
use jinnxd_vulkan::fault::ComputeBuildGate;
use jinnxd_vulkan::{Device, Instance};

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn qmd_dispatch_updates_guest_storage_after_native_completion() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-instruction-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "atomic-0-unsigned")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let (memory, cpu) = common::process(20);
    let owner = memory.retained_owner();
    let (runtime, _) = crate::GpuRuntime::new();
    let maps = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
    let mut resources = test_support::Resources::with_runtime(
        native.take_producer(),
        owner.clone(),
        maps.clone(),
        runtime,
        std::rc::Rc::default(),
    )
    .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(0x1000, cpu, 20 * 4096, MappingKind::PITCH)
        .unwrap();
    // Pool address zero is mapped independently of the shader stage address.
    // Sparse capture preserves its declaration without reading unused TICs.
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(0, cpu + 0x13000, 4096, MappingKind::PITCH)
        .unwrap();
    memory
        .write(cpu + 0x13000 + 20, &(1u32 << 31).to_le_bytes())
        .unwrap();
    let pool_config = crate::PoolConfig {
        texture_address: 0,
        texture_maximum: 0,
        sampler_address: 0,
        sampler_maximum: 7,
        texture_buffer_slot: 2,
        sampler_index: crate::SamplerIndex::Independent,
    };
    let maps = resources.read_view();
    let captured = resources
        .view()
        .capture_captured_resources_at(
            &maps,
            jinnxd_shader::Stage::Compute,
            &[],
            pool_config,
            jinnxd_shader::TransformFeedback::Disabled,
        )
        .unwrap();
    assert_eq!(captured.texture_pool_length(), 1);
    assert_eq!(captured.sampler_pool_length(), 8);
    let compiler = native.compiler.clone();
    for (output, code_offset) in [(0x4000u64, 0u64), (0x4004, 0), (0x4000, 0x10000)] {
        let mut qmd = [0u32; 64];
        qmd[12] = 1;
        qmd[13] = 1 | (1 << 16);
        qmd[18] = 1 << 16;
        qmd[19] = 1 | (1 << 16);
        qmd[20] = 1;
        qmd[29] = 0x3000;
        qmd[30] = 16 << 15;
        memory
            .write(
                cpu,
                &qmd.into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        memory.write(cpu + 0x1000 + code_offset, &code).unwrap();
        if code_offset != 0 {
            // The existing BRA encoding reaches the same atomic fixture beyond
            // a 64 KiB snapshot boundary.
            let branch = 0xe240_0000_0007_000f | ((code_offset - 8) << 20);
            memory.write(cpu + 0x1000, &0u64.to_le_bytes()).unwrap();
            memory.write(cpu + 0x1008, &branch.to_le_bytes()).unwrap();
            // The final dense code identity includes skipped bytes between
            // the branch and target, so that complete extent stays mapped.
        }
        let mut cb = [0; 16];
        cb[..8].copy_from_slice(&output.to_le_bytes());
        cb[8..12].copy_from_slice(&16u32.to_le_bytes());
        memory.write(cpu + 0x2000, &cb).unwrap();
        let initial = [0xface_cafeu32, 37, 0xdead_beef, 0xbad0_0000, 0xfeed_beef];
        memory
            .write(
                cpu + output - 0x1000 - 4,
                &initial
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        resources.advance_sequence();
        let mut engine = ComputeClass::new(crate::GpuArchitecture::Maxwell);
        engine.write(0x2b4, 0x10).unwrap();
        engine.write(0x160c, 0x2000).unwrap();
        // Unused TIC entries require no mapped backing or pool-wide snapshot.
        engine.write(0x1578, 0x8000_0000).unwrap();
        engine.write(0x157c, 0x003f_ffff).unwrap();
        engine.write(0x2bc, 2).unwrap();
        // The dispatch is published before its program is created; with the
        // creation held, remapping its code and uniforms changes nothing.
        let gate = (output == 0x4000).then(ComputeBuildGate::arm);
        let mut executor = ComputeExecutor::new();
        executor
            .dispatch(
                &engine,
                &engine
                    .read_qmd(
                        engine.qmd_address(),
                        &resources.view(),
                        crate::compute::QmdTracking::Untracked,
                    )
                    .unwrap(),
                crate::compute::GroupCounts::Qmd,
                &mut resources.view(),
                &compiler,
            )
            .unwrap();
        if let Some(gate) = &gate {
            gate.wait_entered(1);
        }
        if code_offset != 0 {
            memory.write(cpu + 0x5000, &0u64.to_le_bytes()).unwrap();
            memory
                .write(cpu + 0x5008, &0xe300_0000_0007_000fu64.to_le_bytes())
                .unwrap();
            resources
                .address_space()
                .lock()
                .unwrap()
                .unmap(0x2000 + code_offset, 4096)
                .unwrap();
            resources
                .address_space()
                .lock()
                .unwrap()
                .map(0x2000 + code_offset, cpu + 0x5000, 4096, MappingKind::PITCH)
                .unwrap();
        }
        let mut replacement = [0; 16];
        replacement[..8].copy_from_slice(&0x5000u64.to_le_bytes());
        replacement[8..12].copy_from_slice(&16u32.to_le_bytes());
        memory.write(cpu + 0x4000, &replacement).unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .unmap(0x3000, 4096)
            .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(0x3000, cpu + 0x4000, 4096, MappingKind::PITCH)
            .unwrap();
        // The captured UBO keeps its original CPU range through a GPU remap.
        // Compilation also consumes the captured shader after guest code changes.
        memory
            .write(
                cpu + 0x1000,
                &[0u64, 0xe300_0000_0007_000f]
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        if let Some(gate) = &gate {
            gate.release(0);
        }
        drop(gate);
        resources.publish_host_sync(HostSyncFlags::FORCE).unwrap();
        let mut output_bytes = [0; 20];
        owner
            .cpu_view()
            .read(cpu + output - 0x1000 - 4, &mut output_bytes)
            .unwrap();
        let output_words: Vec<_> = output_bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(
            output_words,
            vec![0xface_cafe, 38, 37, 0xbad0_0000, 0xfeed_beef]
        );
        let mut untouched = [0; 16];
        memory.read(cpu + 0x4000, &mut untouched).unwrap();
        assert_eq!(untouched, replacement);
        resources
            .address_space()
            .lock()
            .unwrap()
            .unmap(0x3000, 4096)
            .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(0x3000, cpu + 0x2000, 4096, MappingKind::PITCH)
            .unwrap();
        if code_offset != 0 {
            resources
                .address_space()
                .lock()
                .unwrap()
                .unmap(0x2000 + code_offset, 4096)
                .unwrap();
            resources
                .address_space()
                .lock()
                .unwrap()
                .map(
                    0x2000 + code_offset,
                    cpu + 0x1000 + code_offset,
                    4096,
                    MappingKind::PITCH,
                )
                .unwrap();
        }
    }
    drop((resources, compiler, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn qmd_cb1_capture_handles_tiny_and_large_declared_ranges() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-discovery.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["id"] == "brx")
            .unwrap();
    let code: Vec<u8> = record["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let cb1: Vec<u8> = record["cb1"]
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (memory, cpu) = common::process(35);
    for declared_size in [1, 0x10001] {
        let (device, queue) = Device::headless(&instance).unwrap();
        let maximum_uniform_range = device.limits().max_uniform_buffer_range;
        let mut native = gal::Native::new(device.clone(), queue);
        let mut resources =
            test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(0x1000, cpu, 35 * 4096, MappingKind::PITCH)
            .unwrap();
        let mut qmd = [0u32; 64];
        qmd[12] = 1;
        qmd[13] = 1 | (1 << 16);
        qmd[18] = 1 << 16;
        qmd[19] = 1 | (1 << 16);
        qmd[20] = 2;
        qmd[31] = 0x3000;
        qmd[32] = declared_size << 15;
        memory
            .write(
                cpu,
                &qmd.into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        memory.write(cpu + 0x1000, &code).unwrap();
        memory.write(cpu + 0x2000, &cb1).unwrap();
        let mut engine = ComputeClass::new(crate::GpuArchitecture::Maxwell);
        engine.write(0x2b4, 0x10).unwrap();
        engine.write(0x160c, 0x2000).unwrap();
        let mut executor = ComputeExecutor::new();
        executor
            .dispatch(
                &engine,
                &engine
                    .read_qmd(
                        engine.qmd_address(),
                        &resources.view(),
                        crate::compute::QmdTracking::Untracked,
                    )
                    .unwrap(),
                crate::compute::GroupCounts::Qmd,
                &mut resources.view(),
                &native.compiler,
            )
            .unwrap();
        drop((executor, resources));
        // Execution forwards the declared range. The consumer rejects a native
        // descriptor range beyond the device limit and ends that render stream.
        let result = native.finish();
        if declared_size > maximum_uniform_range {
            assert!(matches!(result, Err(jinnxd_vulkan::Error::DeviceLimit(_))));
        } else {
            result.unwrap();
        }
        let mut unchanged = vec![0; cb1.len()];
        memory.read(cpu + 0x2000, &mut unchanged).unwrap();
        assert_eq!(unchanged, cb1);
    }
    drop(instance);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn extending_texel_binding_preserves_written_guest_words() {
    dispatch_with_extending_texel(0x9000);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unaligned_storage_and_extending_texel_keep_guest_words() {
    dispatch_with_extending_texel(0x900c);
}

fn dispatch_with_extending_texel(output: u64) {
    // Existing scalar Maxwell buffer fetch: texel 1, then store through CB0.
    let words = [
        0u64,
        0x4c98000000070008,
        0x010000000017f001,
        0xdc0000008ff70104,
        0,
        0xeedc000000070804,
        0xe30000000007000f,
    ];
    let code: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let (memory, cpu) = common::process(20);
    let owner = memory.retained_owner();
    let (runtime, _) = crate::GpuRuntime::new();
    let maps = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
    let mut resources = test_support::Resources::with_runtime(
        native.take_producer(),
        owner.clone(),
        maps.clone(),
        runtime,
        std::rc::Rc::default(),
    )
    .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(0x1000, cpu, 20 * 4096, MappingKind::PITCH)
        .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(0, cpu + 0x13000, 4096, MappingKind::PITCH)
        .unwrap();
    let tic = [0x7ff8fu32, 0x9000, 0, 0, (3072 - 1) | (6 << 23), 0, 0, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    memory.write(cpu + 0x13000, &tic).unwrap();
    let compiler = native.compiler.clone();
    let mut qmd = [0u32; 64];
    qmd[12] = 1;
    qmd[13] = 1 | (1 << 16);
    qmd[18] = 1 << 16;
    qmd[19] = 1 | (1 << 16);
    qmd[20] = 3;
    qmd[29] = 0x3000;
    qmd[30] = 16 << 15;
    qmd[31] = 0x5000;
    qmd[32] = 4 << 15;
    memory
        .write(
            cpu,
            &qmd.into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory.write(cpu + 0x1000, &code).unwrap();
    let mut cb = [0; 16];
    cb[..8].copy_from_slice(&output.to_le_bytes());
    cb[8..12].copy_from_slice(&16u32.to_le_bytes());
    memory.write(cpu + 0x2000, &cb).unwrap();
    // The bound texel handle is in CB1; CB0 word0 is the storage address.
    memory.write(cpu + 0x4000, &0u32.to_le_bytes()).unwrap();
    let initial = [0xface_cafeu32, 0, 5f32.to_bits(), 0xbad0_0000, 0xfeed_beef];
    memory
        .write(
            cpu + output - 0x1000 - 4,
            &initial
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory.write(cpu + 0x8004, &5f32.to_le_bytes()).unwrap();
    resources.advance_sequence();
    let mut engine = ComputeClass::new(crate::GpuArchitecture::Maxwell);
    engine.write(0x2b4, 0x10).unwrap();
    engine.write(0x160c, 0x2000).unwrap();
    engine.write(0x1578, 0).unwrap();
    engine.write(0x157c, 0).unwrap();
    engine.write(0x2608, 1).unwrap();
    engine.write(0x2bc, 2).unwrap();
    let mut executor = ComputeExecutor::new();
    executor
        .dispatch(
            &engine,
            &engine
                .read_qmd(
                    engine.qmd_address(),
                    &resources.view(),
                    crate::compute::QmdTracking::Untracked,
                )
                .unwrap(),
            crate::compute::GroupCounts::Qmd,
            &mut resources.view(),
            &compiler,
        )
        .unwrap();
    resources.publish_host_sync(HostSyncFlags::FORCE).unwrap();
    let mut output_bytes = [0; 20];
    owner
        .cpu_view()
        .read(cpu + output - 0x1000 - 4, &mut output_bytes)
        .unwrap();
    let output_words: Vec<_> = output_bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    // Texel 1 is distinct from the output word. Guards and source stay defined.
    assert_eq!(
        output_words,
        vec![
            0xface_cafe,
            5f32.to_bits(),
            5f32.to_bits(),
            0xbad0_0000,
            0xfeed_beef
        ]
    );
    drop((resources, compiler, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
