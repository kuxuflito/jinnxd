use ash::vk;
#[cfg(feature = "fault-injection")]
use jinnxd_vulkan::compute::CompileRejectReason;
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    graphics::*,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn source(push_size: u32) -> ProgramSource {
    let modules = [
        (
            vk::ShaderStageFlags::VERTEX,
            include_bytes!("../shaders/fullscreen.vert.spv").as_slice(),
        ),
        (
            vk::ShaderStageFlags::FRAGMENT,
            include_bytes!("../shaders/overlay.frag.spv").as_slice(),
        ),
    ];
    let stages = modules
        .into_iter()
        .map(|(stage, bytes)| unsafe {
            StageSource::new(
                stage,
                bytes
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    // Maintained stages declare VertexIndex and sixteen bytes of fragment color.
    unsafe {
        ProgramSource::new(
            stages,
            ShaderLayout {
                descriptors: vec![],
                push_constants: vec![
                    vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                        .size(push_size),
                ],
            },
            None,
        )
    }
    .unwrap()
}
fn ready(ticket: &jinnxd_vulkan::compute::ProgramCompileTicket) -> Arc<ShaderProgram> {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Pending => {}
            other => panic!("unexpected preparation status: {other:?}"),
        }
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn prepared_programs_join_work_despite_retained_results() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_pending_shaders: 4,
            max_cached_shaders: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(source(16), Priority::Demand)
        .unwrap();
    gate.wait_entered(1);
    let join = compiler
        .try_prepare_program(source(16), Priority::Speculative)
        .unwrap();
    assert!(matches!(first.poll(), ProgramStatus::Pending));
    assert!(matches!(join.poll(), ProgramStatus::Pending));
    gate.release(0);
    let one = ready(&first);
    assert!(Arc::ptr_eq(&one, &ready(&join)));
    drop(gate);
    let second = compiler
        .try_prepare_program(source(32), Priority::Demand)
        .unwrap();
    let two = ready(&second);
    let third = compiler
        .try_prepare_program(source(48), Priority::Demand)
        .unwrap();
    let owner = Arc::downgrade(&one);
    assert!(owner.upgrade().is_some());
    drop((one, first, join));
    assert!(owner.upgrade().is_none());
    let three = ready(&third);
    assert!(!Arc::ptr_eq(&two, &three));
    compiler.shutdown();
    assert!(matches!(second.poll(), ProgramStatus::Ready(_)));
    assert!(matches!(third.poll(), ProgramStatus::Ready(_)));
    drop((second, third, two, three, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn cancelled_preparation_keeps_other_tickets_without_publishing() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(source(16), Priority::Demand)
        .unwrap();
    gate.wait_entered(1);
    let join = compiler
        .try_prepare_program(source(16), Priority::Demand)
        .unwrap();
    assert!(compiler.cancel_program_shared(&join));
    assert!(matches!(first.poll(), ProgramStatus::Cancelled));
    assert!(matches!(join.poll(), ProgramStatus::Cancelled));
    compiler.close();
    assert_eq!(
        compiler
            .try_prepare_program(source(32), Priority::Demand)
            .unwrap_err()
            .reason,
        CompileRejectReason::Closed
    );
    gate.release(0);
    compiler.shutdown();
    assert!(matches!(first.poll(), ProgramStatus::Cancelled));
    drop((gate, first, join, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn worker_failures_do_not_publish_programs() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let capture = source(16);
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_spirv_bytes: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let ticket = compiler
        .try_prepare_program(capture, Priority::Demand)
        .unwrap();
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Pending => {}
            ProgramStatus::Failed(error) => {
                assert!(matches!(
                    &*error,
                    jinnxd_vulkan::Error::InvalidComputeInput(_)
                ));
                break;
            }
            status => panic!("unexpected worker failure status: {status:?}"),
        }
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    compiler.shutdown();
    assert!(matches!(ticket.poll(), ProgramStatus::Failed(_)));
    drop((ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn permuted_stages_and_layouts_join_pending_preparation() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    fn capture(reverse: bool) -> ProgramSource {
        let modules = [
            (
                vk::ShaderStageFlags::VERTEX,
                include_bytes!("../shaders/fullscreen.vert.spv").as_slice(),
            ),
            (
                vk::ShaderStageFlags::FRAGMENT,
                include_bytes!("../shaders/overlay.frag.spv").as_slice(),
            ),
        ];
        let mut stages: Vec<_> = modules
            .into_iter()
            .map(|(stage, bytes)| unsafe {
                StageSource::new(
                    stage,
                    bytes
                        .chunks_exact(4)
                        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                        .collect(),
                )
                .unwrap()
            })
            .collect();
        let mut descriptors: Vec<_> = [1, 2]
            .into_iter()
            .map(|binding| DescriptorDeclaration {
                set: 0,
                binding,
                kind: vk::DescriptorType::UNIFORM_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::VERTEX,
                min_size: 16,
            })
            .collect();
        let mut push_constants = vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(16),
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(16)
                .size(16),
        ];
        if reverse {
            stages.reverse();
            descriptors.reverse();
            push_constants.reverse();
        }
        unsafe {
            ProgramSource::new(
                stages,
                ShaderLayout {
                    descriptors,
                    push_constants,
                },
                None,
            )
        }
        .unwrap()
    }
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(capture(false), Priority::Demand)
        .unwrap();
    gate.wait_entered(1);
    let second = compiler
        .try_prepare_program(capture(true), Priority::Demand)
        .unwrap();
    assert!(matches!(second.poll(), ProgramStatus::Pending));
    gate.release(0);
    drop(gate);
    let first_program = ready(&first);
    let second_program = ready(&second);
    assert!(Arc::ptr_eq(&first_program, &second_program));
    compiler.shutdown();
    drop((
        first,
        second,
        first_program,
        second_program,
        compiler,
        queue,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn default_cache_retains_more_than_thirty_two_native_stages() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let mut programs = Vec::new();
    for index in 0..17 {
        let ticket = compiler
            .try_prepare_program(source(16 + 4 * index), Priority::Demand)
            .unwrap();
        programs.push(ready(&ticket));
    }
    for (index, program) in programs.iter().enumerate() {
        let ticket = compiler
            .try_prepare_program(source(16 + 4 * index as u32), Priority::Demand)
            .unwrap();
        assert!(Arc::ptr_eq(program, &ready(&ticket)));
    }
    let retained = Arc::downgrade(&programs[0]);
    drop(programs);
    assert!(retained.upgrade().is_some());
    compiler.shutdown();
    assert!(retained.upgrade().is_none());
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn program_cache_counts_stages_and_excludes_oversized_groups() {
    for cache_limit in [1, 2] {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut compiler = ComputeCompiler::new(
            device.clone(),
            CompileLimits {
                workers: 1,
                max_pending_shaders: 8,
                max_cached_shaders: Some(cache_limit),
                ..Default::default()
            },
        )
        .unwrap();
        let first = compiler
            .try_prepare_program(source(16), Priority::Demand)
            .unwrap();
        let first_program = ready(&first);
        let first_owner = Arc::downgrade(&first_program);
        if cache_limit == 1 {
            let uncached = compiler
                .try_prepare_program(source(16), Priority::Demand)
                .unwrap();
            let uncached_program = ready(&uncached);
            assert!(
                !Arc::ptr_eq(&first_program, &uncached_program),
                "two-stage group must not enter one-stage cache"
            );
            drop((first_program, first, uncached, uncached_program));
        } else {
            let cached_first = compiler
                .try_prepare_program(source(16), Priority::Demand)
                .unwrap();
            let cached_first_program = ready(&cached_first);
            assert!(Arc::ptr_eq(&first_program, &cached_first_program));
            drop((cached_first, cached_first_program));
            let second = compiler
                .try_prepare_program(source(32), Priority::Demand)
                .unwrap();
            let second_program = ready(&second);
            let replaced = compiler
                .try_prepare_program(source(16), Priority::Demand)
                .unwrap();
            let replaced_program = ready(&replaced);
            assert!(
                !Arc::ptr_eq(&first_program, &replaced_program),
                "second two-stage group must evict first from two-stage cache"
            );
            let cached = compiler
                .try_prepare_program(source(16), Priority::Demand)
                .unwrap();
            let cached_program = ready(&cached);
            assert!(Arc::ptr_eq(&replaced_program, &cached_program));
            drop((
                first,
                first_program,
                second,
                second_program,
                replaced,
                replaced_program,
                cached,
                cached_program,
            ));
        }
        compiler.shutdown();
        assert!(first_owner.upgrade().is_none());
        drop((compiler, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}

fn specialization_source(values: Vec<(u32, u32)>) -> ProgramSource {
    let words = include_bytes!("shaders/specialization.comp.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    // The maintained module writes exactly two words with a fixed local size.
    unsafe {
        ProgramSource::new(
            vec![
                StageSource::new(vk::ShaderStageFlags::COMPUTE, words)
                    .unwrap()
                    .with_specialization(values)
                    .unwrap(),
            ],
            ShaderLayout {
                descriptors: vec![DescriptorDeclaration {
                    set: 0,
                    binding: 0,
                    kind: vk::DescriptorType::STORAGE_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 8,
                }],
                push_constants: vec![],
            },
            Some([1; 3]),
        )
    }
    .unwrap()
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn specialization_values_select_distinct_cached_programs() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(
            specialization_source(vec![(0, 26), (1, 7.5f32.to_bits())]),
            Priority::Demand,
        )
        .unwrap();
    let program = ready(&ticket);
    let reordered = compiler
        .try_prepare_program(
            specialization_source(vec![(1, 7.5f32.to_bits()), (0, 26)]),
            Priority::Demand,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&program, &ready(&reordered)));
    let changed = compiler
        .try_prepare_program(
            specialization_source(vec![(0, 43), (1, (-3.0f32).to_bits())]),
            Priority::Demand,
        )
        .unwrap();
    let other = ready(&changed);
    assert!(!Arc::ptr_eq(&program, &other));
    compiler.shutdown();
    drop((
        program, other, ticket, reordered, changed, compiler, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
fn specialization_capture_rejects_duplicate_ids() {
    let words = include_bytes!("shaders/specialization.comp.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let stage = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words).unwrap() };
    assert!(unsafe { stage.with_specialization(vec![(0, 26), (0, 43)]) }.is_err());
}
