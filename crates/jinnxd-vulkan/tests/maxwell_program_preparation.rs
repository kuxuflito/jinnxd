use ash::vk;
use jinnxd_shader::spirv;
#[cfg(feature = "fault-injection")]
use jinnxd_shader::{
    AlphaTest, CompileOptions, InputTopology, TessellationPatch, TessellationSpacing,
};
use jinnxd_shader::{
    CompilationInput, GraphicsState, HostCapabilities, ResourceCapture, Stage, StageCapture,
    TransformFeedback,
};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{
        CompileLimits, CompileRejectReason, ComputeCompiler, Priority, ProgramLookup,
        ProgramSource, ProgramStatus, ShaderCacheConfig, ShaderCacheHandle,
    },
    graphics::*,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "common/maxwell_graphics.rs"]
mod maxwell_graphics;
use maxwell_graphics::{EXIT, minimal as input, mov, state};

fn stage(kind: u64) -> StageCapture {
    stage_with_state(kind, state())
}
fn stage_with_state(kind: u64, state: GraphicsState) -> StageCapture {
    coded_stage(kind, state, &[EXIT], 0, 0)
}
fn coded_stage(
    kind: u64,
    state: GraphicsState,
    code: &[u64],
    output_map: u32,
    constant_mask: u32,
) -> StageCapture {
    let mut words = vec![0; 10];
    words[0] = kind << 10;
    words[9] = u64::from(output_map);
    for instructions in code.chunks(3) {
        words.push(0);
        words.extend(instructions);
    }
    StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &words,
        &[],
        state,
        ResourceCapture::capture(
            constant_mask,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap(),
    )
    .unwrap()
}
fn color_input(host: HostCapabilities) -> CompilationInput {
    let template = input(host);
    let movc = (0x1326 << 50) | (7 << 16);
    let vertex = coded_stage(
        1,
        state(),
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        0,
        0,
    );
    let fragment = coded_stage(
        5,
        state(),
        &[movc, mov(1, 0), mov(2, 0), mov(3, 1f32.to_bits()), EXIT],
        15,
        1,
    );
    CompilationInput::graphics(
        vec![vertex, fragment],
        None,
        host,
        template.bindings(),
        template.options(),
    )
    .unwrap()
}
fn storage_input(host: HostCapabilities, write: bool) -> CompilationInput {
    let template = color_input(host);
    let mut code = vec![
        (0x1326 << 50) | 4 | (7 << 16),
        (0x3bb4 << 50) | (4 << 48) | (4 << 8) | (7 << 16),
        mov(1, 0),
        mov(2, 0),
        mov(3, 1f32.to_bits()),
    ];
    if write {
        code.push((0x3bb6 << 50) | (4 << 48) | (4 << 8) | (7 << 16));
    }
    code.push(EXIT);
    CompilationInput::graphics(
        vec![
            template.stages()[0].clone(),
            coded_stage(5, state(), &code, 15, 1),
        ],
        None,
        host,
        template.bindings(),
        template.options(),
    )
    .unwrap()
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn worker_discovered_graphics_layout_survives_compiler_shutdown() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(
            ProgramSource::guest(color_input(device.capabilities().shader_host())).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    let program = ready(&ticket);
    compiler.shutdown();
    let metadata = program.guest_metadata(Stage::Fragment).unwrap();
    let cb = metadata.constant_buffers[0];
    assert_eq!(cb.slot, 0);
    assert!(!cb.write);
    assert!(
        program
            .guest_metadata(Stage::Vertex)
            .unwrap()
            .constant_buffers
            .is_empty()
    );
    let declaration = program
        .layout()
        .descriptors
        .iter()
        .find(|declaration| {
            declaration.set == cb.binding.set && declaration.binding == cb.binding.binding
        })
        .unwrap();
    assert_eq!(
        (declaration.set, declaration.binding),
        (cb.binding.set, cb.binding.binding)
    );
    assert_eq!(declaration.stages, vk::ShaderStageFlags::FRAGMENT);
    drop((program, ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn persistent_shaders_reopen_and_reuse_dynamic_uniforms() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let directory = std::env::temp_dir().join(format!("jdx-program-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let configuration = ShaderCacheConfig::new(&directory, "graphics-restart")
        .with_dump_directory(directory.join("dumps"));
    let source = ProgramSource::guest(color_input(device.capabilities().shader_host())).unwrap();
    let mut cold = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    cold.configure_cache(configuration.clone()).unwrap();
    let first = cold
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    let first_program = ready(&first);
    cold.open_cache(configuration.clone())
        .unwrap()
        .flush()
        .unwrap();
    assert!(cold.cache_stats().writes >= 2);
    let title_dump = std::fs::read_dir(directory.join("dumps"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let dump_files = std::fs::read_dir(&title_dump)
        .unwrap()
        .map(|file| file.unwrap().path())
        .collect::<Vec<_>>();
    assert_eq!(dump_files.len(), 2);
    let guest_dump = dump_files
        .iter()
        .find(|path| path.to_string_lossy().ends_with("guest.json"))
        .unwrap();
    let guest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(guest_dump).unwrap()).unwrap();
    assert_eq!(
        guest["stages"][0]["raw_graphics_header"]
            .as_array()
            .unwrap()
            .len(),
        10
    );
    let host_dump = dump_files
        .iter()
        .find(|path| path.to_string_lossy().ends_with("host.json"))
        .unwrap();
    let host: serde_json::Value =
        serde_json::from_slice(&std::fs::read(host_dump).unwrap()).unwrap();
    assert!(host["stages"].as_array().unwrap().len() >= 2);
    cold.shutdown();
    let mut warm = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    warm.configure_cache(configuration).unwrap();
    let demanded = warm.try_prepare_program(source, Priority::Demand).unwrap();
    let program = ready(&demanded);
    assert_eq!(warm.cache_stats().translation_hits, 1);
    assert_eq!(warm.cache_stats().binary_hits, 1);
    // Dynamic UBO contents are captured for worker ownership, but do not
    // specialize MOV from a constant buffer. A new draw still binds new data.
    let template = color_input(device.capabilities().shader_host());
    let stages = template
        .stages()
        .iter()
        .map(|stage| {
            let mut buffers = std::array::from_fn(|_| None);
            if stage.stage() == Stage::Fragment {
                buffers[0] = Some(std::sync::Arc::<[u32]>::from([0, 0, 0, 0]));
            }
            stage.clone().with_resources(
                ResourceCapture::capture_guest_sparse(
                    buffers,
                    false,
                    0,
                    0,
                    0,
                    TransformFeedback::Disabled,
                )
                .unwrap(),
            )
        })
        .collect();
    let updated_source = ProgramSource::guest(
        CompilationInput::graphics(
            stages,
            None,
            *template.host(),
            template.bindings(),
            template.options(),
        )
        .unwrap(),
    )
    .unwrap();
    let updated = warm
        .try_prepare_program(updated_source, Priority::Demand)
        .unwrap();
    assert!(
        Arc::ptr_eq(&program, &ready(&updated)),
        "dynamic uniform data recompiled a shader"
    );
    assert_eq!(warm.cache_stats().translation_hits, 1);
    warm.shutdown();
    drop((
        program,
        updated,
        first_program,
        first,
        cold,
        demanded,
        warm,
        queue,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn graphics_storage_metadata_preserves_write_access() {
    for write in [false, true] {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
        let ticket = compiler
            .try_prepare_program(
                ProgramSource::guest(storage_input(device.capabilities().shader_host(), write))
                    .unwrap(),
                Priority::Demand,
            )
            .unwrap();
        let program = ready(&ticket);
        let metadata = program.guest_metadata(Stage::Fragment).unwrap();
        assert_eq!(metadata.storage_buffers.len(), 1);
        assert_eq!(metadata.storage_buffers[0].write, write);
        compiler.shutdown();
        drop((program, ticket, compiler, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
fn ready(ticket: &jinnxd_vulkan::compute::ProgramCompileTicket) -> Arc<ShaderProgram> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Pending => {}
            status => panic!("unexpected program preparation status: {status:?}"),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn pending_duplicates_share_stage_quota_and_keep_metadata() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_pending_shaders: 2,
            max_cached_shaders: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let capture = input(device.capabilities().shader_host());
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(
            ProgramSource::guest(capture.clone()).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    gate.wait_entered(1);
    let prepared = first
        .prepared_metadata()
        .expect("access metadata must precede native creation");
    assert_eq!(prepared.stages().len(), 2);
    for stage in [Stage::Vertex, Stage::Fragment] {
        let metadata = prepared.stage_metadata(stage).unwrap();
        assert!(metadata.storage_buffers.is_empty());
        assert!(metadata.images.is_empty());
    }
    let joined = compiler
        .try_prepare_program(
            ProgramSource::guest(capture).unwrap(),
            Priority::Speculative,
        )
        .unwrap();
    assert!(matches!(first.poll(), ProgramStatus::Pending));
    assert!(matches!(joined.poll(), ProgramStatus::Pending));
    assert!(Arc::ptr_eq(&prepared, &joined.prepared_metadata().unwrap()));
    let mut distinct = input(device.capabilities().shader_host());
    // Debug options are captured specialization, even for identical code.
    distinct = CompilationInput::graphics(
        distinct.stages().to_vec(),
        None,
        *distinct.host(),
        distinct.bindings(),
        CompileOptions {
            analyze_vertex_inputs: !distinct.options().analyze_vertex_inputs,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    assert_eq!(
        compiler
            .try_prepare_program(
                ProgramSource::guest(distinct).unwrap(),
                Priority::Speculative
            )
            .unwrap_err()
            .reason,
        CompileRejectReason::ShadersFull
    );
    gate.release(0);
    drop(gate);
    let program = ready(&first);
    assert!(Arc::ptr_eq(&program, &ready(&joined)));
    compiler.shutdown();
    for stage in [Stage::Vertex, Stage::Fragment] {
        let metadata = program.guest_metadata(stage).unwrap();
        assert!(metadata.constant_buffers.is_empty());
        assert!(metadata.storage_buffers.is_empty());
    }
    // Only the support buffer, which every program declares.
    assert_eq!(
        program
            .layout()
            .descriptors
            .iter()
            .map(|declaration| (declaration.set, declaration.binding))
            .collect::<Vec<_>>(),
        [(0, 0)]
    );
    scoped_cache_ownership(&device);
    drop((program, first, joined, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// A worker translation enters the disk cache after native program creation.
/// While creation runs, the cache holds no record of it.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_worker_translation_is_saved_once_its_program_is_created() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let (device, _queue) = Device::headless(&instance).unwrap();
    let directory = std::env::temp_dir().join(format!("jdx-worker-save-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let configuration = ShaderCacheConfig::new(&directory, "worker-save");
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    compiler.configure_cache(configuration.clone()).unwrap();
    let cache = compiler.open_cache(configuration).unwrap();
    let saved = || {
        cache.flush().unwrap();
        cache.cached_programs_while(Some, || true).count()
    };
    let gate = ComputeBuildGate::arm();
    let ticket = compiler
        .try_prepare_program(
            ProgramSource::guest(input(device.capabilities().shader_host())).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    gate.wait_entered(1);
    assert_eq!(saved(), 0, "the program is still being created");
    gate.release(0);
    drop(gate);
    ready(&ticket);
    assert_eq!(saved(), 1);
    compiler.shutdown();
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn an_ended_games_programs_are_freed_without_those_of_others() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, _queue) = Device::headless(&instance).unwrap();
    let directory = std::env::temp_dir().join(format!("jdx-ended-game-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let open = |title| {
        let configuration = ShaderCacheConfig::new(&directory, title);
        compiler.open_cache(configuration).unwrap()
    };
    let (ended, running) = (open("ended"), open("running"));
    let prepare = |cache: Option<&ShaderCacheHandle>| {
        let source = ProgramSource::guest(input(device.capabilities().shader_host())).unwrap();
        let source = source.with_cache_handle(cache.cloned());
        ready(
            &compiler
                .try_prepare_program(source, Priority::Demand)
                .unwrap(),
        )
    };
    let running_program = prepare(Some(&running));
    // A game with a disk cache, and one without.
    for ended in [Some(&ended), None] {
        let ended_program = Arc::downgrade(&prepare(ended));
        compiler.release_programs(ended);
        // The worker that made the program holds it until it has published it.
        let deadline = Instant::now() + Duration::from_secs(10);
        while ended_program.strong_count() != 0 {
            assert!(Instant::now() < deadline, "the ended game's program stays");
            std::thread::yield_now();
        }
    }
    assert!(Arc::ptr_eq(&running_program, &prepare(Some(&running))));
    drop(running_program);
    compiler.shutdown();
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "fault-injection")]
fn scoped_cache_ownership(device: &Arc<Device>) {
    use jinnxd_vulkan::{compute::ShaderCacheConfig, fault::ComputeBuildGate};
    let directory = std::env::temp_dir().join(format!("jdx-cache-scope-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            workers: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let config_a = ShaderCacheConfig::new(directory.join("records"), "0000000000000001");
    let a = compiler.open_cache(config_a.clone()).unwrap();
    assert_eq!(a, compiler.open_cache(config_a.clone()).unwrap());
    compiler.configure_cache(config_a).unwrap();
    let capture = input(device.capabilities().shader_host());
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(
            ProgramSource::guest(capture.clone()).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    gate.wait_entered(1);
    let different = CompilationInput::graphics(
        capture.stages().to_vec(),
        None,
        *capture.host(),
        capture.bindings(),
        CompileOptions {
            analyze_vertex_inputs: !capture.options().analyze_vertex_inputs,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let occupying = compiler
        .try_prepare_program(
            ProgramSource::guest(different.clone()).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    gate.wait_entered(2);
    let different = color_input(device.capabilities().shader_host());
    let queued = compiler
        .try_prepare_program(
            ProgramSource::guest(different.clone()).unwrap(),
            Priority::Speculative,
        )
        .unwrap();
    let joined = compiler
        .try_prepare_program(
            ProgramSource::guest(different.clone())
                .unwrap()
                .with_cache_handle(Some(a.clone())),
            Priority::Speculative,
        )
        .unwrap();
    assert!(
        !compiler.cancel_speculative_program(&queued),
        "another startup interest owns the queued job"
    );
    let config_b = ShaderCacheConfig::new(directory.join("records"), "0000000000000002");
    let b = compiler.open_cache(config_b.clone()).unwrap();
    compiler.configure_cache(config_b).unwrap();
    gate.release(0);
    gate.release(1);
    drop(gate);
    let first_program = ready(&first);
    let occupying_program = ready(&occupying);
    let queued_program = ready(&queued);
    assert!(Arc::ptr_eq(&queued_program, &ready(&joined)));
    a.flush().unwrap();
    assert!(
        a.stats().writes >= 2,
        "both jobs persist to the cache selected at admission"
    );
    assert_eq!(b.stats().writes, 0);
    let other = compiler
        .try_prepare_program(ProgramSource::guest(different).unwrap(), Priority::Demand)
        .unwrap();
    let other_program = ready(&other);
    assert!(!Arc::ptr_eq(&queued_program, &other_program));
    b.flush().unwrap();
    assert!(b.stats().writes >= 2);
    let mut dump_configuration =
        ShaderCacheConfig::new(directory.join("never-persistent"), "homebrew")
            .with_dump_directory(directory.join("dumps"));
    dump_configuration.persistent = false;
    let dump = compiler.open_cache(dump_configuration.clone()).unwrap();
    compiler.configure_cache(dump_configuration).unwrap();
    let dumped = compiler
        .try_prepare_program(
            ProgramSource::guest(capture.clone()).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    let dumped_program = ready(&dumped);
    assert_eq!(dump.stats().writes, 0);
    assert!(!directory.join("never-persistent").exists());
    let files = || {
        std::fs::read_dir(directory.join("dumps"))
            .unwrap()
            .flat_map(|entry| std::fs::read_dir(entry.unwrap().path()).unwrap())
            .count()
    };
    assert_eq!(files(), 2);
    let disabled = compiler
        .try_prepare_program(
            ProgramSource::guest(capture)
                .unwrap()
                .with_cache_handle(None),
            Priority::Demand,
        )
        .unwrap();
    let disabled_program = ready(&disabled);
    assert!(!Arc::ptr_eq(&dumped_program, &disabled_program));
    assert_eq!(
        files(),
        2,
        "explicit disabled policy must not inherit default dumps"
    );
    compiler.shutdown();
    drop((
        first_program,
        occupying_program,
        queued_program,
        other_program,
        dumped_program,
        disabled_program,
        first,
        occupying,
        queued,
        joined,
        other,
        dumped,
        disabled,
        a,
        b,
        dump,
        compiler,
    ));
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn maxwell_admission_checks_stages_links_host_and_budget() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let capture = input(host);
    for kinds in [vec![1, 2, 3, 5], vec![1, 2, 3, 4, 5]] {
        let supported = CompilationInput::graphics(
            kinds.into_iter().map(stage).collect(),
            None,
            host,
            capture.bindings(),
            capture.options(),
        )
        .unwrap();
        assert!(ProgramSource::guest(supported).is_ok());
    }
    for kinds in [vec![1, 2, 5], vec![1, 3, 5], vec![4, 5]] {
        let unsupported = CompilationInput::graphics(
            kinds.into_iter().map(stage).collect(),
            None,
            host,
            capture.bindings(),
            capture.options(),
        )
        .unwrap();
        assert!(ProgramSource::guest(unsupported).is_err());
    }
    let linked = CompilationInput::graphics(
        capture.stages().to_vec(),
        Some(stage(1)),
        host,
        capture.bindings(),
        capture.options(),
    )
    .unwrap();
    let linked_source = ProgramSource::guest(linked).unwrap();
    let mut wrong_host = host;
    wrong_host.shader_float64 = !host.shader_float64;
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let linked_ticket = compiler
        .try_prepare_program(linked_source, Priority::Demand)
        .unwrap();
    let linked_program = ready(&linked_ticket);
    assert!(linked_program.guest_metadata(Stage::Vertex).is_some());
    assert!(linked_program.guest_metadata(Stage::Fragment).is_some());
    assert!(linked_program.vertex_as_compute().is_none());
    drop((linked_program, linked_ticket));
    let rejected = compiler
        .try_prepare_program(
            ProgramSource::guest(input(wrong_host)).unwrap(),
            Priority::Demand,
        )
        .unwrap_err();
    assert_eq!(rejected.reason, CompileRejectReason::InvalidInput);
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn cancelling_maxwell_program_allows_retry_after_worker_retires() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_pending_shaders: 2,
            max_cached_shaders: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let source = ProgramSource::guest(input(device.capabilities().shader_host())).unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    gate.wait_entered(1);
    let joined = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    assert!(compiler.cancel_program_shared(&joined));
    assert!(matches!(first.poll(), ProgramStatus::Cancelled));
    gate.release(0);
    drop(gate);
    // Cancellation publishes immediately; the worker still owns its native
    // permits until the native call returns and its result is discarded.
    let deadline = Instant::now() + Duration::from_secs(20);
    let retry = loop {
        match compiler.try_prepare_program(source.clone(), Priority::Demand) {
            Ok(ticket) if matches!(ticket.poll(), ProgramStatus::Cancelled) => {}
            Ok(ticket) => break ticket,
            Err(rejected) => panic!("demand program refused: {:?}", rejected.reason),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    };
    let program = ready(&retry);
    compiler.shutdown();
    assert!(matches!(first.poll(), ProgramStatus::Cancelled));
    assert!(program.guest_metadata(Stage::Vertex).is_some());
    drop((
        first, joined, retry, program, compiler, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn worker_spirv_budget_failure_keeps_typed_failed_ticket() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_spirv_bytes: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let ticket = compiler
        .try_prepare_program(
            ProgramSource::guest(input(device.capabilities().shader_host())).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Pending => {}
            ProgramStatus::Failed(error) => {
                assert!(matches!(
                    &*error,
                    jinnxd_vulkan::Error::InvalidComputeInput("emitted SPIR-V exceeds limit")
                ));
                break;
            }
            status => panic!("unexpected program failure status: {status:?}"),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    compiler.shutdown();
    assert!(matches!(ticket.poll(), ProgramStatus::Failed(_)));
    drop((ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unsupported_maxwell_state_is_a_worker_failure() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let mut unsupported = state();
    unsupported.origin_upper_left = false;
    let template = input(host);
    let capture = CompilationInput::graphics(
        vec![stage(1), stage_with_state(5, unsupported)],
        None,
        host,
        template.bindings(),
        template.options(),
    )
    .unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(capture).unwrap(), Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Pending => {}
            ProgramStatus::Failed(error) => {
                assert!(matches!(
                    &*error,
                    jinnxd_vulkan::Error::GuestShader(spirv::ShaderError::UnsupportedState(
                        "Vulkan fragment coordinate origin (invalid SPIR-V)"
                    ))
                ));
                break;
            }
            status => panic!("unexpected unsupported-state status: {status:?}"),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    compiler.shutdown();
    drop((ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// A draw that needs a program a background thread holds joins the creation that runs, hands the
/// one that waits to a compiler worker, and creates neither twice; a request that joins the
/// running creation lifts its thread too. Only the programs draws used enter the disk cache, and
/// one withdrawn or dropped leaves the compiler.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_draw_overtakes_and_joins_background_programs() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let directory = std::env::temp_dir().join(format!("jdx-background-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let configuration = ShaderCacheConfig::new(&directory, "background");
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    compiler.configure_cache(configuration.clone()).unwrap();
    let cache = compiler.open_cache(configuration).unwrap();
    let translate = |input| {
        let source = ProgramSource::guest(input)
            .unwrap()
            .with_cache_handle(Some(cache.clone()));
        let (inline, _) = compiler.translate_background(&source).unwrap();
        (source, compiler.admit_background(inline, None).unwrap())
    };
    let lifts = Arc::new(AtomicUsize::new(0));
    let counted = lifts.clone();
    let lift: jinnxd_vulkan::compute::LiftThread = Arc::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    });
    let (_, withdrawn) = translate(storage_input(host, false));
    compiler.withdraw_background(&withdrawn);
    compiler.create_background(&withdrawn, &lift);
    assert!(compiler.demand_background(&withdrawn).is_none());
    // One program made from two contents waits until neither has it.
    let (source, first) = translate(storage_input(host, false));
    let (_, second) = translate(storage_input(host, false));
    let queued = || {
        let lookup = compiler.lookup(source.clone(), Priority::Speculative);
        matches!(lookup.unwrap(), ProgramLookup::Joined(_))
    };
    drop(first);
    assert!(queued());
    drop(second);
    assert!(!queued());
    let (_, undrawn) = translate(storage_input(host, false));
    compiler.create_background(&undrawn, &lift);
    let (running_source, running) = translate(input(host));
    let (waiting_source, waiting) = translate(color_input(host));
    let gate = ComputeBuildGate::arm();
    let tickets = std::thread::scope(|scope| {
        scope.spawn(|| compiler.create_background(&running, &lift));
        gate.wait_entered(1);
        compiler
            .try_prepare_program(running.source().clone(), Priority::Demand)
            .unwrap();
        assert_eq!(lifts.load(Ordering::Relaxed), 1);
        let running_ticket = compiler.demand_background(&running).unwrap();
        let waiting_ticket = compiler.demand_background(&waiting).unwrap();
        // The background thread stays in the first creation, so a worker entered the second.
        gate.wait_entered(2);
        compiler.create_background(&waiting, &lift);
        assert!(matches!(waiting_ticket.poll(), ProgramStatus::Pending));
        drop(gate);
        [running_ticket, waiting_ticket]
    });
    for (source, ticket) in [running_source, waiting_source].into_iter().zip(tickets) {
        let program = ready(&ticket);
        let later = compiler
            .try_prepare_program(source, Priority::Demand)
            .unwrap();
        assert!(Arc::ptr_eq(&program, &ready(&later)));
    }
    compiler.shutdown();
    cache.flush().unwrap();
    assert_eq!(cache.cached_programs_while(Some, || true).count(), 2);
    drop((
        withdrawn, undrawn, running, waiting, cache, compiler, queue, device, instance,
    ));
    std::fs::remove_dir_all(directory).unwrap();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ready_cache_keys_vertex_prefix_specializations() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let template = input(host);
    let source = |value, suffix, prewarm| {
        let mut code = vec![
            mov(0, value),
            mov(1, 0),
            mov(2, 0),
            mov(3, 1f32.to_bits()),
            EXIT,
        ];
        if suffix {
            code.extend([mov(0, 99), EXIT]);
        }
        let fragment = coded_stage(5, state(), &code, 15, 0);
        let stages = vec![template.stages()[0].clone(), fragment];
        let stages = if prewarm {
            stages
                .into_iter()
                .map(|stage| stage.with_resources(ResourceCapture::static_prewarm(false)))
                .collect()
        } else {
            stages
        };
        let input =
            CompilationInput::graphics(stages, None, host, template.bindings(), template.options())
                .unwrap();
        ProgramSource::guest(input).unwrap()
    };
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let mut programs = Vec::new();
    for value in 0..17 {
        let ticket = compiler
            .try_prepare_program(source(value, false, true), Priority::Demand)
            .unwrap();
        programs.push(ready(&ticket));
    }
    for (value, expected) in programs.iter().enumerate() {
        let ticket = compiler
            .try_prepare_program(source(value as u32, true, false), Priority::Demand)
            .unwrap();
        assert!(
            Arc::ptr_eq(expected, &ready(&ticket)),
            "unused suffix and live resource capture must reuse the prewarmed program"
        );
    }
    let changed = compiler
        .try_prepare_program(source(100, false, false), Priority::Demand)
        .unwrap();
    let changed_program = ready(&changed);
    assert!(
        programs
            .iter()
            .all(|program| !Arc::ptr_eq(program, &changed_program))
    );
    let mut bounded = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_cached_shaders: Some(2),
            ..CompileLimits::default()
        },
    )
    .unwrap();
    let first = ready(
        &bounded
            .try_prepare_program(source(0, false, true), Priority::Demand)
            .unwrap(),
    );
    let second = ready(
        &bounded
            .try_prepare_program(source(1, false, true), Priority::Demand)
            .unwrap(),
    );
    let replaced = ready(
        &bounded
            .try_prepare_program(source(0, true, false), Priority::Demand)
            .unwrap(),
    );
    assert!(
        !Arc::ptr_eq(&first, &replaced),
        "bounded eviction must remove the old code index"
    );
    let cached = ready(
        &bounded
            .try_prepare_program(source(0, true, false), Priority::Demand)
            .unwrap(),
    );
    assert!(Arc::ptr_eq(&replaced, &cached));
    bounded.shutdown();
    drop((first, second, replaced, cached, bounded));
    compiler.shutdown();
    drop((
        changed,
        changed_program,
        programs,
        compiler,
        queue,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ready_cache_combines_stage_code_ids_before_specialization() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, _) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let template = input(host);
    let mut compiler = ComputeCompiler::new(device, CompileLimits::default()).unwrap();
    let source = |vertex, fragment, raw_header_bit| {
        let vertex = coded_stage(1, state(), &[mov(0, vertex), EXIT], 0, 0);
        let fragment = coded_stage(
            5,
            state(),
            &[
                mov(0, fragment),
                mov(1, 0),
                mov(2, 0),
                mov(3, 1f32.to_bits()),
                EXIT,
            ],
            15,
            0,
        );
        let mut words = fragment.raw_graphics_header().unwrap().to_vec();
        words[9] |= u64::from(raw_header_bit) << 63;
        words.extend(fragment.discovery().code_words());
        let fragment = StageCapture::graphics(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            state(),
            fragment.resources().clone(),
        )
        .unwrap();
        ProgramSource::guest(
            CompilationInput::graphics(
                vec![vertex, fragment],
                None,
                host,
                template.bindings(),
                template.options(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let mut programs = Vec::new();
    for vertex in 0..4 {
        for fragment in 0..4 {
            programs.push(ready(
                &compiler
                    .try_prepare_program(source(vertex, fragment, false), Priority::Demand)
                    .unwrap(),
            ));
        }
    }
    for vertex in 0..4 {
        for fragment in 0..4 {
            let program = ready(
                &compiler
                    .try_prepare_program(source(vertex, fragment, false), Priority::Demand)
                    .unwrap(),
            );
            assert!(Arc::ptr_eq(
                &program,
                &programs[(vertex * 4 + fragment) as usize]
            ));
        }
    }
    let changed = ready(
        &compiler
            .try_prepare_program(source(0, 0, true), Priority::Demand)
            .unwrap(),
    );
    assert!(
        !Arc::ptr_eq(&changed, &programs[0]),
        "raw header bytes belong to the code identity"
    );
    compiler.shutdown();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ready_cache_distinguishes_active_alpha_test_state() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let source = |graphics: GraphicsState| {
        let template = input(host);
        let fragment = coded_stage(
            5,
            graphics.clone(),
            &[
                mov(0, 1f32.to_bits()),
                mov(1, 0),
                mov(2, 0),
                mov(3, 0.5f32.to_bits()),
                EXIT,
            ],
            15,
            0,
        );
        ProgramSource::guest(
            CompilationInput::graphics(
                vec![stage_with_state(1, graphics), fragment],
                None,
                host,
                template.bindings(),
                template.options(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(source(state()), Priority::Demand)
        .unwrap();
    let original = ready(&ticket);
    let mut disabled = state();
    disabled.alpha_to_coverage_dither = true;
    disabled.alpha_test_reference_bits = 0.75f32.to_bits();
    let ticket = compiler
        .try_prepare_program(source(disabled), Priority::Demand)
        .unwrap();
    assert!(
        Arc::ptr_eq(&original, &ready(&ticket)),
        "inactive dither and alpha-test reference must reuse the program"
    );
    let mut disabled = state();
    disabled.alpha_to_coverage = true;
    let ticket = compiler
        .try_prepare_program(source(disabled), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &ready(&ticket)),
        "pipeline alpha to coverage must select a distinct program for early fragment tests"
    );

    let mut dither = state();
    dither.alpha_to_coverage = true;
    dither.alpha_to_coverage_dither = true;
    let ticket = compiler
        .try_prepare_program(source(dither), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &ready(&ticket)),
        "active coverage dithering must select a distinct program"
    );
    let mut tested = state();
    tested.alpha_test = AlphaTest::Greater;
    tested.alpha_test_reference_bits = 0.25f32.to_bits();
    let ticket = compiler
        .try_prepare_program(source(tested.clone()), Priority::Demand)
        .unwrap();
    let first_test = ready(&ticket);
    tested.alpha_test_reference_bits = 0.75f32.to_bits();
    let ticket = compiler
        .try_prepare_program(source(tested), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&first_test, &ready(&ticket)),
        "a queried alpha-test reference must remain part of the key"
    );
    compiler.shutdown();
    drop((
        original, first_test, ticket, compiler, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ready_cache_ignores_unused_state_but_keeps_point_size() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let source = |graphics: GraphicsState| {
        let template = input(host);
        ProgramSource::guest(
            CompilationInput::graphics(
                vec![
                    stage_with_state(1, graphics.clone()),
                    stage_with_state(5, graphics),
                ],
                None,
                host,
                template.bindings(),
                template.options(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(source(state()), Priority::Demand)
        .unwrap();
    let original = ready(&ticket);
    let mut unused = state();
    unused.topology = InputTopology::Lines;
    unused.tessellation.patch = TessellationPatch::Quads;
    unused.tessellation.spacing = TessellationSpacing::FractionalEven;
    unused.tessellation.counter_clockwise = true;
    unused.constant_buffer_draw_parameters = true;
    unused.program_point_size = true;
    let ticket = compiler
        .try_prepare_program(source(unused), Priority::Demand)
        .unwrap();
    assert!(
        Arc::ptr_eq(&original, &ready(&ticket)),
        "unqueried graphics dependencies must reuse the program"
    );
    // Ordinary vertex entry bakes PointSize even when the guest flag is inactive.
    let mut point_size = state();
    point_size.point_size_bits = 4f32.to_bits();
    let ticket = compiler
        .try_prepare_program(source(point_size), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &ready(&ticket)),
        "emitted PointSize must not be normalized with its unconsumed flag"
    );
    let mut early_z = state();
    early_z.early_z_force = true;
    let ticket = compiler
        .try_prepare_program(source(early_z), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &ready(&ticket)),
        "emitted EarlyFragmentTests must remain distinct"
    );
    compiler.shutdown();
    drop((original, ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ready_cache_keeps_vertex_a_consumed_topology() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let source = |topology| {
        let template = input(host);
        let graphics = GraphicsState {
            topology,
            ..state()
        };
        // VertexA supplies R0 from SR_INVOCATION_INFO; VertexB stores it to Position.
        let vertex_a = coded_stage(1, graphics.clone(), &[0xf0c8_0000_01d7_0000, EXIT], 0, 0);
        let vertex_b = coded_stage(1, graphics.clone(), &[0xeff0_0000_0707_ff00, EXIT], 0, 0);
        ProgramSource::guest(
            CompilationInput::graphics(
                vec![vertex_b, stage_with_state(5, graphics)],
                Some(vertex_a),
                host,
                template.bindings(),
                template.options(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(source(InputTopology::Triangles), Priority::Demand)
        .unwrap();
    let original = ready(&ticket);
    assert!(
        original
            .guest_metadata(Stage::Vertex)
            .unwrap()
            .uses_topology_constant
    );
    let ticket = compiler
        .try_prepare_program(source(InputTopology::Lines), Priority::Demand)
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &ready(&ticket)),
        "VertexA's consulted topology must remain in the linked key"
    );
    compiler.shutdown();
    drop((original, ticket, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn inline_inflight_join_keeps_metadata_under_aggregate_pressure() {
    use jinnxd_shader::spirv::{CompiledShaderMetadata, compile_graphics, prepare_graphics};
    use jinnxd_vulkan::{compute::PreparedGeneration, fault::ComputeBuildGate};
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let first_input = input(host);
    let second_input = color_input(host);
    let first_output = Arc::new(compile_graphics(&first_input).unwrap());
    let second_output = Arc::new(compile_graphics(&second_input).unwrap());
    let first_bytes = ProgramSource::guest(first_input.clone())
        .unwrap()
        .canonical_translation(first_output.as_ref())
        .input_bytes()
        .unwrap();
    let second_bytes = ProgramSource::guest(second_input.clone())
        .unwrap()
        .canonical_translation(second_output.as_ref())
        .input_bytes()
        .unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            workers: 1,
            max_input_bytes: first_bytes + second_bytes - 1,
            max_cached_shaders: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    let first_inline = compiler
        .finish_preparation(
            ProgramSource::guest(first_input.clone()).unwrap(),
            first_input.clone(),
            PreparedGeneration::Graphics(prepare_graphics(&first_input).unwrap()),
        )
        .unwrap();
    let second_inline = compiler
        .finish_preparation(
            ProgramSource::guest(second_input.clone()).unwrap(),
            second_input.clone(),
            PreparedGeneration::Graphics(prepare_graphics(&second_input).unwrap()),
        )
        .unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler.admit_prepared(first_inline).unwrap().ticket;
    gate.wait_entered(1);
    let metadata = first
        .prepared_metadata()
        .expect("metadata must precede native creation");
    assert_eq!(metadata.stages().len(), 2);
    for stage in [Stage::Vertex, Stage::Fragment] {
        assert_eq!(
            metadata.stage_metadata(stage),
            first_output.stage_metadata(stage)
        );
    }
    let joined_preparation = compiler
        .finish_preparation(
            ProgramSource::guest(first_input.clone()).unwrap(),
            first_input.clone(),
            PreparedGeneration::Graphics(prepare_graphics(&first_input).unwrap()),
        )
        .unwrap();
    let joined = compiler.admit_prepared(joined_preparation).unwrap().ticket;
    assert!(Arc::ptr_eq(&metadata, &joined.prepared_metadata().unwrap()));
    // A translated program is handed to the backend even above the input
    // budget: its draw waits for program creation.
    let second = compiler.admit_prepared(second_inline).unwrap().ticket;
    assert!(second.prepared_metadata().is_some());
    drop(gate);
    let first_program = ready(&first);
    let second_program = ready(&second);
    let native_words = second_program.translation_words_for_test();
    assert_eq!(native_words.len(), second_output.stages().len());
    for ((kind, words), stage) in native_words.iter().zip(second_output.stages()) {
        let expected_kind = match stage.stage() {
            Stage::Vertex => vk::ShaderStageFlags::VERTEX,
            Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
            _ => panic!("unexpected fixture stage"),
        };
        assert_eq!(*kind, expected_kind);
        assert_eq!(&words[..], stage.words());
    }
    drop((first, joined, first_program, metadata));
    compiler.shutdown();
    drop((second, second_program));
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
