use super::*;
use crate::{
    shader_capture_tests::{find, scanned_static_programs},
    shader_prewarm::StaticProgramFile,
    shader_session::{
        PrewarmMode, ProcessShaderSession, ShaderCacheNamespace, ShaderSessionOptions,
        TranslationTarget,
    },
};
use jinnxd_shader::{AddressTranslation, TaskStage, blocks::BufferForm};
use jinnxd_vulkan::{Device, Instance, compute::CompileLimits, compute::ProgramStatus};

/// A stored translation whose driver binary is missing is created when the game creates the
/// program, without translating it again: its draw finds it ready. Preparing shaders then skips it.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn stored_programs_without_binaries_are_ready_before_a_draw() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let directory = std::env::temp_dir().join(format!("jdx-created-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let programs = scanned_static_programs();
    let static_programs = directory.join("static-programs.bin");
    StaticProgramFile::write(&static_programs, &programs).unwrap();
    let translation = HostDriverTranslation {
        host: device.capabilities().shader_host(),
        bindings: device.binding_policy(),
        handle_slot: 2,
        buffers: BufferForm::Descriptors,
        address_translation: AddressTranslation::Tables,
        task_stage: TaskStage::Native,
        selectable_banks: 0,
        unaligned_storage_buffers: false,
    };
    let session = |prewarm| {
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let options = ShaderSessionOptions {
            namespace: Some(ShaderCacheNamespace::program(1)),
            cache_directory: Some(directory.clone()),
            static_programs: Some(static_programs.clone()),
            translation: TranslationTarget::HostDriver(translation),
            prewarm,
            ..Default::default()
        };
        let mut session = ProcessShaderSession::new(compiler, options).unwrap();
        session.initialize(|| false);
        session
    };
    let source =
        host_driver_source(&programs[0], translation, TransformFeedback::Disabled).unwrap();
    for stored in [false, true] {
        let mut session = session(PrewarmMode::default());
        let cache = session.cache_handle().unwrap();
        let programs_of_game = CreatedProgramCompiler {
            compiler: session.compiler().clone(),
            shader_cache: Some(cache.clone()),
            prewarmer: session.prewarmer().cloned(),
            translation,
        };
        assert_eq!(programs_of_game.stored(&source).is_some(), stored);
        let (program, record) = programs_of_game
            .translate(
                &programs[0],
                None,
                StageReplacements::new([], Arc::default()),
            )
            .unwrap();
        programs_of_game.compile(&program, &(Arc::new(|| ()) as LiftThread));
        if let Some(record) = record {
            programs_of_game.store(&program, record);
        }
        let drawn = session.compiler().demand_background(&program.0).unwrap();
        assert!(matches!(drawn.poll(), ProgramStatus::Ready(_)));
        cache.flush().unwrap();
        let stats = cache.stats();
        assert!(
            stats.binary_hits == 0 && stats.binary_misses > 0,
            "{stats:?}"
        );
        drop((program, programs_of_game, drawn));
        session.shutdown().unwrap();
        drop((cache, session));
        // The draw's own record would load the program at start.
        std::fs::remove_dir_all(find(&directory, "binaries").unwrap()).unwrap();
        std::fs::remove_dir_all(find(&directory, "translated").unwrap()).unwrap();
    }
    let mut prepare = session(PrewarmMode::Prepare);
    let progress = prepare.status().poll().static_programs;
    assert_eq!(
        (progress.prepared_programs, progress.failed_programs),
        (0, 0)
    );
    prepare.shutdown().unwrap();
    drop((prepare, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    std::fs::remove_dir_all(directory).unwrap();
}
