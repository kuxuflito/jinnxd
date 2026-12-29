#[path = "../common/mod.rs"]
mod common;
use crate::{GpuAddressSpace, MappingKind, shader_capture::*};
use jinnxd_shader::{ShaderIsa, Stage, TextureKey, TransformFeedback};
use std::sync::Arc;

#[test]
fn snapshots_reuse_data_and_track_guest_writes_and_remaps() {
    let (process, cpu) = common::process(4);
    let owner = process.retained_owner();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4 * 4096, MappingKind::PITCH).unwrap();
    let view = owner.device_view();
    view.write(cpu, &0xe300_0000_0007_000fu64.to_le_bytes())
        .unwrap();
    let mut snapshots = ShaderSnapshotCache::default();
    let first = snapshots.code(&maps, &view, 0x1000).unwrap();
    let warm = snapshots.code(&maps, &view, 0x1000).unwrap();
    assert!(Arc::ptr_eq(&first, &warm));
    view.write(cpu, &0x1234u64.to_le_bytes()).unwrap();
    let changed = snapshots.code(&maps, &view, 0x1000).unwrap();
    assert_eq!(changed[0], 0x1234);
    assert_ne!(changed[0], first[0]);
    assert!(!Arc::ptr_eq(&changed, &first));
    maps.map(0x1000, cpu + 4096, 4096, MappingKind::PITCH)
        .unwrap();
    let remapped = snapshots.code(&maps, &view, 0x1000).unwrap();
    assert_eq!(remapped[0], 0);
    assert_eq!(changed[0], 0x1234);
}

#[test]
fn cpu_snapshots_keep_slot_prefix_without_descriptors() {
    use jinnxd_shader::{CaptureError, ComputeState, StageCapture};
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 2).then_some(ShaderBuffer {
                address: cpu,
                size: 7,
            })
        }),
        texture_pool_address: 0x2000,
        texture_pool_length: 1 << 22,
        sampler_pool_length: 1,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 2,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let key = TextureKey {
        constant_buffer_slot: 2,
        handle: 0,
    };
    let mut cache = ShaderSnapshotCache::default();
    let stage = |resources| {
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &[],
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            resources,
        )
        .unwrap()
    };
    // The texture slot's bounded prefix is captured; descriptors are read
    // live by translation.
    let initial = stage(
        cache
            .resources_cpu(&maps, &view, Stage::Compute, &request)
            .unwrap(),
    );
    assert_eq!(initial.resources().constant_buffer_word(2, 0), Some(0));
    // Every stage keeps its own words, the task and mesh stages included;
    // Mario Kart World's mesh captures once indexed past the stage table.
    for stage in Stage::ALL {
        cache.resources_cpu(&maps, &view, stage, &request).unwrap();
    }
    assert_eq!(
        initial.resources().texture(key),
        Err(CaptureError::RequiredTextureDescriptor {
            stage: Stage::Compute,
            index: 0,
        })
    );
}

fn static_shader_archive() -> Vec<u8> {
    let mut archive = vec![0; 0x1a0];
    archive[..4].copy_from_slice(b"BAHS");
    archive[0x1c..0x20].copy_from_slice(&0x80u32.to_le_bytes());
    for (block, kind, relative, wrapper) in [(0x20, 0u32, 0u32, 0x80), (0x50, 1, 0x90, 0x110)] {
        for (at, value) in [(0, 0x30u32), (4, kind), (8, 0), (12, 0x20), (16, relative)] {
            archive[block + at..block + at + 4].copy_from_slice(&value.to_le_bytes());
        }
        archive[wrapper..wrapper + 4].copy_from_slice(&0x12345678u32.to_le_bytes());
        let code = wrapper + 0x30;
        archive[code..code + 8]
            .copy_from_slice(&(if kind == 0 { 1u64 << 10 } else { 5u64 << 10 }).to_le_bytes());
        archive[code + 88..code + 96].copy_from_slice(&0xe300_0000_0007_000fu64.to_le_bytes());
    }
    archive
}
pub(crate) fn scanned_static_programs() -> Vec<crate::shader_prewarm::StaticProgram> {
    use crate::shader_prewarm::*;
    let archive = static_shader_archive();
    let path = std::env::temp_dir().join(format!("jdx-scanned-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    scanner.scan(&archive).unwrap();
    scanner.scan(&archive).unwrap();
    let progress = scanner.build(&mut [], &path).unwrap();
    assert_eq!(progress.programs, 1, "discovery/dedup");
    let mut file = StaticProgramFile::open(&path).unwrap();
    let programs = (0..file.program_count())
        .map(|i| file.read_program(i).unwrap())
        .collect::<Vec<_>>();
    std::fs::remove_file(path).unwrap();
    assert_eq!(programs.len(), 1, "discovery/dedup");
    programs
}

#[test]
fn static_scan_deduplicates_inputs_and_writes_program_file() {
    use crate::shader_prewarm::*;
    use crate::shader_session::ShaderCacheNamespace;
    assert_eq!(
        ShaderCacheNamespace::program(0xabcdef).as_str(),
        "0000000000abcdef"
    );
    assert_eq!(
        ShaderCacheNamespace::homebrew(Some("0000000000ABCDEF")).unwrap(),
        ShaderCacheNamespace::program(0xabcdef)
    );
    assert!(ShaderCacheNamespace::homebrew(Some("not-a-valid-title")).is_none());
    assert!(ShaderCacheNamespace::homebrew(None).is_none());
    assert_eq!(
        ShaderCacheNamespace::homebrew(Some(" 000000000000001"))
            .unwrap()
            .as_str(),
        " 000000000000001"
    );
    let programs = scanned_static_programs();
    let path = std::env::temp_dir().join(format!("jdx-static-input-{}", std::process::id()));
    let order = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut files = vec![];
    for name in [
        "actual.sharcb",
        "dictionary.zsdic",
        "duplicate.sharcb",
        "ObjectData.szs",
        "bad.pak",
    ] {
        let order = order.clone();
        files.push(ShaderScanFile {
            path: name.into(),
            open: Box::new(move || {
                order.borrow_mut().push(name);
                match name {
                    "actual.sharcb" | "duplicate.sharcb" | "ObjectData.szs" => {
                        Ok(Box::new(std::io::Cursor::new(static_shader_archive())))
                    }
                    _ => Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "fixture unreadable file",
                    )),
                }
            }),
        });
    }
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    let progress = scanner.build(&mut files, &path).unwrap();
    // A model-named SZS archive is read like the shader archives.
    assert_eq!(progress.files_read, 5);
    assert_eq!(progress.failed_files, 2);
    assert_eq!(progress.files_with_shaders, 3);
    assert!(!progress.limit_reached);
    assert_eq!(progress.programs, 1);
    assert_eq!(progress.stages, 2);
    assert_eq!(
        order.borrow().as_slice(),
        [
            "dictionary.zsdic",
            "actual.sharcb",
            "duplicate.sharcb",
            "ObjectData.szs",
            "bad.pak"
        ]
    );
    let mut file = StaticProgramFile::open(&path).unwrap();
    assert_eq!(file.program_count(), 1);
    assert_eq!(file.read_program(0).unwrap(), programs[0]);
    std::fs::remove_file(path).unwrap();
}

/// Reaching the pair limit stops the scan without counting files as unreadable.
#[test]
fn static_scan_stops_at_its_pair_limit() {
    use crate::shader_prewarm::*;
    let path = std::env::temp_dir().join(format!("jdx-static-limit-{}", std::process::id()));
    let mut files: Vec<_> = ["first.sharcb", "second.sharcb"]
        .into_iter()
        .map(|name| ShaderScanFile {
            path: name.into(),
            open: Box::new(move || {
                assert_eq!(name, "first.sharcb", "the scan read past its limit");
                Ok(Box::new(std::io::Cursor::new(static_shader_archive())))
            }),
        })
        .collect();
    let limits = ScanLimits {
        max_programs: 0,
        ..ScanLimits::default()
    };
    let progress = ShaderScanner::new(limits).build(&mut files, &path).unwrap();
    assert!(progress.limit_reached);
    assert_eq!((progress.files_read, progress.failed_files), (1, 0));
    assert_eq!(progress.programs, 0);
    std::fs::remove_file(path).unwrap();
}

/// An entry named `name` below `directory`.
pub(crate) fn find(directory: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let mut directories = vec![directory.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(directory).unwrap().flatten() {
            let path = entry.path();
            if path.file_name().is_some_and(|file| file == name) {
                return Some(path);
            }
            if path.is_dir() {
                directories.push(path);
            }
        }
    }
    None
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn static_prewarm_reuses_workers_and_resumes_store() {
    use crate::shader_prewarm::*;
    use crate::shader_session::*;
    use jinnxd_vulkan::{
        Device, Instance,
        compute::{CompileLimits, ComputeCompiler, ShaderCacheConfig},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let directory = std::env::temp_dir().join(format!("jdx-static-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let config = ShaderCacheConfig::new(&directory, ShaderCacheNamespace::program(3).as_str());
    std::fs::create_dir_all(&directory).unwrap();
    let input_path = directory.join("static-programs.bin");
    StaticProgramFile::write(&input_path, &scanned_static_programs()).unwrap();
    let identity = StaticProgramFile::open(&input_path).unwrap().identity();
    {
        // A launch that plays loads the cache; with no prepared program it
        // has no prewarmer, and it prepares no pair unless the background
        // prewarm is enabled (`JINNXD_SHADER_PREWARM=1`).
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let mut play = ProcessShaderSession::new(
            compiler.clone(),
            ShaderSessionOptions {
                namespace: Some(ShaderCacheNamespace::program(1)),
                cache_directory: Some(directory.clone()),
                static_programs: Some(input_path.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        play.initialize(|| false);
        let progress = play.status().poll();
        assert_eq!(progress.state, ShaderSessionState::Ready);
        assert_eq!(progress.static_programs.total_programs, 0);
        assert!(play.prewarmer().is_none());
        // Without a prewarm the store is not opened.
        assert!(find(&directory, "store.bin").is_none());
        play.shutdown().unwrap();
        drop(play);
        Arc::try_unwrap(compiler).ok().unwrap().shutdown();
    }
    // The first session prepares the program; the second finds it in the store.
    // With a different driver key, the stored translation creates the program.
    for session in 0..3 {
        if session == 2 {
            let store = find(&directory, "store.bin").unwrap();
            let mut bytes = std::fs::read(&store).unwrap();
            bytes[24..40].fill(0);
            std::fs::write(&store, bytes).unwrap();
        }
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let mut prewarm = ProcessShaderSession::new(
            compiler.clone(),
            ShaderSessionOptions {
                namespace: Some(ShaderCacheNamespace::program(1)),
                cache_directory: Some(directory.clone()),
                static_programs: Some(input_path.clone()),
                prewarm: PrewarmMode::Prepare,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(Arc::ptr_eq(prewarm.compiler(), &compiler));
        let selected_cache = prewarm.cache_handle().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        prewarm.initialize(|| std::time::Instant::now() > deadline);
        let progress = prewarm.status().poll();
        assert_eq!(progress.state, ShaderSessionState::Ready);
        let prepared = usize::from(session == 0);
        assert_eq!(
            progress.static_programs.prepared_programs, prepared,
            "{:?}",
            progress.last_error
        );
        assert_eq!(progress.static_programs.translated_programs, prepared);
        assert_eq!(progress.static_programs.failed_programs, 0);
        // Prepared programs stay out of the startup load.
        assert_eq!(progress.prepared_cached_programs, 0);
        selected_cache.flush().unwrap();
        let stats = selected_cache.stats();
        match session {
            0 => assert!(stats.writes >= 1),
            1 => assert_eq!((stats.binary_hits, stats.writes), (0, 0)),
            // Created from its stored translation, with the stored binary.
            _ => assert_eq!((stats.translation_hits, stats.binary_hits), (0, 1)),
        }
        assert_eq!(
            selected_cache.cached_programs_while(Some, || true).count(),
            0
        );
        assert_eq!(
            compiler.cache_stats().writes,
            0,
            "process startup must not replace the global default"
        );
        prewarm.shutdown().unwrap();
        drop(prewarm);
        let store = selected_cache.open_prewarm_store(Some(identity)).unwrap();
        assert_eq!(store.program_count(), 1);
        assert!(store.is_current_driver());
        drop(store);
        Arc::try_unwrap(compiler).ok().unwrap().shutdown();
    }
    {
        use jinnxd_vulkan::fault::ComputeBuildGate;
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let disabled = ProcessShaderSession::new(
            compiler.clone(),
            ShaderSessionOptions {
                cache_directory: Some(directory.clone()),
                static_programs: Some(input_path.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(disabled.status().poll().state, ShaderSessionState::Ready);
        assert!(disabled.cache_handle().is_none());
        drop(disabled);
        let gate = ComputeBuildGate::arm();
        let mut cancelled = ProcessShaderSession::new(
            compiler.clone(),
            ShaderSessionOptions {
                namespace: Some(ShaderCacheNamespace::program(2)),
                cache_directory: Some(directory.clone()),
                static_programs: Some(input_path.clone()),
                prewarm: PrewarmMode::Prepare,
                ..Default::default()
            },
        )
        .unwrap();
        // The GPU thread admits the prewarm's first program, whose build
        // the gate holds; the session stops then.
        let entered = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                gate.wait_entered(1);
                entered.store(true, std::sync::atomic::Ordering::Release);
            });
            cancelled.initialize(|| {
                entered.load(std::sync::atomic::Ordering::Acquire) || waiter.is_finished()
            });
        });
        assert_eq!(
            cancelled.status().poll().state,
            ShaderSessionState::Cancelled
        );
        cancelled.cancel();
        cancelled.shutdown().unwrap();
        assert_eq!(
            cancelled.status().poll().state,
            ShaderSessionState::Cancelled
        );
        gate.release(0);
        drop((gate, cancelled));
        Arc::try_unwrap(compiler).ok().unwrap().shutdown();
    }
    for session in 0..2 {
        let compiler = Arc::new(
            ComputeCompiler::new(
                device.clone(),
                CompileLimits {
                    max_spirv_bytes: 4,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        compiler.configure_cache(config.clone()).unwrap();
        let cache = compiler.open_cache(config.clone()).unwrap();
        let store = Arc::new(cache.open_prewarm_store(Some(identity)).unwrap());
        let prewarmer = Arc::new(Prewarmer::new(cache, Default::default(), &store));
        let (feed, mut prewarm) = static_prewarm(
            compiler.clone(),
            StaticProgramFile::open(&input_path).unwrap(),
            store.clone(),
            prewarmer,
            crate::shader_session::TranslationTarget::Emulated,
            PrewarmState::Fixed(preparation::default_prewarm_state(), false),
            PrewarmBounds::prepare(),
        )
        .unwrap();
        let feed = std::thread::spawn(move || feed.run(&|| false));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let progress = loop {
            prewarm.pump();
            if prewarm.finished() {
                break prewarm.progress();
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        };
        feed.join().unwrap();
        // The failure is stored, and the next session skips the program.
        assert_eq!(progress.failed_programs, usize::from(session == 0));
        assert_eq!(progress.prepared_programs, 0);
        assert_eq!(store.failure_count(), 1);
        assert_eq!(compiler.cache_stats().translation_hits, 0);
        drop((prewarm, store));
        Arc::try_unwrap(compiler).ok().unwrap().shutdown();
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn bounded_word_capture_preserves_declared_buffer_lengths() {
    let (process, cpu) = common::process(16);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let maps = GpuAddressSpace::default();
    let mut snapshots = ShaderSnapshotCache::default();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 1).then_some(ShaderBuffer {
                address: cpu,
                size: 0x1ffff,
            })
        }),
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 1,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let captured = snapshots
        .resources_cpu(&maps, &view, Stage::Compute, &request)
        .unwrap();
    assert_eq!(
        captured.constant_buffer_array_length(1).unwrap(),
        0x1ffff / 8
    );
    assert!(captured.input_bytes().unwrap() < MAX_CONSTANT_BUFFER_BYTES + 4096);
}

#[test]
fn selected_code_keeps_cpu_backing_and_warm_identity() {
    use jinnxd_kernel::{PageState, Permission};
    let (process, heap) = common::process(2);
    let owner = process.retained_owner();
    let cpu = process.layout().stack.start + 0x10000;
    let old = owner.resolve_pages(heap, 4096).unwrap();
    let new = owner.resolve_pages(heap + 4096, 4096).unwrap();
    owner
        .map_pages(cpu, &old, PageState::KernelStack, Permission::ReadWrite)
        .unwrap();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4096, MappingKind::PITCH).unwrap();
    owner
        .device_view()
        .write_untracked(cpu, &0x1234u64.to_le_bytes())
        .unwrap();
    let selected = ShaderCodeSelection::capture_code(
        &maps,
        &owner.device_view(),
        0x1000,
        ProgramLayout::Compute,
    )
    .unwrap();
    owner
        .unmap_pages(cpu, &old, PageState::KernelStack)
        .unwrap();
    owner
        .map_pages(cpu, &new, PageState::KernelStack, Permission::ReadWrite)
        .unwrap();
    owner
        .device_view()
        .write_untracked(cpu, &0x5678u64.to_le_bytes())
        .unwrap();
    let mut cache = ShaderSnapshotCache::default();
    let first = cache
        .code_selected(&maps, &owner.device_view(), &selected)
        .unwrap();
    assert_eq!(first[0], 0x1234);
    let warm = cache
        .code_selected(&maps, &owner.device_view(), &selected)
        .unwrap();
    assert!(Arc::ptr_eq(&first, &warm));
    let current = ShaderCodeSelection::capture_code(
        &maps,
        &owner.device_view(),
        0x1000,
        ProgramLayout::Compute,
    )
    .unwrap();
    let changed = cache
        .code_selected(&maps, &owner.device_view(), &current)
        .unwrap();
    assert_eq!(changed[0], 0x5678);
    assert!(!Arc::ptr_eq(&first, &changed));
    assert!(
        selected.read(4096, &mut [0; 8]).is_err(),
        "unmapped code became zero bytes"
    );
    // Shader capture accepts raw offsets. A complete shader header may cross a page,
    // and expanding an earlier compute-sized snapshot must retain its owners.
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 8192, MappingKind::PITCH).unwrap();
    let mut header = [0u8; 80];
    header[..8].copy_from_slice(&(1u64 << 10).to_le_bytes());
    owner
        .device_view()
        .write_untracked(cpu + 4093, &header)
        .unwrap();
    let selected = ShaderCodeSelection::capture_code(
        &maps,
        &owner.device_view(),
        0x1ffd,
        ProgramLayout::Graphics(ShaderIsa::Maxwell),
    )
    .unwrap();
    assert_eq!(selected.initial_code_size(ProgramLayout::Compute), 8);
    assert_eq!(
        selected.initial_code_size(ProgramLayout::Graphics(ShaderIsa::Maxwell)),
        80
    );
    assert_eq!(
        selected.initial_code_size(ProgramLayout::Graphics(ShaderIsa::Ampere)),
        128
    );
    let mut cache = ShaderSnapshotCache::default();
    assert_eq!(
        cache
            .code_selected(&maps, &owner.device_view(), &selected)
            .unwrap()
            .len(),
        1
    );
    process.set_heap_size(0).unwrap();
    process.set_heap_size(8192).unwrap();
    let full = cache
        .code_selected_graphics(&maps, &owner.device_view(), &selected, ShaderIsa::Maxwell)
        .unwrap();
    let captured = jinnxd_shader::StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &full,
        &[],
        crate::shader_prewarm::preparation::default_prewarm_state(),
        jinnxd_shader::ResourceCapture::static_prewarm(false),
    )
    .unwrap();
    assert_eq!(captured.stage(), jinnxd_shader::Stage::Vertex);
    let warm = cache
        .code_selected_graphics(&maps, &owner.device_view(), &selected, ShaderIsa::Maxwell)
        .unwrap();
    assert!(Arc::ptr_eq(&full, &warm));
}

/// GPU writebacks and other untracked device copies do not dirty CPU tracking.
/// Snapshot reuse compares retained code words with guest memory; unchanged
/// words keep the snapshot.
#[test]
fn untracked_device_writes_revalidate_selected_code_words() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let view = owner.device_view();
    view.write(cpu + 0x1ff8, &0x1234u64.to_le_bytes()).unwrap();
    let selected =
        ShaderCodeSelection::capture_code(&maps, &view, 0x2ff8, ProgramLayout::Compute).unwrap();
    let mut cache = ShaderSnapshotCache::default();
    let initial = cache.code_selected(&maps, &view, &selected).unwrap();

    // The same bytes copied again: the snapshot survives.
    view.write_untracked(cpu + 0x1ff8, &0x1234u64.to_le_bytes())
        .unwrap();
    assert!(Arc::ptr_eq(
        &initial,
        &cache.code_selected(&maps, &view, &selected).unwrap()
    ));

    // A changed word is read on the next capture.
    view.write_untracked(cpu + 0x1ff8, &0xdef0u64.to_le_bytes())
        .unwrap();
    assert_eq!(
        cache.code_selected(&maps, &view, &selected).unwrap()[0],
        0xdef0
    );
}

/// CB_DATA (`write_untracked`) and GPU writebacks do not dirty tracking.
/// Program lookup must read the live texture handle.
#[test]
fn untracked_writes_refresh_uniform_texture_handles() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 2).then_some(ShaderBuffer {
                address: cpu,
                size: 8,
            })
        }),
        texture_pool_address: 0x2000,
        texture_pool_length: 1 << 22,
        sampler_pool_length: 1,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 2,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let mut cache = ShaderSnapshotCache::default();
    cache.retain_texture_word(Stage::Compute, 2, 0);
    assert_eq!(
        cache
            .resources_cpu(&maps, &view, Stage::Compute, &request)
            .unwrap()
            .constant_buffer_word(2, 0),
        Some(0)
    );
    // A CB_DATA-style update binds TIC 1 through the same handle word.
    view.write_untracked(cpu, &1u32.to_le_bytes()).unwrap();
    assert_eq!(
        cache
            .resources_cpu(&maps, &view, Stage::Compute, &request)
            .unwrap()
            .constant_buffer_word(2, 0),
        Some(1),
        "stale uniform snapshot: the old handle is still retained"
    );
}

/// Video decoder output notifies tracking when it acquires the
/// backing and copies later without another notification or device-write count.
/// A code snapshot taken between acquisition and copying must observe the copy.
#[test]
fn acquired_backing_writes_refresh_selected_code() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let view = owner.device_view();
    view.write(cpu + 0x1000, &0x1234u64.to_le_bytes()).unwrap();
    let selected =
        ShaderCodeSelection::capture_code(&maps, &view, 0x2000, ProgramLayout::Compute).unwrap();
    let mut cache = ShaderSnapshotCache::default();
    assert_eq!(
        cache.code_selected(&maps, &view, &selected).unwrap()[0],
        0x1234
    );
    // Acquire (tracking notified), then a recapture before the copy lands.
    let segments = view.acquire_write_backing(cpu + 0x1000, 8).unwrap();
    assert_eq!(
        cache.code_selected(&maps, &view, &selected).unwrap()[0],
        0x1234
    );
    segments[0]
        .backing()
        .write(segments[0].offset(), &0x5678u64.to_le_bytes())
        .unwrap();
    let mut bytes = [0; 8];
    view.read_untracked(cpu + 0x1000, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 0x5678);
    assert_eq!(
        cache.code_selected(&maps, &view, &selected).unwrap()[0],
        0x5678,
        "stale code snapshot after an acquired-backing copy"
    );
}

/// Retained handle words follow tracked and untracked writes. Each stage
/// keeps the words of its own buffer when another stage uses the same slot.
#[test]
fn retained_handle_words_follow_writes_and_stage_bindings() {
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 2 * 4096, MappingKind::PITCH).unwrap();
    let request = |address| ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 3).then_some(ShaderBuffer { address, size: 256 })
        }),
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 0,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let (fragment, vertex) = (request(cpu), request(cpu + 4096));
    let mut cache = ShaderSnapshotCache::default();
    let capture =
        |cache: &mut ShaderSnapshotCache, stage: Stage, request: &ResourceCaptureRequest| {
            cache.resources_cpu(&maps, &view, stage, request).unwrap()
        };
    // No program has read a handle from the buffer yet.
    capture(&mut cache, Stage::Fragment, &fragment);

    // Two handle words of the buffer's 64.
    cache.retain_texture_word(Stage::Fragment, 3, 2);
    cache.retain_texture_word(Stage::Fragment, 3, 40);
    view.write(cpu + 8, &7u32.to_le_bytes()).unwrap();
    let words = capture(&mut cache, Stage::Fragment, &fragment);
    assert_eq!(words.constant_buffer_word(3, 2), Some(7));
    assert_eq!(words.constant_buffer_word(3, 3), None);
    capture(&mut cache, Stage::Fragment, &fragment);
    // A CB_DATA-style write re-reads both handle words.
    view.write_untracked(cpu + 160, &5u32.to_le_bytes())
        .unwrap();
    let words = capture(&mut cache, Stage::Fragment, &fragment);
    assert_eq!(words.constant_buffer_word(3, 40), Some(5));
    // A tracked guest write captures them with new tracking.
    view.write(cpu + 8, &9u32.to_le_bytes()).unwrap();
    let words = capture(&mut cache, Stage::Fragment, &fragment);
    assert_eq!(words.constant_buffer_word(3, 2), Some(9));

    // The vertex stage binds another buffer at the same slot and reads one
    // handle word from it.
    cache.retain_texture_word(Stage::Vertex, 3, 0);
    for _ in 0..3 {
        let words = capture(&mut cache, Stage::Vertex, &vertex);
        assert_eq!(words.constant_buffer_word(3, 0), Some(0));
        assert_eq!(words.constant_buffer_word(3, 2), None);
        let words = capture(&mut cache, Stage::Fragment, &fragment);
        assert_eq!(words.constant_buffer_word(3, 2), Some(9));
        assert_eq!(words.constant_buffer_word(3, 40), Some(5));
    }
}

/// A retained handle word of an unbound or unmapped buffer reads as
/// zero without another request.
#[test]
fn retained_handle_words_of_an_unbound_buffer_read_zero() {
    let (process, _) = common::process(1);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let maps = GpuAddressSpace::default();
    let request = ResourceCaptureRequest {
        constant_buffers: [None; 18],
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 2,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let mut cache = ShaderSnapshotCache::default();
    cache.retain_texture_word(Stage::Fragment, 2, 200);
    let captured = cache
        .resources_cpu(&maps, &view, Stage::Fragment, &request)
        .unwrap();
    assert_eq!(captured.constant_buffer_word(2, 200), Some(0));
    assert_eq!(captured.constant_buffer_use(), 0);
    let other = cache
        .resources_cpu(&maps, &view, Stage::Vertex, &request)
        .unwrap();
    assert_eq!(other.constant_buffer_word(2, 200), None);
}

#[test]
fn retained_handle_words_track_later_pages() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let view = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 12288, MappingKind::PITCH).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 3).then_some(ShaderBuffer {
                address: cpu,
                size: 12288,
            })
        }),
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 0,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let mut cache = ShaderSnapshotCache::default();
    cache.retain_texture_word(Stage::Fragment, 3, 2);
    cache.retain_texture_word(Stage::Fragment, 3, 2100);
    let first = cache
        .resources_cpu(&maps, &view, Stage::Fragment, &request)
        .unwrap();
    assert_eq!(first.constant_buffer_word(3, 2100), Some(0));
    view.write(cpu + 2100 * 4, &9u32.to_le_bytes()).unwrap();
    let second = cache
        .resources_cpu(&maps, &view, Stage::Fragment, &request)
        .unwrap();
    assert_eq!(second.constant_buffer_word(3, 2100), Some(9));
    assert_eq!(second.constant_buffer_word(3, 2), Some(0));
    assert_eq!(second.constant_buffer_word(3, 3), None);
}

#[test]
fn requested_code_and_windows_ignore_unrelated_stale_backing() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    process.set_heap_size(2 * 4096).unwrap();
    let view = owner.device_view();
    view.write(cpu + 8, &0xe300_0000_0007_000fu64.to_le_bytes())
        .unwrap();
    let mut code =
        ShaderCodeSelection::capture_code(&maps, &view, 0x1000, ProgramLayout::Compute).unwrap();
    let mut cache = ShaderSnapshotCache::default();
    assert_eq!(
        cache.code_selected(&maps, &view, &code).unwrap()[1],
        0xe300_0000_0007_000f
    );
    assert!(
        ShaderCodeSelection::capture_code(&maps, &view, 0x3000, ProgramLayout::Compute).is_err()
    );
    let error = code.select_window(&view, 8192, 32).unwrap_err();
    assert!(matches!(
        error,
        ShaderCaptureError::RequestedWindow {
            purpose: "code",
            address: 0x1000,
            offset: 8192,
            size: 32,
            source: crate::MapError::Backing(_)
        }
    ));
}

#[test]
fn scanner_reads_bnsh_compute_multistage_and_raw_nvn() {
    use crate::shader_prewarm::*;
    use jinnxd_shader::ComputeState;

    let write_u32 =
        |buf: &mut [u8], off: usize, v: u32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let write_u64 =
        |buf: &mut [u8], off: usize, v: u64| buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    let make_ctrl = |instructions: u32,
                     cb1_off: u32,
                     cb1_sz: u32,
                     stage_sz: u32,
                     compute: Option<(u32, u32, u32, u32, u32)>| {
        let mut ctrl = vec![0u8; 0x880];
        write_u32(&mut ctrl, 0x00, 0x9876_1234);
        write_u32(&mut ctrl, 0x04, 1);
        write_u32(&mut ctrl, 0x14, 0x878);
        write_u32(&mut ctrl, 0x20, 0x880);
        write_u32(&mut ctrl, 0x6f0, 0x880);
        write_u32(&mut ctrl, 0x6f8, instructions);
        write_u32(&mut ctrl, 0x6fc, cb1_sz);
        write_u32(&mut ctrl, 0x700, cb1_off);
        write_u32(&mut ctrl, 0x704, stage_sz);
        write_u32(&mut ctrl, 0x708, 0x30);
        write_u32(&mut ctrl, 0x7e8, 0x880);
        if let Some((lx, ly, lz, smem, lmem)) = compute {
            write_u32(&mut ctrl, 0x748, lx);
            write_u32(&mut ctrl, 0x74c, ly);
            write_u32(&mut ctrl, 0x750, lz);
            write_u32(&mut ctrl, 0x754, smem);
            write_u32(&mut ctrl, 0x758, lmem);
        }
        ctrl
    };
    let make_stage_blob = |sph_kind: u32, cb1: &[u8]| {
        let mut blob = vec![0u8; 0x100 + cb1.len()];
        write_u32(&mut blob, 0, 0x1234_5678);
        write_u64(&mut blob, 0x30, u64::from(sph_kind) << 10);
        write_u64(&mut blob, 0x88, 0xe300_0000_0007_000f);
        blob[0x100..0x100 + cb1.len()].copy_from_slice(cb1);
        blob
    };

    // Prepare standalone raw NVN compute shaders (`cs_ctrl`+`cs_blob` and `cs3_ctrl`+`cs3_blob`).
    let cs_blob = make_stage_blob(0, b"CB1C");
    let cs_ctrl = make_ctrl(
        0x60,
        0x100,
        4,
        cs_blob.len() as u32,
        Some((8, 4, 1, 256, 16)),
    );

    // Build a BNSH with two grsc blocks: VS+GS+FS in grsc[0], Compute in grsc[1].
    let mut bnsh = vec![0u8; 0x4000];
    bnsh[..4].copy_from_slice(b"BNSH");
    bnsh[12..14].copy_from_slice(&[0xff, 0xfe]);
    write_u32(&mut bnsh, 0x1c, 0x4000);
    // grsc #0 at 0x40 (1 program at 0x100)
    bnsh[0x40..0x44].copy_from_slice(b"grsc");
    write_u32(&mut bnsh, 0x40 + 0x1c, 1);
    write_u64(&mut bnsh, 0x40 + 0x20, 0x100);
    write_u64(&mut bnsh, 0x100 + 0x10, 0x200);
    // grsc #1 at 0x80 (1 compute program at 0x180)
    bnsh[0x80..0x84].copy_from_slice(b"grsc");
    write_u32(&mut bnsh, 0x80 + 0x1c, 1);
    write_u64(&mut bnsh, 0x80 + 0x20, 0x180);
    write_u64(&mut bnsh, 0x180 + 0x10, 0x260);

    let vs_blob = make_stage_blob(1, b"VSCB");
    let gs_blob = make_stage_blob(4, b"GSCB");
    let fs_blob = make_stage_blob(5, b"FSCB");
    let vs_ctrl = make_ctrl(0x60, 0x100, 4, vs_blob.len() as u32, None);
    let gs_ctrl = make_ctrl(0x60, 0x100, 4, gs_blob.len() as u32, None);
    let fs_ctrl = make_ctrl(0x60, 0x100, 4, fs_blob.len() as u32, None);
    let cs2_blob = make_stage_blob(0, b"CS2!");
    let cs2_ctrl = make_ctrl(
        0x60,
        0x100,
        4,
        cs2_blob.len() as u32,
        Some((16, 1, 1, 64, 0)),
    );

    let mut cursor = 0x400usize;
    for (slot_off, blob, ctrl) in [
        (0x200 + 8, &vs_blob, &vs_ctrl),
        (0x200 + 8 + 3 * 8, &gs_blob, &gs_ctrl),
        (0x200 + 8 + 4 * 8, &fs_blob, &fs_ctrl),
        (0x260 + 8 + 5 * 8, &cs2_blob, &cs2_ctrl),
    ] {
        let entry_off = cursor;
        cursor += 0x28;
        let ctrl_off = cursor;
        bnsh[ctrl_off..ctrl_off + ctrl.len()].copy_from_slice(ctrl);
        cursor += ctrl.len();
        let code_off = cursor;
        bnsh[code_off..code_off + blob.len()].copy_from_slice(blob);
        cursor += blob.len();
        write_u64(&mut bnsh, slot_off, entry_off as u64);
        write_u64(&mut bnsh, entry_off + 0x08, ctrl_off as u64);
        write_u64(&mut bnsh, entry_off + 0x10, code_off as u64);
        write_u32(&mut bnsh, entry_off + 0x18, blob.len() as u32);
        write_u32(&mut bnsh, entry_off + 0x1c, ctrl.len() as u32);
    }

    // Concatenate BNSH + [cs_blob][cs_ctrl][cs3_ctrl][cs3_blob] in one buffer to verify
    // both BNSH exclusion and back-to-back compute control separation.
    let cs3_blob = make_stage_blob(0, b"CS3!");
    let cs3_ctrl = make_ctrl(0x60, 0x100, 4, cs3_blob.len() as u32, Some((4, 4, 1, 0, 0)));
    let mut mixed = bnsh.clone();
    mixed.extend_from_slice(&[0u8; 32]);
    mixed.extend_from_slice(&cs_blob);
    mixed.extend_from_slice(&cs_ctrl);
    mixed.extend_from_slice(&cs3_ctrl);
    mixed.extend_from_slice(&cs3_blob);

    let path = std::env::temp_dir().join(format!("jdx-ssp-v3-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    scanner.scan(&mixed).unwrap();
    let progress = scanner.build(&mut [], &path).unwrap();
    assert_eq!(progress.programs, 4);
    assert!(StaticProgramFile::validate(&path, StaticProgramFile::FORMAT_VERSION).unwrap());
    let mut file = StaticProgramFile::open(&path).unwrap();
    assert_eq!(file.program_count(), 4);
    let programs = (0..file.program_count())
        .map(|i| file.read_program(i).unwrap())
        .collect::<Vec<_>>();
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Graphics {
            isa: ShaderIsa::Maxwell,
            vertex_a: None,
            stages,
            mesh: None,
            primitive_header: None,
            ..
        }
            if stages.len() == 3
                && stages[0].cb1.as_ref() == b"VSCB"
                && stages[1].stage == Stage::Geometry
                && stages[1].cb1.as_ref() == b"GSCB"
                && stages[2].cb1.as_ref() == b"FSCB"
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Compute {
            isa: ShaderIsa::Maxwell,
            stage,
            state,
            packed_buffer_bytes: None,
        }
            if stage.cb1.as_ref() == b"CB1C"
                && *state == ComputeState {
                    local_size: [8, 4, 1],
                    local_memory_bytes: 16,
                    shared_memory_bytes: 256,
                }
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Compute {
            isa: ShaderIsa::Maxwell,
            stage,
            state,
            packed_buffer_bytes: None,
        }
            if stage.cb1.as_ref() == b"CS2!" && state.local_size == [16, 1, 1]
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Compute {
            isa: ShaderIsa::Maxwell,
            stage,
            state,
            packed_buffer_bytes: None,
        }
            if stage.cb1.as_ref() == b"CS3!" && state.local_size == [4, 4, 1]
    )));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn scanner_reads_glslc_gzip_u8_and_paired_bnsh() {
    use crate::shader_prewarm::*;
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;

    for candidate in [
        "/Shaders/map.bfsha.zst",
        "/Effect/fx.ptcl.zst",
        "/Archive/a.arc.zst",
        "/Model/M.Nin_NX_NVN.zs",
        "/system/shd/default.bshdat",
        "/NX/shader/test.nsh",
        "/bin/a.bnsh_vsh",
        "/bin/a.bnsh_fsh",
        "/Shaders/Shaders.arc.gz",
        "/Shaders/custom/Blit_A000",
        "/data/deferred/DeferredShader.bin.gz",
        "/shader/ui2d/ui2d.arc",
    ] {
        assert!(ShaderScanner::is_candidate(candidate), "{candidate}");
    }
    for non_candidate in [
        "/Animation/Hero.bfres.zst",
        "/data/other.bin.gz",
        "/Shaders/Dummy.vert",
    ] {
        assert!(
            !ShaderScanner::is_candidate(non_candidate),
            "{non_candidate}"
        );
    }

    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32_be = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let make_ctrl = |base_size: u32, extra_before_reloc: u32, instructions: u32, stage_sz: u32| {
        let reloc_off = base_size + extra_before_reloc;
        let mut ctrl = vec![0u8; reloc_off as usize];
        write_u32(&mut ctrl, 0x00, 0x9876_1234);
        write_u32(&mut ctrl, 0x04, 1);
        write_u32(&mut ctrl, 0x14, base_size - 8);
        write_u32(&mut ctrl, 0x20, base_size);
        write_u32(&mut ctrl, 0x6f0, reloc_off);
        write_u32(&mut ctrl, 0x6f8, instructions);
        write_u32(&mut ctrl, 0x6fc, 4);
        write_u32(&mut ctrl, 0x700, 0x100);
        write_u32(&mut ctrl, 0x704, stage_sz);
        write_u32(&mut ctrl, 0x708, 0x30);
        write_u32(&mut ctrl, 0x7e8, reloc_off);
        ctrl
    };
    let make_stage_blob = |sph_kind: u32, cb1: &[u8; 4]| {
        let mut blob = vec![0u8; 0x104];
        write_u32(&mut blob, 0, 0x1234_5678);
        write_u64(&mut blob, 0x30, u64::from(sph_kind) << 10);
        write_u64(&mut blob, 0x88, 0xe300_0000_0007_000f);
        blob[0x100..0x104].copy_from_slice(cb1);
        blob
    };
    let make_glslc = |entries: &[(u32, &[u8], &[u8])]| -> Vec<u8> {
        let header_size = 0x90usize;
        let data_offset = header_size + entries.len() * 0x90;
        let mut out = vec![0u8; data_offset];
        out[..4].copy_from_slice(&[0x91, 0x68, 0x86, 0x19]);
        write_u32(&mut out, 0x48, data_offset as u32);
        write_u32(&mut out, 0x4c, entries.len() as u32);
        for (i, &(glslc_stage, ctrl, code)) in entries.iter().enumerate() {
            let ctrl_rel = (out.len() - data_offset) as u32;
            out.extend_from_slice(ctrl);
            let code_rel = (out.len() - data_offset) as u32;
            out.extend_from_slice(code);
            let sec = header_size + i * 0x90;
            write_u32(&mut out, sec + 0x04, data_offset as u32);
            write_u32(&mut out, sec + 0x08, 0);
            write_u32(&mut out, sec + 0x2c, glslc_stage);
            write_u32(&mut out, sec + 0x34, ctrl.len() as u32);
            write_u32(&mut out, sec + 0x38, code.len() as u32);
            write_u32(&mut out, sec + 0x3c, code_rel);
            write_u32(&mut out, sec + 0x40, ctrl_rel);
        }
        let total = out.len() as u32;
        write_u32(&mut out, 0x44, total);
        out
    };
    let make_single_bnsh = |blob: &[u8], ctrl: &[u8]| -> Vec<u8> {
        let total = 0x300 + ctrl.len() + blob.len();
        let mut bnsh = vec![0u8; total];
        bnsh[..4].copy_from_slice(b"BNSH");
        bnsh[12..14].copy_from_slice(&[0xff, 0xfe]);
        write_u32(&mut bnsh, 0x1c, total as u32);
        bnsh[0x40..0x44].copy_from_slice(b"grsc");
        write_u32(&mut bnsh, 0x40 + 0x1c, 1);
        write_u64(&mut bnsh, 0x40 + 0x20, 0x100);
        write_u64(&mut bnsh, 0x100 + 0x10, 0x180);
        let slot = if sph_stage_kind(blob) == 1 { 0 } else { 4 };
        let entry_off = 0x200usize;
        let ctrl_off = 0x300usize;
        let code_off = ctrl_off + ctrl.len();
        bnsh[ctrl_off..ctrl_off + ctrl.len()].copy_from_slice(ctrl);
        bnsh[code_off..code_off + blob.len()].copy_from_slice(blob);
        write_u64(&mut bnsh, 0x180 + 8 + slot * 8, entry_off as u64);
        write_u64(&mut bnsh, entry_off + 0x08, ctrl_off as u64);
        write_u64(&mut bnsh, entry_off + 0x10, code_off as u64);
        write_u32(&mut bnsh, entry_off + 0x18, blob.len() as u32);
        write_u32(&mut bnsh, entry_off + 0x1c, ctrl.len() as u32);
        bnsh
    };
    fn sph_stage_kind(blob: &[u8]) -> u32 {
        (u32::from_le_bytes(blob[0x30..0x34].try_into().unwrap()) >> 10) & 15
    }

    // Gzipped U8 archive carrying Fragment before Vertex in a single GLSLCoutput.
    let u8_fs = make_stage_blob(5, b"U8FS");
    let u8_vs = make_stage_blob(1, b"U8VS");
    let u8_payload = make_glslc(&[
        (1, &make_ctrl(0x880, 0, 0x60, u8_fs.len() as u32), &u8_fs),
        (0, &make_ctrl(0x880, 0, 0x60, u8_vs.len() as u32), &u8_vs),
    ]);
    let mut u8_arc = vec![0u8; 0x40 + u8_payload.len()];
    u8_arc[..4].copy_from_slice(b"U\xaa8-");
    write_u32_be(&mut u8_arc, 0x04, 0x20);
    write_u32_be(&mut u8_arc, 0x08, 0x1c);
    write_u32_be(&mut u8_arc, 0x0c, 0x40);
    write_u32_be(&mut u8_arc, 0x20 + 0x08, 2);
    write_u32_be(&mut u8_arc, 0x20 + 0x0c + 0x04, 0x40);
    write_u32_be(&mut u8_arc, 0x20 + 0x0c + 0x08, u8_payload.len() as u32);
    u8_arc[0x40..].copy_from_slice(&u8_payload);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&u8_arc).unwrap();
    let gz_u8 = encoder.finish().unwrap();

    // MSHD container with two sequential single-stage GLSLC blocks and unstripped (>0x880) ctrl.
    let md_vs = make_stage_blob(1, b"MDVS");
    let md_fs = make_stage_blob(5, b"MDFS");
    let mut mshd = vec![0u8; 0x20];
    mshd[..4].copy_from_slice(b"MSHD");
    mshd.extend_from_slice(&make_glslc(&[(
        0,
        &make_ctrl(0x880, 0x80, 0x60, md_vs.len() as u32),
        &md_vs,
    )]));
    mshd.extend_from_slice(&[0u8; 0x30]);
    mshd.extend_from_slice(&make_glslc(&[(
        1,
        &make_ctrl(0x880, 0, 0x60, md_fs.len() as u32),
        &md_fs,
    )]));

    // Uncompressed _S2G pack using 0x848 controls with 1 VS + 2 FS and a 2-pass table.
    let s2_vs = make_stage_blob(1, b"S2VS");
    let s2_f0 = make_stage_blob(5, b"S2F0");
    let s2_f1 = make_stage_blob(5, b"S2F1");
    let g_vs = make_glslc(&[(0, &make_ctrl(0x848, 0, 0x60, s2_vs.len() as u32), &s2_vs)]);
    let g_f0 = make_glslc(&[(1, &make_ctrl(0x848, 0, 0x60, s2_f0.len() as u32), &s2_f0)]);
    let g_f1 = make_glslc(&[(1, &make_ctrl(0x848, 0, 0x60, s2_f1.len() as u32), &s2_f1)]);
    let (pass_off, vs_off, fs_off) = (0xb8usize, 0xd8usize, 0xe0usize);
    let data_off = fs_off + 2 * 8;
    let mut sub = vec![0u8; data_off];
    sub[..4].copy_from_slice(b"_S2G");
    write_u32(&mut sub, 0x68, 1);
    write_u32(&mut sub, 0x6c, 2);
    write_u32(&mut sub, 0x94, pass_off as u32);
    write_u32(&mut sub, 0x98, vs_off as u32);
    write_u32(&mut sub, 0x9c, fs_off as u32);
    write_u32(&mut sub, 0xb0, data_off as u32);
    write_u16(&mut sub, pass_off, 0);
    write_u16(&mut sub, pass_off + 2, 0);
    write_u16(&mut sub, pass_off + 16, 0);
    write_u16(&mut sub, pass_off + 18, 1);
    write_u32(&mut sub, vs_off, 0);
    write_u32(&mut sub, vs_off + 4, g_vs.len() as u32);
    let f0_off = g_vs.len() as u32;
    write_u32(&mut sub, fs_off, f0_off);
    write_u32(&mut sub, fs_off + 4, g_f0.len() as u32);
    let f1_off = f0_off + g_f0.len() as u32;
    write_u32(&mut sub, fs_off + 8, f1_off);
    write_u32(&mut sub, fs_off + 12, g_f1.len() as u32);
    sub.extend_from_slice(&g_vs);
    sub.extend_from_slice(&g_f0);
    sub.extend_from_slice(&g_f1);
    let data_sz = (sub.len() - data_off) as u32;
    write_u32(&mut sub, 0xb4, data_sz);
    let mut s2g_pack = vec![0u8; 12];
    write_u32(&mut s2g_pack, 0, 1);
    write_u32(&mut s2g_pack, 4, 12);
    write_u32(&mut s2g_pack, 8, sub.len() as u32);
    s2g_pack.extend_from_slice(&sub);

    // NSNX file with 1 entry holding VS + FS GLSLCoutput blocks (0x848 controls).
    let nx_vs = make_stage_blob(1, b"NXVS");
    let nx_fs = make_stage_blob(5, b"NXFS");
    let nx_payload = [
        make_glslc(&[(0, &make_ctrl(0x848, 0, 0x60, nx_vs.len() as u32), &nx_vs)]),
        make_glslc(&[(1, &make_ctrl(0x848, 0, 0x60, nx_fs.len() as u32), &nx_fs)]),
    ]
    .concat();
    let entry_size = 0x20 + nx_payload.len();
    let nsnx_len = 0x20 + entry_size;
    let mut nsnx = vec![0u8; nsnx_len];
    nsnx[..4].copy_from_slice(b"NSNX");
    write_u32(&mut nsnx, 4, nsnx_len as u32);
    write_u16(&mut nsnx, 8, 3);
    write_u16(&mut nsnx, 10, 1);
    write_u32(&mut nsnx, 0x20 + 0x18, entry_size as u32);
    nsnx[0x40..].copy_from_slice(&nx_payload);

    // Sibling .bnsh_vsh + .bnsh_fsh pair using 0x850-byte NVN controls.
    let pv_blob = make_stage_blob(1, b"PVSC");
    let pf_blob = make_stage_blob(5, b"PFSC");
    let vsh_file = make_single_bnsh(&pv_blob, &make_ctrl(0x850, 0, 0x60, pv_blob.len() as u32));
    let fsh_file = make_single_bnsh(&pf_blob, &make_ctrl(0x850, 0, 0x60, pf_blob.len() as u32));

    let payloads: Vec<(&str, Vec<u8>)> = vec![
        ("/Shaders/Shaders.arc.gz", gz_u8),
        ("/system/shd/dread.bshdat", mshd),
        ("/data/deferred/DeferredShader.bin.gz", s2g_pack),
        ("/NX/shader/test.nsh", nsnx),
        ("/bin/model.bnsh_vsh", vsh_file),
        ("/bin/model.bnsh_fsh", fsh_file),
    ];
    let mut files: Vec<_> = payloads
        .into_iter()
        .map(|(name, bytes)| ShaderScanFile {
            path: name.into(),
            open: Box::new(move || Ok(Box::new(std::io::Cursor::new(bytes.clone())))),
        })
        .collect();

    let path = std::env::temp_dir().join(format!("jdx-glslc-scan-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let progress = ShaderScanner::new(ScanLimits::default())
        .build(&mut files, &path)
        .unwrap();
    assert_eq!((progress.files_read, progress.failed_files), (6, 0));
    assert_eq!(progress.files_with_shaders, 6);
    assert_eq!(progress.programs, 6);

    let mut file = StaticProgramFile::open(&path).unwrap();
    let programs: Vec<_> = (0..file.program_count())
        .map(|i| file.read_program(i).unwrap())
        .collect();
    std::fs::remove_file(&path).unwrap();

    for (vs_cb1, fs_cb1) in [
        (b"U8VS", b"U8FS"),
        (b"MDVS", b"MDFS"),
        (b"S2VS", b"S2F0"),
        (b"S2VS", b"S2F1"),
        (b"NXVS", b"NXFS"),
        (b"PVSC", b"PFSC"),
    ] {
        assert!(
            programs.iter().any(|p| matches!(
                p,
                StaticProgram::Graphics {
                    isa: ShaderIsa::Maxwell,
                    vertex_a: None,
                    stages,
                    mesh: None,
                    primitive_header: None,
                    ..
                }
                    if stages.len() == 2
                        && stages[0].stage == Stage::Vertex
                        && stages[0].cb1.as_ref() == vs_cb1
                        && stages[1].stage == Stage::Fragment
                        && stages[1].cb1.as_ref() == fs_cb1
            )),
            "missing program ({vs_cb1:?}, {fs_cb1:?})"
        );
    }
}
