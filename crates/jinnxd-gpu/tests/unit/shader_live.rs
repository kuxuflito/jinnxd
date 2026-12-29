use jinnxd_shader::DiscoveryError;
#[path = "../common/mod.rs"]
mod common;
#[path = "../../../jinnxd-shader/tests/common/compute_inputs.rs"]
mod compute_inputs;
#[path = "../../../jinnxd-shader/tests/common/system_capture.rs"]
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod system;
#[path = "../../../jinnxd-shader/tests/common/texture_capture.rs"]
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod texture;
use crate::{
    GpuAddressSpace, MappingKind,
    shader_capture::{ResourceCaptureRequest, ShaderBuffer},
    shader_live::LiveStageQueries,
};
use jinnxd_shader::{
    CaptureError, CompilationView, ComputeState, QueryError, RecordingQueries, ShaderIsa, Stage,
    StageInputQueries, TextureKey, TransformFeedback, TranslationError, spirv::*,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Ampere's program header is 128 bytes, so inline translation reads its
/// code from there and not from Maxwell's 80, where the header's zero
/// input maps would decode as code.
#[test]
fn ampere_graphics_code_follows_its_128_byte_header() {
    let (process, cpu) = common::process(1);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4096, MappingKind::PITCH).unwrap();
    let words: Vec<u64> = (1..=18).collect();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write_untracked(cpu, &bytes).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: [None; 18],
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 1,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Vertex,
        ShaderIsa::Ampere,
    )
    .unwrap();
    assert_eq!(live.code_word(0).unwrap(), 17);
    assert_eq!(live.code_word(8).unwrap(), 18);
    assert_eq!(live.graphics_header().unwrap().unwrap()[..], words[..10]);
}

#[test]
fn cb1_reads_translate_inline_from_untracked_guest_bytes() {
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let host = system::host(32);
    assert_eq!(
        compile_compute(&compute_inputs::cb1_program(&[0], host, texture::policy())).unwrap_err(),
        ShaderError::Discovery(DiscoveryError::RequiredCb1Word {
            stage: Stage::Compute,
            offset: 16,
            size: 4,
        })
    );
    let captured =
        compute_inputs::cb1_program(&compute_inputs::cb1_bytes(), host, texture::policy());
    let code: Vec<_> = compute_inputs::WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    memory.write_untracked(cpu, &code).unwrap();
    let mut cb1 = [0u8; 32];
    for (offset, value) in compute_inputs::CB1_WORDS {
        cb1[offset as usize..offset as usize + 4].copy_from_slice(&value.to_le_bytes());
    }
    memory.write_untracked(cpu + 4096, &cb1).unwrap();
    let callbacks = Arc::new(AtomicUsize::new(0));
    let callback_count = callbacks.clone();
    let track = memory
        .begin_tracking(cpu, 8192, 411, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    track
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            callback_count.fetch_add(1, Ordering::SeqCst);
        })))
        .unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 1).then_some(ShaderBuffer {
                address: cpu + 4096,
                size: 32,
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
    let stage = &captured.stages()[0];
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(stage, &live);
    let view = CompilationView::new(&captured, vec![&recorder], None).unwrap();
    let translated = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    assert_eq!(
        callbacks.load(Ordering::SeqCst),
        0,
        "inline translation must not invoke read tracking"
    );
    let snapshot = compile_compute(&captured).unwrap();
    assert_eq!(translated.words(), snapshot.words());
    assert_eq!(translated.metadata(), snapshot.metadata());
    let recorded = view
        .recorded_input(vec![recorder.capture().unwrap()], None)
        .unwrap();
    assert_eq!(
        recorded.specialization_only(&translated),
        captured.specialization_only(&snapshot)
    );
    // Constant buffer 1 reads accept byte offsets, including unaligned ones;
    // recording must not impose the sparse-extension API's alignment.
    let byte_recorder = RecordingQueries::new(stage, &live);
    let unaligned = u32::from_le_bytes(cb1[17..21].try_into().unwrap());
    assert_eq!(byte_recorder.cb1_word(17).unwrap(), unaligned);
    byte_recorder.complete_code(code.len() as u64).unwrap();
    let retained = byte_recorder.capture().unwrap();
    assert_eq!(
        StageInputQueries::cb1_word(&retained, 17).unwrap(),
        unaligned
    );
    // A stream write changes the next live accessor read.
    memory
        .write_untracked(cpu + 4096 + 20, &0u32.to_le_bytes())
        .unwrap();
    assert_eq!(live.cb1_word(20).unwrap(), 0);
    memory.read_tracked(cpu, &mut [0; 1]).unwrap();
    assert!(
        callbacks.load(Ordering::SeqCst) > 0,
        "tracking control must fire"
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn worker_and_inline_share_keys_words_and_cache_scope() {
    use jinnxd_vulkan::{
        Device, Instance,
        compute::{
            CompileLimits, ComputeCompiler, PreparedGeneration, Priority, ProgramCompileTicket,
            ProgramLookup, ProgramSource, ProgramStatus, ShaderCacheConfig,
        },
    };
    use std::time::{Duration, Instant};
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, _queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let host = device.capabilities().shader_host();
    let captured =
        compute_inputs::cb1_program(&compute_inputs::cb1_bytes(), host, texture::policy());
    let program = {
        let ticket = compiler
            .try_prepare_program(
                ProgramSource::guest(captured.clone())
                    .unwrap()
                    .with_cache_handle(None),
                Priority::Demand,
            )
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match ticket.poll() {
                ProgramStatus::Ready(program) => break program,
                ProgramStatus::Pending => {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                other => panic!("{other:?}"),
            }
        }
    };
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 8192, MappingKind::PITCH).unwrap();
    let code: Vec<_> = compute_inputs::WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    memory.write_untracked(cpu, &code).unwrap();
    let mut cb1 = [0; 32];
    for (offset, value) in compute_inputs::CB1_WORDS {
        cb1[offset as usize..offset as usize + 4].copy_from_slice(&value.to_le_bytes());
    }
    memory.write_untracked(cpu + 4096, &cb1).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 1).then_some(ShaderBuffer {
                address: cpu + 4096,
                size: 32,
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
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(&captured.stages()[0], &live);
    let view = CompilationView::new(&captured, vec![&recorder], None).unwrap();
    let translated = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    let recorded = view
        .recorded_input(vec![recorder.capture().unwrap()], None)
        .unwrap();
    assert_eq!(
        program.translation_words_for_test()[0].1,
        translated.words()
    );
    assert_eq!(
        program.guest_metadata(Stage::Compute).unwrap(),
        translated.metadata()
    );
    assert_eq!(program.local_size(), Some(translated.local_size()));
    let translated = Arc::new(translated);
    let snapshot_source = ProgramSource::guest(captured.clone())
        .unwrap()
        .with_cache_handle(None);
    let inline = snapshot_source
        .clone()
        .with_captured_input(recorded.clone())
        .unwrap()
        .canonical_translation(translated.as_ref());
    let check_reuse =
        |inline_source: &ProgramSource, expected: &Arc<jinnxd_vulkan::graphics::ShaderProgram>| {
            let ProgramLookup::Ready(ticket) = compiler
                .lookup(inline_source.clone(), Priority::Demand)
                .unwrap()
            else {
                panic!("canonical inline source missed the worker artifact")
            };
            let ProgramStatus::Ready(hit) = ticket.poll() else {
                panic!("resident artifact is not ready")
            };
            assert!(Arc::ptr_eq(&hit, expected));
        };
    check_reuse(&inline, &program);
    let directory = std::env::temp_dir().join(format!("t1-identity-{}", std::process::id()));
    let a = compiler
        .open_cache(ShaderCacheConfig::new(&directory, "scope-a"))
        .unwrap();
    let b = compiler
        .open_cache(ShaderCacheConfig::new(&directory, "scope-b"))
        .unwrap();
    let wait_ready = |ticket: ProgramCompileTicket| {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match ticket.poll() {
                ProgramStatus::Ready(program) => break program,
                ProgramStatus::Pending => {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                other => panic!("{other:?}"),
            }
        }
    };
    let scoped_source = snapshot_source.clone().with_cache_handle(Some(a.clone()));
    let scoped_program = wait_ready(
        compiler
            .try_prepare_program(scoped_source.clone(), Priority::Demand)
            .unwrap(),
    );
    let scoped_inline = scoped_source
        .clone()
        .with_captured_input(recorded.clone())
        .unwrap()
        .canonical_translation(translated.as_ref());
    check_reuse(&scoped_inline, &scoped_program);
    let other_scope = snapshot_source
        .with_cache_handle(Some(b.clone()))
        .with_captured_input(recorded.clone())
        .unwrap()
        .canonical_translation(translated.as_ref());
    assert_ne!(&scoped_inline, &other_scope);
    assert!(matches!(
        compiler
            .lookup(other_scope.clone(), Priority::Demand)
            .unwrap(),
        ProgramLookup::Miss(_)
    ));
    a.flush().unwrap();
    // A fresh compiler has no resident artifact to bypass native binary lookup.
    let mut fresh = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let binary_hits = a.stats().binary_hits;
    let inline_program = wait_ready(
        fresh
            .admit_prepared(
                fresh
                    .finish_preparation(
                        scoped_inline.clone(),
                        recorded.clone(),
                        PreparedGeneration::Compute(prepare_compute(&captured).unwrap()),
                    )
                    .unwrap(),
            )
            .unwrap()
            .ticket,
    );
    let reused_binary = a.stats().binary_hits == binary_hits + 1;
    assert_eq!(
        inline_program.translation_words_for_test(),
        scoped_program.translation_words_for_test()
    );
    assert_eq!(
        inline_program.guest_metadata(Stage::Compute),
        scoped_program.guest_metadata(Stage::Compute)
    );
    assert_eq!(inline_program.local_size(), scoped_program.local_size());
    fresh.shutdown();
    compiler.shutdown();
    drop((
        inline_program,
        fresh,
        scoped_program,
        scoped_inline,
        inline,
        other_scope,
        program,
        compiler,
        a,
        b,
        device,
        instance,
    ));
    std::fs::remove_dir_all(directory).unwrap();
    assert!(
        reused_binary,
        "fresh inline preparation must find the worker native binary record"
    );
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
fn sparse_descriptors_and_dense_code_gaps_use_live_copies() {
    use crate::{TextureDescriptor, shader_capture::texture_state};
    let (process, cpu) = common::process(4);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4 * 4096, MappingKind::PITCH).unwrap();
    let host = system::host(32);
    let sparse = compute_inputs::sparse_texture(host, texture::policy());
    let mut tic = [0; 32];
    tic[16..20].copy_from_slice(&(1u32 << 23).to_le_bytes());
    tic[20..24].copy_from_slice(&(1u32 << 31).to_le_bytes());
    let state = texture_state(&TextureDescriptor::from_bytes(&tic).unwrap()).unwrap();
    assert!(matches!(
        compile_compute(&sparse),
        Err(ShaderError::Capture(
            CaptureError::RequiredTextureDescriptor {
                stage: Stage::Compute,
                index: 3
            }
        ))
    ));
    memory
        .write_untracked(
            cpu,
            &compute_inputs::SPARSE_WORDS
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory
        .write_untracked(cpu + 4096, &3u32.to_le_bytes())
        .unwrap();
    memory.write_untracked(cpu + 8192 + 3 * 32, &tic).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|i| {
            (i == 0).then_some(ShaderBuffer {
                address: cpu + 4096,
                size: 4,
            })
        }),
        texture_pool_address: 0x3000,
        texture_pool_length: 1 << 22,
        sampler_pool_length: 1,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 0,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(&sparse.stages()[0], &live);
    let view = CompilationView::new(&sparse, vec![&recorder], None).unwrap();
    let translated = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    let completed = compute_inputs::texture_descriptor_three(state, host, texture::policy());
    let snapshot = compile_compute(&completed).unwrap();
    assert_eq!(translated.words(), snapshot.words());
    assert_eq!(translated.metadata(), snapshot.metadata());
    let recorded = view
        .recorded_input(vec![recorder.capture().unwrap()], None)
        .unwrap();
    // The recorded snapshot holds what translation read, descriptor 3
    // included.
    assert_eq!(
        compile_compute(&recorded).unwrap().words(),
        translated.words()
    );
    // The large logical pool is sparse: only descriptor 3 is backed and read.
    // The snapshot holds only the branch; translation reads the skipped code.
    let gap = compute_inputs::skipped_gap(host, texture::policy());
    let error = compile_compute(&gap).unwrap_err();
    assert!(matches!(error, ShaderError::Discovery(_)), "{error:?}");
    memory
        .write_untracked(
            cpu,
            &compute_inputs::GAP_WORDS
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|_| None),
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 1,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(&gap.stages()[0], &live);
    let view = CompilationView::new(&gap, vec![&recorder], None).unwrap();
    let translated = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    let completed = compute_inputs::complete_gap(host, texture::policy());
    let snapshot = compile_compute(&completed).unwrap();
    assert_eq!(translated.words(), snapshot.words());
    let recorded = view
        .recorded_input(vec![recorder.capture().unwrap()], None)
        .unwrap();
    assert_eq!(
        recorded.specialization_only(&translated),
        completed.specialization_only(&snapshot)
    );
    let mut changed = compute_inputs::GAP_WORDS;
    changed[2] = 99;
    let changed = compute_inputs::gap_code(&changed, host, texture::policy());
    assert_ne!(
        recorded.specialization_only(&translated),
        changed.specialization_only(&snapshot),
        "unvisited bytes still belong to dense guest-code identity"
    );
}

#[path = "../../../jinnxd-vulkan/tests/common/maxwell_graphics.rs"]
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod graphics_capture;
#[test]
fn linked_vertex_live_reads_preserve_stage_origins() {
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-vertex-pair-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let input = graphics_capture::recorded(&record["input"], system::host(32));
    let stages: Vec<_> = input.stages().iter().chain(input.vertex_a()).collect();
    let pages = stages.len() as u64 + 1;
    let (process, cpu) = common::process(pages);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, pages * 4096, MappingKind::PITCH)
        .unwrap();
    for (index, stage) in stages.iter().enumerate() {
        let words: Vec<_> = stage
            .raw_graphics_header()
            .unwrap()
            .iter()
            .chain(stage.discovery().code_words())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        memory
            .write_untracked(cpu + index as u64 * 4096, &words)
            .unwrap();
    }
    let requests: Vec<_> = stages
        .iter()
        .map(|stage| ResourceCaptureRequest {
            constant_buffers: std::array::from_fn(|slot| {
                (stage.resources().constant_buffer_use() & (1 << slot) != 0).then_some(
                    ShaderBuffer {
                        address: cpu + (pages - 1) * 4096,
                        size: stage
                            .resources()
                            .constant_buffer_array_length(slot as u32)
                            .unwrap_or(0) as usize
                            * 8,
                    },
                )
            }),
            texture_pool_address: 0,
            texture_pool_length: stage.resources().texture_pool_length() as usize,
            sampler_pool_length: stage.resources().sampler_pool_length(),
            sampler_pool_address: 0,
            sampler_index: crate::SamplerIndex::Independent,
            texture_buffer_slot: 0,
            unaligned_storage_buffers: stage.resources().unaligned_storage_buffers(),
            transform_feedback: stage.resources().transform_feedback().clone(),
        })
        .collect();
    let providers: Vec<_> = stages
        .iter()
        .enumerate()
        .map(|(index, stage)| {
            LiveStageQueries::new(
                &maps,
                &memory,
                &requests[index],
                0x1000 + index as u64 * 4096,
                stage.stage(),
                stage.isa(),
            )
            .unwrap()
        })
        .collect();
    let recorders: Vec<_> = stages
        .iter()
        .zip(&providers)
        .map(|(stage, provider)| RecordingQueries::new(stage, provider))
        .collect();
    let count = input.stages().len();
    let view = CompilationView::new(
        &input,
        recorders[..count]
            .iter()
            .map(|q| q as &dyn StageInputQueries<AccessError = _>)
            .collect(),
        Some(&recorders[count]),
    )
    .unwrap();
    let translated = prepare_graphics_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    let snapshot = compile_graphics(&input).unwrap();
    let recorded = view
        .recorded_input(
            recorders[..count]
                .iter()
                .map(|r| r.capture().unwrap())
                .collect::<Vec<_>>(),
            Some(recorders[count].capture().unwrap()),
        )
        .unwrap();
    assert_eq!(
        recorded.specialization_only(&translated),
        input.specialization_only(&snapshot)
    );
    for (a, b) in translated.stages().iter().zip(snapshot.stages()) {
        assert_eq!(a.stage(), b.stage());
        assert_eq!(a.words(), b.words());
        assert_eq!(a.metadata(), b.metadata());
    }
}

#[test]
fn live_queries_keep_unbound_zero_and_reject_unbound_cb1() {
    let (process, cpu) = common::process(1);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4096, MappingKind::PITCH).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|_| None),
        texture_pool_address: 0,
        texture_pool_length: 0,
        sampler_pool_length: 0,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 0,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    assert_eq!(live.constant_buffer_array_length(0).unwrap(), 0);
    assert_eq!(
        live.texture(TextureKey {
            constant_buffer_slot: -1,
            handle: 0
        })
        .unwrap()
        .dimension,
        rspirv::spirv::Dim::Dim1D
    );
    assert!(matches!(live.cb1_word(0), Err(QueryError::Access(_))));
}

#[test]
fn missing_snapshot_cb1_prefix_translates_from_live_bytes() {
    use crate::shader_capture::{
        ComputeCaptureRequest, ProgramLayout, ShaderCodeSelection, ShaderSnapshotCache,
    };
    let (process, cpu) = common::process(3);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 3 * 4096, MappingKind::PITCH).unwrap();
    let code: Vec<_> = compute_inputs::WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    memory.write_untracked(cpu, &code).unwrap();
    for (offset, value) in compute_inputs::CB1_WORDS {
        memory
            .write_untracked(cpu + 4096 + u64::from(offset), &value.to_le_bytes())
            .unwrap();
    }
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|index| {
            (index == 1).then_some(ShaderBuffer {
                address: cpu + 4096,
                size: 16,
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
    // The real first snapshot holds 16 constant buffer bytes; the program
    // reads three words from offset 16.
    let capture = |cb1_size| {
        let mut snapshots = ShaderSnapshotCache::default();
        let resources = snapshots
            .resources_cpu(&maps, &memory, Stage::Compute, &request)
            .unwrap();
        let selected =
            ShaderCodeSelection::capture_code(&maps, &memory, 0x1000, ProgramLayout::Compute)
                .unwrap();
        snapshots
            .capture_compute_selected(
                &maps,
                &memory,
                &selected,
                ComputeCaptureRequest {
                    isa: jinnxd_shader::ShaderIsa::Maxwell,
                    shader_address: 0x1000,
                    cb1: None,
                    cb1_cpu: Some(ShaderBuffer {
                        address: cpu + 4096,
                        size: cb1_size,
                    }),
                    state: ComputeState {
                        local_size: [1; 3],
                        local_memory_bytes: 0,
                        shared_memory_bytes: 0,
                    },
                },
                resources,
                system::host(32),
                texture::policy(),
            )
            .unwrap()
    };
    let source = capture(16);
    let first = source.captured_input().unwrap();
    assert!(matches!(
        compile_compute(first),
        Err(ShaderError::Discovery(DiscoveryError::RequiredCb1Word {
            offset: 16,
            ..
        }))
    ));
    let complete = capture(32);
    let recovered = complete.captured_input().unwrap();
    let expected = compile_compute(recovered).unwrap();
    let callbacks = Arc::new(AtomicUsize::new(0));
    let count = callbacks.clone();
    let track = memory
        .begin_tracking(cpu, 8192, 587, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    track
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::SeqCst);
        })))
        .unwrap();
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(&first.stages()[0], &live);
    let view = CompilationView::new(first, vec![&recorder], None).unwrap();
    let actual = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    assert_eq!(callbacks.load(Ordering::SeqCst), 0);
    assert_eq!(actual.words(), expected.words());
    assert_eq!(actual.metadata(), expected.metadata());
    let recorded = view.capture().unwrap();
    assert_eq!(
        recorded.specialization_only(&actual),
        recovered.specialization_only(&expected)
    );
    assert!(
        matches!(
            compile_compute(first),
            Err(ShaderError::Discovery(DiscoveryError::RequiredCb1Word {
                offset: 16,
                ..
            }))
        ),
        "inline recording must not refill the first snapshot"
    );
}

#[test]
fn missing_snapshot_descriptor_translates_from_live_pool() {
    use crate::{
        TextureDescriptor,
        shader_capture::{
            ComputeCaptureRequest, ProgramLayout, ShaderCodeSelection, ShaderSnapshotCache,
            texture_state,
        },
    };
    let (process, cpu) = common::process(4);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x1000, cpu, 4 * 4096, MappingKind::PITCH).unwrap();
    memory
        .write_untracked(
            cpu,
            &compute_inputs::SPARSE_WORDS
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory
        .write_untracked(cpu + 4096, &3u32.to_le_bytes())
        .unwrap();
    let mut tic = [0; 32];
    tic[16..20].copy_from_slice(&(1u32 << 23).to_le_bytes());
    tic[20..24].copy_from_slice(&(1u32 << 31).to_le_bytes());
    memory.write_untracked(cpu + 8192 + 3 * 32, &tic).unwrap();
    let state = texture_state(&TextureDescriptor::from_bytes(&tic).unwrap()).unwrap();
    let request = ResourceCaptureRequest {
        constant_buffers: std::array::from_fn(|index| {
            (index == 0).then_some(ShaderBuffer {
                address: cpu + 4096,
                size: 4,
            })
        }),
        texture_pool_address: 0x3000,
        texture_pool_length: 4,
        sampler_pool_length: 1,
        sampler_pool_address: 0,
        sampler_index: crate::SamplerIndex::Independent,
        texture_buffer_slot: 0,
        unaligned_storage_buffers: false,
        transform_feedback: TransformFeedback::Disabled,
    };
    let mut snapshots = ShaderSnapshotCache::default();
    let resources = snapshots
        .resources_cpu(&maps, &memory, Stage::Compute, &request)
        .unwrap();
    let selected =
        ShaderCodeSelection::capture_code(&maps, &memory, 0x1000, ProgramLayout::Compute).unwrap();
    let source = snapshots
        .capture_compute_selected(
            &maps,
            &memory,
            &selected,
            ComputeCaptureRequest {
                isa: jinnxd_shader::ShaderIsa::Maxwell,
                shader_address: 0x1000,
                cb1: None,
                cb1_cpu: None,
                state: ComputeState {
                    local_size: [1; 3],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 16,
                },
            },
            resources,
            system::host(32),
            texture::policy(),
        )
        .unwrap();
    let first = source.captured_input().unwrap();
    assert!(matches!(
        compile_compute(first),
        Err(ShaderError::Capture(
            CaptureError::RequiredTextureDescriptor {
                stage: Stage::Compute,
                index: 3
            }
        ))
    ));
    // The same program with descriptor 3 captured.
    let expected = compile_compute(&compute_inputs::texture_descriptor_three(
        state,
        system::host(32),
        texture::policy(),
    ))
    .unwrap();
    let callbacks = Arc::new(AtomicUsize::new(0));
    let count = callbacks.clone();
    let track = memory
        .begin_tracking(cpu + 8192, 4096, 793, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    track
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::SeqCst);
        })))
        .unwrap();
    let live = LiveStageQueries::new(
        &maps,
        &memory,
        &request,
        0x1000,
        Stage::Compute,
        ShaderIsa::Maxwell,
    )
    .unwrap();
    let recorder = RecordingQueries::new(&first.stages()[0], &live);
    let view = CompilationView::new(first, vec![&recorder], None).unwrap();
    let actual = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    assert_eq!(callbacks.load(Ordering::SeqCst), 0);
    assert_eq!(actual.words(), expected.words());
    assert_eq!(actual.metadata(), expected.metadata());
    assert!(
        matches!(
            compile_compute(first),
            Err(ShaderError::Capture(
                CaptureError::RequiredTextureDescriptor {
                    stage: Stage::Compute,
                    index: 3
                }
            ))
        ),
        "the first snapshot must remain genuinely incomplete"
    );
}
