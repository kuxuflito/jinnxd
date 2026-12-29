use crate::tests::common::system_capture as system;
use crate::tests::common::texture_capture as texture;
use crate::{
    CaptureError, CompilationInput, CompilationView, CompileOptions, ComputeState, DiscoveryError,
    QueryError, QueryResult, RecordingQueries, ResourceCapture, Stage, StageCapture,
    StageInputQueries, TextureComparison, TextureKey, TextureState, TransformFeedback,
    TranslationError, spirv::*,
};

#[test]
fn recorded_queries_keep_production_identity_and_spirv() {
    let input = texture::captured(system::host(32), &[0, 0xe30000000007000f], &[], 0);
    let stage = &input.stages()[0];
    let recorder = RecordingQueries::new(stage, stage);
    let view = CompilationView::new(&input, vec![&recorder], None).unwrap();
    let prepared = prepare_compute_view(&view).unwrap();
    let recorded = view
        .recorded_input(vec![recorder.capture().unwrap()], None)
        .unwrap();
    drop(view);
    drop(recorder);
    let translated = std::thread::spawn(move || prepared.generate())
        .join()
        .unwrap()
        .unwrap();
    let snapshot = compile_compute(&input).unwrap();
    assert_eq!(translated.words(), snapshot.words());
    assert_eq!(translated.metadata(), snapshot.metadata());
    assert_eq!(
        recorded.specialization_only(&translated),
        input.specialization_only(&snapshot)
    );
}
use crate::tests::common::compute_inputs;
use crate::tests::common::graphics_capture;
use std::{cell::Cell, convert::Infallible, sync::Arc};

fn compute_identity(input: &CompilationInput) -> bool {
    let recorder = RecordingQueries::new(&input.stages()[0], &input.stages()[0]);
    let view = CompilationView::new(input, vec![&recorder], None).unwrap();
    match (
        compile_compute(input),
        prepare_compute_view(&view).and_then(|p| p.generate().map_err(TranslationError::Shader)),
    ) {
        (Ok(snapshot), Ok(translated)) => {
            assert_eq!(snapshot.words(), translated.words());
            assert_eq!(snapshot.metadata(), translated.metadata());
            assert_eq!(snapshot.local_size(), translated.local_size());
            let recorded = view
                .recorded_input(vec![recorder.capture().unwrap()], None)
                .unwrap();
            assert_eq!(
                recorded.specialization_only(&translated),
                input.specialization_only(&snapshot)
            );
            assert!(input.specialization_only(&snapshot).matches_successful(
                &recorded,
                &input.successful_specialization(&snapshot).unwrap()
            ));
            true
        }
        (Err(a), Err(TranslationError::Shader(b))) => {
            assert_eq!(a, b);
            false
        }
        result => panic!("query/snapshot outcome differs: {result:?}"),
    }
}
#[test]
fn maintained_compute_texture_corpus_keeps_exact_identity() {
    let (mut successful, mut typed_errors) = (0, 0);
    for corpus in [
        include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-texture-shape-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-texel-buffer-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-texture-advanced-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-texture-sampled-spirv.jsonl"),
    ] {
        for line in corpus.lines() {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            if compute_identity(&texture::recorded(&record["input"], system::host(32))) {
                successful += 1
            } else {
                typed_errors += 1
            }
        }
    }
    assert!(compute_identity(&compute_inputs::cb1_program(
        &compute_inputs::cb1_bytes(),
        system::host(32),
        texture::policy()
    )));
    eprintln!(
        "T1 captured-query compute corpus: {successful} successful JSONL records, {typed_errors} equal typed errors; plus one CB1 program"
    );
}
fn graphics_identity(input: &CompilationInput) -> bool {
    let recorders: Vec<_> = input
        .stages()
        .iter()
        .map(|s| RecordingQueries::new(s, s))
        .collect();
    let vertex_a = input.vertex_a().map(|s| RecordingQueries::new(s, s));
    let queries = recorders
        .iter()
        .map(|s| s as &dyn StageInputQueries<AccessError = Infallible>)
        .collect();
    let view = CompilationView::new(
        input,
        queries,
        vertex_a
            .as_ref()
            .map(|s| s as &dyn StageInputQueries<AccessError = Infallible>),
    )
    .unwrap();
    match (
        compile_graphics(input),
        prepare_graphics_view(&view).and_then(|p| p.generate().map_err(TranslationError::Shader)),
    ) {
        (Ok(snapshot), Ok(translated)) => {
            let stages = recorders
                .iter()
                .map(|r| r.capture().unwrap())
                .collect::<Vec<_>>();
            let recorded = view
                .recorded_input(stages, vertex_a.as_ref().map(|r| r.capture().unwrap()))
                .unwrap();
            assert_eq!(
                recorded.specialization_only(&translated),
                input.specialization_only(&snapshot)
            );
            assert_eq!(snapshot.stages().len(), translated.stages().len());
            for (a, b) in snapshot.stages().iter().zip(translated.stages()) {
                assert_eq!(a.stage(), b.stage());
                assert_eq!(a.words(), b.words());
                assert_eq!(a.metadata(), b.metadata());
            }
            for (a, b) in [
                (snapshot.vertex_as_compute(), translated.vertex_as_compute()),
                (
                    snapshot.geometry_as_compute(),
                    translated.geometry_as_compute(),
                ),
            ] {
                assert_eq!(a.is_some(), b.is_some());
                if let (Some(a), Some(b)) = (a, b) {
                    assert_eq!(a.words(), b.words());
                    assert_eq!(a.metadata(), b.metadata());
                }
            }
            true
        }
        (Err(a), Err(TranslationError::Shader(b))) => {
            assert_eq!(a, b);
            false
        }
        result => panic!("query/snapshot outcome differs: {result:?}"),
    }
}
#[test]
fn graphics_and_linked_vertex_corpus_preserves_artifact_words() {
    let (mut successful, mut typed_errors) = (0, 0);
    for corpus in [
        include_str!("../../../tests/fixtures/shader-graphics-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-graphics-texture-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-vertex-pair-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-vertex-resource-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-program-flow-spirv.jsonl"),
        include_str!("../../../tests/fixtures/shader-program-flow-review-spirv.jsonl"),
    ] {
        for line in corpus.lines() {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            let input = graphics_capture::recorded_with_textures(
                &record["input"],
                system::host(32),
                &texture::states(&record["input"]),
            );
            if graphics_identity(&input) {
                successful += 1
            } else {
                typed_errors += 1
            }
        }
    }
    eprintln!(
        "T1 captured-query graphics corpus: {successful} successful JSONL records, {typed_errors} equal typed errors"
    );
}
#[derive(Debug, PartialEq, Eq)]
struct AccessFailure {
    address: u64,
    context: Vec<u8>,
}
struct Failing<'a> {
    stage: &'a StageCapture,
    access: bool,
    capture: bool,
    reads: Cell<usize>,
    succeed: bool,
    copies: Cell<usize>,
}
fn widen<T>(result: QueryResult<T, Infallible>) -> QueryResult<T, AccessFailure> {
    result.map_err(|e| match e {
        QueryError::Discovery(e) => QueryError::Discovery(e),
        QueryError::Capture(e) => QueryError::Capture(e),
        QueryError::Access(e) => match e {},
    })
}
impl StageInputQueries for Failing<'_> {
    type AccessError = AccessFailure;
    fn code_word(&self, o: u64) -> QueryResult<u64, AccessFailure> {
        self.reads.set(self.reads.get() + 1);
        if self.succeed {
            return widen(StageInputQueries::code_word(self.stage, o));
        }
        if self.capture {
            Err(QueryError::Capture(
                CaptureError::MissingConstantBufferLength(7),
            ))
        } else if self.access {
            Err(QueryError::Access(AccessFailure {
                address: o,
                context: vec![1, 2, 3],
            }))
        } else {
            Err(QueryError::Discovery(DiscoveryError::MissingCode(o)))
        }
    }
    fn cb1_word(&self, o: u32) -> QueryResult<u32, AccessFailure> {
        widen(StageInputQueries::cb1_word(self.stage, o))
    }
    fn complete_code(&self, n: u64) -> QueryResult<Arc<[u64]>, AccessFailure> {
        self.copies.set(self.copies.get() + 1);
        widen(StageInputQueries::complete_code(self.stage, n))
    }
    fn constant_buffer_word(&self, s: u16, o: u32) -> QueryResult<Option<u32>, AccessFailure> {
        widen(StageInputQueries::constant_buffer_word(self.stage, s, o))
    }
    fn texture(&self, k: TextureKey) -> QueryResult<TextureState, AccessFailure> {
        widen(StageInputQueries::texture(self.stage, k))
    }
    fn texture_comparison(
        &self,
        k: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, AccessFailure> {
        widen(StageInputQueries::texture_comparison(self.stage, k))
    }
    fn constant_buffer_array_length(&self, s: u32) -> QueryResult<u32, AccessFailure> {
        widen(StageInputQueries::constant_buffer_array_length(
            self.stage, s,
        ))
    }
    fn texture_pool_length(&self) -> u32 {
        StageInputQueries::texture_pool_length(self.stage)
    }
    fn sampler_pool_length(&self) -> u32 {
        StageInputQueries::sampler_pool_length(self.stage)
    }
    fn constant_buffer_use(&self) -> u32 {
        StageInputQueries::constant_buffer_use(self.stage)
    }
    fn unaligned_storage_buffers(&self) -> bool {
        StageInputQueries::unaligned_storage_buffers(self.stage)
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        StageInputQueries::transform_feedback(self.stage)
    }
}
#[test]
fn live_entry_preserves_typed_access_and_shader_errors() {
    let input = texture::captured(system::host(32), &[0, 0xe30000000007000f], &[], 0);
    for (access, capture) in [(false, false), (true, false), (false, true)] {
        let provider = Failing {
            stage: &input.stages()[0],
            access,
            capture,
            reads: Cell::new(0),
            succeed: false,
            copies: Cell::new(0),
        };
        let view = CompilationView::new(&input, vec![&provider], None).unwrap();
        let result = prepare_compute_view(&view)
            .and_then(|p| p.generate().map_err(TranslationError::Shader));
        if capture {
            assert_eq!(
                result.unwrap_err(),
                TranslationError::Shader(ShaderError::Capture(
                    CaptureError::MissingConstantBufferLength(7)
                ))
            );
        } else if access {
            assert_eq!(
                result.unwrap_err(),
                TranslationError::Access(AccessFailure {
                    address: 8,
                    context: vec![1, 2, 3]
                })
            );
        } else {
            assert_eq!(
                result.unwrap_err(),
                TranslationError::Shader(ShaderError::Discovery(DiscoveryError::MissingCode(8)))
            );
        }
        assert_eq!(provider.reads.get(), 1);
    }
}

#[test]
fn recorder_captures_bulk_code_and_constant_buffer_values() {
    let template = texture::captured(system::host(32), &[0, 0xe30000000007000f], &[], 0);
    let mut cb1 = [0; 24];
    cb1[17..21].copy_from_slice(&0x12345678u32.to_le_bytes());
    let stage = StageCapture::compute(
        crate::ShaderIsa::Maxwell,
        &[0, 0xe30000000007000f],
        &cb1,
        ComputeState {
            local_size: [1; 3],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        template.stages()[0].resources().clone(),
    )
    .unwrap();
    let provider = Failing {
        stage: &stage,
        access: false,
        capture: false,
        reads: Cell::new(0),
        succeed: true,
        copies: Cell::new(0),
    };
    let recorder = RecordingQueries::new(&stage, &provider);
    assert_eq!(recorder.cb1_word(17).unwrap(), 0x12345678);
    recorder.complete_code(16).unwrap();
    let retained = recorder.capture().unwrap();
    assert_eq!(
        retained.discovery().code_words(),
        stage.discovery().code_words()
    );
    assert_eq!(
        StageInputQueries::cb1_word(&retained, 17).unwrap(),
        0x12345678
    );
    assert_eq!(provider.copies.get(), 1);
}

#[test]
fn production_recording_keeps_precanonical_array_observations() {
    let mut host = system::host(32);
    host.shader_non_uniform_indexing = true;
    for input in [
        texture::indexed(host, false),
        texture::indexed_sample(host),
        texture::indexed_typed_store_load(host),
    ] {
        let expected = compile_compute(&input).unwrap();
        let descriptor = expected
            .metadata()
            .textures
            .iter()
            .chain(&expected.metadata().images)
            .find(|descriptor| descriptor.array_length > 1)
            .expect("maintained indexed fixture emits an array");
        let key = descriptor.key;
        let state = TextureState {
            dimension: rspirv::spirv::Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: rspirv::spirv::ImageFormat::Rgba8,
            normalized_coordinates: true,
        };
        let mut lengths = [Some(65536); 18];
        lengths[2] = Some(3);
        let resources = ResourceCapture::capture(
            5,
            false,
            &lengths,
            1,
            1,
            &[(key, state)],
            TransformFeedback::Disabled,
        )
        .unwrap();
        let input = CompilationInput::compute(
            input.stages()[0].clone().with_resources(resources),
            host,
            input.bindings(),
            input.options(),
        )
        .unwrap();
        let expected = compile_compute(&input).unwrap();
        let canonical = input.specialization_only(&expected);
        let limit = canonical.input_bytes().unwrap();
        let stage = &input.stages()[0];
        let recorder = RecordingQueries::new(stage, stage);
        // Explicitly exercise a precanonical observation of the emitted array's
        // state: canonical array specialization intentionally omits this state.
        assert_eq!(recorder.texture(key).unwrap(), state);
        let view = CompilationView::new(&input, vec![&recorder], None).unwrap();
        let actual = prepare_compute_view(&view)
            .and_then(|p| p.generate().map_err(TranslationError::Shader))
            .unwrap();
        let recorded = view.capture().unwrap();
        assert!(recorded.input_bytes().unwrap() > limit);
        assert_eq!(
            recorded.stages()[0].resources().texture(key).unwrap(),
            state
        );
        assert_eq!(
            canonical.stages()[0].resources().texture(key),
            Err(CaptureError::MissingTexture(key))
        );
        assert_eq!(actual.words(), expected.words());
        assert_eq!(actual.metadata(), expected.metadata());
        assert_eq!(recorded.specialization_only(&actual), canonical);
    }
}

#[test]
fn cb1_log_accepts_worker_prefix_and_sparse_extension() {
    let mut code = compute_inputs::WORDS;
    // The maintained BRX table fixture, with 16,385 entries instead of three.
    code[1] = (code[1] & !(0x7ffff << 20)) | (16384 << 20);
    code[3] &= !(0xffff << 20); // Table base zero: exactly one word beyond64KiB.
    let resources = || {
        ResourceCapture::capture_guest_sparse(
            std::array::from_fn(|index| (index == 1).then(|| std::sync::Arc::from([]))),
            false,
            0,
            0,
            1,
            TransformFeedback::Disabled,
        )
        .unwrap()
    };
    let make = |cb1: &[u8]| {
        CompilationInput::compute(
            StageCapture::compute(
                crate::ShaderIsa::Maxwell,
                &code,
                cb1,
                ComputeState {
                    local_size: [1; 3],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 0,
                },
                resources(),
            )
            .unwrap(),
            system::host(32),
            texture::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: crate::blocks::BufferForm::Descriptors,
                address_translation: crate::AddressTranslation::Tables,
                task_stage: crate::TaskStage::Native,
            },
        )
        .unwrap()
    };
    let first = make(&vec![0; 65536]);
    assert_eq!(
        compile_compute(&first).unwrap_err(),
        ShaderError::Discovery(DiscoveryError::RequiredCb1Word {
            stage: Stage::Compute,
            offset: 65536,
            size: 4
        })
    );
    let provider = make(&vec![0; 65540]);
    let expected = compile_compute(&provider).unwrap();
    assert_eq!(expected.metadata().source_cb1_words.len(), 16385);
    let canonical = provider.specialization_only(&expected);
    let recorder = RecordingQueries::new(&first.stages()[0], &provider.stages()[0]);
    let view = CompilationView::new(&first, vec![&recorder], None).unwrap();
    let actual = prepare_compute_view(&view)
        .and_then(|p| p.generate().map_err(TranslationError::Shader))
        .unwrap();
    assert_eq!(actual.words(), expected.words());
    assert_eq!(actual.metadata(), expected.metadata());
    assert_eq!(
        view.capture().unwrap().specialization_only(&actual),
        canonical
    );
}
