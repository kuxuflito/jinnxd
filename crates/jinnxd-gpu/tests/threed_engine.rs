use jinnxd_gpu::{
    BufferDrawState, GuestDraw, RegisterState, ThreedBackend, ThreedEngine, ThreedError,
    ThreedOperation, ThreedSnapshot,
};
/// The engine state an operation read, copied for the checks.
struct RecordedState {
    registers: RegisterState,
    feedback_generation: u64,
    vertex_buffer_generation: u64,
    buffer_draw: BufferDrawState,
    advanced_blend: Option<jinnxd_vulkan::graphics::AdvancedBlendState>,
}
impl RecordedState {
    fn new(state: &ThreedSnapshot) -> Self {
        Self {
            registers: state.registers.clone(),
            feedback_generation: state.feedback_generation,
            vertex_buffer_generation: state.vertex_buffer_generation,
            buffer_draw: state.buffer_draw,
            advanced_blend: state.advanced_blend,
        }
    }
}
/// An executed operation, with a copy of the state it read.
enum Recorded {
    /// `Draw`, `UpdateState` or `DrawImpl`.
    Draw {
        stage: DrawStage,
        state: RecordedState,
        draw: GuestDraw,
    },
    UniformUpdate {
        address: u64,
        gpu_address: u64,
        words: Vec<u32>,
    },
    Other,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawStage {
    Draw,
    UpdateState,
    DrawImpl,
}
impl Recorded {
    fn new(operation: &ThreedOperation) -> Self {
        let (stage, state, draw) = match operation {
            ThreedOperation::Draw { state, draw } => (DrawStage::Draw, state, draw),
            ThreedOperation::UpdateState { state, draw } => (DrawStage::UpdateState, state, draw),
            ThreedOperation::DrawImpl { state, draw } => (DrawStage::DrawImpl, state, draw),
            ThreedOperation::UniformUpdate {
                address,
                gpu_address,
                words,
            } => {
                return Self::UniformUpdate {
                    address: *address,
                    gpu_address: *gpu_address,
                    words: words.to_vec(),
                };
            }
            _ => return Self::Other,
        };
        Self::Draw {
            stage,
            state: RecordedState::new(state),
            draw: draw.clone(),
        }
    }
}
#[derive(Default)]
struct Backend {
    disabled: bool,
    /// The vertex stage of the last `UpdateState`'s program reads the
    /// instance index.
    instance_id: bool,
    conditional_ends: usize,
    translation_delta: u64,
    translations: Vec<u64>,
    captures: Vec<u64>,
    after_uniform_delta: Option<u64>,
    operations: Vec<Recorded>,
}
impl ThreedBackend for Backend {
    fn translate_uniform_update(&mut self, address: u64) -> Result<u64, ThreedError> {
        self.translations.push(address);
        Ok(address + self.translation_delta)
    }
    fn last_draw_enabled(&self) -> bool {
        !self.disabled
    }
    fn capture_uniform(
        &mut self,
        binding: jinnxd_gpu::UniformBinding,
        _previous: Option<&jinnxd_gpu::CapturedUniform>,
    ) -> Result<Option<jinnxd_gpu::CapturedUniform>, ThreedError> {
        self.captures.push(binding.address + self.translation_delta);
        Ok(None)
    }
    fn end_conditional(&mut self) {
        self.conditional_ends += 1;
    }
    fn render_enable(
        &mut self,
        _state: &ThreedSnapshot,
        _pending: bool,
    ) -> Result<bool, ThreedError> {
        Ok(!self.disabled)
    }
    fn uses_instance_id(&self) -> bool {
        self.instance_id
    }
    fn execute(&mut self, operation: &ThreedOperation) -> Result<(), ThreedError> {
        if let ThreedOperation::UpdateState { state, .. } = operation {
            self.instance_id = state.registers.read(0x2044)? == 0x100;
        }
        if matches!(operation, ThreedOperation::UniformUpdate { .. })
            && let Some(delta) = self.after_uniform_delta.take()
        {
            self.translation_delta = delta;
        }
        self.operations.push(Recorded::new(operation));
        Ok(())
    }
}
#[test]
fn draw_end_uses_engine_state_and_tracks_generations() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    for value in [1, 2, 1, 1] {
        engine.write(0x380, value, &mut backend).unwrap();
    }
    assert_eq!(engine.snapshot().feedback_generation, 3);
    for value in [0x1000, 0, 0x1000, 0x1000] {
        engine.write(0x1c00, value, &mut backend).unwrap();
    }
    assert_eq!(engine.snapshot().vertex_buffer_generation, 3);
    for value in [12, 0, 12, 12] {
        engine.write(0x800, value, &mut backend).unwrap();
    }
    assert_eq!(engine.snapshot().render_target_generation, 3);
    engine.write(0x15d0, 1, &mut backend).unwrap();
    engine.write(0xff4, 1, &mut backend).unwrap();
    assert_eq!(engine.snapshot().render_target_generation, 3);

    engine.write(0x124, 2, &mut backend).unwrap();
    engine.write(0xd74, 7, &mut backend).unwrap();
    engine.write(0xd78, 3, &mut backend).unwrap();
    engine.write(0x1618, 4, &mut backend).unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    assert_eq!(
        stages(&backend),
        [DrawStage::UpdateState, DrawStage::DrawImpl]
    );
    let Recorded::Draw {
        state,
        draw: GuestDraw::Direct { count, first, .. },
        ..
    } = &backend.operations[0]
    else {
        panic!("native draw callback")
    };
    assert_eq!((*count, *first), (3, 7));
    assert_eq!(state.registers.read(0xd78).unwrap(), 3);
    assert_eq!(state.feedback_generation, 3);
    engine.write(0x1948, 1, &mut backend).unwrap();
    for (value, primitive, topology) in [
        (1, 0, ash::vk::PrimitiveTopology::POINT_LIST),
        (2, 1, ash::vk::PrimitiveTopology::LINE_LIST),
        (3, 3, ash::vk::PrimitiveTopology::LINE_STRIP),
        (0x1015, 6, ash::vk::PrimitiveTopology::TRIANGLE_FAN),
        (0xffff, 4, ash::vk::PrimitiveTopology::TRIANGLE_LIST),
    ] {
        engine.write(0x1970, value, &mut backend).unwrap();
        engine.write(0x1618, 4, &mut backend).unwrap();
        assert_eq!(engine.snapshot().primitive, primitive);
        assert_eq!(engine.snapshot().topology, topology);
    }
    engine.write(0x1948, 2, &mut backend).unwrap();
    engine.write(0x1618, 0xffff, &mut backend).unwrap();
    assert_eq!(engine.snapshot().primitive, 4);
    assert_eq!(
        engine.snapshot().topology,
        ash::vk::PrimitiveTopology::TRIANGLE_LIST
    );
}
#[test]
fn shadows_uniform_flushes_and_packed_draws_reach_backend() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    engine.write(0x2380, 64, &mut backend).unwrap();
    engine.write(0x2384, 0, &mut backend).unwrap();
    engine.write(0x2388, 0x1000, &mut backend).unwrap();
    engine.write(0x2390, 0x11223344, &mut backend).unwrap();
    engine.write(0x2390, 0x55667788, &mut backend).unwrap();
    engine.write(0x2410, 1, &mut backend).unwrap();
    let Recorded::UniformUpdate { address, words, .. } = &backend.operations[0] else {
        panic!("constant buffer update")
    };
    assert_eq!(
        (*address, words.as_slice()),
        (0x1000, [0x11223344, 0x55667788].as_slice())
    );
    engine.set_uniform_buffer(4096, 0x1000, Some(0)).unwrap();
    backend.translation_delta = 0x1000;
    engine.write(0x2390, 10, &mut backend).unwrap();
    backend.translation_delta = 0x9000;
    engine.write(0x2390, 11, &mut backend).unwrap();
    assert_eq!(backend.translations.last(), Some(&0x1000));
    let words = vec![12; 513];
    engine
        .update_uniform(words[..].into(), &mut backend)
        .unwrap();
    engine.flush_uniform_updates(&mut backend).unwrap();
    let updates: Vec<_> = backend
        .operations
        .iter()
        .filter_map(|operation| match operation {
            Recorded::UniformUpdate {
                address,
                gpu_address,
                words,
            } => Some((*address, *gpu_address, words.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(updates[1], (0x2000, 0x1000, vec![10, 11]));
    assert_eq!(updates[2], (0xa008, 0x1008, vec![12; 512]));
    assert_eq!(updates[3], (0xa808, 0x1808, vec![12]));
    assert_eq!(engine.registers().read(0x238c).unwrap(), 2060);
    engine.set_uniform_buffer(4096, 0x1000, Some(0)).unwrap();
    engine.write(0x2390, 7, &mut backend).unwrap();
    backend.after_uniform_delta = Some(0x5000);
    engine.write(0x2410, 1, &mut backend).unwrap();
    assert_eq!(backend.captures.last(), Some(&0x6000));
    engine.write(0x124, 2, &mut backend).unwrap();
    engine.write(0x17d8, 2, &mut backend).unwrap();
    engine
        .write(0x17e8, 4 << 28 | 3 << 16 | 2, &mut backend)
        .unwrap();
    let Recorded::Draw {
        state,
        draw:
            GuestDraw::Direct {
                indexed,
                count,
                first,
                ..
            },
        ..
    } = backend.operations.last().unwrap()
    else {
        panic!("indexed draw")
    };
    assert!(*indexed);
    assert_eq!((*count, *first), (3, 2));
    assert_eq!(state.registers.read(0x17d8).unwrap(), 2);
    assert_eq!(
        (state.buffer_draw.first_index, state.buffer_draw.index_count),
        (2, 3)
    );
    assert!(!state.buffer_draw.uses_engine_state);
    engine.write(0x17dc, 4, &mut backend).unwrap();
    engine.write(0x17e0, 3, &mut backend).unwrap();
    let packed = 4 << 28 | 2 << 16 | 7;
    engine.write(0x1214, packed, &mut backend).unwrap();
    engine.write(0x1618, 4, &mut backend).unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    assert!(matches!(
        backend.operations.last().unwrap(),
        Recorded::Draw {
            draw: GuestDraw::Direct {
                indexed: true,
                count: 3,
                first: 4,
                ..
            },
            ..
        }
    ));
    engine.write(0xd74, 9, &mut backend).unwrap();
    engine.write(0x15f0, 0x00010000, &mut backend).unwrap();
    engine.write(0x1214, packed, &mut backend).unwrap();
    assert!(matches!(
        backend.operations.last().unwrap(),
        Recorded::Draw {
            draw: GuestDraw::Direct {
                indexed: true,
                count: 2,
                first: 0,
                ..
            },
            ..
        }
    ));
    engine.set_shadow_control(0);
    engine.set_color_masks([0x1111; 8]).unwrap();
    engine.set_shadow_control(2);
    engine.set_color_masks([1; 8]).unwrap();
    engine.set_shadow_control(3);
    engine.set_color_masks([0xffff; 8]).unwrap();
    assert_eq!(engine.registers().read(0x1a00).unwrap(), 1);
    engine.write(0x1a00, 0xffff, &mut backend).unwrap();
    assert_eq!(engine.registers().read(0x1a00).unwrap(), 0x1111);
    let buffers = {
        let state = engine.snapshot();
        (
            state.buffer_draw,
            state.vertex_buffer_generation,
            state.index_buffer_generation,
        )
    };
    backend.disabled = true;
    engine
        .draw(
            GuestDraw::Direct {
                count: 3,
                instances: 1,
                first: 10,
                vertex_offset: 9,
                first_instance: 8,
                first_instance_id: 0,
                indexed: true,
                inline_index_count: Default::default(),
            },
            4,
            &mut backend,
        )
        .unwrap();
    let rejected = engine.snapshot();
    assert_eq!(
        (
            rejected.buffer_draw,
            rejected.vertex_buffer_generation,
            rejected.index_buffer_generation,
        ),
        buffers
    );
    backend.disabled = false;
    engine
        .draw(
            GuestDraw::Indirect {
                address: 0x1000,
                size: 20,
                count_address: None,
                max_count: 1,
                stride: 20,
                indexed: true,
                index_count: 0x80000000,
            },
            4,
            &mut backend,
        )
        .unwrap();
    assert_eq!(engine.snapshot().buffer_draw.index_count, 0x10000);
    let mut registers = RegisterState::new(0x3800, 0x124);
    registers.write(0x800, 12).unwrap();
    registers.set_shadow_control(2);
    registers.write(0x800, 19).unwrap();
    registers.set_shadow_control(3);
    assert_eq!(registers.write(0x800, 77).unwrap().value, 12);
    registers.write(0x124, 2).unwrap();
    assert_eq!(registers.read(0x124).unwrap(), 2);
    assert_eq!(engine.read(0x1558).unwrap(), 0);
    assert_eq!(engine.registers().read(0x1558).unwrap(), 1);
}
#[test]
fn initialized_channel_has_nonzero_native_render_defaults() {
    let engine = ThreedEngine::new_initialized(jinnxd_gpu::GpuArchitecture::Maxwell);
    let state = engine.registers();
    assert_eq!(state.read(0x810).unwrap(), 0xcf);
    assert_eq!(state.read(0x808).unwrap(), 1024);
    assert_eq!(state.read(0x80c).unwrap(), 768);
    assert_eq!(state.read(0xfbc).unwrap(), 0xffff);
    assert_eq!(state.read(0x12cc).unwrap(), 0);
}

#[test]
fn uploaded_blend_program_is_captured_at_the_draw_caller() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    // Upload a premultiplied multiply blend program with multiply and add operations.
    for (offset, value) in [
        (0x124, 2),
        (0xdf0, 128),
        (0xdf4, 0x5001),
        (0xdf4, 0x30217001),
        (0xdf4, 0x609029),
        (0xdd4, 3),
        (0xdd0, 1),
        (0xd78, 3),
        (0x1618, 4),
        (0x1614, 0),
    ] {
        engine.write(offset, value, &mut backend).unwrap();
    }
    let Recorded::Draw { state, .. } = backend.operations.last().unwrap() else {
        panic!("draw callback")
    };
    let blend = state.advanced_blend.unwrap();
    assert_eq!(blend.operation, ash::vk::BlendOp::MULTIPLY_EXT);
    assert!(blend.src_premultiplied);
    assert_eq!(blend.overlap, ash::vk::BlendOverlapEXT::UNCORRELATED);
    engine.write(0xdd0, 3, &mut backend).unwrap();
    engine.write(0x1618, 4, &mut backend).unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    let Recorded::Draw { state, .. } = backend.operations.last().unwrap() else {
        panic!("draw callback")
    };
    assert!(
        state.advanced_blend.is_none(),
        "mismatched blend alpha mode must use the fallback"
    );
}

#[test]
fn instancing_commits_state_at_draw_end_before_deferred_draw() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    for (offset, value) in [(0x124, 2), (0xd78, 3), (0x1618, 4), (0x1614, 0)] {
        engine.write(offset, value, &mut backend).unwrap();
    }
    assert_eq!(
        stages(&backend),
        [DrawStage::UpdateState, DrawStage::DrawImpl]
    );
    engine.write(0x2044, 0x100, &mut backend).unwrap();
    engine.write(0x1618, 4, &mut backend).unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    assert_eq!(
        backend.conditional_ends, 2,
        "the instanced deferral ends host interest as the drawn DrawEnd does"
    );
    let Recorded::Draw {
        stage: DrawStage::UpdateState,
        state,
        ..
    } = backend.operations.last().unwrap()
    else {
        panic!("DrawEnd updates the state of the instanced draw")
    };
    assert_eq!(state.registers.read(0x2044).unwrap(), 0x100);
    engine
        .write(0x1618, 4 | (1 << 26) | (1 << 27), &mut backend)
        .unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    assert_eq!(backend.operations.len(), 3, "later instances only count");
    // Clearing leaves the deferred draw pending.
    engine.write(0x19d0, 0, &mut backend).unwrap();
    assert!(matches!(backend.operations.last(), Some(Recorded::Other)));
    engine.flush_deferred_draws(&mut backend).unwrap();
    let Recorded::Draw {
        stage: DrawStage::DrawImpl,
        draw: GuestDraw::Direct { instances, .. },
        ..
    } = backend.operations.last().unwrap()
    else {
        panic!("instance draw")
    };
    assert_eq!(*instances, 2);
    engine.write(0x2044, 0, &mut backend).unwrap();
    engine.write(0x1618, 4, &mut backend).unwrap();
    engine.write(0x1614, 0, &mut backend).unwrap();
    assert_eq!(
        stages(&backend)[4..],
        [DrawStage::UpdateState, DrawStage::DrawImpl],
        "a program without the instance index draws at its DrawEnd"
    );
}
/// The instance ranges of the issued draws: each `DrawImpl`'s first guest
/// instance ID and instance count.
fn issued_instances(backend: &Backend) -> Vec<(u32, u32)> {
    backend
        .operations
        .iter()
        .filter_map(|operation| match operation {
            Recorded::Draw {
                stage: DrawStage::DrawImpl,
                draw:
                    GuestDraw::Direct {
                        first_instance_id,
                        instances,
                        ..
                    },
                ..
            } => Some((*first_instance_id, *instances)),
            _ => None,
        })
        .collect()
}
/// Runs an instanced draw `BEGIN`; `next` marks a subsequent instance.
fn instance_draw(engine: &mut ThreedEngine, backend: &mut Backend, next: bool) {
    engine
        .write(0x1618, 4 | u32::from(next) << 26, backend)
        .unwrap();
    engine.write(0x1614, 0, backend).unwrap();
}
#[test]
fn a_flush_inside_an_instance_run_issues_each_instance_once() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    engine.write(0x2044, 0x100, &mut backend).unwrap();
    instance_draw(&mut engine, &mut backend, false);
    engine.flush_deferred_draws(&mut backend).unwrap();
    for _ in 0..3 {
        instance_draw(&mut engine, &mut backend, true);
    }
    engine.flush_deferred_draws(&mut backend).unwrap();
    assert_eq!(issued_instances(&backend), [(0, 1), (1, 3)]);
}
/// Report semaphores and syncpoint increments issue the deferred draw too;
/// the run continues from the instance after them.
#[test]
fn a_semaphore_inside_an_instance_run_issues_each_instance_once() {
    for method in [0x1b0c, 0x2c8] {
        let mut engine = ThreedEngine::new();
        let mut backend = Backend::default();
        engine.write(0x2044, 0x100, &mut backend).unwrap();
        instance_draw(&mut engine, &mut backend, false);
        engine.write(method, 0, &mut backend).unwrap();
        for _ in 0..3 {
            instance_draw(&mut engine, &mut backend, true);
        }
        engine.flush_deferred_draws(&mut backend).unwrap();
        assert_eq!(
            issued_instances(&backend),
            [(0, 1), (1, 3)],
            "method {method:#x}"
        );
    }
}
/// A macro draw during a pending instanced run is drawn after the run.
#[test]
fn a_macro_draw_issues_a_pending_instance_run_first() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    engine.write(0x2044, 0x100, &mut backend).unwrap();
    instance_draw(&mut engine, &mut backend, false);
    instance_draw(&mut engine, &mut backend, true);
    engine
        .draw(
            GuestDraw::Direct {
                count: 3,
                instances: 1,
                first: 0,
                vertex_offset: 0,
                first_instance: 0,
                first_instance_id: 0,
                indexed: false,
                inline_index_count: 0,
            },
            4,
            &mut backend,
        )
        .unwrap();
    assert_eq!(issued_instances(&backend), [(0, 2)]);
    assert_eq!(
        stages(&backend).last(),
        Some(&DrawStage::Draw),
        "the macro draw follows the run"
    );
}
#[test]
fn a_disabled_instance_in_a_run_is_not_issued() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    engine.write(0x2044, 0x100, &mut backend).unwrap();
    instance_draw(&mut engine, &mut backend, false);
    instance_draw(&mut engine, &mut backend, true);
    backend.disabled = true;
    instance_draw(&mut engine, &mut backend, true);
    backend.disabled = false;
    instance_draw(&mut engine, &mut backend, true);
    engine.flush_deferred_draws(&mut backend).unwrap();
    assert_eq!(issued_instances(&backend), [(0, 2), (3, 1)]);
}
/// A report semaphore method or a syncpoint increment issues a deferred
/// instanced draw before the backend runs it: the value it writes follows
/// the draw, as on the GPU.
#[test]
fn semaphore_methods_issue_the_deferred_draw_first() {
    for method in [0x1b0c, 0x2c8] {
        let mut engine = ThreedEngine::new();
        let mut backend = Backend::default();
        for (offset, value) in [
            (0x124, 2),
            (0xd78, 3),
            (0x2044, 0x100),
            (0x1618, 4),
            (0x1614, 0),
        ] {
            engine.write(offset, value, &mut backend).unwrap();
        }
        assert_eq!(
            stages(&backend),
            [DrawStage::UpdateState],
            "the instanced draw is deferred"
        );
        engine.write(method, 0, &mut backend).unwrap();
        assert_eq!(
            stages(&backend),
            [DrawStage::UpdateState, DrawStage::DrawImpl],
            "method {method:#x} issues the deferred draw"
        );
        assert!(
            matches!(backend.operations.last(), Some(Recorded::Other)),
            "method {method:#x} runs after the draw"
        );
    }
}
/// The draw stages executed so far.
fn stages(backend: &Backend) -> Vec<DrawStage> {
    backend
        .operations
        .iter()
        .filter_map(|operation| match operation {
            Recorded::Draw { stage, .. } => Some(*stage),
            _ => None,
        })
        .collect()
}

#[test]
fn inline_draw_finishes_before_vertex_buffers_become_dirty() {
    let mut engine = ThreedEngine::new();
    let mut backend = Backend::default();
    let before = engine.snapshot().vertex_buffer_generation;
    engine
        .write(0x1214, 4 << 28 | 3 << 16, &mut backend)
        .unwrap();
    for operation in &backend.operations {
        if let Recorded::Draw { state, .. } = operation {
            assert_eq!(state.vertex_buffer_generation, before);
        }
    }
    assert_eq!(
        stages(&backend),
        [DrawStage::UpdateState, DrawStage::DrawImpl]
    );
    assert_eq!(engine.snapshot().vertex_buffer_generation, before + 1);
}
