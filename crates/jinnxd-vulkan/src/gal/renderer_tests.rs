use super::*;
use crate::{
    Instance,
    compute::{CompileLimits, ComputeCompiler},
    gal::{
        Binding, BufferAccess, BufferRange, DescriptorBinding, ImageCrop, Program, SyncSubmission,
        TextureIo,
    },
    graphics::{DescriptorDeclaration, ShaderLayout, ShaderProgram, StageSource},
};
use ash::vk;

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../../jinnxd-shader/tests/common/texture_capture.rs"]
mod texture_capture;

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../tests/common/maxwell_graphics.rs"]
mod maxwell_graphics;

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../tests/common/mesh_graphics.rs"]
mod mesh_graphics;

fn cached(source: crate::compute::ProgramSource) -> crate::compute::CachedProgram {
    crate::compute::CachedProgram {
        source,
        replaces: None,
    }
}
fn new_renderer(
    queue: crate::Queue,
    compiler: Arc<ComputeCompiler>,
) -> crate::Result<(crate::gal::GalProducer, RenderLoop)> {
    let settings = crate::graphics::AllocationSettings::default();
    let profile = crate::AllocationProfile::lazy(queue.device(), &settings);
    let images = Arc::new(crate::graphics::MemoryAllocationDomain::new_profiled(
        queue.device().clone(),
        crate::graphics::MemoryPoolClass::OptimalImage,
        settings.clone(),
        profile.clone(),
    ));
    let buffers = Arc::new(crate::graphics::MemoryAllocationDomain::new_profiled(
        queue.device().clone(),
        crate::graphics::MemoryPoolClass::Buffer,
        settings,
        profile,
    ));
    ThreadedRenderer::with_domains(queue, compiler, images, buffers)
}

/// Runs `gpu` on a bound GPU thread while this thread renders.
fn with_gpu_thread(gpu: impl FnOnce(&ThreadedRenderer) + Send + 'static) {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (gal, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let producer = (*gal).clone();
    let worker = std::thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            producer.bind_gpu_thread();
            gpu(&producer);
        }));
        producer.close();
        result.unwrap();
    });
    while consumer.poll(&mut NoWindow).unwrap() {
        std::thread::park();
    }
    worker.join().unwrap();
    drop((consumer, gal));
    compiler.shutdown_shared();
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

struct NoWindow;
impl WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut Queue) -> crate::Result<()> {
        Ok(())
    }
    fn present(
        &mut self,
        _: &mut Queue,
        _main: &mut impl crate::gal::PresentationCommands,
        _: Arc<graphics::ImageView>,
        _: ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> crate::Result<()> {
        unreachable!("binding dispatches do not present")
    }
}

/// Polls the render loop until `thread` finishes, so a thread waiting for
/// the render loop can complete.
fn finish<T>(consumer: &mut RenderLoop, thread: std::thread::JoinHandle<T>) -> T {
    while !thread.is_finished() {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    thread.join().unwrap()
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn command_unwind_destroys_executing_and_queued_payloads_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Payload(Arc<AtomicUsize>);
    impl Drop for Payload {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, consumer) = new_renderer(queue, compiler).unwrap();
    let destroyed = Arc::new(AtomicUsize::new(0));
    let executed = Arc::new(AtomicUsize::new(0));
    for _ in 0..2 {
        let payload = Payload(destroyed.clone());
        let executed = executed.clone();
        renderer
            .shared
            .send_cold(super::super::command::ColdCommand::TextureAction(Box::new(
                move |_| {
                    let _payload = payload;
                    executed.fetch_add(1, Ordering::Relaxed);
                    panic!("texture action interrupted");
                },
            )))
            .unwrap();
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut consumer = consumer;
        consumer.poll(&mut NoWindow).unwrap();
    }));
    assert!(result.is_err());
    assert_eq!(executed.load(Ordering::Relaxed), 1);
    assert_eq!(destroyed.load(Ordering::Relaxed), 2);
    assert!(renderer.pre_frame().is_err());
    drop(renderer);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

enum UploadSource {
    Complete { length: usize, value: u8 },
    Error(usize),
    Panic(usize),
}
// SAFETY: Complete initializes its exact reported extent before returning Ok.
// Error/Panic leave partial bytes unpublished and never report completion.
unsafe impl jinnxd_memory::copy::ByteSource for UploadSource {
    fn byte_len(&self) -> usize {
        match *self {
            Self::Complete { length, .. } | Self::Error(length) | Self::Panic(length) => length,
        }
    }
    fn initialize(
        self,
        output: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), jinnxd_memory::GuestMemoryError> {
        if output.len() != self.byte_len() {
            return Err(jinnxd_memory::GuestMemoryError::OutOfRange);
        }
        if let Self::Complete { value, .. } = self {
            for byte in output {
                byte.write(value);
            }
            return Ok(());
        }
        for byte in output.iter_mut().take(8) {
            byte.write(9);
        }
        match self {
            Self::Error(_) => Err(jinnxd_memory::GuestMemoryError::OutOfRange),
            Self::Panic(_) => panic!("upload source interrupted"),
            Self::Complete { .. } => unreachable!(),
        }
    }
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn pooled_uploads_survive_failed_builds_wrap_and_close() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (mut producer, mut consumer) = new_renderer(queue, compiler).unwrap();
    producer.bind_gpu_thread();
    let renderer = (*producer).clone();
    let length = super::super::span_pool::SPAN_POOL_BYTES * 3 / 8;
    let buffers: [_; 4] = std::array::from_fn(|_| {
        renderer
            .create_buffer(length as i32, BufferAccess::HOST_MEMORY)
            .unwrap()
    });
    producer
        .set_buffer_data_from::<Box<dyn std::error::Error>>(
            buffers[0],
            0,
            UploadSource::Complete { length, value: 1 },
        )
        .unwrap();
    for failed_length in [16, super::super::span_pool::SPAN_POOL_BYTES] {
        assert!(
            producer
                .set_buffer_data_from::<Box<dyn std::error::Error>>(
                    buffers[1],
                    0,
                    UploadSource::Error(failed_length)
                )
                .is_err()
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                producer.set_buffer_data_from::<Box<dyn std::error::Error>>(
                    buffers[1],
                    0,
                    UploadSource::Panic(failed_length),
                )
            }))
            .is_err()
        );
    }
    producer
        .set_buffer_data(buffers[1], 0, &vec![2; length])
        .unwrap();
    producer
        .set_buffer_data_from::<Box<dyn std::error::Error>>(
            buffers[2],
            0,
            UploadSource::Complete { length, value: 3 },
        )
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    producer
        .set_buffer_data_from::<Box<dyn std::error::Error>>(
            buffers[3],
            0,
            UploadSource::Complete { length, value: 4 },
        )
        .unwrap();
    renderer.close();
    assert!(producer.set_buffer_data(buffers[0], 0, &[5; 16]).is_err());
    drop(producer);
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let foreign = renderer.clone();
    std::thread::spawn(move || {
        for (index, buffer) in buffers.into_iter().enumerate() {
            let mut bytes = vec![0; length];
            foreign.get_buffer_data(&buffer, 0, &mut bytes).unwrap();
            assert!(bytes.iter().all(|value| usize::from(*value) == index + 1));
        }
    })
    .join()
    .unwrap();
    drop(renderer);
    drop(consumer);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_retired_producer_hands_the_renderer_to_its_successor() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (producer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let frontend = (*producer).clone();
    // Each guest writes from its own GPU thread, deletes one buffer and
    // leaves its first sync point behind; the second binds and numbers syncs
    // as on a new renderer.
    let guest = |producer: crate::gal::GalProducer, value: u8| {
        std::thread::spawn(move || {
            producer.bind_gpu_thread();
            let buffer = producer
                .create_buffer(64, BufferAccess::HOST_MEMORY)
                .unwrap();
            let deleted = producer
                .create_buffer(64, BufferAccess::HOST_MEMORY)
                .unwrap();
            producer.delete_buffer(deleted).unwrap();
            producer.set_buffer_data(buffer, 0, &[value; 64]).unwrap();
            producer.create_sync(1, SyncSubmission::Deferred).unwrap();
            producer.flush().unwrap();
            (deleted, buffer)
        })
    };
    let (stale, first) = finish(&mut consumer, guest(producer, 1));
    let successor = consumer.retire_producer(&mut NoWindow).unwrap();
    // A renderer never hands out a second live producer.
    assert!(consumer.retire_producer(&mut NoWindow).is_err());
    let (_, second) = finish(&mut consumer, guest(successor, 2));
    let foreign = frontend.clone();
    finish(
        &mut consumer,
        std::thread::spawn(move || {
            for (buffer, value) in [(first, 1), (second, 2)] {
                let mut bytes = [0; 64];
                foreign.get_buffer_data(&buffer, 0, &mut bytes).unwrap();
                assert!(bytes.iter().all(|byte| *byte == value));
            }
            // The successor's buffer reuses the first guest's deleted index;
            // the first guest's id does not resolve to it.
            assert_eq!(second.index(), stale.index());
            assert!(foreign.get_buffer_data(&stale, 0, &mut [0; 64]).is_err());
        }),
    );
    // A producer dropped while its GPU thread lives keeps the renderer bound.
    let successor = consumer.retire_producer(&mut NoWindow).unwrap();
    let (bound, release) = std::sync::mpsc::channel();
    let (resume, wait) = std::sync::mpsc::channel();
    let live = std::thread::spawn(move || {
        successor.bind_gpu_thread();
        drop(successor);
        bound.send(()).unwrap();
        wait.recv().unwrap();
    });
    release.recv().unwrap();
    assert!(consumer.retire_producer(&mut NoWindow).is_err());
    resume.send(()).unwrap();
    finish(&mut consumer, live);
    drop(consumer.retire_producer(&mut NoWindow).unwrap());
    consumer.close();
    while consumer.poll(&mut NoWindow).unwrap() {
        std::thread::park();
    }
    drop(frontend);
    drop(consumer);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The compute program of `buffer-order.comp`: it stores the sum of the four
/// words of the uniform buffer at binding 0 and of the storage buffer at
/// binding 1 in the storage buffer at binding 2. Every bound range must
/// hold those 16 bytes.
fn buffer_order_program(device: Arc<Device>) -> Arc<ShaderProgram> {
    buffer_order_layout_program(device, 3)
}

/// As `buffer_order_program`, with a layout of `bindings` bindings, of which
/// the shader uses the first three.
fn buffer_order_layout_program(device: Arc<Device>, bindings: u32) -> Arc<ShaderProgram> {
    let words = include_bytes!("../../tests/shaders/buffer-order.comp.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    // SAFETY: the maintained kernel matches this layout and accesses four words
    // at local size one; the callers bind at least those 16 bytes.
    let source = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words) }.unwrap();
    ShaderProgram::new(
        device,
        vec![source],
        ShaderLayout {
            descriptors: (0..bindings)
                .map(|binding| DescriptorDeclaration {
                    set: 0,
                    binding,
                    kind: if binding == 0 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    },
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 16,
                })
                .collect(),
            push_constants: vec![],
        },
    )
    .unwrap()
}

/// Runs a game of one dispatch of `program`, a buffer order program, on its own GPU thread and
/// deletes its buffers of `size` bytes at the end. Returns the first word of the output, the sum
/// of `value` from both inputs.
fn dispatching_game(
    producer: crate::gal::GalProducer,
    program: Arc<ShaderProgram>,
    size: i32,
    value: u32,
) -> std::thread::JoinHandle<u32> {
    std::thread::spawn(move || {
        producer.bind_gpu_thread();
        let (handle, creation) = Program::pending_creation(None);
        creation.complete(Ok(program));
        handle.bind_renderer(&producer.shared);
        let buffers = [value, value, 0].map(|word| {
            let buffer = producer
                .create_buffer(size, BufferAccess::HOST_MEMORY)
                .unwrap();
            producer
                .set_buffer_data(buffer, 0, &word.to_le_bytes().repeat(4))
                .unwrap();
            buffer
        });
        let pipeline = producer.pipeline();
        pipeline.set_program(&handle).unwrap();
        for (binding, buffer) in (0..).zip(buffers) {
            pipeline
                .update_binding(DescriptorBinding {
                    set: 0,
                    binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(buffer, 0, 16))],
                })
                .unwrap();
        }
        pipeline
            .set_vertex_buffers(&[crate::gal::VertexBuffer {
                binding: 0,
                range: BufferRange::new(buffers[0], 0, 16),
                stride: 4,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            }])
            .unwrap();
        pipeline.dispatch_compute([1; 3]).unwrap();
        producer.create_sync(1, SyncSubmission::Immediate).unwrap();
        producer.wait_sync(1).unwrap();
        let mut word = [0; 4];
        producer.get_buffer_data(&buffers[2], 0, &mut word).unwrap();
        for buffer in buffers {
            producer.delete_buffer(buffer).unwrap();
        }
        u32::from_le_bytes(word)
    })
}

/// The buffers a game binds last stay bound when it ends; the renderer
/// releases them and returns their memory to the device.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn an_ended_game_leaves_no_device_memory_behind() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (mut producer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let program = buffer_order_program(device.clone());
    // The first game also creates what the renderer keeps, such as its
    // descriptor defaults; the second needs more memory.
    let mut left = Vec::new();
    for size in [16, 48 << 20] {
        let game = dispatching_game(producer, program.clone(), size, 5);
        assert_eq!(finish(&mut consumer, game), 10);
        producer = consumer.retire_producer(&mut NoWindow).unwrap();
        left.push(device.memory_stats().physical_bytes);
    }
    assert_eq!(left[0], left[1]);
    drop((producer, consumer, program, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A layout that only an ended game used is destroyed, and the next game's
/// new layout, which takes its id, and a kept program both dispatch.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn an_ended_games_descriptor_layouts_are_freed() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (mut producer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let kept = buffer_order_program(device.clone());
    let mut ended = std::sync::Weak::new();
    for bindings in [4, 5, 4] {
        let program = buffer_order_layout_program(device.clone(), bindings);
        assert!(ended.upgrade().is_none());
        ended = Arc::downgrade(&program.descriptors);
        for (program, value) in [(program, 5), (kept.clone(), 7)] {
            let game = dispatching_game(producer, program, 16, value);
            assert_eq!(finish(&mut consumer, game), 2 * value);
            producer = consumer.retire_producer(&mut NoWindow).unwrap();
        }
    }
    assert!(ended.upgrade().is_none());
    drop((producer, consumer, kept, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn partial_assignments_preserve_other_renderer_bindings() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let program = buffer_order_program(device);
    let (handle, creation) = Program::pending_creation(None);
    creation.complete(Ok(program));
    let program = handle;
    program.bind_renderer(&renderer.shared);
    let buffers: Vec<_> = [3u32, 5, 7, 0, 0, 0]
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let buffer = renderer
                .create_buffer(
                    if index == 2 {
                        40 * 1024 * 1024 + 16
                    } else {
                        16
                    },
                    BufferAccess::HOST_MEMORY,
                )
                .unwrap();
            renderer
                .set_buffer_data(
                    buffer,
                    if index == 2 { 16 } else { 0 },
                    &value.to_le_bytes().repeat(4),
                )
                .unwrap();
            buffer
        })
        .collect();
    let binding = |binding, buffer: &BufferHandle| DescriptorBinding {
        set: 0,
        binding,
        elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
            *buffer,
            if binding == 1 { 16 } else { 0 },
            16
        ),)],
    };
    let pipeline = renderer.pipeline();
    pipeline.set_program(&program).unwrap();
    pipeline
        .update_bindings(&mut vec![
            binding(0, &buffers[0]),
            binding(1, &buffers[2]),
            binding(2, &buffers[3]),
            binding(9, &buffers[0]),
        ])
        .unwrap();
    // Retained publication ignores a retained slot unused by this program,
    // even when there are no changed assignments to carry the mode switch.
    pipeline.update_bindings(&mut Vec::new()).unwrap();
    for (index, buffer) in [(0, &buffers[0]), (1, &buffers[2]), (2, &buffers[3])] {
        pipeline.update_binding(binding(index, buffer)).unwrap();
    }
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline.compute_barrier().unwrap();
    pipeline.update_binding(binding(0, &buffers[1])).unwrap();
    pipeline.update_binding(binding(2, &buffers[4])).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer
        .set_buffer_data(buffers[1], 0, &9u32.to_le_bytes().repeat(4))
        .unwrap();
    renderer
        .set_buffer_data(
            buffers[2],
            16,
            &11u32.to_le_bytes().repeat(10 * 1024 * 1024),
        )
        .unwrap();
    pipeline.update_binding(binding(0, &buffers[1])).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline.compute_barrier().unwrap();
    pipeline
        .update_bindings(&mut vec![
            DescriptorBinding {
                set: 0,
                binding: 1,
                elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                    buffers[2],
                    40 * 1024 * 1024,
                    16
                ),)],
            },
            binding(2, &buffers[5]),
        ])
        .unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline
        .copy_buffer(
            BufferRange::new(buffers[1], 0, 16),
            BufferRange::new(buffers[0], 0, 16),
        )
        .unwrap();
    pipeline
        .clear_buffer(BufferRange::new(buffers[1], 0, 16), 13)
        .unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    for (output, expected) in [(0, 9u32), (3, 10), (4, 20), (5, 24)] {
        let mut bytes = [0; 16];
        renderer
            .get_buffer_data(&buffers[output], 0, &mut bytes)
            .unwrap();
        assert_eq!(bytes[..], expected.to_le_bytes().repeat(4));
    }
    drop((buffers, program, consumer, renderer, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan"]
fn released_array_frees_elements_on_finish_and_reuses_index() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, _queue) = crate::Device::headless(&instance).unwrap();
    let upload_domain = crate::graphics::MemoryAllocationDomain::new(
        device.clone(),
        crate::graphics::MemoryPoolClass::Buffer,
        Default::default(),
    );
    let buffers: Vec<_> = (0..2)
        .map(|_| upload_domain.upload(&[0; 16]).unwrap())
        .collect();
    let reference = |buffer: &Arc<graphics::NativeBuffer>| {
        graphics::descriptor::DescriptorRef::Element(graphics::DescriptorElement::Buffer(
            graphics::BufferRange::new(buffer.clone(), 0, 16).unwrap(),
        ))
    };
    let ids = crate::gal::ids::IdAllocator::<crate::gal::ids::kind::ResourceArray>::default();
    let mut arrays = ArrayTable::default();
    let mut descriptors = graphics::DescriptorState::default();
    let array = ids.allocate();
    let index = arrays.create(array);
    assert_eq!(arrays.index(array).unwrap(), index);
    descriptors.create_array(index, 2).unwrap();
    descriptors
        .set_array_elements(index, 0, buffers.iter().map(reference).map(Ok))
        .unwrap();
    descriptors.graphics().set_array(4, 0, index).unwrap();
    arrays.release(array).unwrap();
    ids.recycle(array);
    // The id is gone at once; the index and its elements, held by both
    // binding tables, wait for the finish.
    assert!(arrays.index(array).is_err());
    assert_eq!(Arc::strong_count(&buffers[1]), 3);
    let again = ids.allocate();
    assert_eq!(again.index(), array.index());
    assert!(arrays.index(again).is_err());
    arrays
        .finish_released(|released| {
            assert_eq!(released, index);
            descriptors.dispose_array(released)
        })
        .unwrap();
    assert_eq!(Arc::strong_count(&buffers[1]), 1);
    // The binding that held it is missing, not the next array's.
    assert!(descriptors.graphics().refs(4, 0).is_empty());
    assert_eq!(arrays.create(again), index);
    assert!(arrays.index(array).is_err());
}

/// A line-only depth bias leaves filled triangles unbiased; the fill
/// enable biases them.
#[test]
fn depth_bias_follows_the_rasterized_polygon_mode() {
    let mut state = PipelineState::default();
    let line = crate::gal::PolygonModeMask {
        line: true,
        ..Default::default()
    };
    state.depth_bias = (line, [2.0, 0.75, 4.0]);
    state.render.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    state
        .render
        .update_polygon_mode_and_depth_bias(state.polygon_modes, state.depth_bias, true);
    assert_eq!(state.render.depth_bias, None);
    state.polygon_modes = [vk::PolygonMode::LINE; 2];
    state
        .render
        .update_polygon_mode_and_depth_bias(state.polygon_modes, state.depth_bias, true);
    assert_eq!(state.render.depth_bias, Some([2.0, 0.75, 4.0]));
    // Without non-solid fill support, triangles fill.
    state
        .render
        .update_polygon_mode_and_depth_bias(state.polygon_modes, state.depth_bias, false);
    assert_eq!(state.render.polygon, vk::PolygonMode::FILL);
    assert_eq!(state.render.depth_bias, None);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn buffer_ids_follow_command_deletion_and_consumer_lifetime() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let first = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let removed = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(first, 0, &[7; 16]).unwrap();
    let logical = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let direct = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let logical_lifetime = Arc::downgrade(
        consumer
            .renderer
            .slabs
            .buffers
            .find(logical)
            .unwrap()
            .unwrap(),
    );
    let direct_lifetime = Arc::downgrade(
        consumer
            .renderer
            .slabs
            .buffers
            .find(direct)
            .unwrap()
            .unwrap(),
    );
    renderer
        .pipeline()
        .set_vertex_buffers(&[
            crate::gal::VertexBuffer {
                binding: 0,
                range: BufferRange::new(logical, 0, 16),
                stride: 3,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            },
            crate::gal::VertexBuffer {
                binding: 1,
                range: BufferRange::new(direct, 0, 16),
                stride: 4,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            },
        ])
        .unwrap();
    renderer.pipeline().set_vertex_buffers(&[]).unwrap();
    renderer.delete_buffer(logical).unwrap();
    renderer.delete_buffer(direct).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    // An omitted handle state owns no native allocation, even while an
    // unrelated native binding keeps this recording open.
    assert!(logical_lifetime.upgrade().is_none());
    consumer.renderer.flush().unwrap();
    while let Some(submission) = consumer.renderer.pending.pop_front() {
        submission.native.wait().unwrap();
    }
    // After command users retire, the direct binding retains its explicit
    // owner through omission and handle deletion.
    assert!(direct_lifetime.upgrade().is_some());

    renderer.delete_buffer(removed).unwrap();
    let next = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    assert!(first != next && removed != next);
    renderer.set_buffer_data(first, 0, &[9; 16]).unwrap();
    let owned = renderer
        .create_owned_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let dropped = *owned;
    renderer.set_buffer_data(*owned, 0, &[3; 16]).unwrap();
    drop(owned);
    renderer
        .create_owned_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap()
        .dispose()
        .unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let foreign = renderer.clone();
    let bytes = std::thread::spawn(move || {
        let mut bytes = [0; 16];
        foreign.get_buffer_data(&first, 0, &mut bytes).unwrap();
        assert!(foreign.get_buffer_data(&removed, 0, &mut bytes).is_err());
        assert!(foreign.get_buffer_data(&dropped, 0, &mut bytes).is_err());
        bytes
    })
    .join()
    .unwrap();
    assert_eq!(bytes, [9; 16]);
    drop(consumer);
    assert!(direct_lifetime.upgrade().is_none());
    assert!(renderer.get_buffer_data(&first, 0, &mut [0; 16]).is_err());
    drop(renderer);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A released view's id reads as absent once its deletion runs, and its
/// index then names the next view, while the targets that still hold the
/// released view keep it alive until they change and the recording that
/// used it completes.
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn released_target_view_lives_until_recorded_use_completes() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (producer, mut consumer) = new_renderer(queue, compiler).unwrap();
    producer.bind_gpu_thread();
    let pipeline = producer.pipeline();
    let view = || {
        let texture = producer
            .create_texture_with_view_formats(
                crate::gal::TextureInfo {
                    image: graphics::ImageInfo::color([3, 1]),
                    format: crate::Format::R8G8B8A8Unorm,
                    samples: 1,
                },
                &[],
                false,
            )
            .unwrap();
        producer
            .create_texture_view(
                texture,
                graphics::ViewInfo {
                    kind: vk::ImageViewType::TYPE_2D,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                    components: vk::ComponentMapping::default(),
                },
            )
            .unwrap()
    };
    let clear = |view: &crate::gal::TextureView| {
        pipeline
            .set_render_targets(
                &[crate::gal::ColorTarget {
                    slot: 0,
                    view: view.id(),
                }],
                None,
                [3, 1],
                1,
            )
            .unwrap();
        pipeline
            .clear_render_target_color(
                0,
                0,
                1,
                vk::ColorComponentFlags::RGBA,
                vk::ClearColorValue::default(),
            )
            .unwrap();
    };
    pipeline
        .set_scissors(&[vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 3,
                height: 1,
            },
        }])
        .unwrap();
    let first = view();
    clear(&first);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let old = first.id();
    let native = Arc::downgrade(consumer.renderer.slabs.views.find(old).unwrap().unwrap());
    drop(first);
    // The deletion runs before the index is issued again.
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert!(consumer.renderer.slabs.views.find(old).unwrap().is_none());
    let second = view();
    assert_eq!(second.id().index(), old.index());
    assert_ne!(second.id(), old);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let successor = consumer.renderer.slabs.views.get(second.id()).unwrap();
    assert!(!std::ptr::eq(Arc::as_ptr(successor), native.as_ptr()));
    assert!(native.upgrade().is_some());
    clear(&second);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    consumer.renderer.flush().unwrap();
    while let Some(submission) = consumer.renderer.pending.pop_front() {
        submission.native.wait().unwrap();
    }
    assert!(native.upgrade().is_none());
    drop(second);
    producer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((consumer, producer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

fn set_position_feedback_program(
    renderer: &crate::gal::GalProducer,
    compiler: &ComputeCompiler,
    device: &Device,
) {
    set_feedback_program(
        renderer,
        compiler,
        device,
        serde_json::json!([{ "locations": [28, 29, 30, 31], "stride": 16 }]),
    );
}

/// Binds the passthrough program with the transform feedback layout `buffers`
/// and sets point primitives with rasterization discarded.
fn set_feedback_program(
    renderer: &crate::gal::GalProducer,
    compiler: &ComputeCompiler,
    device: &Device,
    buffers: serde_json::Value,
) {
    use crate::compute::ProgramSelection;

    let mut input: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    input["input"]["topology"] = serde_json::json!(0);
    input["input"]["transform_feedback"] = buffers;
    let ticket = admit_demand(
        compiler,
        maxwell_graphics::recorded(&input["input"], device.capabilities().shader_host()),
    );
    let ProgramSelection::Linked(linked) = renderer.select_program(&ticket).unwrap() else {
        panic!("ready graphics metadata");
    };
    renderer.pipeline().set_program(linked.program()).unwrap();
    renderer.pipeline().set_rasterizer_discard(true).unwrap();
    renderer
        .pipeline()
        .set_primitive_topology(vk::PrimitiveTopology::POINT_LIST)
        .unwrap();
}

/// Admits `input` as demand work, as the GPU thread admits a program a draw
/// needs: its plan is published at once, and queued helper or speculative work
/// never refuses it.
fn admit_demand(
    compiler: &ComputeCompiler,
    input: jinnxd_shader::CompilationInput,
) -> crate::compute::ProgramCompileTicket {
    use crate::compute::{PreparedGeneration, ProgramSource};
    let generation =
        PreparedGeneration::Graphics(jinnxd_shader::spirv::prepare_graphics(&input).unwrap());
    let source = ProgramSource::guest(input.clone()).unwrap();
    let prepared = compiler
        .finish_preparation(source, input, generation)
        .unwrap();
    compiler.admit_prepared(prepared).unwrap().ticket
}

/// Reads each vertex position as four floats from `vertices`, `stride` bytes
/// apart.
fn set_position_vertices(renderer: &crate::gal::GalProducer, vertices: BufferRange, stride: u32) {
    renderer
        .pipeline()
        .set_vertex_buffers(&[crate::gal::VertexBuffer {
            binding: 0,
            range: vertices,
            stride,
            rate: vk::VertexInputRate::VERTEX,
            divisor: 1,
        }])
        .unwrap();
    renderer
        .pipeline()
        .set_vertex_attributes(&[crate::gal::VertexAttribute {
            location: 0,
            binding: 0,
            format: crate::Format::R32G32B32A32Float,
            offset: 0,
        }])
        .unwrap();
}

#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn a_feedback_binding_may_share_bytes_with_another() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    // Buffer 0 captures the position; buffer 1 is enabled with no outputs.
    set_feedback_program(
        &renderer,
        &compiler,
        &device,
        serde_json::json!([
            { "locations": [28, 29, 30, 31], "stride": 16 },
            { "locations": [], "stride": 16 },
        ]),
    );
    let position = [0.25f32, -0.5, 0.75, 1.0];
    let source = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let bytes: Vec<_> = position.into_iter().flat_map(f32::to_le_bytes).collect();
    renderer.set_buffer_data(source, 0, &bytes).unwrap();
    set_position_vertices(&renderer, BufferRange::new(source, 0, 16), 16);
    let feedback = renderer
        .create_buffer(24, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(feedback, 0, &[0; 24]).unwrap();
    // Bytes 8 to 16 lie in both bindings.
    renderer
        .pipeline()
        .set_transform_feedback_buffers([
            Some(BufferRange::new(feedback, 0, 16)),
            Some(BufferRange::new(feedback, 8, 16)),
            None,
            None,
        ])
        .unwrap();
    renderer
        .pipeline()
        .begin_transform_feedback(vk::PrimitiveTopology::POINT_LIST)
        .unwrap();
    draw_vertices(&renderer, 1);
    renderer.pipeline().end_transform_feedback().unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 16];
    renderer.get_buffer_data(&feedback, 0, &mut actual).unwrap();
    assert_eq!(actual.as_slice(), bytes);
    drop((consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Registers and submits a counter report of `kind`.
fn submit_counter_report(
    renderer: &crate::gal::GalProducer,
    kind: graphics::CounterKind,
) -> crate::gal::CounterConsumer<graphics::CounterRead> {
    let (event, consumer) = crate::gal::CounterEvent::new(graphics::CounterRead::default());
    renderer
        .register_counter_report(kind, || Ok::<_, crate::Error>(event))
        .unwrap()
        .submit()
        .unwrap();
    consumer
}

/// Draws `vertices` vertices of one instance.
fn draw_vertices(renderer: &crate::gal::GalProducer, vertices: u32) {
    renderer
        .pipeline()
        .draw(crate::gal::Draw::Direct {
            vertices,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        })
        .unwrap()
}

/// The values of counter reports whose submissions completed.
fn completed_values<const N: usize>(
    renderer: &crate::gal::GalProducer,
    reports: [&mut crate::gal::CounterConsumer<graphics::CounterRead>; N],
) -> [u64; N] {
    let context = renderer.counter_context();
    reports.map(|report| {
        let status = report
            .with_reader(&context, |mut reader| reader.poll().unwrap())
            .unwrap()
            .unwrap();
        let graphics::CounterStatus::Ready(result) = status else {
            panic!("completed counter report")
        };
        result.value
    })
}

#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn byte_count_reports_the_position_of_the_latest_capture() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    set_position_feedback_program(&renderer, &compiler, &device);
    let source = renderer
        .create_buffer(48, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(source, 0, &[0; 48]).unwrap();
    set_position_vertices(&renderer, BufferRange::new(source, 0, 48), 16);
    let feedback = renderer
        .create_buffer(96, BufferAccess::HOST_MEMORY)
        .unwrap();
    let report = |buffer| {
        submit_counter_report(
            &renderer,
            graphics::CounterKind::StreamingByteCount { buffer },
        )
    };
    renderer
        .pipeline()
        .set_transform_feedback_buffers([Some(BufferRange::new(feedback, 0, 96)), None, None, None])
        .unwrap();
    let mut bound = report(0);
    renderer
        .pipeline()
        .begin_transform_feedback(vk::PrimitiveTopology::POINT_LIST)
        .unwrap();
    draw_vertices(&renderer, 3);
    // Three 16-byte points; the second buffer is not bound.
    let mut captured = report(0);
    let mut unbound = report(1);
    // The report ended rendering; the capture resumes from the counters the
    // copy above read, and the next end overwrites them.
    draw_vertices(&renderer, 2);
    let mut continued = report(0);
    renderer.pipeline().end_transform_feedback().unwrap();
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.wait_sync(1).unwrap();
    let values = completed_values(
        &renderer,
        [&mut bound, &mut captured, &mut unbound, &mut continued],
    );
    assert_eq!(values, [0, 48, 0, 80]);
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((
        bound, captured, unbound, continued, consumer, renderer, compiler, device,
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The primitive counter counts the primitives of draws without a geometry
/// shader, as the guest counter does, and starts on its first use.
#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn primitive_counter_counts_draws_without_a_geometry_shader() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert!(device.capabilities().primitives_generated_queries);
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    set_position_feedback_program(&renderer, &compiler, &device);
    let source = renderer
        .create_buffer(48, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(source, 0, &[0; 48]).unwrap();
    set_position_vertices(&renderer, BufferRange::new(source, 0, 48), 16);
    let kind = graphics::CounterKind::PrimitivesGenerated;
    // Draws before first use do not contribute to the primitive counter.
    draw_vertices(&renderer, 3);
    let mut first = submit_counter_report(&renderer, kind);
    draw_vertices(&renderer, 3);
    let mut counted = submit_counter_report(&renderer, kind);
    draw_vertices(&renderer, 1);
    renderer.reset_counter(kind).unwrap();
    draw_vertices(&renderer, 2);
    let mut after_reset = submit_counter_report(&renderer, kind);
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.wait_sync(1).unwrap();
    let values = completed_values(&renderer, [&mut first, &mut counted, &mut after_reset]);
    // Each report reads its interval; the reset discards the point before it.
    assert_eq!(values, [0, 3, 2]);
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((
        first,
        counted,
        after_reset,
        consumer,
        renderer,
        compiler,
        device,
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The transform feedback counter counts the primitives captures write: none
/// of a draw outside a capture or past the end of a full buffer.
#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn transform_feedback_counter_counts_written_primitives() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert!(device.capabilities().transform_feedback_queries);
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    set_position_feedback_program(&renderer, &compiler, &device);
    let source = renderer
        .create_buffer(48, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(source, 0, &[0; 48]).unwrap();
    set_position_vertices(&renderer, BufferRange::new(source, 0, 48), 16);
    // Each buffer holds four 16-byte points.
    let feedback: [_; 2] = std::array::from_fn(|_| {
        renderer
            .create_buffer(64, BufferAccess::HOST_MEMORY)
            .unwrap()
    });
    let capture_into = |buffer| {
        renderer
            .pipeline()
            .set_transform_feedback_buffers([
                Some(BufferRange::new(buffer, 0, 64)),
                None,
                None,
                None,
            ])
            .unwrap();
        // Captures append across rebinds unless the position is loaded.
        renderer.pipeline().load_transform_feedback(0, 0).unwrap();
        renderer
            .pipeline()
            .begin_transform_feedback(vk::PrimitiveTopology::POINT_LIST)
            .unwrap();
    };
    let kind = graphics::CounterKind::TransformFeedbackPrimitivesWritten;
    renderer.reset_counter(kind).unwrap();
    draw_vertices(&renderer, 3);
    capture_into(feedback[0]);
    draw_vertices(&renderer, 3);
    let mut inside = submit_counter_report(&renderer, kind);
    // One of these points fits the buffer.
    draw_vertices(&renderer, 3);
    renderer.pipeline().end_transform_feedback().unwrap();
    draw_vertices(&renderer, 3);
    let mut full = submit_counter_report(&renderer, kind);
    capture_into(feedback[1]);
    draw_vertices(&renderer, 1);
    renderer.reset_counter(kind).unwrap();
    draw_vertices(&renderer, 2);
    // The interval continues in the next submission's command buffer.
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    draw_vertices(&renderer, 1);
    renderer.pipeline().end_transform_feedback().unwrap();
    let mut after_reset = submit_counter_report(&renderer, kind);
    renderer.create_sync(2, SyncSubmission::Immediate).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.wait_sync(2).unwrap();
    let values = completed_values(&renderer, [&mut inside, &mut full, &mut after_reset]);
    // Each report reads its interval; the reset discards the point before it.
    assert_eq!(values, [3, 1, 3]);
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((
        inside,
        full,
        after_reset,
        consumer,
        renderer,
        compiler,
        device,
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn pending_vertex_data_on_a_fresh_recording_tracks_later_writes() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    set_position_feedback_program(&renderer, &compiler, &device);
    let source = renderer
        .create_buffer(16 * 1024, BufferAccess::HOST_MEMORY)
        .unwrap();
    let scratch = renderer
        .create_buffer(18, BufferAccess::HOST_MEMORY)
        .unwrap();
    let feedback: [_; 2] = std::array::from_fn(|_| {
        renderer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap()
    });
    let element = |position: [f32; 4]| {
        let mut bytes: Vec<_> = position.into_iter().flat_map(f32::to_le_bytes).collect();
        bytes.resize(18, 0);
        bytes
    };
    renderer
        .set_buffer_data(source, 0, &element([0.0, 0.0, 0.0, 1.0]))
        .unwrap();
    renderer
        .pipeline()
        .copy_buffer(
            BufferRange::new(source, 0, 18),
            BufferRange::new(scratch, 0, 18),
        )
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let first = [0.25, -0.5, 0.75, 1.0];
    renderer
        .set_buffer_data(source, 0, &element(first))
        .unwrap();
    set_position_vertices(&renderer, BufferRange::new(source, 0, 18), 18);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    // Pending source bytes have no vertex mirror on the submitted recording.
    // The new helper's whole storage range is too large to mirror, so its
    // acquisition uploads the bytes after the conversion snapshot is captured.
    consumer.renderer.flush().unwrap();
    renderer
        .pipeline()
        .set_transform_feedback_buffers([
            Some(BufferRange::new(feedback[0], 0, 16)),
            None,
            None,
            None,
        ])
        .unwrap();
    renderer
        .pipeline()
        .begin_transform_feedback(vk::PrimitiveTopology::POINT_LIST)
        .unwrap();
    draw_vertices(&renderer, 1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let second = [-0.75, 0.5, 0.25, 1.0];
    renderer
        .set_buffer_data(source, 0, &element(second))
        .unwrap();
    renderer
        .pipeline()
        .set_transform_feedback_buffers([
            Some(BufferRange::new(feedback[1], 0, 16)),
            None,
            None,
            None,
        ])
        .unwrap();
    renderer.pipeline().load_transform_feedback(0, 0).unwrap();
    // No vertex/attribute setter or submission separates this write and draw.
    draw_vertices(&renderer, 1);
    renderer.pipeline().end_transform_feedback().unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 32];
    for (buffer, bytes) in feedback.iter().zip(actual.chunks_mut(16)) {
        renderer.get_buffer_data(buffer, 0, bytes).unwrap();
    }
    let expected: Vec<_> = first
        .into_iter()
        .chain(second)
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(actual.as_slice(), expected);
    drop((consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn mapped_device_memory_reads_back_cpu_and_gpu_writes() {
    // The GPU thread reads this buffer through a flush copy only where its
    // memory type, as on a discrete GPU behind the BAR, is not HOST_CACHED;
    // elsewhere, as on lavapipe, the read stays in place.
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (producer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let guest = std::thread::spawn(move || {
        producer.bind_gpu_thread();
        let buffer = producer
            .create_buffer(64, BufferAccess::DEVICE_MEMORY_MAPPED)
            .unwrap();
        let source = producer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap();
        producer.set_buffer_data(buffer, 0, &[1; 64]).unwrap();
        producer.set_buffer_data(source, 0, &[2; 16]).unwrap();
        producer
            .pipeline()
            .copy_buffer(
                BufferRange::new(source, 0, 16),
                BufferRange::new(buffer, 16, 16),
            )
            .unwrap();
        let mut bytes = [0; 64];
        producer.get_buffer_data(&buffer, 0, &mut bytes).unwrap();
        (producer, bytes)
    });
    let (producer, bytes) = finish(&mut consumer, guest);
    let mut expected = [1; 64];
    expected[16..32].fill(2);
    assert_eq!(bytes, expected);
    producer.close();
    while consumer.poll(&mut NoWindow).unwrap() {}
    drop((consumer, producer));
    compiler.shutdown_shared();
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn discarded_buffer_creation_wakes_a_foreign_readback() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, consumer) = new_renderer(queue, compiler).unwrap();
    let pending = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let readback =
        std::thread::spawn(move || renderer.get_buffer_data(&pending, 0, &mut [0; 16]).is_err());
    // Drop drains/discards a creation even when poll has never run.
    drop(consumer);
    assert!(readback.join().unwrap());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn strict_sync_publishes_before_future_command_rental() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let lease = crate::resources::Commands::new(&consumer.renderer.queue, 1).unwrap();
    // Startup owns one slot; hold every other slot so a future rental must
    // wait for the gated main submission rather than finding an idle slot.
    let remaining: Vec<_> = (2..lease.command_use().slot_uses().len())
        .map(|_| crate::resources::Commands::new(&consumer.renderer.queue, 1).unwrap())
        .collect();
    let gate =
        crate::fault::SubmissionGate::new(device, Arc::new(std::sync::atomic::AtomicUsize::new(0)))
            .unwrap();
    gate.arm();
    let (published, publication) = std::sync::mpsc::channel();
    let release = std::thread::spawn(move || {
        let published = publication
            .recv_timeout(std::time::Duration::from_secs(5))
            .is_ok();
        gate.release();
        published
    });
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert_eq!(renderer.get_current_sync().unwrap(), 0);
    published.send(()).unwrap();
    assert!(
        release.join().unwrap(),
        "sync publication waited for a future lease"
    );
    drop((remaining, lease));
    renderer.wait_sync(1).unwrap();
    drop((consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn nonstrict_sync_waits_only_for_recorded_native_commands() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let mut presenter = NoWindow;
    renderer.create_sync(1, SyncSubmission::Deferred).unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    assert_eq!(renderer.get_current_sync().unwrap(), 0);
    let waiter = renderer.clone();
    let waiter = std::thread::spawn(move || waiter.wait_sync(1));
    while !waiter.is_finished() {
        assert!(consumer.poll(&mut presenter).unwrap());
        std::thread::yield_now();
    }
    waiter.join().unwrap().unwrap();
    assert_eq!(renderer.get_current_sync().unwrap(), 1);

    presentation::present_without_draw(&renderer, &mut consumer);
    renderer.create_sync(2, SyncSubmission::Deferred).unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    assert_eq!(renderer.get_current_sync().unwrap(), 2);
    renderer.wait_sync(2).unwrap();
    renderer.create_sync(3, SyncSubmission::Immediate).unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    renderer.wait_sync(3).unwrap();
    assert_eq!(renderer.get_current_sync().unwrap(), 3);
    drop((consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Nothing waits for the sync and its queue has no unfinished submission:
/// the recording the sync would be pending on is submitted, at the sync or
/// before the render thread sleeps.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ordered_sync_is_submitted_with_an_idle_queue() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let mut presenter = NoWindow;
    renderer
        .create_sync(1, SyncSubmission::DeferredInOrder)
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while renderer.get_current_sync().unwrap() != 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the recording was not submitted"
        );
        assert!(consumer.poll(&mut presenter).unwrap());
        std::thread::yield_now();
    }
    drop((consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A guest compute launch binds its sets and pushes at the native compute
/// bind point, where the 3D table's vertex emulation dispatches also bind.
/// The same 3D dispatch after the launch, with nothing in its table changed,
/// must still read and write its own buffers. Each dispatch adds its
/// constant to an accumulator bound as both input and output.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_dispatch_after_a_guest_launch_keeps_its_own_bindings() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let mut presenter = NoWindow;
    let (program, creation) = Program::pending_creation(None);
    creation.complete(Ok(buffer_order_program(device)));
    program.bind_renderer(&renderer.shared);
    let words = |value: u32| {
        let buffer = renderer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap();
        renderer
            .set_buffer_data(buffer, 0, &value.to_le_bytes().repeat(4))
            .unwrap();
        buffer
    };
    let [
        emulation_constant,
        launch_constant,
        emulation_sum,
        launch_sum,
    ] = [3, 100, 0, 0].map(words);
    let bind = |constant: &BufferHandle, sum: &BufferHandle| {
        let pipeline = renderer.pipeline();
        pipeline.set_program(&program).unwrap();
        for (binding, buffer) in [(0, constant), (1, sum), (2, sum)] {
            pipeline
                .update_binding(DescriptorBinding {
                    set: 0,
                    binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                        *buffer, 0, 16
                    ))],
                })
                .unwrap();
        }
    };
    let pipeline = renderer.pipeline();
    bind(&emulation_constant, &emulation_sum);
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline
        .set_bind_point(crate::gal::BindPoint::Compute)
        .unwrap();
    bind(&launch_constant, &launch_sum);
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline
        .set_bind_point(crate::gal::BindPoint::Graphics)
        .unwrap();
    pipeline.set_program(&program).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while renderer.get_current_sync().unwrap() != 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the dispatches were not submitted"
        );
        assert!(consumer.poll(&mut presenter).unwrap());
        std::thread::yield_now();
    }
    renderer.close();
    assert!(!consumer.poll(&mut presenter).unwrap());
    let read = |buffer: &BufferHandle| {
        let mut bytes = [0; 16];
        renderer.get_buffer_data(buffer, 0, &mut bytes).unwrap();
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    };
    assert_eq!((read(&emulation_sum), read(&launch_sum)), (6, 100));
    drop((program, consumer, renderer, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Records two dispatches of a guest program around an ordered sync that
/// nothing waits for, the second reading what the first wrote, after a copy
/// of `BUSY_BYTES` meant to keep the queue busy meanwhile. This thread parks
/// between polls as a renderer's owner does, so a recording left open at the
/// sync is submitted only if the copy's completion wakes it. Returns the
/// dispatches and memory barriers the renderer recorded.
fn dispatches_around_an_ordered_sync() -> Vec<crate::command_trace::Event> {
    const BUSY_BYTES: i32 = 64 << 20;
    let mut instance = Instance::new(&[], true).unwrap();
    crate::command_trace::install(&mut instance, crate::command_trace::Calls::DispatchOrder);
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let mut presenter = NoWindow;
    let (program, creation) = Program::pending_creation(None);
    creation.complete(Ok(ShaderProgram::with_guest_barriers(
        buffer_order_program(device),
    )));
    program.bind_renderer(&renderer.shared);
    let words = |value: u32| {
        let buffer = renderer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap();
        renderer
            .set_buffer_data(buffer, 0, &value.to_le_bytes().repeat(4))
            .unwrap();
        buffer
    };
    let [constants, input] = [3, 5].map(words);
    // The dispatches write every byte of their outputs, which hold no CPU
    // data: no upload, with its own barriers, stands between the two.
    let [unused, first, second] = [(); 3].map(|()| {
        renderer
            .create_buffer(16, BufferAccess::DEVICE_MEMORY)
            .unwrap()
    });
    let busy = [(); 2].map(|()| {
        renderer
            .create_buffer(BUSY_BYTES, BufferAccess::DEVICE_MEMORY)
            .unwrap()
    });
    let binding = |binding, buffer: &BufferHandle| DescriptorBinding {
        set: 0,
        binding,
        elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(*buffer, 0, 16))],
    };
    let pipeline = renderer.pipeline();
    // The program's first dispatch is slow to record: it comes before the
    // copy, so that the next one is recorded while the copy runs.
    pipeline.set_program(&program).unwrap();
    for (index, buffer) in [(0, &constants), (1, &input), (2, &unused)] {
        pipeline.update_binding(binding(index, buffer)).unwrap();
    }
    pipeline.dispatch_compute([1; 3]).unwrap();
    pipeline
        .copy_buffer(
            BufferRange::new(busy[0], 0, BUSY_BYTES),
            BufferRange::new(busy[1], 0, BUSY_BYTES),
        )
        .unwrap();
    renderer.create_sync(1, SyncSubmission::Immediate).unwrap();
    pipeline.update_binding(binding(2, &first)).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer
        .create_sync(2, SyncSubmission::DeferredInOrder)
        .unwrap();
    pipeline.update_binding(binding(1, &first)).unwrap();
    pipeline.update_binding(binding(2, &second)).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        assert!(consumer.poll(&mut presenter).unwrap());
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(!left.is_zero(), "the recording was not submitted");
        if renderer.get_current_sync().unwrap() == 2 {
            break;
        }
        std::thread::park_timeout(left);
    }
    renderer.close();
    assert!(!consumer.poll(&mut presenter).unwrap());
    let mut bytes = [0; 16];
    renderer.get_buffer_data(&second, 0, &mut bytes).unwrap();
    assert_eq!(bytes[..], 11u32.to_le_bytes().repeat(4));
    drop((program, consumer, renderer, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
    crate::command_trace::take()
}

/// An ordered sync that finds its queue busy leaves the recording open, with
/// a barrier that orders the dispatch after it behind the one before, and
/// the recording is submitted when the queue drains although nothing waits.
///
/// The barrier is checked twice. Without it, on RADV (RX 6800M) the second
/// dispatch read the buffer before the first had written it in every run,
/// and stored a wrong result. Under lavapipe the result was right without
/// it in every run, and Khronos validation 1.4.363 reports no hazard
/// between these dispatches, so there only the calls the renderer makes
/// show the barrier: a memory barrier out of shader writes between the two
/// dispatches, in their command buffer.
///
/// Whether the queue is busy at the sync depends on the device: a copy that
/// ends before the sync is created has the sync submit at once, and the
/// second dispatch opens another command buffer. Such a run shows nothing
/// and is repeated; the test fails if no run finds the queue busy.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn ordered_sync_is_submitted_when_its_busy_queue_drains() {
    use crate::command_trace::Event;
    const ATTEMPTS: usize = 4;
    for _ in 0..ATTEMPTS {
        let events = dispatches_around_an_ordered_sync();
        let dispatches: Vec<_> = events
            .iter()
            .enumerate()
            .filter_map(|(index, event)| match event {
                Event::Dispatch(command) => Some((index, *command)),
                _ => None,
            })
            .collect();
        // Device creation can dispatch probes, such as the address segment
        // probe, before the renderer records; the test's are the last three.
        let [.., _, (first, command), (second, later)] = dispatches[..] else {
            panic!("{events:?}");
        };
        if command != later {
            continue;
        }
        let ordered = events[first..second].iter().any(|event| {
            matches!(event, Event::MemoryBarrier(barrier, source)
                if *barrier == command && source.contains(vk::AccessFlags::SHADER_WRITE))
        });
        assert!(ordered, "{events:?}");
        return;
    }
    panic!("no run found the queue busy at the ordered sync");
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unpublished_counter_detects_render_consumer_discard() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = crate::Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, consumer) = new_renderer(queue, compiler).unwrap();
    let counters = renderer.counter_context();
    let (event, mut discarded) = crate::gal::CounterEvent::new(graphics::CounterRead::default());
    let abandoned = renderer
        .register_counter_report(graphics::CounterKind::SamplesPassed, || {
            Ok::<_, crate::Error>(event)
        })
        .unwrap();
    drop(abandoned);
    assert!(discarded.with_reader(&counters, |_| ()).is_err());
    let (event, mut pending) = crate::gal::CounterEvent::new(graphics::CounterRead::default());
    let report = renderer
        .register_counter_report(graphics::CounterKind::SamplesPassed, || {
            Ok::<_, crate::Error>(event)
        })
        .unwrap();
    report.submit().unwrap();
    assert!(pending.with_reader(&counters, |_| ()).unwrap().is_none());
    drop(consumer);
    assert!(pending.with_reader(&counters, |_| ()).is_err());
    drop((pending, discarded, counters, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native Vulkan buffers and Khronos validation"]
fn repeated_buffer_assignments_validate_ranges_and_deletion() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    for (offset, size, delete) in [(0, 0, false), (-1, 4, false), (16, 4, false), (0, 16, true)] {
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
        let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
        let buffer = renderer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap();
        let bind = |offset, size| {
            renderer
                .pipeline()
                .update_binding(DescriptorBinding {
                    set: 1,
                    binding: 0,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                        buffer, offset, size
                    ))],
                })
                .unwrap()
        };
        for _ in 0..2 {
            bind(0, 16);
            assert!(consumer.poll(&mut NoWindow).unwrap());
        }
        let lifetime = Arc::downgrade(
            consumer
                .renderer
                .slabs
                .buffers
                .find(buffer)
                .unwrap()
                .unwrap(),
        );
        if delete {
            renderer.delete_buffer(buffer).unwrap();
        }
        bind(offset, size);
        renderer.close();
        let error = consumer.poll(&mut NoWindow).unwrap_err();
        if delete {
            // The released id reads as absent.
            assert!(matches!(error, crate::Error::Unsupported(_)));
        } else {
            assert!(matches!(error, crate::Error::Message(_)));
        }
        assert!(lifetime.upgrade().is_some());
        drop((consumer, renderer));
        assert!(lifetime.upgrade().is_none());
    }
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn signed_logical_ranges_wrap_before_native_bounds_validation() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    for (offset, size, valid) in [
        (0x1_0000_0004u64 as i32, 4, true),
        (-1, 4, false),
        (0, -1, false),
        (16, 4, false),
    ] {
        let (device, queue) = Device::headless(&instance).unwrap();
        let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
        let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
        let buffer = renderer
            .create_buffer(16, BufferAccess::HOST_MEMORY)
            .unwrap();
        renderer.set_buffer_data(buffer, 0, &[7; 16]).unwrap();
        let range = BufferRange::new(buffer, offset, size);
        renderer
            .pipeline()
            .clear_buffer(range, 0x1234_5678)
            .unwrap();
        renderer.close();
        let result = consumer.poll(&mut NoWindow);
        if valid {
            assert!(!result.unwrap());
            let mut bytes = [0; 16];
            renderer.get_buffer_data(&buffer, 0, &mut bytes).unwrap();
            assert_eq!(&bytes[..4], &[7; 4]);
            assert_eq!(&bytes[4..8], &0x1234_5678u32.to_le_bytes());
            assert_eq!(&bytes[8..], &[7; 8]);
        } else {
            assert!(matches!(result, Err(crate::Error::Message(_))));
        }
    }
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let invalid = renderer
        .create_buffer(-1, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let error = renderer.get_buffer_data(&invalid, 0, &mut [0; 1]);
    assert!(matches!(
        error.unwrap_err().as_ref(),
        crate::Error::Unsupported(_)
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn logical_buffer_textures_follow_retirement_and_stream_closure() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let create = || {
        let (device, queue) = Device::headless(&instance).unwrap();
        let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
        new_renderer(queue, compiler).unwrap()
    };
    let binding = jinnxd_shader::Binding { set: 2, binding: 2 };
    let (renderer, mut consumer) = create();
    let buffer = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let texture = renderer
        .create_buffer_texture(vk::Format::R32_UINT)
        .unwrap();
    texture
        .set_binding(binding, Some(BufferRange::new(buffer, 0, 16)))
        .unwrap();
    renderer.delete_buffer(buffer).unwrap();
    drop(texture);
    let retained = renderer
        .create_buffer_texture(vk::Format::R32_UINT)
        .unwrap();
    retained.set_binding(binding, None).unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    assert!(retained.set_binding(binding, None).is_err());
    assert!(
        renderer
            .create_buffer_texture(vk::Format::R32_UINT)
            .is_err()
    );
    drop(retained);
    drop(consumer);
    drop(renderer);

    let (renderer, consumer) = create();
    let texture = renderer
        .create_buffer_texture(vk::Format::R32_UINT)
        .unwrap();
    texture.set_binding(binding, None).unwrap();
    // Consumer teardown discards the creation and setter while the owner lives.
    drop(consumer);
    drop(renderer);
    assert!(texture.set_binding(binding, None).is_err());
    drop(texture);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn materialized_buffer_texture_retains_deleted_buffer_backing() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let fixture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-texel-buffer-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let input = texture_capture::recorded(&fixture["input"], device.capabilities().shader_host());
    let ticket = compiler
        .try_prepare_program(
            crate::compute::ProgramSource::guest(input).unwrap(),
            crate::compute::Priority::Demand,
        )
        .unwrap();
    assert!(matches!(
        ticket.wait_metadata(),
        crate::compute::ProgramStatus::Ready(_)
    ));
    let crate::compute::ProgramStatus::Ready(program) = ticket.poll() else {
        panic!("buffer-fetch program creation failed")
    };
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let (program_handle, creation) = Program::pending_creation(None);
    creation.complete(Ok(program));
    program_handle.bind_renderer(&renderer.shared);
    let buffer = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer
        .set_buffer_data(buffer, 0, &9f32.to_le_bytes().repeat(4))
        .unwrap();
    let output = renderer
        .create_buffer(4, BufferAccess::HOST_MEMORY)
        .unwrap();
    let cached = renderer
        .create_buffer_texture(vk::Format::R32_SFLOAT)
        .unwrap();
    let unseen = renderer
        .create_buffer_texture(vk::Format::R32_SFLOAT)
        .unwrap();
    let binding = jinnxd_shader::Binding {
        set: 2,
        binding: 32,
    };
    let range = Some(BufferRange::new(buffer, 0, 16));
    cached.set_binding(binding, range).unwrap();
    let pipeline = renderer.pipeline();
    pipeline.set_program(&program_handle).unwrap();
    pipeline
        .update_binding(DescriptorBinding {
            set: 1,
            binding: 0,
            elements: smallvec::smallvec![Binding::Buffer(BufferRange {
                write: true,
                ..BufferRange::new(output, 0, 4)
            })],
        })
        .unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());

    renderer.delete_buffer(buffer).unwrap();
    // Replacing the logical assignment forces descriptor materialization to
    // request the cached view again, after the buffer ID has been retired.
    unseen.set_binding(binding, range).unwrap();
    cached.set_binding(binding, range).unwrap();
    pipeline.compute_barrier().unwrap();
    pipeline
        .clear_buffer(BufferRange::new(output, 0, 4), 0)
        .unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    // A distinct logical texture has no cached view for the retired ID.
    // Zero invocations materialize its null descriptor without resource access.
    unseen.set_binding(binding, range).unwrap();
    pipeline.dispatch_compute([0, 1, 1]).unwrap();
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut bytes = [0; 4];
    renderer.get_buffer_data(&output, 0, &mut bytes).unwrap();
    assert_eq!(bytes, 9f32.to_le_bytes());
    drop((cached, unseen, consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn writable_assignments_invalidate_the_whole_buffer_conversion() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let mut helper = graphics::IndexConversionTicket::prepare(
        &compiler,
        consumer.renderer.allocations.buffers.clone(),
    )
    .unwrap_or_else(|_| panic!("index helper admission"))
    .wait()
    .unwrap();
    let buffer = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(buffer, 0, &[0; 16]).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let source = graphics::BufferRange::new(
        consumer.renderer.slabs.buffers.get(buffer).unwrap().clone(),
        8,
        8,
    )
    .unwrap();
    let mut convert = |consumer: &mut RenderLoop| {
        helper
            .convert(
                &mut consumer.renderer,
                &source,
                graphics::IndexPattern::Quads,
                2,
                false,
            )
            .unwrap()
            .range
            .unwrap()
            .buffer
    };
    let first = convert(&mut consumer);
    assert!(Arc::ptr_eq(&first, &convert(&mut consumer)));
    for write in [false, true] {
        renderer
            .pipeline()
            .update_binding(DescriptorBinding {
                set: 1,
                binding: 0,
                elements: smallvec::smallvec![Binding::EmptyBuffer { buffer, write }],
            })
            .unwrap();
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert_eq!(Arc::ptr_eq(&first, &convert(&mut consumer)), !write);
    }
    let mut converted = convert(&mut consumer);
    for write in [false, true, true] {
        renderer
            .pipeline()
            .update_binding(DescriptorBinding {
                set: 1,
                binding: 0,
                elements: smallvec::smallvec![Binding::Buffer(BufferRange {
                    buffer,
                    offset: 0,
                    size: 8,
                    write,
                })],
            })
            .unwrap();
        assert!(consumer.poll(&mut NoWindow).unwrap());
        let next = convert(&mut consumer);
        assert_eq!(Arc::ptr_eq(&converted, &next), !write);
        converted = next;
    }
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((source, first, converted, consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn prepared_wait_drives_admission_and_close_releases_sources() {
    use crate::compute::{
        CompileRejectReason, InlineProgram, PreparedGeneration, ProgramSelection, ProgramSource,
        ProgramStatus, TranslatedProgram,
    };
    use jinnxd_shader::spirv::prepare_compute;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let prepare = |shared| {
        let input = texture_capture::captured(
            device.capabilities().shader_host(),
            &[0, 0xe300_0000_0007_000f],
            &[],
            shared,
        );
        compiler
            .finish_preparation(
                ProgramSource::guest(input.clone()).unwrap(),
                input.clone(),
                PreparedGeneration::Compute(prepare_compute(&input).unwrap()),
            )
            .unwrap()
    };
    let first = compiler.admit_prepared(prepare(0)).unwrap().ticket;
    let ProgramSelection::Linked(linked) = renderer.select_program(&first).unwrap() else {
        panic!("prepared metadata must be published at admission")
    };
    assert!(!linked.program().is_created());
    renderer.pipeline().set_program(linked.program()).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert!(matches!(first.poll(), ProgramStatus::Ready(_)));

    let stored_input = maxwell_graphics::minimal(device.capabilities().shader_host());
    let translated = Arc::new(TranslatedProgram::Graphics(Arc::new(
        jinnxd_shader::spirv::compile_graphics(&stored_input).unwrap(),
    )));
    let stored = InlineProgram {
        source: ProgramSource::guest(stored_input)
            .unwrap()
            .canonical_translation(translated.as_ref()),
        translated,
    };
    let prewarm = compiler.admit_prewarm_translated(&stored).unwrap();
    assert!(compiler.cancel_speculative_program(&prewarm));
    assert!(matches!(prewarm.poll(), ProgramStatus::Pending));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while matches!(prewarm.poll(), ProgramStatus::Pending) {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    let ProgramStatus::Ready(native) = prewarm.poll() else {
        panic!("prewarm native creation")
    };
    let released = Arc::downgrade(&native);
    drop((native, prewarm));
    // Compile tracking may still own its CPU task, but it does not retain the
    // native result: the queued program release frees it.
    while released.upgrade().is_some() {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    let startup = compiler
        .admit_sources(
            compiler
                .prepare_cached(cached(prepare(12).source().clone()))
                .unwrap(),
        )
        .unwrap_or_else(|rejected| panic!("startup admission: {:?}", rejected.reason));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while matches!(startup.poll(), ProgramStatus::Pending) {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(matches!(startup.poll(), ProgramStatus::Ready(_)));
    let ready = compiler.admit_translated(&stored).unwrap().ticket;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while matches!(ready.poll(), ProgramStatus::Pending) {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(matches!(ready.poll(), ProgramStatus::Ready(_)));

    let pending = compiler.admit_prepared(prepare(4)).unwrap().ticket;
    let linked_pending = pending.planned_program().unwrap();
    assert!(!linked_pending.program().is_created());
    renderer.close();
    let rejected = compiler
        .admit_prepared(prepare(8))
        .err()
        .expect("closed creation stream");
    assert_eq!(rejected.reason, CompileRejectReason::Closed);
    compiler.close();
    assert!(
        linked_pending.program().is_created(),
        "close retires unadmitted creation without waiting for source work"
    );
    assert!(!linked_pending.program().native_admitted());
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop(consumer);
    compiler.shutdown_shared();
    assert!(matches!(pending.poll(), ProgramStatus::Cancelled));
    assert!(linked_pending.program().is_created());
    drop((
        renderer,
        linked,
        linked_pending,
        first,
        pending,
        ready,
        startup,
        stored,
        compiler,
        device,
        instance,
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn converted_selection_finishes_without_sibling_native_compile() {
    use crate::compute::{CompileRejectReason, ProgramSource};
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) =
        crate::fault::device_for_graphics_transforms(&instance, false, false, true).unwrap();
    let compiler = Arc::new(
        ComputeCompiler::new(
            device.clone(),
            CompileLimits {
                workers: 2,
                max_queued: 1,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    // The renderer admits its helper programs at construction, the ASTC
    // conversion programs last. Workers take Demand work in admission order,
    // so once those are ready no helper is queued, and the build gate below
    // catches this program's two parts.
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !renderer.astc_conversion_ready() {
        assert!(
            std::time::Instant::now() < end,
            "the renderer's ASTC conversion programs did not become ready"
        );
        std::thread::yield_now();
    }
    let fixture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let input = maxwell_graphics::recorded(&fixture["input"], device.capabilities().shader_host());
    // Preparation runs on this thread and builds nothing, so arming the gate
    // before it still catches only this program's two parts.
    let gate = crate::fault::ComputeBuildGate::arm();
    let ticket = admit_demand(&compiler, input);
    let linked = ticket.planned_program().unwrap();
    let child = linked.vertex_as_compute().expect("vertex store conversion");
    assert!(linked.geometry_as_compute().is_none());
    renderer.select_program(&ticket).unwrap();
    while !linked.program().native_admitted() || !child.program().native_admitted() {
        assert!(consumer.poll(&mut NoWindow).unwrap());
        assert!(std::time::Instant::now() < end);
        std::thread::yield_now();
    }
    gate.wait_entered(2);
    // Program parts record no layout at the gate. The helpers admitted just
    // before the ASTC programs, index and stride conversion, are compute
    // programs and would record theirs.
    assert!(
        gate.layouts().is_empty(),
        "a renderer helper reached the build gate"
    );
    let snapshot = |value| {
        let input = texture_capture::captured(
            device.capabilities().shader_host(),
            &[0, maxwell_graphics::mov(0, value), maxwell_graphics::EXIT],
            &[],
            0,
        );
        compiler
            .prepare_cached(cached(ProgramSource::guest(input).unwrap()))
            .unwrap()
    };
    // Running driver tasks do not consume the speculative queue bound. Once
    // the new ready program is actually queued behind them, that bound does.
    let queued = compiler
        .admit_sources(snapshot(4))
        .unwrap_or_else(|rejected| panic!("running work counted as queued: {:?}", rejected.reason));
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let rejected = compiler
        .admit_sources(snapshot(8))
        .expect_err("queued native capacity");
    assert_eq!(rejected.reason, CompileRejectReason::QueueFull);
    assert!(
        rejected.prepared.is_some(),
        "capacity rejection retains its unique source plan"
    );
    drop(rejected);
    gate.release(0);
    gate.wait_finished(0);
    while !linked.program().is_created() && !child.program().is_created() {
        assert!(std::time::Instant::now() < end);
        std::thread::yield_now();
    }
    let (created, unfinished) = if linked.program().is_created() {
        (linked.program(), child.program())
    } else {
        (child.program(), linked.program())
    };
    assert!(!unfinished.is_created());
    renderer.pipeline().set_program(created).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert!(
        !unfinished.is_created(),
        "selection must not await the sibling's native compilation"
    );
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop(consumer);
    // Teardown retains the other driver's owner until it returns; the
    // controller disarms before releasing that final arrival.
    drop(gate);
    compiler.shutdown_shared();
    assert!(unfinished.is_created());
    drop((linked, ticket, queued, renderer, compiler, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn demanded_source_failure_propagates_through_the_render_loop() {
    use crate::compute::{PreparedGeneration, ProgramSelection, ProgramSource, ProgramStatus};
    use jinnxd_shader::spirv::prepare_compute;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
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
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let buffer = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer
        .pipeline()
        .clear_buffer(BufferRange::new(buffer, 0, 16), 0)
        .unwrap();
    let input = texture_capture::captured(
        device.capabilities().shader_host(),
        &[0, 0xe300_0000_0007_000f],
        &[],
        0,
    );
    let prepared = compiler
        .finish_preparation(
            ProgramSource::guest(input.clone()).unwrap(),
            input.clone(),
            PreparedGeneration::Compute(prepare_compute(&input).unwrap()),
        )
        .unwrap();
    let ticket = compiler.admit_prepared(prepared).unwrap().ticket;
    let ProgramSelection::Linked(linked) = renderer.select_program(&ticket).unwrap() else {
        panic!("prepared program metadata")
    };
    renderer.pipeline().set_program(linked.program()).unwrap();
    let error = consumer.poll(&mut NoWindow).unwrap_err();
    let crate::Error::Shared(error) = error else {
        panic!("render loop must retain the typed source error")
    };
    assert!(matches!(
        &*error,
        crate::Error::InvalidComputeInput("emitted SPIR-V exceeds limit")
    ));
    let ProgramStatus::Failed(recorded) = ticket.poll() else {
        panic!("source failure ticket")
    };
    assert!(Arc::ptr_eq(&error, &recorded));
    drop(consumer);
    compiler.shutdown_shared();
    drop((renderer, linked, ticket, compiler, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn off_gpu_aliased_scaled_copy_executes_on_the_render_owner() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (gal, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let renderer = (*gal).clone();
    let producer = renderer.clone();
    let worker = std::thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            producer.bind_gpu_thread();
            let view = |extent| {
                let texture = producer
                    .create_texture_with_view_formats(
                        crate::gal::TextureInfo {
                            image: graphics::ImageInfo::color(extent),
                            format: crate::Format::R8G8B8A8Unorm,
                            samples: 1,
                        },
                        &[vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB],
                        false,
                    )
                    .unwrap();
                producer
                    .create_texture_view_with_format(
                        texture,
                        graphics::ViewInfo {
                            kind: vk::ImageViewType::TYPE_2D,
                            aspect: vk::ImageAspectFlags::COLOR,
                            mips: 0..1,
                            layers: 0..1,
                            components: vk::ComponentMapping::default(),
                        },
                        crate::Format::R8G8B8A8Srgb,
                    )
                    .unwrap()
            };
            let source = view([2, 1]);
            let destination = view([4, 2]);
            producer
                .set_texture_data(source.id(), [255, 0, 0, 255].repeat(2).into())
                .unwrap();
            producer.create_sync(1, SyncSubmission::Immediate).unwrap();
            producer.wait_sync(1).unwrap();
            let foreign = producer.clone();
            std::thread::spawn(move || {
                assert!(!foreign.is_gpu_thread());
                // Repeated copies exercise the warm cache or reusable shader
                // request, and readback observes the final submitted contents.
                for _ in 0..3 {
                    foreign
                        .copy_background_flush_texture(
                            &source,
                            &destination,
                            [[0, 0], [2, 1]],
                            [[0, 0], [4, 2]],
                            false,
                        )
                        .unwrap();
                }
                drop(source);
                // The assertion observes completed pixels, not a promise that
                // the synchronous CPU reply waits for GPU execution.
                foreign.create_sync(2, SyncSubmission::Immediate).unwrap();
                foreign.wait_sync(2).unwrap();
                foreign
                    .with_texture_data(&destination, None, |bytes| {
                        assert_eq!(bytes, [255, 0, 0, 255].repeat(8));
                    })
                    .unwrap();
            })
            .join()
            .unwrap();
        }));
        producer.close();
        result.unwrap();
    });
    while consumer.poll(&mut NoWindow).unwrap() {
        std::thread::park();
    }
    worker.join().unwrap();
    drop((consumer, renderer, gal));
    compiler.shutdown_shared();
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn native_blits_keep_regions_depth_slice_and_filter() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let view = |image: graphics::ImageInfo, format: crate::Format| {
        let kind = if image.kind == vk::ImageType::TYPE_3D {
            vk::ImageViewType::TYPE_3D
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let texture = renderer
            .create_texture_with_view_formats(
                crate::gal::TextureInfo {
                    image,
                    format,
                    samples: 1,
                },
                &[],
                false,
            )
            .unwrap();
        renderer
            .create_texture_view_with_format(
                texture,
                graphics::ViewInfo {
                    kind,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                    components: vk::ComponentMapping::default(),
                },
                format,
            )
            .unwrap()
    };
    let mut info = graphics::ImageInfo::color([2, 1]);
    info.kind = vk::ImageType::TYPE_3D;
    info.extent[2] = 2;
    let source = view(info, crate::Format::R8G8B8A8Unorm);
    let destination = view(
        graphics::ImageInfo::color([4, 1]),
        crate::Format::R8G8B8A8Unorm,
    );
    let pixels = [[255, 0, 0, 255].repeat(2), [0, 255, 0, 255].repeat(2)].concat();
    renderer
        .set_texture_data(source.id(), pixels.into())
        .unwrap();
    renderer
        .copy_texture_scaled(
            &source,
            &destination,
            [[0, 0], [2, 1]],
            [[0, 0], [4, 1]],
            false,
        )
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    NativeTextureIo(&mut consumer.renderer)
        .with_texture_data(&destination, None, |bytes| {
            assert_eq!(bytes, [255, 0, 0, 255].repeat(4))
        })
        .unwrap();

    let in_place = view(
        graphics::ImageInfo::color([8, 2]),
        crate::Format::R8G8B8A8Unorm,
    );
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let mut pixels = vec![0; 64];
    pixels[..12].copy_from_slice(&[red, green, [0, 0, 255, 255]].concat());
    let mut expected = pixels.clone();
    expected[48..56].copy_from_slice(&[red, green].concat());
    expected[56..64].copy_from_slice(&[green, red].concat());
    renderer
        .set_texture_data(in_place.id(), pixels.into())
        .unwrap();
    for (source_region, destination_region, linear) in [
        ([[2, 1], [0, 0]], [[6, 1], [8, 2]], false),
        ([[0, 0], [2, 1]], [[4, 1], [6, 2]], true),
    ] {
        renderer
            .copy_texture_scaled(
                &in_place,
                &in_place,
                source_region,
                destination_region,
                linear,
            )
            .unwrap();
    }
    assert!(consumer.poll(&mut NoWindow).unwrap());
    NativeTextureIo(&mut consumer.renderer)
        .with_texture_data(&in_place, None, |bytes| assert_eq!(bytes, expected))
        .unwrap();

    let mut integer = graphics::ImageInfo::color([2, 1]);
    integer.format = vk::Format::R8_UINT;
    let source = view(integer, crate::Format::R8Uint);
    integer.extent[0] = 4;
    let destination = view(integer, crate::Format::R8Uint);
    renderer
        .copy_texture_scaled(
            &source,
            &destination,
            [[0, 0], [2, 1]],
            [[0, 0], [4, 1]],
            true,
        )
        .unwrap();
    assert!(matches!(
        consumer.poll(&mut NoWindow),
        Err(crate::Error::Unsupported(_))
    ));
    renderer.close();
    drop((consumer, renderer));
    compiler.shutdown_shared();
    drop((compiler, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

fn uniform_sum_program(device: Arc<Device>) -> Arc<ShaderProgram> {
    let source = |stage, bytes: &[u8]| {
        // SAFETY: Maintained shaders read the two uniform vec4 bindings below.
        unsafe {
            StageSource::new(
                stage,
                bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            )
        }
        .unwrap()
    };
    ShaderProgram::with_guest_barriers(
        ShaderProgram::new(
            device,
            vec![
                source(
                    vk::ShaderStageFlags::VERTEX,
                    include_bytes!("../../shaders/fullscreen.vert.spv"),
                ),
                source(
                    vk::ShaderStageFlags::FRAGMENT,
                    include_bytes!("../../tests/shaders/uniform-sum.frag.spv"),
                ),
            ],
            ShaderLayout {
                descriptors: [
                    (0, 0, vk::DescriptorType::UNIFORM_BUFFER),
                    (0, 1, vk::DescriptorType::UNIFORM_BUFFER),
                    (1, 0, vk::DescriptorType::STORAGE_BUFFER),
                ]
                .into_iter()
                .map(|(set, binding, kind)| DescriptorDeclaration {
                    set,
                    binding,
                    kind,
                    count: 1,
                    stages: vk::ShaderStageFlags::FRAGMENT,
                    min_size: 16,
                })
                .collect(),
                push_constants: vec![],
            },
        )
        .unwrap(),
    )
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn guest_draws_survive_uploads_target_changes_and_clears() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let program = uniform_sum_program(device.clone());
    let (handle, creation) = Program::pending_creation(None);
    creation.complete(Ok(program));
    handle.bind_renderer(&renderer.shared);
    let pipeline = renderer.pipeline();
    pipeline.set_program(&handle).unwrap();
    pipeline
        .set_color_masks([vk::ColorComponentFlags::RGBA; 8])
        .unwrap();
    let views: [_; 2] = std::array::from_fn(|_| {
        let texture = renderer
            .create_texture_with_view_formats(
                crate::gal::TextureInfo {
                    image: graphics::ImageInfo::color([3, 1]),
                    format: crate::Format::R8G8B8A8Unorm,
                    samples: 1,
                },
                &[],
                false,
            )
            .unwrap();
        renderer
            .create_texture_view(
                texture,
                graphics::ViewInfo {
                    kind: vk::ImageViewType::TYPE_2D,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                    components: vk::ComponentMapping::default(),
                },
            )
            .unwrap()
    });
    let color = renderer
        .create_buffer(16 * 1024, BufferAccess::HOST_MEMORY)
        .unwrap();
    let zero = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(zero, 0, &[0; 16]).unwrap();
    let set_color = |rgba: [f32; 4]| {
        let bytes: Vec<_> = rgba.into_iter().flat_map(f32::to_le_bytes).collect();
        renderer.set_buffer_data(color, 0, &bytes).unwrap();
    };
    set_color([1., 0., 0., 1.]);
    let binding = |set, binding, buffer, size| DescriptorBinding {
        set,
        binding,
        elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(buffer, 0, size))],
    };
    pipeline
        .update_bindings(&mut vec![
            binding(0, 0, color, 16),
            binding(0, 1, zero, 16),
            binding(1, 0, color, 16 * 1024),
        ])
        .unwrap();
    pipeline
        .set_viewports(&[vk::Viewport {
            width: 3.,
            height: 1.,
            max_depth: 1.,
            ..Default::default()
        }])
        .unwrap();
    let scissor = |x, width| {
        pipeline
            .set_scissors(&[vk::Rect2D {
                offset: vk::Offset2D { x, y: 0 },
                extent: vk::Extent2D { width, height: 1 },
            }])
            .unwrap();
    };
    let target = |index: usize| {
        pipeline
            .set_render_targets(
                &[crate::gal::ColorTarget {
                    slot: 0,
                    view: views[index].id(),
                }],
                None,
                [3, 1],
                1,
            )
            .unwrap();
    };
    let draw = |x| {
        pipeline
            .update_bindings(&mut vec![
                binding(0, 0, color, 16),
                binding(0, 1, zero, 16),
                binding(1, 0, color, 16 * 1024),
            ])
            .unwrap();
        scissor(x, 1);
        pipeline
            .draw(crate::gal::Draw::Direct {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            })
            .unwrap();
    };
    target(0);
    draw(0);
    target(0);
    draw(0);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let helper_output = renderer.buffer_domain().upload(&[0; 16]).unwrap();
    let words = include_bytes!("../../shaders/compute-add.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    // SAFETY: The maintained compute shader adds eleven within this storage range.
    let source = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words) }.unwrap();
    let compute = ShaderProgram::new(
        device,
        vec![source],
        ShaderLayout {
            descriptors: vec![DescriptorDeclaration {
                set: 0,
                binding: 0,
                kind: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 16,
            }],
            push_constants: vec![],
        },
    )
    .unwrap();
    let destination = consumer
        .renderer
        .slabs
        .views
        .get(views[1].id())
        .unwrap()
        .clone();
    {
        use graphics::HelperCommands;
        let (mut commands, helpers) = RenderCommands::borrow(&mut consumer.renderer);
        helpers
            .native(graphics::ImageHelperKind::color_clear(&destination))
            .unwrap()
            .clear_color(
                &mut commands,
                destination,
                vk::ClearColorValue { float32: [1.; 4] },
                vk::ColorComponentFlags::RGBA,
                vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: 3,
                        height: 1,
                    },
                },
            )
            .unwrap();
        commands
            .record(RenderCommand::Dispatch(graphics::Dispatch {
                program: compute,
                descriptors: vec![graphics::DescriptorBinding {
                    set: 0,
                    binding: 0,
                    elements: vec![graphics::DescriptorElement::Buffer(
                        graphics::BufferRange::new(helper_output.clone(), 0, 16).unwrap(),
                    )],
                }]
                .into(),
                push_constants: vec![],
                command: graphics::DispatchCommand::Direct { groups: [1, 1, 1] },
            }))
            .unwrap();
        commands.finish_helper();
    }
    let helper_pixels = renderer
        .create_buffer(12, BufferAccess::HOST_MEMORY)
        .unwrap();
    pipeline
        .copy_texture_to_buffer(
            views[1].id(),
            BufferRange::new(helper_pixels, 0, 12),
            [0; 3],
            [3, 1, 1],
            0,
            0,
        )
        .unwrap();
    draw(0);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    // The large ordinary storage range flushes pending uniform bytes during
    // descriptor preparation, after the early attachment-retention check.
    set_color([0., 1., 0., 1.]);
    pipeline
        .update_binding(binding(1, 0, color, 16 * 1024))
        .unwrap();
    draw(1);
    draw(1);
    target(1);
    scissor(0, 3);
    pipeline
        .clear_render_target_color(
            0,
            0,
            1,
            vk::ColorComponentFlags::RGBA,
            vk::ClearColorValue {
                float32: [1., 1., 0., 1.],
            },
        )
        .unwrap();
    draw(1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    consumer.renderer.flush().unwrap();
    set_color([0., 0., 1., 1.]);
    target(0);
    draw(2);
    target(1);
    draw(2);
    let output = renderer
        .create_buffer(24, BufferAccess::HOST_MEMORY)
        .unwrap();
    for (index, view) in views.iter().enumerate() {
        pipeline
            .copy_texture_to_buffer(
                view.id(),
                BufferRange::new(output, index as i32 * 12, 12),
                [0; 3],
                [3, 1, 1],
                0,
                0,
            )
            .unwrap();
    }
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 24];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(
        actual,
        [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255, 0, 255, 0, 255, 0, 0,
            255, 255
        ]
    );
    let mut cleared = [0; 12];
    renderer
        .get_buffer_data(&helper_pixels, 0, &mut cleared)
        .unwrap();
    assert_eq!(cleared, [255; 12]);
    assert_eq!(
        helper_output.staging_buffer().read().unwrap(),
        [11u32.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat()
    );
    drop((views, helper_output, consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects, transform feedback and Khronos validation"]
fn vertex_layout_tracks_attributes_strides_and_divisors() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert!(device.capabilities().vertex_attribute_divisor);
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    set_position_feedback_program(&renderer, &compiler, &device);
    let positions = [
        [0.0f32, 0.0, 0.0, 1.0],
        [0.25, -0.5, 0.75, 1.0],
        [-0.75, 0.5, 0.25, 1.0],
        [0.5, 0.25, -0.75, 1.0],
        [-0.25, -0.75, 0.5, 1.0],
    ];
    let source = renderer
        .create_buffer(80, BufferAccess::HOST_MEMORY)
        .unwrap();
    let bytes: Vec<_> = positions
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    renderer.set_buffer_data(source, 0, &bytes).unwrap();
    let other_source = renderer
        .create_buffer(80, BufferAccess::HOST_MEMORY)
        .unwrap();
    let other_bytes: Vec<_> = positions
        .iter()
        .rev()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    renderer
        .set_buffer_data(other_source, 0, &other_bytes)
        .unwrap();
    let feedback: [_; 10] = std::array::from_fn(|_| {
        renderer
            .create_buffer(32, BufferAccess::HOST_MEMORY)
            .unwrap()
    });
    for (case, buffer) in feedback.iter().copied().enumerate() {
        if case == 6 {
            consumer.renderer.flush().unwrap();
        }
        if matches!(case, 0 | 3 | 4 | 5 | 7 | 8 | 9) {
            renderer
                .pipeline()
                .set_vertex_buffers(&[
                    crate::gal::VertexBuffer {
                        binding: if case == 9 { 16 } else { 0 },
                        range: BufferRange::new(
                            if case == 8 { other_source } else { source },
                            if case == 7 { 16 } else { 0 },
                            if case == 7 { 64 } else { 80 },
                        ),
                        stride: match case {
                            3 => 48,
                            9 => 0,
                            _ => 32,
                        },
                        rate: if (4..9).contains(&case) {
                            vk::VertexInputRate::INSTANCE
                        } else {
                            vk::VertexInputRate::VERTEX
                        },
                        divisor: if (5..9).contains(&case) { 2 } else { 1 },
                    },
                    // Preparing this buffer remains required even though the
                    // native layout has no attribute that reads its binding.
                    crate::gal::VertexBuffer {
                        binding: 1,
                        range: BufferRange::new(source, 0, 80),
                        stride: 16,
                        rate: vk::VertexInputRate::VERTEX,
                        divisor: 1,
                    },
                ])
                .unwrap();
        }
        if case < 2 || case == 9 {
            // Offset changes preserve scalar alignment and need no native rebind.
            renderer
                .pipeline()
                .set_vertex_attributes(&[crate::gal::VertexAttribute {
                    location: 0,
                    binding: if case == 9 { 16 } else { 0 },
                    format: crate::Format::R32G32B32A32Float,
                    offset: if matches!(case, 0 | 9) { 0 } else { 16 },
                }])
                .unwrap();
        }
        renderer
            .pipeline()
            .set_transform_feedback_buffers([
                Some(BufferRange::new(buffer, 0, 32)),
                None,
                None,
                None,
            ])
            .unwrap();
        // Each case captures into its own buffer from the start.
        renderer.pipeline().load_transform_feedback(0, 0).unwrap();
        renderer
            .pipeline()
            .begin_transform_feedback(vk::PrimitiveTopology::POINT_LIST)
            .unwrap();
        renderer
            .pipeline()
            .draw(crate::gal::Draw::Direct {
                vertices: 1,
                instances: if case < 4 { 1 } else { 2 },
                first_vertex: if case < 4 { 1 } else { 0 },
                first_instance: 0,
            })
            .unwrap();
        renderer.pipeline().end_transform_feedback().unwrap();
        assert!(consumer.poll(&mut NoWindow).unwrap());
    }
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let selections: [&[usize]; 10] = [
        &[2],
        &[3],
        &[3],
        &[4],
        &[1, 3],
        &[1, 1],
        &[1, 1],
        &[2, 2],
        &[3, 3],
        &[0, 0],
    ];
    for (buffer, selected) in feedback.iter().zip(selections) {
        let mut actual = vec![0; selected.len() * 16];
        renderer.get_buffer_data(buffer, 0, &mut actual).unwrap();
        let expected: Vec<_> = selected
            .iter()
            .flat_map(|&index| positions[index])
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(actual, expected);
    }
    drop((consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[path = "renderer_present_tests.rs"]
mod presentation;
#[path = "renderer_residency_tests.rs"]
mod residency;
#[path = "renderer_target_tests.rs"]
mod targets;
#[path = "renderer_texture_io_tests.rs"]
mod texture_io;

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn attachment_clears_preserve_layers_scissors_masks_and_aspects() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let pipeline = renderer.pipeline();
    let texture = |format: crate::Format| {
        let depth = format == crate::Format::D32FloatS8Uint;
        renderer
            .create_texture_with_view_formats(
                crate::gal::TextureInfo {
                    image: graphics::ImageInfo {
                        format: format.vulkan(),
                        layers: 2,
                        usage: vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | if depth {
                                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            } else {
                                vk::ImageUsageFlags::COLOR_ATTACHMENT
                            },
                        ..graphics::ImageInfo::color([2, 1])
                    },
                    format,
                    samples: 1,
                },
                &[],
                false,
            )
            .unwrap()
    };
    let view = |texture: crate::gal::Texture, aspect| {
        renderer
            .create_texture_view(
                texture,
                graphics::ViewInfo {
                    kind: vk::ImageViewType::TYPE_2D_ARRAY,
                    aspect,
                    mips: 0..1,
                    layers: 0..2,
                    components: vk::ComponentMapping::default(),
                },
            )
            .unwrap()
    };
    let color = view(
        texture(crate::Format::R8G8B8A8Unorm),
        vk::ImageAspectFlags::COLOR,
    );
    let depth_texture = texture(crate::Format::D32FloatS8Uint);
    let depth_stencil = view(
        depth_texture.clone(),
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let depth = view(depth_texture.clone(), vk::ImageAspectFlags::DEPTH);
    let stencil = view(depth_texture, vk::ImageAspectFlags::STENCIL);
    let output = renderer
        .create_buffer(112, BufferAccess::HOST_MEMORY)
        .unwrap();
    let copy = |view: &crate::gal::TextureView, offset, size| {
        pipeline
            .copy_texture_to_buffer(
                view.id(),
                BufferRange::new(output, offset, size),
                [0; 3],
                [2, 1, 1],
                0,
                0,
            )
            .unwrap();
    };
    let scissor = |x, width| {
        pipeline
            .set_scissors(&[vk::Rect2D {
                offset: vk::Offset2D { x, y: 0 },
                extent: vk::Extent2D { width, height: 1 },
            }])
            .unwrap();
    };
    let clear_color = |layer, count, mask, rgba| {
        pipeline
            .clear_render_target_color(2, layer, count, mask, vk::ClearColorValue { float32: rgba })
            .unwrap();
    };
    pipeline
        .set_render_targets(
            &[crate::gal::ColorTarget {
                slot: 2,
                view: color.id(),
            }],
            None,
            [2, 1],
            2,
        )
        .unwrap();
    clear_color(0, 2, vk::ColorComponentFlags::RGBA, [1., 0., 0., 1.]);
    copy(&color, 0, 16);
    clear_color(0, 2, vk::ColorComponentFlags::RGBA, [1.; 4]);
    scissor(1, 1);
    clear_color(1, 1, vk::ColorComponentFlags::RGBA, [0., 0., 1., 1.]);
    scissor(0, 1);
    clear_color(0, 2, vk::ColorComponentFlags::R, [0.; 4]);
    copy(&color, 16, 16);
    scissor(0, 2);
    clear_color(0, 1, vk::ColorComponentFlags::RGBA, [0., 1., 0., 1.]);
    copy(&color, 32, 16);
    pipeline
        .set_render_targets(&[], Some(depth_stencil.id()), [2, 1], 2)
        .unwrap();
    let clear_depth = |depth, depth_mask, stencil, stencil_mask| {
        pipeline
            .clear_render_target_depth_stencil(crate::gal::DepthStencilClear {
                layer: 0,
                layer_count: 2,
                values: crate::gal::DepthStencilValues {
                    depth,
                    depth_mask,
                    stencil,
                    stencil_mask,
                },
            })
            .unwrap();
    };
    clear_depth(0.25, true, 0x55, 0xff);
    copy(&depth, 48, 16);
    copy(&stencil, 64, 4);
    clear_depth(0.75, true, 0, 0);
    copy(&depth, 68, 16);
    copy(&stencil, 84, 4);
    clear_depth(0., false, 0xaa, 0xff);
    copy(&depth, 88, 16);
    copy(&stencil, 104, 4);
    clear_depth(0., false, 0, 0x0f);
    copy(&stencil, 108, 4);
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 112];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(&actual[..16], &[255, 0, 0, 255].repeat(4));
    assert_eq!(
        &actual[16..32],
        &[
            0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 255, 255
        ]
    );
    assert_eq!(
        &actual[32..48],
        &[
            0, 255, 0, 255, 0, 255, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255
        ]
    );
    assert_eq!(&actual[48..64], &0.25f32.to_le_bytes().repeat(4));
    assert_eq!(&actual[64..68], &[0x55; 4]);
    assert_eq!(&actual[68..84], &0.75f32.to_le_bytes().repeat(4));
    assert_eq!(&actual[84..88], &[0x55; 4]);
    assert_eq!(&actual[88..104], &0.75f32.to_le_bytes().repeat(4));
    assert_eq!(&actual[104..108], &[0xaa; 4]);
    assert_eq!(&actual[108..112], &[0xa0, 0xa0, 0xaa, 0xaa]);
    drop((depth_stencil, depth, stencil, color, consumer, renderer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn polling_yields_with_commands_pending_and_retirement_drains() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const COMMANDS: usize = 1024;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let executed = Arc::new(AtomicUsize::new(0));
    for _ in 0..COMMANDS {
        let executed = executed.clone();
        renderer
            .shared
            .send_cold(ColdCommand::TextureAction(Box::new(move |_| {
                executed.fetch_add(1, Ordering::Relaxed);
            })))
            .unwrap();
    }
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let first_poll_commands = executed.load(Ordering::Relaxed);
    drop(renderer);
    let successor = consumer.retire_producer(&mut NoWindow).unwrap();
    assert_eq!(
        executed.load(Ordering::Relaxed),
        COMMANDS,
        "retirement must execute every predecessor command"
    );
    assert!(
        (1..COMMANDS).contains(&first_poll_commands),
        "poll must leave work for the next owner iteration"
    );
    successor.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((successor, consumer));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Write pointer loads with no other command between them record together:
/// one set of counter words, the last load of a buffer replacing its
/// earlier one. Nothing is left to record after that.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn consecutive_loads_record_together_and_the_last_wins() {
    let instance = Instance::new(&[], false).unwrap();
    let (device, _queue) = Device::headless(&instance).unwrap();
    let allocations = crate::graphics::MemoryAllocationDomain::new_profiled(
        device.clone(),
        crate::graphics::MemoryPoolClass::Buffer,
        crate::graphics::AllocationSettings::default(),
        crate::AllocationProfile::lazy(&device, &crate::graphics::AllocationSettings::default()),
    );
    let mut feedback = super::super::feedback::FeedbackState::default();
    assert!(feedback.take_loads().is_none());
    for (buffer, position) in [(0, 64), (2, 8), (0, 16)] {
        feedback.load(&allocations, buffer, position).unwrap();
    }
    let (counters, positions) = feedback.take_loads().unwrap();
    assert_eq!(counters.size, 16);
    assert_eq!(positions, [Some(16), None, Some(8), None]);
    assert!(feedback.take_loads().is_none());
}

/// Buffer copies with no other command between them record together, and
/// those that need no order among themselves share one pair of barriers.
/// Every buffer ends with the bytes the commands give when each runs after
/// the one before it: where a copy reads or overwrites what an earlier copy
/// wrote or read, where another command stands between two copies, and in a
/// run of more copies than one pair of barriers takes. Synchronization
/// validation reports any access recorded without its dependency.
#[test]
#[ignore = "requires native Vulkan buffers and Khronos validation"]
fn consecutive_buffer_copies_keep_their_order() {
    const SIZE: usize = 256;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let buffers: [_; 4] = std::array::from_fn(|_| {
        renderer
            .create_buffer(SIZE as i32, BufferAccess::DEVICE_MEMORY)
            .unwrap()
    });
    // What the buffers hold after the commands so far, each run in turn.
    let mut expected: [[u8; SIZE]; 4] = std::array::from_fn(|buffer| {
        std::array::from_fn(|byte| (17 * buffer + 3 * byte + 1) as u8)
    });
    for (buffer, bytes) in buffers.iter().zip(&expected) {
        renderer.set_buffer_data(*buffer, 0, bytes).unwrap();
    }
    let range = |(buffer, offset): (usize, usize), size: usize| {
        BufferRange::new(buffers[buffer], offset as i32, size as i32)
    };
    let copy = |expected: &mut [[u8; SIZE]; 4], from: (usize, usize), to: (usize, usize), size| {
        renderer
            .pipeline()
            .copy_buffer(range(from, size), range(to, size))
            .unwrap();
        let bytes = expected[from.0][from.1..from.1 + size].to_vec();
        expected[to.0][to.1..to.1 + size].copy_from_slice(&bytes);
    };
    // More copies that need no order than one pair of barriers takes.
    for word in 0..crate::graphics::MAX_SHARED_COPIES + 4 {
        copy(&mut expected, (0, 4 * word), (1, 4 * word), 4);
    }
    // Each copy reads what the copy before it wrote.
    copy(&mut expected, (0, 100), (2, 0), 4);
    copy(&mut expected, (2, 0), (3, 0), 4);
    copy(&mut expected, (3, 0), (2, 8), 4);
    // A destination written twice, then part of it a third time.
    copy(&mut expected, (0, 104), (3, 16), 8);
    copy(&mut expected, (0, 112), (3, 16), 8);
    copy(&mut expected, (0, 120), (3, 20), 4);
    // A copy that overwrites the source of the copy before it.
    copy(&mut expected, (0, 128), (2, 32), 4);
    copy(&mut expected, (1, 0), (0, 128), 4);
    // A clear and an upload between copies of the bytes they write.
    copy(&mut expected, (0, 140), (3, 64), 8);
    renderer
        .pipeline()
        .clear_buffer(range((3, 64), 4), 0)
        .unwrap();
    expected[3][64..68].fill(0);
    copy(&mut expected, (0, 148), (3, 68), 4);
    renderer
        .set_buffer_data(buffers[3], 72, &[0xa5; 4])
        .unwrap();
    expected[3][72..76].fill(0xa5);
    copy(&mut expected, (3, 72), (2, 48), 4);
    copy(&mut expected, (0, 152), (3, 72), 4);
    // Every command is queued: the render thread takes the copies of each
    // run one after another.
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    for (index, (buffer, expected)) in buffers.iter().zip(&expected).enumerate() {
        let mut bytes = [0; SIZE];
        renderer.get_buffer_data(buffer, 0, &mut bytes).unwrap();
        assert_eq!(bytes, *expected, "buffer {index}");
    }
    drop((consumer, renderer));
    compiler.shutdown_shared();
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A sparse buffer and the buffer whose memory it aliases name the same
/// bytes: a copy through one that reads or writes what a copy through the
/// other wrote does not share its barriers. The copies record on a compute
/// channel's queue where the device has one.
#[test]
#[ignore = "requires sparse Vulkan buffers and Khronos validation"]
fn copies_through_a_sparse_alias_keep_their_order() {
    const BLOCK: i32 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) =
        crate::test_devices::headless_with(&instance, |capabilities| capabilities.sparse_buffer);
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let device_buffer = |size| {
        renderer
            .create_buffer(size, BufferAccess::DEVICE_MEMORY)
            .unwrap()
    };
    let (source, output) = (device_buffer(16), device_buffer(8));
    // Two buffers, each with a sparse buffer over its second block.
    let [(first, first_alias), (second, second_alias)] = [(); 2].map(|()| {
        let backing = renderer
            .create_buffer(
                2 * BLOCK,
                BufferAccess::DEVICE_MEMORY | BufferAccess::SPARSE_COMPATIBLE,
            )
            .unwrap();
        let alias = renderer
            .create_sparse_buffer(vec![crate::gal::SparseBinding {
                buffer: backing,
                offset: BLOCK as u64,
                size: BLOCK as u64,
            }])
            .unwrap();
        renderer
            .set_buffer_data(backing, BLOCK as u64, &[0; 64])
            .unwrap();
        (backing, alias)
    });
    let words: [u8; 16] = std::array::from_fn(|byte| byte as u8 + 1);
    renderer.set_buffer_data(source, 0, &words).unwrap();
    renderer.set_buffer_data(output, 0, &[0; 8]).unwrap();
    renderer
        .set_channel_queue(crate::GpuQueue::Compute)
        .unwrap();
    let copy = |from: (crate::gal::BufferHandle, i32), to: (crate::gal::BufferHandle, i32)| {
        renderer
            .pipeline()
            .copy_buffer(
                BufferRange::new(from.0, from.1, 4),
                BufferRange::new(to.0, to.1, 4),
            )
            .unwrap();
    };
    // Each copy reads through one buffer what the copy before it wrote
    // through the other buffer over the same memory.
    copy((source, 0), (first, BLOCK));
    for step in (0..48).step_by(16) {
        copy((first_alias, step), (second, BLOCK + step));
        copy((second_alias, step), (first, BLOCK + step + 16));
    }
    copy((first_alias, 48), (output, 0));
    // The same bytes written through the sparse buffer, then through the
    // buffer under it, and read.
    copy((source, 4), (first_alias, 8));
    copy((source, 8), (first, BLOCK + 8));
    copy((first, BLOCK + 8), (output, 4));
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut bytes = [0; 8];
    renderer.get_buffer_data(&output, 0, &mut bytes).unwrap();
    assert_eq!(bytes, [1, 2, 3, 4, 9, 10, 11, 12]);
    let mut bytes = [0; 12];
    renderer
        .get_buffer_data(&first_alias, 0, &mut bytes)
        .unwrap();
    assert_eq!(bytes, [1, 2, 3, 4, 0, 0, 0, 0, 9, 10, 11, 12]);
    drop((consumer, renderer));
    compiler.shutdown_shared();
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires a native Vulkan device and Khronos validation"]
fn fsr3_refuses_a_layered_output_without_recording() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, _consumer) = new_renderer(queue, compiler).unwrap();
    let mut recorder =
        crate::driver::DriverRecorder::new(&renderer, Box::new(|| {}), Arc::default()).unwrap();
    let mut view = |layers: u32| {
        let info = graphics::ImageInfo {
            layers,
            ..graphics::ImageInfo::color([8, 8])
        };
        let image = recorder
            .create_image(info, &[info.format], graphics::ViewFormats::Listed)
            .unwrap();
        image
            .view(graphics::ViewInfo {
                kind: if layers > 1 {
                    vk::ImageViewType::TYPE_2D_ARRAY
                } else {
                    vk::ImageViewType::TYPE_2D
                },
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..layers,
                components: vk::ComponentMapping::default(),
            })
            .unwrap()
    };
    let images = graphics::Fsr3Images {
        color: view(1),
        depth: view(1),
        motion_vectors: view(1),
        output: view(2),
        exposure: None,
        reactive: None,
    };
    let parameters = graphics::Fsr3Parameters {
        network_instance: 1,
        evaluation_index: 0,
        config: graphics::Fsr3Config {
            hdr: false,
            depth_inverted: false,
            low_res_motion_vectors: true,
            jittered_motion_vectors: false,
            auto_exposure: false,
            enable_sharpening: false,
        },
        render_rect: [0, 0, 4, 4],
        depth_base: [0, 0],
        motion_vector_base: [0, 0],
        reactive_base: [0, 0],
        output_rect: [0, 0, 8, 8],
        jitter_offset: [0.0, 0.0],
        motion_vector_scale: [1.0, 1.0],
        pre_exposure: 1.0,
        reset: true,
    };
    assert!(!recorder.evaluate_fsr3(images, parameters));
    recorder.hand_over().unwrap();
    drop(recorder);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
