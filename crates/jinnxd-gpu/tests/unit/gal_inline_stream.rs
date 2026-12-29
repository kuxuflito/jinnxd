#[path = "../common/mod.rs"]
mod common;
use crate::router;
#[path = "../common/counter.rs"]
mod counter;
use crate::test_support;

use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{
    Device, Instance,
    compute::ComputeCompiler,
    gal::{GalProducer, ImageCrop, ThreadedRenderer, WindowPresenter},
    graphics::{CounterKind, ImageView},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn new_renderer(
    queue: jinnxd_vulkan::Queue,
    compiler: Arc<ComputeCompiler>,
) -> jinnxd_vulkan::Result<(GalProducer, jinnxd_vulkan::gal::RenderLoop)> {
    let settings = jinnxd_vulkan::graphics::AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(queue.device(), &settings);
    let images = Arc::new(
        jinnxd_vulkan::graphics::MemoryAllocationDomain::new_profiled(
            queue.device().clone(),
            jinnxd_vulkan::graphics::MemoryPoolClass::OptimalImage,
            settings.clone(),
            profile.clone(),
        ),
    );
    let buffers = Arc::new(
        jinnxd_vulkan::graphics::MemoryAllocationDomain::new_profiled(
            queue.device().clone(),
            jinnxd_vulkan::graphics::MemoryPoolClass::Buffer,
            settings,
            profile,
        ),
    );
    ThreadedRenderer::with_domains(queue, compiler, images, buffers)
}

struct NoWindow;
impl WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }

    fn present(
        &mut self,
        _: &mut jinnxd_vulkan::Queue,
        _main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        _: Arc<ImageView>,
        _: ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        Err(jinnxd_vulkan::Error::Unsupported(
            "headless draw has no window",
        ))
    }
}

struct Effects;
impl ThreedEffects for Effects {
    type CounterView = counter::View;
    fn method(
        &mut self,
        _: u32,
        _: u32,
        _: &RegisterState,
        _: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        Ok(())
    }
    fn conditional(
        &mut self,
        _: u64,
        condition: u32,
        _: &mut GuestResources,
    ) -> Result<bool, ThreedError> {
        Ok(condition != 0)
    }
    fn counter_report(
        &mut self,
        _: CounterKind,
        _: u64,
        _: crate::report_semaphore::Structure,
        _: u64,
        _: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<counter::View>, ThreedError> {
        Err(ThreedError::Invalid(
            "draw does not request a counter report",
        ))
    }
    fn timestamp(&self) -> u64 {
        0
    }
    fn architecture(&self) -> crate::GpuArchitecture {
        crate::GpuArchitecture::Maxwell
    }
}

fn write(
    engine: &mut ThreedEngine,
    executor: &mut ThreedExecutor,
    resources: &mut GuestResources,
    compiler: &ComputeCompiler,
    effects: &mut Effects,
    method: (u32, u32),
) {
    let mut backend = executor.backend(resources.reborrow(), compiler, effects);
    engine.write(method.0, method.1, &mut backend).unwrap();
}

#[test]
#[ignore = "requires native Vulkan shaders and Khronos validation"]
fn inline_chunks_survive_deferred_ends_growth_and_reuse() {
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, Default::default()).unwrap());
    let (producer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let worker_compiler = compiler.clone();
    let worker = std::thread::spawn(move || {
        struct Close(ThreadedRenderer);
        impl Drop for Close {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        let _close = Close(producer.clone());
        producer.bind_gpu_thread();
        let (memory, cpu) = common::process(6 * ALIGN / PAGE_SIZE);
        let owner = memory.retained_owner();
        let fixture: serde_json::Value = serde_json::from_str(
            include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
            let bytes: Vec<_> = fixture["input"][key]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|word| {
                    u64::from_str_radix(word.as_str().unwrap(), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            owner.cpu_view().write(cpu + offset, &bytes).unwrap();
        }
        // The prefix draws the left half; the tail draws the right half.
        let vertices: Vec<_> = [
            [-1f32, -1.],
            [0., -1.],
            [-1., 1.],
            [-1., 1.],
            [0., -1.],
            [0., 1.],
            [0., -1.],
            [1., -1.],
            [0., 1.],
            [0., 1.],
            [1., -1.],
            [1., 1.],
        ]
        .into_iter()
        .flat_map(|[x, y]| [x, y, 0., 1.])
        .flat_map(f32::to_le_bytes)
        .collect();
        owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
        let mut resources = test_support::Resources::new(producer, owner.clone()).unwrap();
        for slot in 1..=4 {
            resources
                .address_space()
                .lock()
                .unwrap()
                .map(
                    slot * ALIGN,
                    cpu + (slot - 1) * ALIGN,
                    ALIGN,
                    MappingKind::PITCH,
                )
                .unwrap();
        }
        let mut executor = ThreedExecutor::default();
        let mut engine = ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
        let mut effects = Effects;
        for method in crate::test_support::target_clips(4, 2).into_iter().chain([
            (0x124, 2),
            (0x800, 0),
            (0x804, (3 * ALIGN) as u32),
            (0x808, 16),
            (0x80c, 2),
            (0x810, 0xd5),
            (0x814, 0x1000),
            (0x818, 1),
            (0x121c, 1),
            (0x1538, 0),
            (0x12cc, 2),
            (0x12e8, 2),
            (0x12e4, 2),
            (0x135c, 3),
            (0x1360, 2),
            (0x1344, 0x4000),
            (0x1348, 0x4000),
            (0x37c, 1),
            (0x1918, 0),
            (0x192c, 1),
            (0xa00, 2f32.to_bits()),
            (0xa04, 1f32.to_bits()),
            (0xa08, 1f32.to_bits()),
            (0xa0c, 2f32.to_bits()),
            (0xa10, 1f32.to_bits()),
            (0xa14, 0),
            (0xc08, 0),
            (0xc0c, 1f32.to_bits()),
            (0xd7c, 1),
            (0x193c, 1),
            (0xe00, 0),
            (0x13ac, 0),
            (0x1608, 0),
            (0x160c, ALIGN as u32),
            (0x2040, 1),
            (0x2044, 0),
            (0x2140, 1),
            (0x2144, 4096),
            (0x1c00, 16 | 1 << 12),
            (0x1c04, 0),
            (0x1c08, (2 * ALIGN) as u32),
            (0x1f00, 0),
            (0x1f04, (2 * ALIGN + vertices.len() as u64 - 1) as u32),
            (0x1160, 1 << 21 | 7 << 27),
            (0xd74, 0),
            (0xd78, 6),
            (0x1558, 0),
        ]) {
            write(
                &mut engine,
                &mut executor,
                &mut resources.view(),
                &worker_compiler,
                &mut effects,
                method,
            );
        }
        let mut indices = vec![0u32; 522];
        indices[..6].copy_from_slice(&[0, 1, 2, 3, 4, 5]);
        indices[516..].copy_from_slice(&[6, 7, 8, 9, 10, 11]);
        for &index in &indices[..260] {
            write(
                &mut engine,
                &mut executor,
                &mut resources.view(),
                &worker_compiler,
                &mut effects,
                (0x15e8, index),
            );
        }
        for method in [
            (0x1618, 4),
            (0x1614, 0),
            (0x1558, 1),
            // An unused instanced vertex buffer defers this draw.
            (0x1cf0, 0x1000),
            (0x18bc, 1),
            (0x1cfc, 1),
            (0x1618, 4),
            (0x1614, 0),
        ] {
            write(
                &mut engine,
                &mut executor,
                &mut resources.view(),
                &worker_compiler,
                &mut effects,
                method,
            );
        }
        for &index in &indices[260..] {
            write(
                &mut engine,
                &mut executor,
                &mut resources.view(),
                &worker_compiler,
                &mut effects,
                (0x15e8, index),
            );
        }
        let mut backend = executor.backend(resources.view(), &worker_compiler, &mut effects);
        engine.flush_deferred_draws(&mut backend).unwrap();
        resources.publish_host_sync(HostSyncFlags::FORCE).unwrap();
        let mut first = [0; 32];
        owner.cpu_view().read(cpu + 2 * ALIGN, &mut first).unwrap();

        for method in [
            (0x1cf0, 0),
            (0x804, (4 * ALIGN) as u32),
            (0x1304, 0x03020100),
            (0x15f0, 0x00050004),
            (0x1618, 4),
            (0x1614, 0),
        ] {
            write(
                &mut engine,
                &mut executor,
                &mut resources.view(),
                &worker_compiler,
                &mut effects,
                method,
            );
        }
        resources.publish_host_sync(HostSyncFlags::FORCE).unwrap();
        let mut second = [0; 32];
        owner.cpu_view().read(cpu + 3 * ALIGN, &mut second).unwrap();
        (first, second)
    });
    let mut window = NoWindow;
    while consumer.poll(&mut window).unwrap() {
        std::thread::park();
    }
    let (first, second) = worker.join().unwrap();
    compiler.shutdown_shared();
    assert!(
        first.chunks_exact(4).all(|pixel| pixel == [255, 0, 0, 255]),
        "{first:?}"
    );
    for row in second.chunks_exact(16) {
        assert_eq!(&row[..8], &[255, 0, 0, 255, 255, 0, 0, 255]);
        assert_eq!(&row[8..], &[0; 8]);
    }
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

struct PresentationLease {
    released: Arc<std::sync::atomic::AtomicUsize>,
}
impl DisplayFrameLease for PresentationLease {
    fn wait(&mut self) -> Result<(), DisplayError> {
        Ok(())
    }
    fn release(&mut self) {
        self.released
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

struct DisplayProducer {
    runtime: GpuRuntime,
    executor: router::Gpu,
    channel: ChannelId,
    memory: jinnxd_kernel::RetainedProcessMemory,
    info: DisplayFrameInfo,
}
impl DisplayProducer {
    fn new(renderer: GalProducer, compiler: Arc<ComputeCompiler>) -> Self {
        const ALIGN: u64 = 65536;
        let (memory, cpu) = common::process(4 * ALIGN / PAGE_SIZE);
        let owner = memory.retained_owner();
        let (runtime, queue) = GpuRuntime::new();
        let id = runtime
            .open_channel(owner.clone(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(id).unwrap();
        runtime
            .map_address_space(
                &context.address_space,
                ALIGN,
                cpu,
                4 * ALIGN,
                MappingKind::PITCH,
            )
            .unwrap();
        let record: serde_json::Value = serde_json::from_str(
            include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
            let bytes: Vec<_> = record["input"][key]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|word| {
                    u64::from_str_radix(word.as_str().unwrap(), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            owner.cpu_view().write(cpu + offset, &bytes).unwrap();
        }
        let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
        let mut words = Vec::new();
        for (offset, value) in crate::test_support::target_clips(4, 2).into_iter().chain([
            (0x124, 2),
            (0x800, 0),
            (0x804, (3 * ALIGN) as u32),
            (0x808, 4),
            (0x80c, 2),
            (0x810, 0xd5),
            (0x814, 0),
            (0x818, 1),
            (0x121c, 1),
            (0x1538, 0),
            (0x12cc, 2),
            (0x12e8, 2),
            (0x12e4, 2),
            (0x1360, 2),
            (0x37c, 1),
            (0x1918, 0),
            (0x192c, 1),
            (0xa00, 2f32.to_bits()),
            (0xa04, 1f32.to_bits()),
            (0xa08, 1f32.to_bits()),
            (0xa0c, 2f32.to_bits()),
            (0xa10, 1f32.to_bits()),
            (0xa14, 0),
            (0xc08, 0),
            (0xc0c, 1f32.to_bits()),
            (0xd7c, 1),
            (0x193c, 1),
            (0xe00, 0),
            (0x13ac, 0),
            (0x1608, 0),
            (0x160c, ALIGN as u32),
            (0x2040, 1),
            (0x2044, 0),
            (0x2140, 1),
            (0x2144, 4096),
            (0x1c00, 16 | 1 << 12),
            (0x1c04, 0),
            (0x1c08, (2 * ALIGN) as u32),
            (0x1f00, 0),
            (0x1f04, (2 * ALIGN + 47) as u32),
            (0x1160, 1 << 21 | 7 << 27),
            (0xd74, 0),
            (0xd78, 3),
            (0x1a00, 0x1111),
            (0x1618, 4),
            (0x1614, 0),
        ]) {
            words.extend([(1 << 29) | (1 << 16) | (offset / 4), value]);
        }

        runtime.enqueue_host_commands(id, &words).unwrap();
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(queue, renderer, compiler, Default::default())
                .unwrap(),
        );
        let mut producer = Self {
            runtime,
            executor,
            channel: id,
            memory: owner,
            info: DisplayFrameInfo {
                process_id: 1,
                cpu_address: cpu + 2 * ALIGN,
                width: 4,
                height: 2,
                stride: 0,
                is_linear: false,
                gob_blocks_y: 1,
                gob: jinnxd_texture::GobArrangement::Tegra,
                format: DisplayFormat::Rgba8,
                crop: DisplayCrop {
                    left: 1,
                    right: 3,
                    top: 0,
                    bottom: 2,
                    flip_y: true,
                    is_stretched: true,
                    ..Default::default()
                },
                swap_interval: 1,
                timestamp: 0,
                frame_number: 1,
                host_driver_fence: None,
            },
        };
        producer.finish_fifo();
        producer
    }
    fn finish_fifo(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            self.executor.dispatch_calls().unwrap();
            if !self
                .executor
                .runtime()
                .wait_for_commands(std::time::Duration::ZERO)
            {
                break;
            }
            assert!(Instant::now() < deadline, "display FIFO did not complete");
            std::thread::yield_now();
        }
    }
    fn clear_green(&mut self) {
        let mut words = Vec::new();
        for (offset, value) in [
            (0xd80, 0),
            (0xd84, 1f32.to_bits()),
            (0xd88, 0),
            (0xd8c, 1f32.to_bits()),
            (0x19d0, 15 << 2),
        ] {
            words.extend([(1 << 29) | (1 << 16) | (offset / 4), value]);
        }
        self.runtime
            .enqueue_host_commands(self.channel, &words)
            .unwrap();
        self.finish_fifo();
    }
    fn frame(&self, number: u64, released: Arc<std::sync::atomic::AtomicUsize>) -> DisplayFrame {
        DisplayFrame::new(
            DisplayFrameInfo {
                frame_number: number,
                host_driver_fence: None,
                ..self.info
            },
            self.memory.clone(),
            Box::new(PresentationLease { released }),
        )
    }
    /// Lets the back present `frame` after the commands before it.
    fn present(&mut self, frame: DisplayFrame) {
        self.executor.present(frame).unwrap();
    }
    fn drop_frontend(mut self) {
        self.runtime.close_channel(self.channel).unwrap();
        self.executor.dispatch_calls().unwrap();
        self.executor.retire().unwrap();
    }
}

struct OrderedPresentation {
    began: std::sync::mpsc::Sender<()>,
    finish: std::sync::mpsc::Receiver<()>,
    calls: usize,
}
impl WindowPresenter for OrderedPresentation {
    fn drain(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }

    fn present(
        &mut self,
        queue: &mut jinnxd_vulkan::Queue,
        main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        texture: Arc<ImageView>,
        crop: ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        main.acquired(queue)?;
        assert_eq!(texture.extent(), [4, 2, 1]);
        assert_eq!([crop.left, crop.right, crop.top, crop.bottom], [1, 3, 0, 2]);
        assert!(!crop.flip_x);
        assert!(crop.flip_y);
        assert!(crop.is_stretched);
        assert_eq!([crop.aspect_ratio_x, crop.aspect_ratio_y], [16., 9.]);
        self.began.send(()).unwrap();
        self.finish.recv_timeout(Duration::from_secs(20)).unwrap();
        self.calls += 1;
        main.before_submit(queue)?;
        swap();
        Ok(())
    }
}

/// The two compositions of `present_two_frames`, each of which waits for `finish`.
struct Compositions {
    began: std::sync::mpsc::Receiver<()>,
    finish: std::sync::mpsc::Sender<()>,
}
impl Compositions {
    fn wait_for_next(&self) {
        self.began.recv_timeout(Duration::from_secs(20)).unwrap();
    }
    fn finish(&self) {
        self.finish.send(()).unwrap();
    }
}

/// Runs `produce`, which presents two frames, against a presenter it controls. `produce` gets
/// the count of released frames.
fn present_two_frames(
    produce: impl FnOnce(DisplayProducer, Compositions, Arc<std::sync::atomic::AtomicUsize>)
    + Send
    + 'static,
) {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, Default::default()).unwrap());
    let (producer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let renderer = (*producer).clone();
    let producer_renderer = renderer.clone();
    let producer_compiler = compiler.clone();
    let released = Arc::new(AtomicUsize::new(0));
    let producer_released = released.clone();
    let (began, native_began) = mpsc::channel();
    let (finish, native_finish) = mpsc::channel();
    let producer = std::thread::spawn(move || {
        struct Close(ThreadedRenderer);
        impl Drop for Close {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        let _close = Close(producer_renderer.clone());
        let source = DisplayProducer::new(producer, producer_compiler);
        let compositions = Compositions {
            began: native_began,
            finish,
        };
        produce(source, compositions, producer_released);
    });
    let mut presenter = OrderedPresentation {
        began,
        finish: native_finish,
        calls: 0,
    };
    while consumer.poll(&mut presenter).unwrap() {
        std::thread::park();
    }
    producer.join().unwrap();
    compiler.shutdown_shared();
    assert_eq!(released.load(Ordering::Acquire), 2);
    assert_eq!(presenter.calls, 2);
    drop((presenter, consumer, renderer, compiler, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native Vulkan shaders and Khronos validation"]
fn present_keeps_sources_and_admits_next_frame_before_return() {
    present_two_frames(|mut source, compositions, released| {
        let first = source.frame(1, released.clone());
        source.present(first);
        compositions.wait_for_next();
        source.clear_green();
        let second = source.frame(2, released.clone());
        source.present(second);
        source.drop_frontend();
        assert_eq!(released.load(std::sync::atomic::Ordering::Acquire), 2);
        compositions.finish();
        compositions.wait_for_next();
        compositions.finish();
    });
}

/// A host driver whose window image is a texture of the renderer. It sends the count of released
/// frames each time the display asks for the image.
struct WindowDriver {
    released: Arc<std::sync::atomic::AtomicUsize>,
    released_at_capture: std::sync::mpsc::Sender<usize>,
    image: Option<jinnxd_vulkan::gal::TextureView>,
}
impl HostDriverExecutor for WindowDriver {
    fn run(
        &mut self,
        _: &mut HostDriverContext<'_>,
    ) -> Result<Option<jinnxd_common::host_time::HostInstant>, HostDriverError> {
        Ok(None)
    }
    fn frame_ready(&self, _: u64) -> bool {
        true
    }
    fn frame(
        &mut self,
        _: u64,
        surface: &TextureInfo,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<jinnxd_vulkan::gal::TextureView>, HostDriverError> {
        let released = self.released.load(std::sync::atomic::Ordering::Acquire);
        self.released_at_capture.send(released)?;
        if self.image.is_none() {
            let texture = context.gal().create_texture_with_view_formats(
                jinnxd_vulkan::gal::TextureInfo {
                    image: jinnxd_vulkan::graphics::ImageInfo::color([
                        surface.width as u32,
                        surface.height as u32,
                    ]),
                    format: jinnxd_vulkan::Format::R8G8B8A8Unorm,
                    samples: 1,
                },
                &[],
                false,
            )?;
            self.image = Some(context.gal().create_texture_view(
                texture,
                jinnxd_vulkan::graphics::ViewInfo {
                    kind: ash::vk::ImageViewType::TYPE_2D,
                    aspect: ash::vk::ImageAspectFlags::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                    components: Default::default(),
                },
            )?);
        }
        Ok(self.image.clone())
    }
}

#[test]
#[ignore = "requires native Vulkan shaders and Khronos validation"]
fn a_host_driver_frame_is_held_until_composed_or_stopped() {
    use std::sync::atomic::Ordering;
    present_two_frames(|mut source, compositions, released| {
        let (released_at_capture, captures) = std::sync::mpsc::channel();
        source.runtime.install_host_driver(
            Box::new(WindowDriver {
                released: released.clone(),
                released_at_capture,
                image: None,
            }),
            source.memory.clone(),
        );
        let first = source.frame(1, released.clone());
        source.present(first);
        compositions.wait_for_next();
        let second = source.frame(2, released.clone());
        source.present(second);
        // The second capture follows the first frame's handover to the render thread.
        for _ in 0..2 {
            let released = captures.recv_timeout(Duration::from_secs(20)).unwrap();
            assert_eq!(released, 0);
        }
        compositions.finish();
        compositions.wait_for_next();
        assert_eq!(released.load(Ordering::Acquire), 1);
        source.drop_frontend();
        assert_eq!(released.load(Ordering::Acquire), 2);
        compositions.finish();
    });
}
