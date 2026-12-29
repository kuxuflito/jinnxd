#![expect(
    dead_code,
    reason = "shared headless renderer fixtures use different subsets of producer and synchronization helpers"
)]

use jinnxd_vulkan::{
    Device, Queue,
    compute::{CompileLimits, ComputeCompiler},
    gal::{GalProducer, ImageCrop, SyncSubmission, ThreadedRenderer, WindowPresenter},
    graphics::ImageView,
};
use std::{
    sync::{Arc, mpsc},
    thread::JoinHandle,
};

struct NoWindow;
impl WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }

    fn present(
        &mut self,
        _: &mut Queue,
        _main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        _: Arc<ImageView>,
        _: ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        Err(jinnxd_vulkan::Error::Unsupported(
            "headless buffer has no window",
        ))
    }
}

pub(super) struct Native {
    pub(super) renderer: ThreadedRenderer,
    producer: Option<GalProducer>,
    pub(super) compiler: Arc<ComputeCompiler>,
    consumer: Option<JoinHandle<jinnxd_vulkan::Result<()>>>,
}
impl Native {
    pub(super) fn new(device: Arc<Device>, queue: Queue) -> Self {
        Self::with_limits(device, queue, CompileLimits::default())
    }
    pub(super) fn with_limits(device: Arc<Device>, queue: Queue, limits: CompileLimits) -> Self {
        let compiler = Arc::new(ComputeCompiler::new(device, limits).unwrap());
        let (started, ready) = mpsc::sync_channel(1);
        let worker_compiler = compiler.clone();
        let consumer = std::thread::spawn(move || {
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
            let (renderer, mut consumer) =
                ThreadedRenderer::with_domains(queue, worker_compiler, images, buffers)?;
            started.send(renderer).map_err(|_| {
                jinnxd_vulkan::Error::Unsupported("native fixture startup cancelled")
            })?;
            let mut window = NoWindow;
            while consumer.poll(&mut window)? {
                std::thread::park();
            }
            Ok(())
        });
        let producer = ready.recv().unwrap();
        producer.bind_gpu_thread();
        let renderer = (*producer).clone();
        Self {
            renderer,
            producer: Some(producer),
            compiler,
            consumer: Some(consumer),
        }
    }
    pub(super) fn take_producer(&mut self) -> GalProducer {
        self.producer
            .take()
            .expect("native fixture producer already moved")
    }
    pub(super) fn producer(&self) -> &GalProducer {
        self.producer
            .as_ref()
            .expect("native fixture producer already moved")
    }
    pub(super) fn finish(mut self) -> jinnxd_vulkan::Result<()> {
        self.join_consumer().unwrap().unwrap()
    }
    fn join_consumer(&mut self) -> Option<std::thread::Result<jinnxd_vulkan::Result<()>>> {
        let consumer = self.consumer.take()?;
        self.renderer.close();
        let result = consumer.join();
        self.compiler.shutdown_shared();
        Some(result)
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        if let Some(result) = self.join_consumer()
            && !std::thread::panicking()
        {
            result.unwrap().unwrap();
        }
    }
}

/// Creates the next sync and advances its id after GPU completion.
pub(super) fn wait_for_gpu(renderer: &ThreadedRenderer, sync: &mut u64) {
    renderer
        .create_sync(*sync, SyncSubmission::Immediate)
        .unwrap();
    renderer.wait_sync(*sync).unwrap();
    *sync += 1;
}
