//! A threaded renderer without a window, for tests that record work and read
//! results back.
use jinnxd_vulkan::{
    Queue,
    compute::ComputeCompiler,
    gal::{GalProducer, ImageCrop, RenderLoop, ThreadedRenderer, WindowPresenter},
    graphics::{AllocationSettings, ImageView, MemoryAllocationDomain, MemoryPoolClass},
};
use std::sync::Arc;

/// A presenter for render loops that never present.
pub struct NoWindow;
impl WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut Queue) -> jinnxd_vulkan::Result<()> {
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
        unreachable!("headless render loops do not present")
    }
}

/// A renderer on `queue` with default image and buffer allocation domains.
pub fn renderer(queue: Queue, compiler: Arc<ComputeCompiler>) -> (GalProducer, RenderLoop) {
    let settings = AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(queue.device(), &settings);
    let domain = |class| {
        Arc::new(MemoryAllocationDomain::new_profiled(
            queue.device().clone(),
            class,
            settings.clone(),
            profile.clone(),
        ))
    };
    let images = domain(MemoryPoolClass::OptimalImage);
    let buffers = domain(MemoryPoolClass::Buffer);
    ThreadedRenderer::with_domains(queue, compiler, images, buffers).unwrap()
}
