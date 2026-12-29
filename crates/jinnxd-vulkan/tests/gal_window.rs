use ash::vk;
use jinnxd_vulkan::{
    Device, Error, Instance, Queue,
    compute::ComputeCompiler,
    gal::{ImageCrop, ThreadedRenderer, WindowPresenter},
    graphics::ImageView,
};
use std::sync::Arc;

struct LostSurface;
impl WindowPresenter for LostSurface {
    fn drain(&mut self, _: &mut Queue) -> jinnxd_vulkan::Result<()> {
        Err(Error::Vulkan(vk::Result::ERROR_SURFACE_LOST_KHR))
    }

    fn present(
        &mut self,
        _: &mut Queue,
        _main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        _: Arc<ImageView>,
        _: ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        unreachable!()
    }
}

#[test]
#[ignore = "requires native Vulkan shaders and Khronos validation"]
fn closing_the_renderer_propagates_presentation_drain_failure() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, Default::default()).unwrap());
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
        ThreadedRenderer::with_domains(queue, compiler, images, buffers).unwrap();
    renderer.close();
    assert!(matches!(
        consumer.poll(&mut LostSurface),
        Err(Error::Vulkan(vk::Result::ERROR_SURFACE_LOST_KHR))
    ));
    assert!(!consumer.poll(&mut LostSurface).unwrap());
    drop(consumer);
    drop(renderer);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
