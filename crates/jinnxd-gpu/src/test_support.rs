use crate::{
    BufferCache, ChannelResources, GpuAddressSpace, GpuRuntime, GuestResources, HostSyncFlags,
    TextureCache, ThreedError,
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::GuestMemory;
use jinnxd_vulkan::gal::GalProducer;
use std::{
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex},
};

/// A channel's resources and its process's buffer and texture caches, owned
/// together as the executor owns them; `view` borrows them for one operation.
pub(crate) struct Resources {
    pub(crate) channel: ChannelResources,
    /// The channel's error slot, which a fault of its address accesses
    /// fills.
    pub(crate) errors: Arc<Mutex<Option<crate::ChannelError>>>,
    pub(crate) buffers: BufferCache,
    pub(crate) textures: TextureCache,
    /// The process's render scale, which the session sets.
    pub(crate) render_scale: crate::RenderScale,
    programs: crate::physical_memory::ShaderPrograms,
    pub(crate) renderer_resources: crate::support_buffer::RendererResources,
    context: Context,
    maps: Arc<Mutex<GpuAddressSpace>>,
    memory_manager: crate::ChannelMemoryManager,
}
pub(crate) struct Context {
    runtime: GpuRuntime,
    memory: RetainedProcessMemory,
    registry: std::rc::Rc<crate::host_sync::SyncRegistry>,
    architecture: crate::GpuArchitecture,
}
impl Drop for Context {
    fn drop(&mut self) {
        self.runtime.unregister_process(&self.memory);
        self.registry.dispose();
    }
}
impl Resources {
    pub(crate) fn address_space(&self) -> Arc<Mutex<GpuAddressSpace>> {
        self.maps.clone()
    }
    /// The channel's live read view of its address space.
    pub(crate) fn read_view(&self) -> GpuAddressSpace {
        self.maps.lock().unwrap().read_view()
    }
    pub(crate) fn new(
        gal: GalProducer,
        memory: RetainedProcessMemory,
    ) -> Result<Self, ThreedError> {
        let (runtime, _) = GpuRuntime::new();
        let maps = runtime.create_address_space(&memory, crate::GpuArchitecture::Maxwell);
        Self::with_runtime(gal, memory, maps, runtime, std::rc::Rc::default())
    }
    /// The resources of a Switch 2 process, whose buffers have device
    /// addresses.
    pub(crate) fn ampere(
        gal: GalProducer,
        memory: RetainedProcessMemory,
    ) -> Result<Self, ThreedError> {
        gal.address_guest_buffers().map_err(ThreedError::backend)?;
        let (runtime, _) = GpuRuntime::new();
        let architecture = crate::GpuArchitecture::Ampere;
        let maps = runtime.create_address_space(&memory, architecture);
        Self::build(
            gal,
            memory,
            maps,
            runtime,
            std::rc::Rc::default(),
            architecture,
        )
    }
    /// A new channel of the same process, bound to `maps`.
    pub(crate) fn bind_new_channel(&mut self, maps: Arc<Mutex<GpuAddressSpace>>) {
        self.channel.pools.dispose(&mut self.textures);
        self.channel = ChannelResources::new(
            self.buffers.renderer().clone(),
            self.channel.memory.clone(),
            self.channel.sequence.clone(),
            self.context.registry.clone(),
            self.context.architecture,
            self.errors.clone(),
        );
        self.memory_manager = memory_manager(&self.context.runtime, &self.context.memory, &maps);
        self.maps = maps;
    }
    pub(crate) fn with_runtime(
        gal: GalProducer,
        memory: RetainedProcessMemory,
        maps: Arc<Mutex<GpuAddressSpace>>,
        runtime: GpuRuntime,
        registry: std::rc::Rc<crate::host_sync::SyncRegistry>,
    ) -> Result<Self, ThreedError> {
        let architecture = crate::GpuArchitecture::Maxwell;
        Self::build(gal, memory, maps, runtime, registry, architecture)
    }
    fn build(
        gal: GalProducer,
        memory: RetainedProcessMemory,
        maps: Arc<Mutex<GpuAddressSpace>>,
        runtime: GpuRuntime,
        registry: std::rc::Rc<crate::host_sync::SyncRegistry>,
        architecture: crate::GpuArchitecture,
    ) -> Result<Self, ThreedError> {
        let renderer = (*gal).clone();
        let writer = memory
            .claim_resource_writer()
            .map_err(ThreedError::backend)?;
        let physical = runtime.register_process(writer.memory());
        let context = Context {
            runtime,
            memory: memory.clone(),
            registry: registry.clone(),
            architecture,
        };
        let sequence = context.runtime.sequence();
        let render_scale = crate::RenderScale::default();
        let (buffers, textures) = crate::guest_resources::process_caches(
            renderer.clone(),
            &physical,
            writer,
            sequence.clone(),
            registry.clone(),
            render_scale.clone(),
            &crate::NativeEngineSettings {
                texture_conversion: crate::TextureConversion {
                    recompression: false,
                    gpu_astc_conversion: false,
                },
                ..Default::default()
            },
        );
        let renderer_resources = crate::support_buffer::RendererResources::new(gal);
        let errors = Arc::default();
        let resources = ChannelResources::new(
            renderer,
            memory,
            sequence,
            registry,
            architecture,
            Arc::clone(&errors),
        );
        let memory_manager = memory_manager(&context.runtime, &context.memory, &maps);
        Ok(Self {
            channel: resources,
            errors,
            buffers,
            textures,
            render_scale,
            programs: Default::default(),
            renderer_resources,
            context,
            memory_manager,
            maps,
        })
    }
    pub(crate) fn publish_host_sync(
        &mut self,
        flags: HostSyncFlags,
    ) -> Result<Option<u64>, ThreedError> {
        publish(&mut self.view(), flags)
    }
    pub(crate) fn view(&mut self) -> GuestResources<'_> {
        GuestResources::new(
            &mut self.channel,
            self.memory_manager.current(),
            (&mut self.buffers, &mut self.textures),
            &mut self.programs,
            &mut self.renderer_resources,
            // A zero-sized value: leaking it allocates nothing.
            Box::leak(Box::new(SingleProcess)),
        )
    }
    pub(crate) fn into_parts(self) -> ((ChannelResources, BufferCache, TextureCache), Context) {
        ((self.channel, self.buffers, self.textures), self.context)
    }
    /// The process retires as the executor retires it: the channel's pools
    /// release their textures and the process is unregistered. Its
    /// textures are disposed when the texture cache drops.
    pub(crate) fn unregister(&mut self) {
        self.channel.pools.dispose(&mut self.textures);
        self.context
            .runtime
            .unregister_process(&self.channel.memory);
    }
}
/// The channel's address space bound to `maps`.
fn memory_manager(
    runtime: &GpuRuntime,
    memory: &RetainedProcessMemory,
    maps: &Arc<Mutex<GpuAddressSpace>>,
) -> crate::ChannelMemoryManager {
    let channel = runtime
        .open_channel(memory.clone(), crate::EntryFetch::Submission)
        .unwrap();
    runtime.bind_address_space(channel, maps.clone()).unwrap();
    let context = runtime.channel_context(channel).unwrap();
    crate::ChannelMemoryManager::new(context.live_binding())
}
impl Deref for Resources {
    type Target = ChannelResources;
    fn deref(&self) -> &Self::Target {
        &self.channel
    }
}
impl DerefMut for Resources {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.channel
    }
}

pub(crate) fn publish(
    resources: &mut GuestResources,
    flags: HostSyncFlags,
) -> Result<Option<u64>, ThreedError> {
    resources.create_host_sync_if_needed(flags)
}

/// A renderer with one process: every buffer is in its own cache.
pub(crate) struct SingleProcess;
impl crate::buffers::BufferCaches for SingleProcess {
    fn buffer_backing_changed(
        &mut self,
        _: &mut jinnxd_vulkan::gal::GalProducer,
        _: &crate::buffers::Buffer,
    ) -> Result<(), crate::BufferCacheError> {
        unreachable!("a single process's buffers are in its own cache")
    }
}
impl crate::guest_resources::ProcessCaches for SingleProcess {
    fn texture_cache(
        &mut self,
        _: &crate::image::TextureContext,
    ) -> Option<&mut crate::TextureCache> {
        unreachable!("a single process's textures are in its own cache")
    }
}

/// The guest bytes of a texture, read as the CPU reads them: the tracked read
/// writes GPU modifications back to guest memory first.
pub(crate) fn read_target(resources: &Resources, info: &crate::TextureInfo) -> Vec<u8> {
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    let cpu = resources.read_view().translate(info.gpu_address).unwrap();
    let mut bytes = vec![0; layout.guest_size()];
    resources.memory.cpu_view().read(cpu, &mut bytes).unwrap();
    bytes
}

/// A copy of command words a class receives.
pub(crate) fn command_words(words: crate::CommandWords<'_>) -> Vec<u32> {
    let mut copy = vec![0; words.len()];
    words.read_into(bytemuck::cast_slice_mut(&mut copy));
    copy
}

/// The surface clip and viewport clip 0 over a `width` by `height` render
/// target, as guest drivers set them with the target and the viewport:
/// draws and clears stay inside them.
pub(crate) fn target_clips(width: u32, height: u32) -> [(u32, u32); 4] {
    [
        (0xff4, width << 16),
        (0xff8, height << 16),
        (0xc00, width << 16),
        (0xc04, height << 16),
    ]
}
