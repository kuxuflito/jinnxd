use crate::physical_memory::PhysicalCaches;
use crate::shader_capture::{ResourceCaptureRequest, ShaderBuffer};
use crate::*;
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_shader::device_address::GlobalAddressUse;
use jinnxd_shader::{ResourceCapture, Stage, TransformFeedback};
use jinnxd_vulkan::{
    gal::{GalProducer, ThreadedRenderer},
    graphics::*,
};
use std::sync::{
    Arc,
    atomic::{AtomicI32, Ordering},
};

#[derive(Clone, Copy, Debug)]
pub struct PoolConfig {
    pub texture_address: u64,
    pub texture_maximum: i32,
    pub sampler_address: u64,
    pub sampler_maximum: i32,
    pub texture_buffer_slot: u16,
    pub sampler_index: SamplerIndex,
}
/// The executor's view of the channel's address space. It takes a binding
/// published by `bind_address_space` before the next command buffer runs.
pub(crate) struct ChannelMemoryManager {
    binding: Arc<crate::channel::ChannelBinding>,
    generation: u64,
    maps: GpuAddressSpace,
}
impl ChannelMemoryManager {
    pub(crate) fn new(binding: Arc<crate::channel::ChannelBinding>) -> Self {
        let generation = binding.generation();
        let maps = binding.read_view();
        Self {
            binding,
            generation,
            maps,
        }
    }
    /// The bound address space, after a rebind published since the last
    /// call. The generation is read first, so a rebind racing the read
    /// view is taken again on the next call. Blocks that GPU writes backed
    /// since the last call are published to the caches first; callers call
    /// it between command buffers, where no cache callback is on the stack.
    /// The publication never waits for the writer's mutex, whose holders
    /// can wait for this thread's work: while the writer holds it, the
    /// writer publishes before its change, or the next call publishes.
    pub(crate) fn current(&mut self) -> &GpuAddressSpace {
        let generation = self.binding.generation();
        if generation != self.generation {
            self.maps = self.binding.read_view();
            self.generation = generation;
        }
        if self.maps.has_pending_backings()
            && let Ok(mut writer) = self.binding.writer().try_lock()
        {
            writer.publish_backings();
        }
        &self.maps
    }
    /// The address space as of the last `current`.
    pub(crate) fn maps(&self) -> &GpuAddressSpace {
        &self.maps
    }
}
/// One channel's resource bindings, shared by its graphics and compute engines.
/// Renderer resources and commands use the same ordered GAL stream.
pub(crate) struct ChannelResources {
    pub memory: RetainedProcessMemory,
    pub(crate) sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
    pub pools: TexturePoolCache,
    pub samplers: SamplerPoolCache,
    pub arrays: GuestTextureArrayCache,
    pub sequence: Arc<AtomicI32>,
    pub sampler_policy: f32,
    shader_cache_scope: Option<Option<jinnxd_vulkan::compute::ShaderCacheHandle>>,
    storage_alignment: [[bool; 16]; 6],
    unaligned_storage_buffers: u16,
    /// The channel's error slot, where a fault of its address accesses ends
    /// it.
    errors: Arc<std::sync::Mutex<Option<crate::ChannelError>>>,
}

/// A channel's resources with its process's buffer and texture caches and
/// the renderer's resources, for one action of the GPU thread's executor,
/// which owns them.
pub(crate) struct GuestResources<'a> {
    pub(crate) channel: &'a mut ChannelResources,
    /// The channel's bound address space.
    pub(crate) maps: &'a GpuAddressSpace,
    pub(crate) buffers: &'a mut BufferCache,
    pub(crate) textures: &'a mut TextureCache,
    pub(crate) programs: &'a mut crate::physical_memory::ShaderPrograms,
    pub(crate) renderer_resources: &'a mut crate::support_buffer::RendererResources,
    /// The caches of the renderer's other processes, whose buffers and
    /// textures a host sync's pre-actions may change.
    other_processes: &'a mut dyn ProcessCaches,
}

/// The caches of the GPU thread's other processes, which a host sync's
/// actions reach: buffer backing changes and texture scale blacklisting
/// apply in the cache of the resource's own process.
pub(crate) trait ProcessCaches: crate::buffers::BufferCaches {
    fn texture_cache(
        &mut self,
        context: &crate::image::TextureContext,
    ) -> Option<&mut TextureCache>;
}

impl<'a> GuestResources<'a> {
    pub(crate) fn new(
        channel: &'a mut ChannelResources,
        maps: &'a GpuAddressSpace,
        (buffers, textures): (&'a mut BufferCache, &'a mut TextureCache),
        programs: &'a mut crate::physical_memory::ShaderPrograms,
        renderer_resources: &'a mut crate::support_buffer::RendererResources,
        other_processes: &'a mut dyn ProcessCaches,
    ) -> Self {
        Self {
            channel,
            maps,
            buffers,
            textures,
            programs,
            renderer_resources,
            other_processes,
        }
    }

    pub(crate) fn create_host_sync_if_needed(
        &mut self,
        flags: HostSyncFlags,
    ) -> Result<Option<u64>, ThreedError> {
        let mut sync = SyncCaches {
            gal: &mut self.renderer_resources.gal,
            current: self.buffers,
            textures: self.textures,
            others: &mut *self.other_processes,
        };
        crate::host_sync::create_host_sync_if_needed(&self.channel.sync, &mut sync, flags)
    }

    /// Prepares a command of a program with address accesses: orders it
    /// against the other queue's work, brings the process's device tables
    /// up to date and points the support buffer of `point` at them and at the
    /// channel's status block, before the support buffer's commit.
    pub(crate) fn prepare_address_accesses(
        &mut self,
        point: jinnxd_vulkan::gal::BindPoint,
    ) -> Result<(), ThreedError> {
        let gal = &mut self.renderer_resources.gal;
        gal.order_address_work().map_err(ThreedError::backend)?;
        let addresses = self
            .buffers
            .update_device_tables(gal, self.maps, &self.channel.errors)
            .map_err(ThreedError::backend)?;
        self.renderer_resources
            .support(point)
            .0
            .set_device_tables(addresses);
        Ok(())
    }
    /// Records that the command just published has the address accesses
    /// `accesses`. After one that stores, a host sync marks its work, which the
    /// next publication to the guest waits for to apply the stores, as
    /// buffer uploads and texture loads do until then. The faults of one
    /// that only loads are read once its work completes.
    pub(crate) fn record_address_accesses(
        &mut self,
        accesses: GlobalAddressUse,
    ) -> Result<(), ThreedError> {
        let (sync, stores) = match accesses {
            GlobalAddressUse::None => return Ok(()),
            GlobalAddressUse::Read => (self.channel.sync.shared().sync_number(), false),
            GlobalAddressUse::Write => (
                self.create_host_sync_if_needed(HostSyncFlags::FORCE)?
                    .expect("a forced host sync is always created"),
                true,
            ),
        };
        self.buffers
            .record_address_accesses(&self.channel.errors, sync, stores);
        Ok(())
    }
    /// Applies the stores through device addresses of the commands before
    /// a semaphore release, report or syncpoint increment, which tells the
    /// guest that their work completed. Every such publication calls this
    /// first; it waits for the work only while stores are pending.
    pub(crate) fn apply_address_writes(&mut self) -> Result<(), ThreedError> {
        self.buffers
            .apply_address_writes(&mut self.renderer_resources.gal)
            .map_err(ThreedError::backend)
    }
    /// Publishes the commands of a draw, dispatch or transfer whose
    /// bindings were committed.
    pub(crate) fn submit(
        &mut self,
        publish: impl FnOnce(&GalProducer) -> jinnxd_vulkan::Result<()>,
    ) -> Result<(), ThreedError> {
        publish(&self.renderer_resources.gal).map_err(ThreedError::backend)
    }
    /// The same borrows for a shorter use, as a struct field needs.
    pub(crate) fn reborrow(&mut self) -> GuestResources<'_> {
        GuestResources {
            channel: self.channel,
            maps: self.maps,
            buffers: self.buffers,
            textures: self.textures,
            programs: self.programs,
            renderer_resources: self.renderer_resources,
            other_processes: self.other_processes,
        }
    }
}

/// A host sync's actions on the GPU thread: the current process's caches,
/// then the other processes', and the renderer's producer.
struct SyncCaches<'a> {
    gal: &'a mut GalProducer,
    current: &'a mut BufferCache,
    textures: &'a mut TextureCache,
    others: &'a mut dyn ProcessCaches,
}
impl crate::host_sync::SyncContext for SyncCaches<'_> {
    fn buffer_backing_changed(
        &mut self,
        buffer: &crate::buffers::Buffer,
    ) -> Result<(), crate::BufferCacheError> {
        if self.current.owns(buffer) {
            crate::buffers::BufferCaches::buffer_backing_changed(self.current, self.gal, buffer)
        } else {
            self.others.buffer_backing_changed(self.gal, buffer)
        }
    }
    fn texture_cache(
        &mut self,
        context: &crate::image::TextureContext,
    ) -> Option<&mut TextureCache> {
        if std::ptr::eq(Arc::as_ptr(self.textures.context()), context) {
            Some(self.textures)
        } else {
            self.others.texture_cache(context)
        }
    }
    fn gal(&mut self) -> &mut GalProducer {
        self.gal
    }
}

impl ThreedError {
    /// Boxes a backend failure; outlined so failure paths stay out of the
    /// methods that propagate them.
    #[cold]
    #[inline(never)]
    pub fn backend(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Backend(Box::new(error))
    }
}
/// The caches of a process the GPU thread starts serving: the buffer and
/// texture caches for the GPU thread, and their shared parts installed in
/// its `PhysicalMemory`.
pub(crate) fn process_caches(
    renderer: ThreadedRenderer,
    physical: &Arc<PhysicalMemory>,
    writer: jinnxd_kernel::ResourceWriter,
    sequence: Arc<AtomicI32>,
    host_sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
    render_scale: crate::RenderScale,
    settings: &crate::NativeEngineSettings,
) -> (BufferCache, TextureCache) {
    let memory = writer.memory().clone();
    let address_stores = Arc::default();
    let buffers = BufferCache::new(
        renderer.clone(),
        writer,
        host_sync.clone(),
        sequence,
        Arc::clone(&address_stores),
    );
    let textures = TextureCache::new(
        renderer,
        memory,
        host_sync.shared().clone(),
        address_stores,
        render_scale,
        settings.cache_budgets.emulated_memory_bytes,
        settings.texture_conversion,
    );
    physical.set_caches(PhysicalCaches {
        buffer_cache: buffers.shared().clone(),
        texture_cache: textures.shared().clone(),
    });
    (buffers, textures)
}

impl ChannelResources {
    /// Age both pool caches once per executing texture binding commit attempt.
    pub(crate) fn tick_texture_bindings(&mut self) {
        self.pools.tick();
        self.samplers.tick();
    }
    /// Binds every newly captured program to the retained process session. None
    /// disables persistence rather than inheriting another caller's default.
    pub(crate) fn set_shader_cache_handle(
        &mut self,
        cache: Option<jinnxd_vulkan::compute::ShaderCacheHandle>,
    ) {
        self.shader_cache_scope = Some(cache);
    }
    pub(crate) fn shader_cache_source(
        &self,
        source: jinnxd_vulkan::compute::ProgramSource,
    ) -> jinnxd_vulkan::compute::ProgramSource {
        match &self.shader_cache_scope {
            Some(cache) => source.with_cache_handle(cache.clone()),
            None => source,
        }
    }
    /// Channel bindings sharing the renderer context.
    pub(crate) fn new(
        renderer: ThreadedRenderer,
        memory: RetainedProcessMemory,
        sequence: Arc<AtomicI32>,
        sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
        architecture: GpuArchitecture,
        errors: Arc<std::sync::Mutex<Option<crate::ChannelError>>>,
    ) -> Self {
        let pools =
            TexturePoolCache::new(memory.clone(), sync.clone(), sequence.clone(), architecture);
        let samplers = SamplerPoolCache::new(
            renderer.clone(),
            memory.clone(),
            sequence.clone(),
            architecture,
        );
        Self {
            memory,
            sync,
            pools,
            samplers,
            arrays: GuestTextureArrayCache::default(),
            sequence,
            sampler_policy: -1.0,
            shader_cache_scope: None,
            storage_alignment: [[false; 16]; 6],
            unaligned_storage_buffers: 0,
            errors,
        }
    }
    pub(crate) fn has_unaligned_storage_buffers(&self) -> bool {
        self.unaligned_storage_buffers != 0
    }
    pub(crate) fn record_storage_alignment(&mut self, stage: Stage, slot: u8, value: bool) {
        let bank = match stage {
            Stage::Compute => 0,
            // A mesh pipeline has no vertex through geometry stages, so its
            // task and mesh stages take the entries of two of them.
            Stage::Vertex | Stage::Task => 1,
            Stage::TessellationControl => 2,
            Stage::TessellationEvaluation | Stage::Mesh => 3,
            Stage::Geometry => 4,
            Stage::Fragment => 5,
        };
        let entry = &mut self.storage_alignment[bank][usize::from(slot)];
        if *entry != value {
            *entry = value;
            if value {
                self.unaligned_storage_buffers += 1;
            } else {
                self.unaligned_storage_buffers -= 1;
            }
        }
    }
    pub(crate) fn advance_sequence(&mut self) {
        self.sequence.fetch_add(1, Ordering::AcqRel);
    }
    pub(crate) fn shader_resource_request(
        &self,
        uniforms: &[Option<CapturedUniform>],
        config: PoolConfig,
        feedback: TransformFeedback,
    ) -> Result<ResourceCaptureRequest, ThreedError> {
        Ok(ResourceCaptureRequest {
            constant_buffers: std::array::from_fn(|i| {
                uniforms.get(i).and_then(Option::as_ref).and_then(|b| {
                    b.cpu_address.map(|address| ShaderBuffer {
                        address,
                        size: b.binding.size as usize,
                    })
                })
            }),
            texture_pool_address: config.texture_address,
            texture_pool_length: config
                .texture_maximum
                .checked_add(1)
                .ok_or_else(|| ThreedError::Invalid("texture pool length overflow"))?
                as usize,
            sampler_pool_length: config.sampler_maximum.wrapping_add(1) as u32,
            sampler_pool_address: config.sampler_address,
            sampler_index: config.sampler_index,
            texture_buffer_slot: config.texture_buffer_slot,
            unaligned_storage_buffers: self.has_unaligned_storage_buffers(),
            transform_feedback: feedback,
        })
    }
}

impl GuestResources<'_> {
    pub(crate) fn capture_captured_resources_at(
        &mut self,
        maps: &GpuAddressSpace,
        stage: Stage,
        uniforms: &[Option<CapturedUniform>],
        config: PoolConfig,
        feedback: TransformFeedback,
    ) -> Result<ResourceCapture, ThreedError> {
        let view = self.channel.memory.device_view();
        let request = self
            .channel
            .shader_resource_request(uniforms, config, feedback)?;
        self.programs
            .snapshots
            .resources_cpu(maps, &view, stage, &request)
            .map_err(ThreedError::backend)
    }
}

/// The first render scale slot of `stage`'s textures and images: the vertex
/// stage's follow the fragment stage's.
pub(crate) fn texture_scale_base(program: &ProgramMetadata, stage: Stage) -> usize {
    if stage == Stage::Vertex {
        texture_scale_count(program, Stage::Fragment)
    } else {
        0
    }
}

/// The number of render scale slots of `stage`: one per texture and image.
pub(crate) fn texture_scale_count(program: &ProgramMetadata, stage: Stage) -> usize {
    program.guest_metadata(stage).map_or(0, |metadata| {
        metadata.textures.len() + metadata.images.len()
    })
}
