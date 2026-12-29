//! The GPU back: every channel's engines and resources, every process's
//! caches and the GAL producer. It applies the front's records in stream
//! order.
use super::record::Record;
use super::ring::SharedRegisters;
use super::*;
use jinnxd_vulkan::{FollowScope, GpuQueue};
use std::collections::VecDeque;

pub(super) struct Back {
    pub(super) runtime: GpuRuntime,
    pub(super) renderer: jinnxd_vulkan::gal::ThreadedRenderer,
    compiler: Arc<ComputeCompiler>,
    pub(super) settings: NativeEngineSettings,
    sampler_policy: f32,
    pub(super) processes: Vec<ProcessResources>,
    /// The channel that records apply to, kept out of `channels` so that a
    /// record reaches it without a lookup.
    pub(super) current: Option<(ChannelId, Box<NativeChannel>)>,
    /// The other channels, on the heap so that map insertion and removal
    /// move pointers rather than the engine state.
    pub(super) channels: BTreeMap<ChannelId, Box<NativeChannel>>,
    pub(super) host_sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
    pub(super) renderer_resources: crate::support_buffer::RendererResources,
    /// Guest execution readiness, set by `initialize_shader_cache`.
    gpu_ready: Arc<jinnxd_kernel::GpuReady>,
    /// The arguments of the next recognized macro; the allocation is kept.
    macro_arguments: VecDeque<MacroArgument>,
    /// The order of semaphore writes between render queues, when the
    /// renderer has a compute queue.
    release_order: Option<Arc<crate::channel::ReleaseOrder>>,
    /// The host driver's executor, once the runtime installed one.
    pub(super) host_driver: Option<crate::host_driver::InstalledDriver>,
    /// When the back runs the host driver again if no record arrives before, for work the
    /// executor holds back.
    pub(super) host_driver_deadline: Option<jinnxd_common::host_time::HostInstant>,
    pub(super) pending_frames: VecDeque<DisplayFrame>,
    /// The host driver's frames handed to the render thread and not composed.
    pub(super) uncomposed_frames: super::presentation::UncomposedFrames,
}

impl Back {
    pub(super) fn new(
        runtime: GpuRuntime,
        gal: jinnxd_vulkan::gal::GalProducer,
        compiler: Arc<ComputeCompiler>,
        settings: NativeEngineSettings,
    ) -> Self {
        let renderer = (*gal).clone();
        let release_order = renderer
            .device()
            .has_compute_queue()
            .then(|| Arc::new(crate::channel::ReleaseOrder::new(renderer.clone())));
        Self {
            release_order,
            renderer_resources: crate::support_buffer::RendererResources::new(gal),
            runtime,
            renderer,
            compiler,
            settings,
            sampler_policy: -1.0,
            processes: Vec::new(),
            current: None,
            channels: BTreeMap::new(),
            host_sync: std::rc::Rc::new(crate::host_sync::SyncRegistry::default()),
            gpu_ready: Arc::default(),
            macro_arguments: VecDeque::new(),
            host_driver: None,
            host_driver_deadline: None,
            pending_frames: VecDeque::with_capacity(super::presentation::PENDING_FRAMES),
            uncomposed_frames: Default::default(),
        }
    }
    /// Runs the host driver's queued submissions.
    pub(super) fn run_host_driver(
        &mut self,
        statistics: &PerformanceStatistics,
    ) -> Result<(), ChannelError> {
        self.uncomposed_frames.check()?;
        loop {
            self.host_driver_deadline = self
                .with_host_driver(|executor, context| executor.run(context))?
                .flatten();
            self.process_shader_cache_queue();
            if !self.present_ready_frames(statistics)? {
                return Ok(());
            }
        }
    }
    /// Runs `action` on the installed host driver's executor with the renderer and its process's
    /// caches; none without an installed driver.
    pub(super) fn with_host_driver<R>(
        &mut self,
        action: impl FnOnce(
            &mut dyn crate::HostDriverExecutor,
            &mut crate::HostDriverContext<'_>,
        ) -> Result<R, crate::HostDriverError>,
    ) -> Result<Option<R>, ChannelError> {
        if self.host_driver.is_none() {
            self.host_driver = self.runtime.take_host_driver();
            // The host driver records and submits its own work; the render thread only
            // presents its frames and runs its resource requests.
            if self.host_driver.is_some() {
                self.renderer.sleep_when_empty();
            }
        }
        let Some((_, memory)) = &self.host_driver else {
            return Ok(None);
        };
        let memory = memory.clone();
        let index = self.process_index(memory.clone())?;
        self.ensure_native_process(index, memory, self.runtime.sequence())?;
        let process = &mut self.processes[index];
        let shader_cache = process
            .shaders
            .as_ref()
            .and_then(crate::shader_session::ProcessShaderSession::cache_handle);
        let prewarmer = process
            .shaders
            .as_ref()
            .and_then(crate::shader_session::ProcessShaderSession::prewarmer);
        let native = process.native.as_mut().unwrap();
        let (executor, _) = self.host_driver.as_mut().unwrap();
        action(
            executor.as_mut(),
            &mut crate::HostDriverContext {
                gal: &mut self.renderer_resources.gal,
                textures: &mut native.textures,
                compiler: &self.compiler,
                shader_cache,
                prewarmer,
                shader_saves: &mut native.programs.to_save,
                support: &mut self.renderer_resources.support_buffer,
                compute_support: &mut self.renderer_resources.compute_support_buffer,
            },
        )
        .map(Some)
        .map_err(|cause| ChannelError::HostDriver(crate::HostDriverFailure { cause }))
    }
    pub(super) fn gpu_ready(&self) -> Arc<jinnxd_kernel::GpuReady> {
        self.gpu_ready.clone()
    }
    pub(super) fn shared_compiler(&self) -> Arc<ComputeCompiler> {
        self.compiler.clone()
    }
    /// Every channel, the current one first.
    fn channels_mut(&mut self) -> impl Iterator<Item = &mut NativeChannel> {
        self.current
            .iter_mut()
            .map(|(_, channel)| &mut **channel)
            .chain(self.channels.values_mut().map(|channel| &mut **channel))
    }
    pub(super) fn set_sampler_anisotropy(&mut self, anisotropy: f32) -> Result<(), ChannelError> {
        if !anisotropy.is_finite() || (anisotropy != -1.0 && !(1.0..=16.0).contains(&anisotropy)) {
            return Err(ChannelError::Engine("sampler anisotropy policy"));
        }
        self.sampler_policy = anisotropy;
        for channel in self.channels_mut() {
            channel.resources.sampler_policy = anisotropy;
        }
        Ok(())
    }
    pub(super) fn render_scale(
        &mut self,
        memory: jinnxd_kernel::RetainedProcessMemory,
    ) -> Result<RenderScale, ChannelError> {
        let index = self.process_index(memory)?;
        Ok(self.processes[index].render_scale.clone())
    }
    /// The process's resources, added on its first use.
    pub(super) fn process_index(
        &mut self,
        memory: jinnxd_kernel::RetainedProcessMemory,
    ) -> Result<usize, ChannelError> {
        if let Some(index) = self
            .processes
            .iter()
            .position(|process| process.memory.same_memory_owner(&memory))
        {
            return Ok(index);
        }
        self.processes.try_reserve(1)?;
        self.processes.push(ProcessResources {
            memory,
            render_scale: RenderScale::default(),
            native: None,
            shaders: None,
        });
        Ok(self.processes.len() - 1)
    }
    pub(super) fn register_shader_session(
        &mut self,
        memory: jinnxd_kernel::RetainedProcessMemory,
        shaders: crate::shader_session::ProcessShaderSession,
    ) -> Result<(), ChannelError> {
        if !Arc::ptr_eq(shaders.compiler(), &self.compiler) {
            return Err(ChannelError::Engine("shader session compiler mismatch"));
        }
        let index = self.process_index(memory)?;
        let process = &mut self.processes[index];
        if process.native.is_some() || process.shaders.is_some() {
            return Err(ChannelError::Engine(
                "the process already has a shader session",
            ));
        }
        process.shaders = Some(shaders);
        Ok(())
    }
    pub(super) fn initialize_shader_cache(&mut self, stopped: impl Fn() -> bool) {
        for process in &mut self.processes {
            if let Some(shaders) = &mut process.shaders {
                shaders.initialize(&stopped);
            }
        }
        self.gpu_ready.set();
    }
    fn process_shader_cache_queue(&mut self) {
        for process in &mut self.processes {
            if let Some(shaders) = &mut process.shaders {
                shaders.process_on_gpu_thread();
            }
            if let Some(native) = &mut process.native {
                native.programs.process_shader_cache_queue();
            }
        }
    }
    /// Releases every channel and process cache while the renderer accepts
    /// commands.
    pub(super) fn retire_processes(&mut self) {
        let Self {
            processes,
            current,
            channels,
            ..
        } = self;
        let current = current.take().map(|(_, channel)| channel);
        for mut channel in current
            .into_iter()
            .chain(std::mem::take(channels).into_values())
        {
            release_channel_pools(processes, &mut channel);
        }
        for process in &mut self.processes {
            if let Some(native) = &mut process.native {
                native.programs.process_shader_cache_queue();
            }
            if let Some(shaders) = &mut process.shaders {
                shaders.cancel();
            }
            self.runtime.unregister_process(&process.memory);
            process.native = None;
        }
        self.host_sync.dispose();
        self.renderer_resources.dispose();
    }
    /// Shuts the processes' shader sessions down and drops the programs the
    /// shared compiler keeps for them, returning the first failure.
    pub(super) fn shut_down_shader_sessions(&mut self) -> Result<(), ChannelError> {
        let mut failure = None;
        for process in &mut self.processes {
            let Some(shaders) = &mut process.shaders else {
                continue;
            };
            if let Err(error) = shaders.shutdown() {
                failure.get_or_insert_with(|| native_error(error));
            }
            self.compiler
                .release_programs(shaders.cache_handle().as_ref());
        }
        failure.map_or(Ok(()), Err)
    }
    /// Creates the engines of channel `id`, before the front's first record
    /// for it.
    // Engine construction has large by-value temporaries. Keep its frame and
    // ownership clones on channel admission, outside ordinary method dispatch.
    #[cold]
    #[inline(never)]
    pub(super) fn open_channel(
        &mut self,
        id: ChannelId,
        context: &ChannelContext,
    ) -> Result<(), ChannelError> {
        let index = self.process_index(context.memory.clone())?;
        self.ensure_native_process(index, context.memory.clone(), context.sequence.clone())?;
        let process = &mut self.processes[index];
        let mut resources = crate::ChannelResources::new(
            self.renderer.clone(),
            context.memory.clone(),
            context.sequence.clone(),
            self.host_sync.clone(),
            self.settings.architecture,
            context.errors.clone(),
        );
        resources.sampler_policy = self.sampler_policy;
        // A process without a shader session persists nothing; its programs
        // must not reach the compiler's default cache of renderer programs.
        resources.set_shader_cache_handle(
            process
                .shaders
                .as_ref()
                .and_then(crate::shader_session::ProcessShaderSession::cache_handle),
        );
        let first = self.current.is_none() && self.channels.is_empty();
        let queue = if first || !self.renderer.device().has_compute_queue() {
            GpuQueue::Graphics
        } else {
            GpuQueue::Compute
        };
        let memory_manager = crate::ChannelMemoryManager::new(context.live_binding());
        let mut context = context.clone();
        context.release_order = self.release_order.clone();
        context.render_queue = queue;
        let channel = Box::new(NativeChannel {
            context,
            devices: Devices {
                architecture: self.settings.architecture,
                threed: ThreedEngine::new_initialized(self.settings.architecture),
                graphics: ThreedExecutor::default(),
                compute: ComputeClass::new(self.settings.architecture),
                compute_executor: ComputeExecutor::new(),
                inline: InlineEngine::new(self.settings.architecture),
                dma: DmaEngine::new(self.settings.architecture),
                twod: TwodEngine::new(self.settings.architecture),
                transfers: NativeTransferContext::new(self.settings.fast_2d_copy),
                create_sync_pending: false,
                host_conditional: false,
                macro_values: None,
            },
            timing: FrontEndTiming::default(),
            buffer_start: Mark::now(),
            resources,
            memory_manager,
            process: index,
        });
        self.channels.insert(id, channel);
        Ok(())
    }
    /// Applies one record of the front to the current channel's engines.
    #[inline]
    pub(super) fn apply(&mut self, record: Record<'_>) -> Result<(), ChannelError> {
        match record {
            Record::EnterChannel(id) => self.enter_channel(id),
            Record::CloseChannel(id) => self.close_channel(id),
            Record::BufferBegin => {
                let channel = current_channel(&mut self.current);
                // The front took the address space when it decoded the
                // buffer; a rebinding of a running channel between the two
                // would give the back the new one.
                channel.memory_manager.current();
                channel.buffer_start = Mark::now();
                channel.timing.begin_buffer(channel.buffer_start);
                Ok(())
            }
            Record::BufferPark => {
                let channel = current_channel(&mut self.current);
                channel
                    .timing
                    .park_buffer(channel.buffer_start, Mark::now());
                Ok(())
            }
            Record::BufferEnd => {
                self.classes().flush_ubo_dirty()?;
                end_buffer(current_channel(&mut self.current), &self.runtime);
                Ok(())
            }
            Record::Write {
                engine,
                offset,
                value,
            } => self.classes().write(engine, offset, value),
            Record::InlineData { engine, words } => self.classes().load_inline_data(engine, words),
            Record::UniformData(words) => self.classes().constant_buffer_update(words),
            Record::MacroArgument(argument) => {
                self.macro_arguments.push_back(argument);
                Ok(())
            }
            Record::MacroHle {
                target,
                index,
                kind,
                argument,
            } => {
                let Self {
                    current,
                    processes,
                    renderer_resources,
                    compiler,
                    macro_arguments,
                    ..
                } = self;
                native_classes(
                    current_channel(current),
                    processes,
                    renderer_resources,
                    compiler,
                )
                .macro_hle(target, index, kind, argument, macro_arguments)
            }
            Record::MacroEnd { target, index } => self.classes().macro_end(target, index),
            Record::SyncpointIncrement(id) => self.classes().syncpoint_increment(id),
            Record::WaitEnded(address) => {
                crate::channel::end_wait(&current_channel(&mut self.current).context);
                if let Some(scope) = self.wait_follow_scope(address) {
                    self.renderer
                        .follow_other_queue(scope)
                        .map_err(native_error)?;
                }
                Ok(())
            }
            Record::Semaphore(semaphore) => self.classes().semaphore(semaphore),
            Record::FetchSync => self.classes().fetch_sync(),
            Record::AcquireSync => self.classes().acquire_sync(),
            Record::DmaSync { read } => self.classes().dma_sync(read),
            Record::StoreSymbol { word, symbol } => self.classes().store_symbol(word, symbol),
            Record::SymbolicWrite {
                engine,
                offset,
                symbol,
            } => self.classes().symbolic_write(engine, offset, symbol),
        }
    }
    /// Publishes the work applied so far with a host sync, between records,
    /// for `Link::sync_applied`. Without a current channel, none was entered
    /// yet or the current one closed, which published its work.
    pub(super) fn sync_applied(&mut self) -> Result<(), ChannelError> {
        if self.current.is_none() {
            return Ok(());
        }
        self.classes().fetch_sync()
    }
    /// The current channel's classes for one record, or for a run of
    /// register writes.
    #[inline(always)]
    pub(super) fn classes(&mut self) -> NativeClasses<'_> {
        native_classes(
            current_channel(&mut self.current),
            &mut self.processes,
            &mut self.renderer_resources,
            &self.compiler,
        )
    }
    /// Gives the engines to channel `id`. The channel left completes the
    /// uniform updates a parked buffer keeps batched, as the end of the
    /// buffer would, so a channel that waits on the parked channel's earlier
    /// signals reads them from memory. A channel switch forces a full host
    /// state update.
    #[cold]
    #[inline(never)]
    fn enter_channel(&mut self, id: ChannelId) -> Result<(), ChannelError> {
        if let Some((previous, mut channel)) = self.current.take() {
            let left = native_classes(
                &mut channel,
                &mut self.processes,
                &mut self.renderer_resources,
                &self.compiler,
            )
            .flush_ubo_dirty();
            self.channels.insert(previous, channel);
            left?;
        }
        let mut channel = self
            .channels
            .remove(&id)
            .expect("the front opens a channel before entering it");
        // Channel switches dirty every state group, while shader-only
        // updates retain the ordinary buffer CPU coordinates already selected.
        // The channel left wrote the renderer's compute binding table too.
        channel.devices.graphics.force_state_update();
        channel.devices.compute_executor.forget_bindings();
        let queue = channel.context.render_queue;
        self.current = Some((id, channel));
        self.host_sync.shared().enter_channel_queue(queue);
        self.renderer.set_channel_queue(queue).map_err(native_error)
    }
    /// How much of the other render queue's work the current channel's
    /// ended wait follows: up to its last release for an acquire of a
    /// semaphore a channel of that queue wrote, all of it for a syncpoint
    /// wait or an untranslated semaphore address (none), which any of that
    /// queue's work may have ended.
    fn wait_follow_scope(&self, address: Option<u64>) -> Option<FollowScope> {
        let (_, channel) = self.current.as_ref()?;
        let order = self.release_order.as_ref()?;
        let Some(address) = address else {
            return Some(FollowScope::AllWork);
        };
        let other = channel.context.render_queue.other();
        order
            .written_by(address, other)
            .then_some(FollowScope::LastRelease)
    }
    /// Releases a destroyed channel's texture pools and engines. The
    /// current channel first publishes the work applied so far with a host
    /// sync, as `Record::FetchSync` does: until the next channel enters, a
    /// sync request finds no channel to create one through.
    #[cold]
    fn close_channel(&mut self, id: ChannelId) -> Result<(), ChannelError> {
        if self
            .current
            .as_ref()
            .is_some_and(|(current, _)| *current == id)
        {
            self.classes().fetch_sync()?;
        }
        let channel = match self.current.take_if(|(current, _)| *current == id) {
            Some((_, channel)) => Some(channel),
            None => self.channels.remove(&id),
        };
        if let Some(mut channel) = channel {
            release_channel_pools(&mut self.processes, &mut channel);
        }
        Ok(())
    }
    /// Copies the current channel's 3D and 2D registers for the front's
    /// mirror, which takes the registers macros read from them and checks
    /// itself against them in debug builds.
    #[cold]
    pub(super) fn share_registers(&self, shared: &mut SharedRegisters) {
        let (_, channel) = self
            .current
            .as_ref()
            .expect("the front enters a channel before its macros");
        shared.threed.copy_from(channel.devices.threed.registers());
        shared.twod.copy_from(channel.devices.twod.registers());
    }
    /// The current channel's compute register at `offset`, a register
    /// offset below the macro methods, for a compute macro's `STATE` read.
    /// A symbolic register is read back from its home.
    #[cold]
    pub(super) fn compute_register(&self, offset: u32) -> Result<u32, ChannelError> {
        let (_, channel) = self
            .current
            .as_ref()
            .expect("the front enters a channel before its macros");
        let devices = &channel.devices;
        if let Some(home) = devices.compute.symbolic_home(offset) {
            let values = devices
                .macro_values
                .as_ref()
                .expect("a symbolic register's home was written");
            return values
                .read(&self.renderer_resources.gal, home)
                .map_err(engine_error);
        }
        Ok(devices
            .compute
            .registers()
            .read(offset)
            .expect("the front reads compute registers below the macro methods"))
    }
    /// The value of the current channel's symbolic data RAM word `word`,
    /// read back from its home once the GPU wrote it.
    #[cold]
    pub(super) fn data_ram_value(&self, word: u16) -> Result<u32, ChannelError> {
        let (_, channel) = self
            .current
            .as_ref()
            .expect("the front enters a channel before its macros");
        channel
            .devices
            .macro_values
            .as_ref()
            .expect("a symbolic data RAM word's home was written")
            .read(
                &self.renderer_resources.gal,
                crate::macro_values::Home::DataRam(word),
            )
            .map_err(engine_error)
    }
    /// Starts a dispatch pass: advances the shader cache queue and starts
    /// the renderer's frame.
    pub(super) fn begin_pass(&mut self) -> Result<(), ChannelError> {
        self.process_shader_cache_queue();
        self.renderer.pre_frame().map_err(native_error)
    }
}

/// The channel that records apply to.
#[inline(always)]
fn current_channel(current: &mut Option<(ChannelId, Box<NativeChannel>)>) -> &mut NativeChannel {
    let (_, channel) = current
        .as_mut()
        .expect("the front enters a channel before its records");
    channel
}

/// Ends the current buffer's timing and logs its report, if any.
#[inline]
fn end_buffer(channel: &mut NativeChannel, runtime: &GpuRuntime) {
    let end = Mark::now();
    let id = channel.context.id;
    let report = channel.timing.end_buffer(
        channel.buffer_start,
        end,
        || runtime.runnable_for_other_channels(id),
        || log::log_enabled!(target: "Gpu", log::Level::Debug),
    );
    if let Some(report) = report {
        report.log(id);
    }
}
