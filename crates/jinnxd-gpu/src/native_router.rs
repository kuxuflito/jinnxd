//! GPU emulation connects acknowledged guest methods to native engine consumers.
mod back;
mod compute_qmds;
mod front;
mod front_end_timing;
mod host_writes;
mod macro_symbols;
mod mirror;
mod presentation;
mod record;
mod ring;
use crate::report_semaphore::{
    Operation, ReportSemaphore, SemaphoreClass, Source, Structure, UNCOUNTED_VALUE, report_bytes,
    reset_counter,
};
use crate::*;
use back::Back;
use front::Front;
use front_end_timing::{FrontEndTiming, Mark};
use jinnxd_common::statistics::{FifoThread, PerformanceStatistics};
use jinnxd_memory::MemoryRange;
use jinnxd_vulkan::{compute::ComputeCompiler, graphics::CounterKind};
use ring::Link;
use std::{collections::BTreeMap, sync::Arc};

/// Guest command and compute instruction architecture fixed for an executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArchitecture {
    Maxwell,
    Ampere,
}

impl GpuArchitecture {
    /// The instruction set of the architecture's shader programs.
    pub(crate) fn shader_isa(self) -> jinnxd_shader::ShaderIsa {
        match self {
            Self::Maxwell => jinnxd_shader::ShaderIsa::Maxwell,
            Self::Ampere => jinnxd_shader::ShaderIsa::Ampere,
        }
    }
    /// The order of segments in the architecture's block-linear GOBs.
    pub(crate) fn gob_arrangement(self) -> jinnxd_texture::GobArrangement {
        match self {
            Self::Maxwell => jinnxd_texture::GobArrangement::Tegra,
            Self::Ampere => jinnxd_texture::GobArrangement::Turing,
        }
    }
}

/// Effective engine policy supplied by the runtime owner. Configuration-file
/// loading belongs to application startup; these values govern native callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEngineSettings {
    pub architecture: GpuArchitecture,
    pub fast_2d_copy: bool,
    pub macro_jit: bool,
    pub macro_hle: bool,
    pub cache_budgets: crate::CacheBudgetSettings,
    pub texture_conversion: TextureConversion,
}
impl Default for NativeEngineSettings {
    fn default() -> Self {
        Self {
            architecture: GpuArchitecture::Maxwell,
            fast_2d_copy: true,
            macro_jit: true,
            macro_hle: true,
            cache_budgets: Default::default(),
            texture_conversion: TextureConversion {
                recompression: false,
                gpu_astc_conversion: true,
            },
        }
    }
}

/// How textures in formats the host cannot sample are converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureConversion {
    /// Converts ASTC to BC7 instead of RGBA8.
    pub recompression: bool,
    /// ASTC converts in compute passes on the render thread instead of on
    /// the CPU.
    pub gpu_astc_conversion: bool,
}

struct ProcessResources {
    memory: jinnxd_kernel::RetainedProcessMemory,
    render_scale: RenderScale,
    native: Option<NativeProcessResources>,
    shaders: Option<crate::shader_session::ProcessShaderSession>,
}
struct NativeProcessResources {
    /// Buffer cache modified only by the GPU back.
    buffers: crate::BufferCache,
    /// Texture cache owned by the GPU back.
    textures: crate::TextureCache,
    programs: crate::physical_memory::ShaderPrograms,
    /// The process's waiting QMDs, which any of its channels may change.
    qmds: crate::compute_schedule::QmdScheduler,
}
struct Devices {
    architecture: GpuArchitecture,
    threed: ThreedEngine,
    graphics: ThreedExecutor,
    compute: ComputeClass,
    compute_executor: ComputeExecutor,
    inline: InlineEngine,
    dma: DmaEngine,
    twod: TwodEngine,
    transfers: NativeTransferContext,
    create_sync_pending: bool,
    host_conditional: bool,
    /// The homes of the channel's symbolic macro values, created when the
    /// first one reaches the back.
    macro_values: Option<crate::macro_values::MacroValues>,
}
/// A channel's engines and resources on the GPU back.
struct NativeChannel {
    resources: crate::ChannelResources,
    memory_manager: crate::ChannelMemoryManager,
    /// The channel's entry in the back's processes, which stay in place.
    process: usize,
    context: ChannelContext,
    devices: Devices,
    timing: FrontEndTiming,
    /// When the channel's current buffer began.
    buffer_start: Mark,
}
/// Releases the channel's texture-pool references in its process cache.
fn release_channel_pools(processes: &mut [ProcessResources], channel: &mut NativeChannel) {
    if let Some(native) = &mut processes[channel.process].native {
        channel.resources.pools.dispose(&mut native.textures);
    }
}
/// A guest's GPU executor before its threads start: the front decodes
/// command buffers and runs macros, and the back runs their engine work.
/// `split` gives each half to its thread, with the ring of records between
/// them.
/// Mutable guest resources stay on the GPU emulation owner. Only cache
/// notification metadata is shared with NV; tracked access never holds an
/// outer cache mutex.
pub struct NativeEngineExecutor {
    front: Front,
    back: Back,
}
// SAFETY: all owner-only cache, query and sync views are private to this
// executor's graph. Public access needs &mut self and exposes no owner alias;
// shared callbacks retain only the thread-safe resource projections. Moving
// the executor transfers that entire graph before another operation can run.
// Each process's nonclone resource writer/token and private precise registrations
// move with all its dirty owners. No public method lends/extracts any of them;
// external memory views cannot enter precise dispatch or recover its callbacks.
// Retirement unregisters those callbacks before releasing the unique claim.
// This is ownership exclusion, independent of an OS thread identity.
unsafe impl Send for NativeEngineExecutor {}

impl NativeEngineExecutor {
    /// The GPU executor of the runtime whose queue `queue` consumes.
    pub fn new_with_settings(
        mut queue: QueueOwner,
        gal: jinnxd_vulkan::gal::GalProducer,
        compiler: Arc<ComputeCompiler>,
        settings: NativeEngineSettings,
    ) -> Result<Self, ChannelError> {
        if compiler
            .native_device()
            .is_none_or(|device| !Arc::ptr_eq(device, gal.device()))
        {
            return Err(ChannelError::Engine("renderer/compiler device mismatch"));
        }
        queue.bind_counter_renderer(&gal)?;
        // Only Ampere programs reach memory through device addresses.
        if settings.architecture == GpuArchitecture::Ampere {
            gal.address_guest_buffers()
                .map_err(|error| ChannelError::Backend(Box::new(error)))?;
        }
        let macros = front::MacroSettings {
            jit: settings.macro_jit,
            hle: settings.macro_hle,
            indirect_count: gal.device().capabilities().draw_indirect_count,
            gpu_group_counts: crate::compute::dispatches_any_group_counts(gal.device()),
        };
        let runtime = queue.runtime();
        Ok(Self {
            front: Front::new(queue, macros, settings.architecture),
            back: Back::new(runtime, gal, compiler, settings),
        })
    }
    /// Readiness event guest threads wait on before running guest code.
    pub fn gpu_ready(&self) -> Arc<jinnxd_kernel::GpuReady> {
        self.back.gpu_ready()
    }
    pub fn shared_compiler(&self) -> Arc<ComputeCompiler> {
        self.back.shared_compiler()
    }
    /// The sampler anisotropy policy applies to existing and future channels.
    pub fn set_sampler_anisotropy(&mut self, anisotropy: f32) -> Result<(), ChannelError> {
        self.back.set_sampler_anisotropy(anisotropy)
    }
    /// The process's render scale. Launch configuration can arrive before the
    /// process's first native channel; every channel sharing this memory owner
    /// reads it.
    pub fn render_scale(
        &mut self,
        memory: jinnxd_kernel::RetainedProcessMemory,
    ) -> Result<RenderScale, ChannelError> {
        self.back.render_scale(memory)
    }
    /// Cache policy is fixed at process registration, before its first native
    /// consumer. Program captures retain that session through worker admission.
    pub fn register_shader_session(
        &mut self,
        memory: jinnxd_kernel::RetainedProcessMemory,
        shaders: crate::shader_session::ProcessShaderSession,
    ) -> Result<(), ChannelError> {
        self.back.register_shader_session(memory, shaders)
    }
    /// The front for `GPU.MainThread` and the back for `GPU.Back`, joined
    /// by a new ring.
    pub fn split(self) -> (GpuFront, GpuBack) {
        let (link, reader) = ring::ring(
            threed_registers::initialized(),
            TwodEngine::initial_registers(),
            self.back.runtime.host_driver_wake(),
        );
        (
            GpuFront {
                front: self.front,
                link,
            },
            GpuBack {
                back: self.back,
                reader,
                ending: None,
            },
        )
    }
}

/// The GPU front on `GPU.MainThread`: it decodes command buffers and runs
/// macros, and hands their engine work and the frames to present to the
/// back.
pub struct GpuFront {
    front: Front,
    link: Link,
}

impl GpuFront {
    pub fn runtime(&self) -> &GpuRuntime {
        self.front.runtime()
    }
    /// Runs queued buffers until empty, interrupted or failed, then retires
    /// destroyed channels. The back applies the records on its own thread;
    /// an error of the back fails a later dispatch.
    pub fn dispatch_calls(&mut self) -> Result<(), ChannelError> {
        self.front.dispatch(&mut self.link)
    }
    /// Lets the back present `frame` after the records dispatched before.
    pub fn present(&mut self, frame: DisplayFrame) -> Result<(), ChannelError> {
        self.link.present(frame)
    }
    /// Tells the back that the front dispatches nothing more.
    pub fn stop(&mut self) {
        self.link.stop();
    }
    /// Ends this guest's front: the queue stops, the counter consumers end
    /// and the front's state goes. The back then releases its resources.
    pub fn retire(self) {
        let Self {
            mut front,
            mut link,
        } = self;
        front.runtime().shutdown();
        front.retire();
        drop(front);
        link.retire();
    }
    /// Ends the ring without retiring and leaks the front's state, which a
    /// panic may have left inconsistent.
    pub fn abandon(self) {
        let Self { front, link } = self;
        std::mem::forget(front);
        drop(link);
    }
}

/// The GPU back on `GPU.Back`: every channel's engines and resources, every
/// process's caches and the GAL producer. It applies the front's records in
/// order.
pub struct GpuBack {
    back: Back,
    reader: ring::Reader,
    /// How applying the front's records ended, once it did.
    ending: Option<ring::Ending>,
}
// SAFETY: as for `NativeEngineExecutor`: the back's part of the executor's
// graph moves whole, and no part of it is shared with the front.
unsafe impl Send for GpuBack {}

impl GpuBack {
    pub fn renderer(&self) -> &jinnxd_vulkan::gal::ThreadedRenderer {
        &self.back.renderer
    }
    /// Initializes process shader caches before command execution. `stopped`
    /// can interrupt loading; readiness is signalled after the loop.
    pub fn initialize_shader_cache(&mut self, stopped: impl Fn() -> bool) {
        self.back.initialize_shader_cache(stopped);
    }
    /// Applies the front's records until the front stops or ends the ring,
    /// recording in `statistics` the time spent applying them.
    pub fn run(&mut self, statistics: &PerformanceStatistics) -> Result<(), ChannelError> {
        statistics.record_fifo_start(FifoThread::Back);
        let ending = self.reader.apply(&mut self.back, statistics);
        statistics.record_fifo_end(FifoThread::Back);
        self.ending = Some(ending?);
        Ok(())
    }
    /// Applies nothing more: the front's next dispatch fails.
    pub fn fail(&mut self) {
        self.reader.fail();
    }
    /// Waits, applying nothing, until the front stops or ends the ring, then releases the
    /// display frames the back still holds: the back holds none once the front dispatches
    /// nothing more.
    pub fn wait_for_stop(&mut self) {
        if self.ending.is_none() {
            self.ending = Some(self.reader.discard_until_stop());
        }
        self.back.release_pending_frames();
    }
    /// Waits, applying nothing, until the front retires; false when it ended
    /// the ring without retiring.
    pub fn wait_for_retirement(&mut self) -> bool {
        self.wait_for_stop();
        if self.ending == Some(ring::Ending::Stopped) {
            self.ending = Some(self.reader.discard_until_retirement());
        }
        self.ending == Some(ring::Ending::Retired)
    }
    /// Releases every process cache and resource while the renderer accepts
    /// commands, and ends this guest's shader sessions. The renderer and the
    /// shared compiler stay open: the renderer's owner closes them, or a
    /// persistent frontend keeps them for its next guest. Dropping the
    /// back's GAL producer lets the renderer's owner retire it on its render
    /// loop. If cleanup panics, the back's state is leaked because dropping
    /// partially released caches can panic again during unwinding.
    pub fn retire(self) -> Result<(), ChannelError> {
        let mut back = std::mem::ManuallyDrop::new(self.back);
        back.retire_processes();
        let result = back.shut_down_shader_sessions();
        drop(std::mem::ManuallyDrop::into_inner(back));
        result
    }
    /// Ends the ring and leaks the back's state, which a panic may have left
    /// inconsistent or a renderer nobody drains may still need.
    pub fn abandon(self) {
        let Self { back, reader, .. } = self;
        std::mem::forget(back);
        drop(reader);
    }
}
/// The channel's classes for one record.
fn native_classes<'a>(
    channel: &'a mut NativeChannel,
    processes: &'a mut Vec<ProcessResources>,
    renderer_resources: &'a mut crate::support_buffer::RendererResources,
    compiler: &'a ComputeCompiler,
) -> NativeClasses<'a> {
    let NativeChannel {
        resources,
        memory_manager,
        process,
        context,
        devices,
        timing,
        buffer_start: _,
    } = channel;
    NativeClasses {
        process: *process,
        context,
        resources,
        maps: memory_manager.maps(),
        devices,
        timing,
        processes,
        renderer_resources,
        compiler,
    }
}
/// A channel's engines and resources borrowed for one record.
pub(crate) struct NativeClasses<'a> {
    process: usize,
    context: &'a ChannelContext,
    resources: &'a mut crate::ChannelResources,
    maps: &'a GpuAddressSpace,
    devices: &'a mut Devices,
    timing: &'a mut FrontEndTiming,
    processes: &'a mut Vec<ProcessResources>,
    renderer_resources: &'a mut crate::support_buffer::RendererResources,
    compiler: &'a ComputeCompiler,
}
/// What one class method reaches: its channel's engines and resources.
struct ClassContext<'a> {
    context: &'a ChannelContext,
    devices: &'a mut Devices,
    resources: GuestResources<'a>,
    compiler: &'a ComputeCompiler,
    qmds: &'a mut crate::compute_schedule::QmdScheduler,
}
impl NativeClasses<'_> {
    /// Runs one class method on the channel's engines, timing it when the
    /// channel's methods are timed.
    #[inline(always)]
    fn method(
        &mut self,
        failure: impl Fn() -> MethodContext,
        body: impl FnOnce(ClassContext<'_>) -> Result<(), ThreedError>,
    ) -> Result<(), ChannelError> {
        let start = self.timing.method_start();
        let (before, rest) = self.processes.split_at_mut(self.process);
        let (process, after) = rest.split_first_mut().unwrap();
        let mut others = ProcessBufferCaches { before, after };
        let process = process.native.as_mut().unwrap();
        let result = body(ClassContext {
            context: self.context,
            devices: self.devices,
            resources: GuestResources::new(
                self.resources,
                self.maps,
                (&mut process.buffers, &mut process.textures),
                &mut process.programs,
                self.renderer_resources,
                &mut others,
            ),
            compiler: self.compiler,
            qmds: &mut process.qmds,
        });
        if let Some(start) = start {
            self.timing.method_end(start, Mark::now(), failure());
        }
        result.map_err(|error| method_error(failure, error))
    }
}
/// A class method's failure, with the method it ran.
#[cold]
#[inline(never)]
fn method_error(failure: impl Fn() -> MethodContext, error: ThreedError) -> ChannelError {
    ChannelError::Backend(Box::new(ChannelFailure {
        action: FailureContext::Method(failure()),
        error: Box::new(error),
    }))
}
impl NativeClasses<'_> {
    #[inline]
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        let failure = || MethodContext::write(engine, byte_offset);
        match engine {
            // Store the register before running its callback with channel
            // resources. Switch 2 methods pass the Ampere class's admission.
            Engine::Threed => {
                let threed = &mut self.devices.threed;
                let written = match self.devices.architecture {
                    GpuArchitecture::Maxwell => threed.write_register(byte_offset, value),
                    GpuArchitecture::Ampere => threed.write_ampere_register(byte_offset, value),
                };
                match written {
                    Ok(None) => Ok(()),
                    Ok(Some(callback)) => self.method(failure, |c| threed_callback(c, callback)),
                    Err(error) => Err(method_error(failure, error)),
                }
            }
            Engine::Compute => self.method(failure, |c| compute_write(c, byte_offset, value)),
            Engine::Fifo => self.method(failure, |c| fifo_write(c, byte_offset, value)),
            Engine::InlineToMemory | Engine::Twod | Engine::Dma => {
                self.method(failure, |c| transfer_write(c, engine, byte_offset, value))
            }
        }
    }
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::data("inline data", engine, words.len()),
            |c| load_inline_data(c, engine, words),
        )
    }
    /// A macro's `DWRITE` of a symbolic value to data RAM word `word`.
    fn store_symbol(&mut self, word: u16, symbol: MacroSymbol) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::named("macro data RAM store"),
            |c| macro_symbols::store(c, word, symbol),
        )
    }
    /// A macro's write of a symbolic value; only the compute class receives
    /// them.
    fn symbolic_write(
        &mut self,
        engine: Engine,
        offset: u32,
        symbol: MacroSymbol,
    ) -> Result<(), ChannelError> {
        let failure = || MethodContext::write(engine, offset);
        if engine != Engine::Compute {
            return Err(method_error(
                failure,
                ThreedError::Invalid("a symbolic write outside the compute class"),
            ));
        }
        self.method(failure, |c| macro_symbols::write(c, offset, symbol))
    }
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::data("uniform buffer data", Engine::Threed, words.len()),
            |mut c| {
                let (threed, graphics, mut effects) = c.devices.threed_parts(c.context);
                let mut backend =
                    graphics.backend(c.resources.reborrow(), c.compiler, &mut effects);
                threed.update_uniform(words, &mut backend)
            },
        )
    }
    // Inlined: it runs at the end of every buffer.
    #[inline(always)]
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::named("uniform buffer flush"),
            |mut c| {
                flush(
                    c.devices,
                    c.context,
                    &mut c.resources,
                    c.compiler,
                    Batched::Uniforms,
                )
            },
        )
    }
    /// Runs a recognized macro with its queued arguments.
    fn macro_hle(
        &mut self,
        target: Engine,
        index: u8,
        kind: KnownMacro,
        argument: u32,
        arguments: &mut std::collections::VecDeque<MacroArgument>,
    ) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::macro_index(target, index),
            |c| run_hle(c, target, kind, argument, arguments),
        )
    }
    /// Issues the draws a macro deferred.
    fn macro_end(&mut self, target: Engine, index: u8) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::macro_index(target, index),
            |mut c| {
                flush(
                    c.devices,
                    c.context,
                    &mut c.resources,
                    c.compiler,
                    Batched::Draws,
                )
            },
        )
    }
    fn syncpoint_increment(&mut self, id: u32) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::write(Engine::Fifo, 0x74),
            |mut c| {
                refresh_modified_textures(c.devices, &mut c.resources)?;
                c.resources.apply_address_writes()?;
                c.resources
                    .create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT)
                    .map(drop)
            },
        )?;
        let held = crate::channel::increment_syncpoint(self.context, id)?;
        self.publish_held_signal(held)
    }
    /// Publishes the work before a command fetch that may read what it
    /// wrote, as a syncpoint increment does: the modified textures are
    /// refreshed, and a strict host sync with the syncpoint actions, which
    /// modified textures wait for, lets the fetch's tracked read wait for
    /// that work on the host GPU and write back what it wrote.
    fn fetch_sync(&mut self) -> Result<(), ChannelError> {
        self.publishing_sync("command fetch sync", HostSyncFlags::STRICT_SYNCPOINT)
    }
    /// Publishes the work before a semaphore acquire whose value did not
    /// meet it, as `fetch_sync` does for the acquire's repeated read, and
    /// leaves the recording open. The guest ordered the work after the
    /// acquire behind the work whose release it waits for; the sync keeps
    /// that order on the host GPU with a barrier in place of a submission,
    /// and whatever waits for the sync has the recording submitted.
    fn acquire_sync(&mut self) -> Result<(), ChannelError> {
        self.publishing_sync("semaphore acquire sync", HostSyncFlags::ORDERED_SYNCPOINT)
    }
    /// Refreshes the modified textures, applies the stores through device
    /// addresses, which the tracked read must see, and creates a host sync
    /// of `flags` with the syncpoint actions.
    fn publishing_sync(
        &mut self,
        kind: &'static str,
        flags: HostSyncFlags,
    ) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::named(kind),
            |mut c| {
                refresh_modified_textures(c.devices, &mut c.resources)?;
                c.resources.apply_address_writes()?;
                c.resources.create_host_sync_if_needed(flags).map(drop)
            },
        )
    }
    /// Publishes the work before a macro DMA method, which reads or writes
    /// guest memory on the front: the deferred draws and uniform updates are
    /// issued, the pending query copies are submitted when a report may
    /// write the range `read` reads, or for a write, and the stores through
    /// device addresses are applied. A non-strict host sync
    /// publishes every memory callback; the DMA's tracked range requests
    /// submission and waits only when it reaches GPU writes. Counter reads
    /// can then wait for the reports before them.
    fn dma_sync(&mut self, read: Option<MemoryRange>) -> Result<(), ChannelError> {
        self.method(
            || MethodContext::named("macro DMA sync"),
            |mut c| {
                flush(
                    c.devices,
                    c.context,
                    &mut c.resources,
                    c.compiler,
                    Batched::DrawsAndUniforms,
                )?;
                // The front waits for the reports in a read range, which
                // complete once their copies are submitted.
                if read.is_none_or(|read| {
                    c.context.reports.pending_in(
                        &c.context.current_address_space(),
                        read.address,
                        read.size,
                    )
                }) {
                    c.resources
                        .renderer_resources
                        .gal
                        .flush_pending_query()
                        .map_err(ThreedError::backend)?;
                }
                refresh_modified_textures(c.devices, &mut c.resources)?;
                c.resources.apply_address_writes()?;
                c.resources
                    .create_host_sync_if_needed(HostSyncFlags::SYNCPOINT)
                    .map(drop)
            },
        )
    }
    fn semaphore(&mut self, semaphore: crate::channel::FifoSemaphore) -> Result<(), ChannelError> {
        if matches!(semaphore, crate::channel::FifoSemaphore::Release { .. })
            && semaphore.waits_for_idle()
        {
            self.method(
                || MethodContext::named("semaphore wait for idle"),
                |mut c| {
                    flush(
                        c.devices,
                        c.context,
                        &mut c.resources,
                        c.compiler,
                        Batched::DrawsAndUniforms,
                    )?;
                    refresh_modified_textures(c.devices, &mut c.resources)?;
                    let sync = c
                        .resources
                        .create_host_sync_if_needed(
                            HostSyncFlags::FORCE | HostSyncFlags::STRICT_SYNCPOINT,
                        )?
                        .expect("a forced host sync is always created");
                    c.resources
                        .renderer_resources
                        .gal
                        .wait_sync(sync)
                        .map_err(ThreedError::backend)
                },
            )?;
        }
        self.method(
            || MethodContext::named("semaphore address writes"),
            |mut c| c.resources.apply_address_writes(),
        )?;
        let held = crate::channel::run_semaphore(self.context, semaphore)?;
        self.publish_held_signal(held)
    }
    /// Publishes the work before a FIFO signal held behind counter reports
    /// (`signal_after_counters`).
    fn publish_held_signal(&mut self, held: bool) -> Result<(), ChannelError> {
        if !held {
            return Ok(());
        }
        self.method(
            || MethodContext::named("host sync"),
            |mut c| create_held_signal_sync(&mut c.resources),
        )
    }
}
/// A class method: kind, engine, method and the command word's GPU address
/// where the class receives it. Built when the method fails or is timed.
#[derive(Clone, Copy)]
struct MethodContext {
    kind: &'static str,
    engine: Option<Engine>,
    method: Option<u32>,
    macro_index: Option<u8>,
    words: usize,
    source_address: Option<u64>,
}
impl MethodContext {
    fn named(kind: &'static str) -> Self {
        Self {
            kind,
            engine: None,
            method: None,
            macro_index: None,
            words: 0,
            source_address: None,
        }
    }
    fn write(engine: Engine, byte_offset: u32) -> Self {
        Self {
            engine: Some(engine),
            method: Some(byte_offset / 4),
            ..Self::named("method write")
        }
    }
    fn data(kind: &'static str, engine: Engine, words: usize) -> Self {
        Self {
            engine: Some(engine),
            words,
            ..Self::named(kind)
        }
    }
    fn call_macro(call: &MacroCall) -> Self {
        Self {
            source_address: Some(call.gpu_va),
            ..Self::macro_index(call.engine, call.index)
        }
    }
    fn macro_index(engine: Engine, index: u8) -> Self {
        Self {
            engine: Some(engine),
            macro_index: Some(index),
            ..Self::named("macro")
        }
    }
}
impl std::fmt::Debug for MethodContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Hexadecimal offsets and addresses match register and memory notation.
        write!(
            f,
            "MethodContext {{ kind: {:?}, engine: {:?}",
            self.kind, self.engine
        )?;
        if let Some(method) = self.method {
            write!(f, ", method: {method:#x}")?;
        }
        if let Some(index) = self.macro_index {
            write!(f, ", macro_index: {index}")?;
        }
        if self.words != 0 {
            write!(f, ", words: {}", self.words)?;
        }
        if let Some(address) = self.source_address {
            write!(f, ", source_address: {address:#x}")?;
        }
        f.write_str(" }")
    }
}
/// A failed class method with its context and the error's complete source
/// chain. Debug prints each layer's Display, which names the error type's
/// meaning (for example GPU versus guest CPU addresses) where the bare Debug
/// of a boxed error does not.
#[derive(Clone, Copy, Debug)]
enum FailureContext {
    Method(MethodContext),
    Site(&'static str),
}
struct ChannelFailure {
    action: FailureContext,
    error: Box<dyn std::error::Error + Send + Sync>,
}
impl std::fmt::Debug for ChannelFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut chain = Vec::new();
        let mut current: Option<&(dyn std::error::Error + 'static)> = Some(self.error.as_ref());
        while let Some(error) = current {
            chain.push(error.to_string());
            current = error.source();
        }
        f.debug_struct("ChannelFailure")
            .field("action", &self.action)
            .field("error", &self.error)
            .field("chain", &chain)
            .finish()
    }
}
impl std::fmt::Display for ChannelFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.action {
            FailureContext::Method(method) => write!(f, "{} failed: {}", method.kind, self.error),
            FailureContext::Site(site) => write!(f, "{site} failed: {}", self.error),
        }
    }
}
impl std::error::Error for ChannelFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error.as_ref())
    }
}
fn engine_error(error: impl std::error::Error + Send + Sync + 'static) -> ChannelError {
    ChannelError::Backend(Box::new(error))
}
/// An engine failure outside a class method, named by its executor site, with
/// the error's source chain.
fn engine_failure<E: std::error::Error + Send + Sync + 'static>(
    site: &'static str,
) -> impl FnOnce(E) -> ChannelError {
    move |error| {
        ChannelError::Backend(Box::new(ChannelFailure {
            action: FailureContext::Site(site),
            error: Box::new(error),
        }))
    }
}
fn native_error(error: jinnxd_vulkan::Error) -> ChannelError {
    engine_error(error)
}
fn transfer_error(error: TransferError) -> ThreedError {
    ThreedError::backend(error)
}
fn embedded_inline(state: &RegisterState) -> Result<[u32; 12], ThreedError> {
    let mut registers = [0; 12];
    for (index, value) in registers.iter_mut().enumerate() {
        *value = state.read(0x180 + index as u32 * 4)?;
    }
    Ok(registers)
}
/// The caches of the processes other than the method's own.
struct ProcessBufferCaches<'a> {
    before: &'a mut [ProcessResources],
    after: &'a mut [ProcessResources],
}
impl crate::buffers::BufferCaches for ProcessBufferCaches<'_> {
    /// Notifies the buffer's owning process cache. Referenced buffers run
    /// pre-actions before retirement drops their cache references.
    fn buffer_backing_changed(
        &mut self,
        gal: &mut jinnxd_vulkan::gal::GalProducer,
        buffer: &crate::buffers::Buffer,
    ) -> Result<(), crate::BufferCacheError> {
        self.before
            .iter_mut()
            .chain(self.after.iter_mut())
            .filter_map(|process| process.native.as_mut())
            .find(|native| native.buffers.owns(buffer))
            .expect("a referenced buffer's process keeps its cache")
            .buffers
            .buffer_backing_changed(gal, buffer)
    }
}
impl crate::guest_resources::ProcessCaches for ProcessBufferCaches<'_> {
    /// The cache of the process whose textures `context` serves; `None`
    /// once the executor retired it.
    fn texture_cache(
        &mut self,
        context: &crate::image::TextureContext,
    ) -> Option<&mut crate::TextureCache> {
        self.before
            .iter_mut()
            .chain(self.after.iter_mut())
            .filter_map(|process| process.native.as_mut())
            .map(|native| &mut native.textures)
            .find(|textures| std::ptr::eq(Arc::as_ptr(textures.context()), context))
    }
}
fn barrier(
    resources: &mut GuestResources,
    kind: jinnxd_vulkan::graphics::GuestBarrier,
) -> Result<(), ThreedError> {
    resources.submit(|renderer| match kind {
        jinnxd_vulkan::graphics::GuestBarrier::All => renderer.pipeline().barrier(),
        jinnxd_vulkan::graphics::GuestBarrier::Texture => renderer.pipeline().texture_barrier(),
        jinnxd_vulkan::graphics::GuestBarrier::CommandBuffer => {
            renderer.pipeline().command_buffer_barrier()
        }
    })
}

/// The 3D engine's batched work a class method completes.
#[derive(Clone, Copy)]
enum Batched {
    /// Pending draws.
    Draws,
    /// Pending uniform uploads.
    Uniforms,
    /// Pending draws and uniform uploads.
    DrawsAndUniforms,
}
fn flush(
    devices: &mut Devices,
    context: &ChannelContext,
    resources: &mut GuestResources,
    compiler: &ComputeCompiler,
    batched: Batched,
) -> Result<(), ThreedError> {
    let (threed, graphics, mut effects) = devices.threed_parts(context);
    let mut backend = graphics.backend(resources.reborrow(), compiler, &mut effects);
    match batched {
        Batched::Draws => threed.flush_deferred_draws(&mut backend),
        Batched::Uniforms => threed.flush_uniform_updates(&mut backend),
        Batched::DrawsAndUniforms => threed.flush(&mut backend),
    }
}
fn refresh_modified_textures(
    devices: &mut Devices,
    resources: &mut GuestResources,
) -> Result<(), ThreedError> {
    devices.graphics.refresh_modified_textures(resources)
}

/// Runs a 3D register callback with its channel resources and effects.
fn threed_callback(
    c: ClassContext<'_>,
    callback: crate::threed::Callback,
) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        ..
    } = c;
    let (threed, graphics, mut effects) = devices.threed_parts(context);
    let mut backend = graphics.backend(resources.reborrow(), compiler, &mut effects);
    threed.run_callback(callback, &mut backend)
}
/// Stores a compute register and runs its launch or inline transfer callback.
fn compute_write(c: ClassContext<'_>, byte_offset: u32, value: u32) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        qmds,
    } = c;
    let resources = &mut resources;
    match devices
        .compute
        .write(byte_offset, value)
        .map_err(ThreedError::backend)?
    {
        ComputeMethod::Dispatch => {
            let qmd = devices.compute.read_qmd(
                devices.compute.qmd_address(),
                resources,
                crate::compute::QmdTracking::Untracked,
            )?;
            compute_dispatch(
                devices,
                &qmd,
                crate::compute::GroupCounts::Qmd,
                context,
                resources,
                compiler,
            )
        }
        ComputeMethod::Qmd(action) => {
            let address = devices.compute.qmd_address();
            compute_qmds::apply(
                compute_qmds::Channel {
                    devices,
                    context,
                    resources,
                    compiler,
                },
                qmds,
                address,
                action,
            )
        }
        ComputeMethod::InlineDma(flags) => compute_inline_launch(devices, flags),
        ComputeMethod::InlineData(value) => compute_inline_data(devices, context, resources, value),
        ComputeMethod::ReportSemaphore(value) => {
            let registers = devices.compute.registers();
            let (address, payload) = (
                registers.address(0x1b00)?,
                u64::from(registers.read(0x1b08)?),
            );
            issue_before_semaphore(devices, context, resources, compiler, address)?;
            class_semaphore(
                context,
                resources,
                byte_offset,
                value,
                ReportSemaphore::decode_compute(value),
                address,
                payload,
            )
        }
        ComputeMethod::ReportSemaphoreExecute(value) => {
            let registers = devices.compute.registers();
            let (address, payload) = (execute_address(registers)?, execute_payload(registers)?);
            issue_before_semaphore(devices, context, resources, compiler, address)?;
            class_semaphore(
                context,
                resources,
                byte_offset,
                value,
                ReportSemaphore::decode_execute(value, SemaphoreClass::Compute),
                address,
                payload,
            )
        }
        ComputeMethod::InlineQmd => compute_qmds::load_inline(
            compute_qmds::Channel {
                devices,
                context,
                resources,
                compiler,
            },
            qmds,
        ),
        ComputeMethod::State => Ok(()),
    }
}
/// Issues the 3D engine's deferred draws before a compute class semaphore
/// method writes to `address`, as before a 3D class release: whoever sees
/// the value finds those draws before it in the renderer's order. A method
/// to the null address writes nothing.
fn issue_before_semaphore(
    devices: &mut Devices,
    context: &ChannelContext,
    resources: &mut GuestResources,
    compiler: &ComputeCompiler,
    address: u64,
) -> Result<(), ThreedError> {
    if address == NULL_GPU_ADDRESS {
        return Ok(());
    }
    flush(devices, context, resources, compiler, Batched::Draws)
}
/// Flushes 3D work, captures the compute launch and publishes the dispatch.
#[inline(never)]
fn compute_dispatch(
    devices: &mut Devices,
    qmd: &crate::compute_qmd::ComputeQmd,
    counts: crate::compute::GroupCounts,
    context: &ChannelContext,
    resources: &mut GuestResources<'_>,
    compiler: &ComputeCompiler,
) -> Result<(), ThreedError> {
    flush(
        devices,
        context,
        resources,
        compiler,
        Batched::DrawsAndUniforms,
    )?;
    devices
        .compute_executor
        .dispatch(&devices.compute, qmd, counts, resources, compiler)
}
#[inline(never)]
fn compute_inline_launch(devices: &mut Devices, flags: u32) -> Result<(), ThreedError> {
    devices
        .transfers
        .inline_launch(
            &mut devices.inline,
            &embedded_inline(devices.compute.registers())?,
            flags,
        )
        .map_err(transfer_error)
}
#[inline(never)]
fn compute_inline_data(
    devices: &mut Devices,
    context: &ChannelContext,
    resources: &mut GuestResources<'_>,
    value: u32,
) -> Result<(), ThreedError> {
    let mut ordering = OrderingEffects::new(context, devices.architecture);
    devices
        .transfers
        .inline_data(
            &mut devices.inline,
            CommandWords::from(&[value][..]),
            resources,
            &mut ordering,
        )
        .map_err(transfer_error)?;
    ordering.signal_after_counters(resources)
}
/// Handles shadow RAM control, wait-for-idle and command buffer barriers.
fn fifo_write(c: ClassContext<'_>, byte_offset: u32, value: u32) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        ..
    } = c;
    let resources = &mut resources;
    match byte_offset {
        0x124 => devices.threed.set_shadow_control(value),
        0x110 => {
            flush(devices, context, resources, compiler, Batched::Draws)?;
            barrier(resources, jinnxd_vulkan::graphics::GuestBarrier::All)?;
            devices.create_sync_pending = true;
        }
        0x50 => {
            barrier(
                resources,
                jinnxd_vulkan::graphics::GuestBarrier::CommandBuffer,
            )?;
            resources.create_host_sync_if_needed(HostSyncFlags::STRICT)?;
        }
        _ => {}
    }
    Ok(())
}
/// Routes inline, 2D and DMA methods, preparing deferred work before DMA copies.
fn transfer_write(
    c: ClassContext<'_>,
    engine: Engine,
    byte_offset: u32,
    value: u32,
) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        ..
    } = c;
    let resources = &mut resources;
    let stored = match engine {
        Engine::InlineToMemory => devices.inline.write_register(byte_offset, value),
        Engine::Twod => devices.twod.write_register(byte_offset, value),
        Engine::Dma => devices.dma.write_register(byte_offset, value),
        _ => unreachable!(),
    }
    .map_err(transfer_error)?;
    if stored {
        return Ok(());
    }
    if engine == Engine::Dma
        && byte_offset == 0x300
        && devices.dma.read(0x418).map_err(transfer_error)? != 0
    {
        refresh_modified_textures(devices, resources)?;
        if devices.create_sync_pending {
            devices.create_sync_pending = false;
            resources.create_host_sync_if_needed(HostSyncFlags::NONE)?;
        }
        flush(devices, context, resources, compiler, Batched::Uniforms)?;
    }
    let mut ordering = OrderingEffects::new(context, devices.architecture);
    devices
        .transfers
        .with_sink(resources, &mut ordering, |sink| match engine {
            Engine::InlineToMemory => devices.inline.write(byte_offset, value, sink),
            Engine::Twod => devices.twod.write(byte_offset, value, sink),
            Engine::Dma => devices.dma.write(byte_offset, value, sink),
            _ => unreachable!(),
        })
        .map_err(transfer_error)?;
    ordering.signal_after_counters(resources)
}
/// Feeds batched inline words from 3D, compute or inline methods to the
/// channel's shared inline engine.
fn load_inline_data(
    c: ClassContext<'_>,
    engine: Engine,
    words: CommandWords<'_>,
) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        ..
    } = c;
    if devices.architecture == GpuArchitecture::Ampere
        && let Some(value) = words.get(
            devices
                .inline
                .remaining_words()
                .min(words.len().saturating_sub(1)),
        )
    {
        // Below 0x200, writes bypass shadow RAM. Keep the final data value
        // for macro reads, including the first word past the upload.
        match engine {
            Engine::Threed => {
                devices.threed.write_ampere_register(0x1b4, value)?;
            }
            Engine::Compute => {
                devices
                    .compute
                    .write(0x1b4, value)
                    .map_err(ThreedError::backend)?;
            }
            Engine::InlineToMemory => {}
            _ => unreachable!("only inline transfer classes receive inline data"),
        }
    }
    let mut ordering = OrderingEffects::new(context, devices.architecture);
    devices
        .transfers
        .inline_data(&mut devices.inline, words, &mut resources, &mut ordering)
        .map_err(transfer_error)?;
    ordering.signal_after_counters(&mut resources)
}
/// Runs a recognized macro against the channel's engines.
fn run_hle(
    c: ClassContext<'_>,
    target: Engine,
    kind: KnownMacro,
    argument: u32,
    arguments: &mut std::collections::VecDeque<MacroArgument>,
) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        resources,
        compiler,
        ..
    } = c;
    let mut device = MixedMacro {
        target,
        devices,
        context,
        resources,
        compiler,
    };
    crate::macro_hle::execute_hle(kind, argument, arguments, &mut device)
}
impl Devices {
    /// The 3D engine, its executor and the effects its backend runs on the
    /// other engines, borrowed together.
    fn threed_parts<'a>(
        &'a mut self,
        context: &'a ChannelContext,
    ) -> (&'a mut ThreedEngine, &'a mut ThreedExecutor, Effects<'a>) {
        (
            &mut self.threed,
            &mut self.graphics,
            Effects {
                architecture: self.architecture,
                context,
                inline: &mut self.inline,
                transfers: &mut self.transfers,
                host_conditional: &mut self.host_conditional,
                create_sync_pending: &mut self.create_sync_pending,
            },
        )
    }
}
struct Effects<'a> {
    architecture: GpuArchitecture,
    context: &'a ChannelContext,
    inline: &'a mut InlineEngine,
    transfers: &'a mut NativeTransferContext,
    host_conditional: &'a mut bool,
    create_sync_pending: &'a mut bool,
}
impl ThreedEffects for Effects<'_> {
    type CounterView = crate::counter_reports::CounterEvent;
    /// Publishes a host sync requested by a wait-for-idle method.
    fn create_pending_syncs(&mut self, resources: &mut GuestResources) -> Result<(), ThreedError> {
        if *self.create_sync_pending {
            *self.create_sync_pending = false;
            resources.create_host_sync_if_needed(HostSyncFlags::NONE)?;
        }
        Ok(())
    }
    fn end_conditional(&mut self, resources: &mut GuestResources) {
        if std::mem::take(self.host_conditional)
            && let Err(error) = resources.renderer_resources.gal.end_host_conditional()
        {
            self.context
                .record_error(ChannelError::Backend(Box::new(error)));
        }
    }
    fn method(
        &mut self,
        offset: u32,
        value: u32,
        state: &RegisterState,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        match offset {
            0x1b0 => self
                .transfers
                .inline_launch(self.inline, &embedded_inline(state)?, value)
                .map_err(transfer_error)?,
            0x1b4 => {
                let mut ordering = OrderingEffects::new(self.context, self.architecture);
                self.transfers
                    .inline_data(
                        self.inline,
                        CommandWords::from(&[value][..]),
                        resources,
                        &mut ordering,
                    )
                    .map_err(transfer_error)?;
                ordering.signal_after_counters(resources)?;
            }
            0x2c8 => {
                let id = value & 0xffff;
                self.context
                    .syncpoints
                    .value(id)
                    .map_err(ThreedError::backend)?;
                // Publish preceding work before the ordered syncpoint increment.
                self.context.advance_sequence();
                resources.apply_address_writes()?;
                resources.create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT)?;
                resources
                    .renderer_resources
                    .gal
                    .update_counters()
                    .map_err(ThreedError::backend)?;
                let held = if self.context.counters.must_order() {
                    let syncpoints = self.context.syncpoints.clone();
                    let errors = self.context.errors.clone();
                    self.context.counters.signal(move || {
                        if let Err(error) = syncpoints.increment(id) {
                            *errors.lock().unwrap() = Some(ChannelError::Syncpoint(error));
                        }
                    })
                } else {
                    self.context
                        .syncpoints
                        .increment(id)
                        .map_err(ThreedError::backend)?;
                    false
                };
                signal_after_counters(held, resources)?;
            }
            0x1530 => {
                if let Some(kind) = reset_counter(value) {
                    self.context.reports.reset(kind);
                }
            }
            0x1b0c => {
                let address = state.address(0x1b00)?;
                let payload = u64::from(state.read(0x1b08)?);
                let semaphore = ReportSemaphore::decode(value);
                if self.architecture == GpuArchitecture::Ampere {
                    return class_semaphore(
                        self.context,
                        resources,
                        offset,
                        value,
                        semaphore,
                        address,
                        payload,
                    );
                }
                // The Switch 1 3D engine registers host counter reports; acquire
                // and trap are not emulated.
                let held = match (semaphore.operation, semaphore.source()) {
                    (Operation::Release, _) => {
                        let held = release(
                            self.context,
                            semaphore.maxwell_release(address, payload),
                            GpuArchitecture::Maxwell,
                        );
                        signal_after_counters(held, resources)?;
                        self.context.advance_sequence();
                        false
                    }
                    (Operation::ReportOnly, Source::Payload) => {
                        record_payload(self.context, address)?;
                        report(
                            self.context,
                            address,
                            payload as u32 as i32 as i64 as u64,
                            semaphore.structure,
                        )
                    }
                    (Operation::ReportOnly, Source::Constant(value)) => {
                        record_payload(self.context, address)?;
                        report(self.context, address, value, semaphore.structure)
                    }
                    _ => false,
                };
                signal_after_counters(held, resources)?;
            }
            0x168 => {
                let semaphore = ReportSemaphore::decode_execute(value, SemaphoreClass::Threed);
                class_semaphore(
                    self.context,
                    resources,
                    offset,
                    value,
                    semaphore,
                    execute_address(state)?,
                    execute_payload(state)?,
                )?;
            }
            _ => {}
        }
        Ok(())
    }
    /// Uses host conditional rendering when possible; otherwise flushes pending
    /// reports before evaluating the condition from guest memory.
    fn conditional(
        &mut self,
        address: u64,
        condition: u32,
        resources: &mut GuestResources,
    ) -> Result<bool, ThreedError> {
        if let Some(enabled) = crate::threed_registers::constant_render_condition(condition) {
            return Ok(enabled);
        }
        let space = self.context.current_binding();
        let current = &space.writer;
        // The equality conditions compare the reports at the address and 16
        // bytes after it; the nonzero condition reads the first.
        let events = if condition >= 3 {
            self.context
                .reports
                .events_at(current, [address, address.wrapping_add(16)])
        } else {
            let [event] = self.context.reports.events_at(current, [address]);
            [event, None]
        };
        let mut query_flushed = false;
        if condition >= 3 {
            let event = match &events {
                [Some(event), None] => Some((event, address.wrapping_add(16))),
                [None, Some(event)] => Some((event, address)),
                _ => None,
            };
            if let Some((event, compare_address)) = event {
                let maps = space.reader.read_view();
                let mut compare = [0; 8];
                maps.read_untracked(
                    &resources.channel.memory.device_view(),
                    compare_address,
                    &mut compare,
                )
                .map_err(ThreedError::gpu_access(
                    "conditional rendering compare read",
                ))?;
                let compare = u64::from_le_bytes(compare);
                query_flushed = event.host_eligible(compare);
                if let Some(access) = Arc::clone(event)
                    .reserve(compare, &self.context.reports)
                    .map_err(ThreedError::backend)?
                {
                    resources
                        .renderer_resources
                        .gal
                        .begin_host_conditional(access)
                        .map_err(ThreedError::backend)?;
                    *self.host_conditional = true;
                    return Ok(true);
                }
                // An eligible event suppresses the extra query flush even if
                // reservation failed; pending reports are flushed below.
            }
        }
        // Submit a pending query copy when a cached event did not take the
        // eligible host-event path.
        if events.iter().any(Option::is_some) && !query_flushed {
            resources
                .renderer_resources
                .gal
                .flush_pending_query()
                .map_err(ThreedError::backend)?;
        }
        // Submit and wait for pending reports before reading their values.
        if events.iter().flatten().any(|event| event.pending()) {
            self.context
                .reports
                .flush(self.context, current, address)
                .map_err(ThreedError::backend)?;
            if condition >= 3 {
                self.context
                    .reports
                    .flush(self.context, current, address.wrapping_add(16))
                    .map_err(ThreedError::backend)?;
            }
        }
        // Each tracked read selects the binding's mapping after callbacks
        // from earlier reads have run.
        let read = |resources: &mut GuestResources, address: u64, bytes: &mut [u8]| {
            space
                .reader
                .read_view()
                .read_tracked(&resources.channel.memory.device_view(), address, bytes)
                .map_err(ThreedError::gpu_access("conditional rendering read"))
        };
        if condition == 2 {
            let mut value = [0; 4];
            read(resources, address.wrapping_add(4), &mut value)?;
            return Ok(u32::from_le_bytes(value) != 0);
        }
        let mut first = [0; 8];
        read(resources, address, &mut first)?;
        let mut second = [0; 8];
        read(resources, address.wrapping_add(16), &mut second)?;
        let equal = first == second;
        Ok(if condition == 3 { equal } else { !equal })
    }
    fn counter_report(
        &mut self,
        kind: CounterKind,
        address: u64,
        structure: Structure,
        timestamp: u64,
        divisor: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<Self::CounterView>, ThreedError> {
        self.context
            .reports
            .enqueue(self.context, kind, address, structure, timestamp, divisor)
            .map_err(ThreedError::backend)
    }
    fn timestamp(&self) -> u64 {
        self.context.timestamp()
    }
    fn architecture(&self) -> GpuArchitecture {
        self.architecture
    }
}
fn record_payload(context: &ChannelContext, address: u64) -> Result<(), ThreedError> {
    context
        .reports
        .record_payload(context, address)
        .map_err(ThreedError::backend)
}
/// The null GPU address. Mario Kart World releases 3D and compute class
/// semaphores to it, next to releases to its real fences; the Switch 2 does
/// not fault the channel for them, and nothing the guest reads lives there.
const NULL_GPU_ADDRESS: u64 = 0;
/// Publishes a class, QMD or transfer semaphore release through the shared
/// writer, behind pending counter reports when they must order. A Switch 2
/// release signals the queue's wait event. Returns whether the release is
/// held behind counter reports. A failed write ends the channel with its
/// error.
fn release(
    context: &ChannelContext,
    release: crate::semaphore::SemaphoreRelease,
    architecture: GpuArchitecture,
) -> bool {
    let timestamp = if release.timestamp {
        context.timestamp()
    } else {
        0
    };
    let issued_space = context.read_view();
    context.semaphore_written(&issued_space, release.address);
    let wait_event = (architecture == GpuArchitecture::Ampere).then_some(&context.wait_event);
    if context.counters.must_order() {
        let memory = context.memory.clone();
        let errors = context.errors.clone();
        let wait_event = wait_event.cloned();
        context.counters.signal(move || {
            if let Err(error) = crate::semaphore::publish(
                release,
                timestamp,
                &memory,
                &issued_space,
                wait_event.as_deref(),
            ) {
                *errors.lock().unwrap() = Some(error.into());
            }
        })
    } else {
        if let Err(error) = crate::semaphore::publish(
            release,
            timestamp,
            &context.memory,
            &issued_space,
            wait_event.map(|event| &**event),
        ) {
            context.record_error(error.into());
        }
        false
    }
}
/// Writes a report of `value` at `address`, registered there for
/// conditional rendering, behind pending counter reports when they must
/// order, and passes its value to the queue's wait event as a release does:
/// a Switch 2 acquire may wait for a payload report. Returns whether the
/// report is held behind counter reports.
fn report(context: &ChannelContext, address: u64, value: u64, structure: Structure) -> bool {
    context.semaphore_written(&context.read_view(), address);
    let timestamp = if structure == Structure::FourWords {
        context.timestamp()
    } else {
        0
    };
    if context.counters.must_order() {
        let binding = context.live_binding();
        let errors = context.errors.clone();
        let wait_event = context.wait_event.clone();
        context.counters.signal(move || {
            let result = write_payload_report(
                &binding.memory,
                || binding.read_view(),
                || !binding.is_destroyed(),
                PayloadReport {
                    address,
                    payload: value,
                    structure,
                    timestamp,
                },
                &wait_event,
            );
            if let Err(error) = result {
                *errors.lock().unwrap() = Some(error);
            }
        })
    } else {
        if let Err(error) = write_payload_report(
            &context.memory,
            || context.read_view(),
            || !context.is_destroyed(),
            PayloadReport {
                address,
                payload: value,
                structure,
                timestamp,
            },
            &context.wait_event,
        ) {
            context.record_error(error);
        }
        false
    }
}
/// A payload report's address, value, structure and timestamp.
#[derive(Clone, Copy)]
struct PayloadReport {
    address: u64,
    payload: u64,
    structure: Structure,
    timestamp: u64,
}
/// Writes `report` while `valid` holds, then passes its value and the one
/// it replaced to `released`. The replaced value is read just before the
/// write, which keeps its guard against a remap; a release between the two
/// leaves a value that was in memory.
fn write_payload_report(
    memory: &jinnxd_kernel::RetainedProcessMemory,
    read_space: impl FnOnce() -> GpuAddressSpace,
    valid: impl Fn() -> bool,
    report: PayloadReport,
    released: &crate::channel::WaitEvent,
) -> Result<(), ChannelError> {
    if !valid() {
        return Err(ChannelError::Closed);
    }
    let maps = read_space();
    let view = memory.device_view();
    let width = match report.structure {
        Structure::OneWord => crate::semaphore::Width::Four,
        Structure::TwoWords | Structure::FourWords => crate::semaphore::Width::Eight,
    };
    let replaced = if report.address.is_multiple_of(u64::from(width.bytes())) {
        let at = maps.translate(report.address)?;
        // An update to the same value reads it with the write's tracking, as
        // a release's store does; a tracked read could wait for the back.
        let replaced = view
            .atomic_update(at, width.bytes(), |value| value)
            .map_err(MapError::Backing)?;
        Some((at, replaced))
    } else {
        None
    };
    let bytes = report_bytes(report.payload, report.timestamp);
    maps.write_if(
        &view,
        report.address,
        &bytes[..report.structure.bytes()],
        &valid,
    )?;
    if !valid() {
        return Err(ChannelError::Closed);
    }
    released.published(
        replaced.map(|(address, replaced)| crate::channel::PublishedValue {
            address,
            width,
            replaced,
            written: report.payload & width.mask(),
        }),
    );
    Ok(())
}
/// The address of `REPORT_SEMAPHORE_EXECUTE`: the lower word at 0x160 and
/// the upper byte at 0x164.
fn execute_address(state: &RegisterState) -> Result<u64, ThreedError> {
    Ok(u64::from(state.read(0x164)? & 0xff) << 32 | u64::from(state.read(0x160)?))
}
/// The 64-bit payload of `REPORT_SEMAPHORE_EXECUTE`: the lower word at 0x158
/// and the upper word at 0x15c.
fn execute_payload(state: &RegisterState) -> Result<u64, ThreedError> {
    Ok(u64::from(state.read(0x15c)?) << 32 | u64::from(state.read(0x158)?))
}
/// Runs a Switch 2 class report semaphore method other than a counter
/// report, which the 3D engine registers: a release, or a report of the
/// payload or of a value no host counter measures.
fn class_semaphore(
    context: &ChannelContext,
    resources: &mut GuestResources,
    method: u32,
    value: u32,
    semaphore: ReportSemaphore,
    address: u64,
    payload: u64,
) -> Result<(), ThreedError> {
    let unsupported = |reason| {
        ThreedError::backend(crate::semaphore::SemaphoreError {
            method,
            value,
            reason,
        })
    };
    if let Some(reason) = semaphore.unsupported() {
        return Err(unsupported(reason));
    }
    // Switch 2 class releases and reports to the null address are dropped.
    if address == NULL_GPU_ADDRESS {
        return Ok(());
    }
    resources.apply_address_writes()?;
    let held = match (semaphore.operation, semaphore.source()) {
        (Operation::Release, _) => {
            let held = release(
                context,
                semaphore.release(address, payload).map_err(unsupported)?,
                GpuArchitecture::Ampere,
            );
            context.advance_sequence();
            held
        }
        (Operation::ReportOnly, source) => {
            let value = match source {
                Source::Payload => payload as u32 as i32 as i64 as u64,
                Source::Constant(value) => value,
                Source::Counter(_) => UNCOUNTED_VALUE,
            };
            record_payload(context, address)?;
            report(context, address, value, semaphore.structure)
        }
        _ => unreachable!("an acquire or a trap is unsupported"),
    };
    signal_after_counters(held, resources)
}

/// A transfer's semaphore releases, ordered after counter reports.
struct OrderingEffects<'a> {
    context: &'a ChannelContext,
    architecture: GpuArchitecture,
    /// A release was held behind pending counter reports.
    held: bool,
}
impl<'a> OrderingEffects<'a> {
    fn new(context: &'a ChannelContext, architecture: GpuArchitecture) -> Self {
        Self {
            context,
            architecture,
            held: false,
        }
    }
    /// Publishes the host sync for a held release after its transfer returns.
    fn signal_after_counters(self, resources: &mut GuestResources) -> Result<(), ThreedError> {
        signal_after_counters(self.held, resources)
    }
}
/// Creates the host sync of a signal that was held behind counter reports.
fn signal_after_counters(held: bool, resources: &mut GuestResources) -> Result<(), ThreedError> {
    if held {
        create_held_signal_sync(resources)?;
    }
    Ok(())
}
/// Creates the host sync after a signal held behind counter reports. The
/// signal is delivered once the reports' values are written, which needs
/// their query copies on the host GPU: the sync submits the open recording
/// if it holds one, and otherwise leaves it open.
fn create_held_signal_sync(resources: &mut GuestResources) -> Result<(), ThreedError> {
    resources.create_host_sync_if_needed(HostSyncFlags::HELD_SIGNAL)?;
    Ok(())
}
impl TransferOrdering for OrderingEffects<'_> {
    fn prepare_dma(&mut self) -> Result<(), TransferError> {
        Ok(())
    }
    fn advance_sequence(&mut self) {
        self.context.advance_sequence();
    }
    fn release_semaphore(&mut self, transfer: TransferRelease) -> Result<(), TransferError> {
        let semaphore = transfer
            .semaphore_release()
            .expect("the transfer engines admit only supported releases");
        self.held |= release(self.context, semaphore, self.architecture);
        Ok(())
    }
}
/// The device a recognized macro reaches on the back: its subchannel's
/// registers, and the 3D class for its operations whichever subchannel
/// invoked it.
struct MixedMacro<'a> {
    target: Engine,
    devices: &'a mut Devices,
    context: &'a ChannelContext,
    resources: GuestResources<'a>,
    compiler: &'a ComputeCompiler,
}
impl MacroDevice for MixedMacro<'_> {
    type Error = ThreedError;
    fn read(&mut self, offset: u32) -> Result<u32, ThreedError> {
        if offset >= 0x3800 {
            return Ok(0);
        }
        if self.target == Engine::Twod {
            self.devices.twod.read(offset).map_err(transfer_error)
        } else {
            self.devices.threed.read(offset)
        }
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), ThreedError> {
        if offset >= 0x3800 {
            return Ok(());
        }
        if self.target == Engine::Twod {
            if self
                .devices
                .twod
                .write_register(offset, value)
                .map_err(transfer_error)?
            {
                return Ok(());
            }
            let mut ordering = OrderingEffects::new(self.context, self.devices.architecture);
            self.devices
                .transfers
                .with_sink(&mut self.resources, &mut ordering, |sink| {
                    self.devices.twod.write(offset, value, sink)
                })
                .map_err(transfer_error)?;
            ordering.signal_after_counters(&mut self.resources)
        } else {
            let (threed, graphics, mut effects) = self.devices.threed_parts(self.context);
            let mut backend =
                graphics.backend(self.resources.reborrow(), self.compiler, &mut effects);
            threed.write(offset, value, &mut backend)
        }
    }
}
impl crate::macro_engine::HleDevice for MixedMacro<'_> {
    fn buffer_modified(&mut self, address: u64, size: u64) -> Result<bool, ThreedError> {
        let (_, graphics, mut effects) = self.devices.threed_parts(self.context);
        graphics
            .backend(self.resources.reborrow(), self.compiler, &mut effects)
            .macro_buffer_modified(address, size)
    }
    fn read_memory(&mut self, address: u64) -> Result<u32, ThreedError> {
        let (_, graphics, mut effects) = self.devices.threed_parts(self.context);
        graphics
            .backend(self.resources.reborrow(), self.compiler, &mut effects)
            .macro_read_memory(address)
    }
    fn set_shader_offset(&mut self, stage: u32, offset: u32) -> Result<(), ThreedError> {
        self.devices.threed.set_shader_offset(stage, offset)
    }
    fn set_uniform_buffer(
        &mut self,
        size: u32,
        address: u64,
        offset: Option<u32>,
    ) -> Result<(), ThreedError> {
        self.devices
            .threed
            .set_uniform_buffer(size, address, offset)
    }
    fn set_index_buffer(&mut self, address: u64, index_type: u32) -> Result<(), ThreedError> {
        self.devices.threed.set_index_buffer(address, index_type)
    }
    fn set_blend_enable(&mut self, values: [u32; 8]) -> Result<(), ThreedError> {
        self.devices.threed.set_blend_enable(values)
    }
    fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), ThreedError> {
        self.devices.threed.set_color_masks(values)
    }
    fn clear(&mut self, argument: u32, layers: u32) -> Result<(), ThreedError> {
        let (threed, graphics, mut effects) = self.devices.threed_parts(self.context);
        let mut backend = graphics.backend(self.resources.reborrow(), self.compiler, &mut effects);
        threed.clear(argument, layers, &mut backend)
    }
    fn draw(&mut self, draw: GuestDraw, primitive: u32) -> Result<(), ThreedError> {
        let (threed, graphics, mut effects) = self.devices.threed_parts(self.context);
        let mut backend = graphics.backend(self.resources.reborrow(), self.compiler, &mut effects);
        threed.draw(draw, primitive, &mut backend)
    }
}

#[cfg(test)]
#[path = "native_router/tests.rs"]
mod tests;
