//! Audio renderer sessions and their IPC owners. A manager thread generates
//! command lists, and a processor thread executes them.
#[cfg(test)]
mod buffer_tests;
mod buffers;
#[cfg(test)]
mod effect_tests;
#[cfg(test)]
mod lifecycle_tests;
mod mailbox;
#[cfg(test)]
mod performance_tests;
mod processor;
#[cfg(test)]
use crate::audio_receiver_fixture as receiver_fixture;
#[cfg(test)]
mod sink_tests;
#[cfg(test)]
mod worker_tests;
use super::{device_service::AudioDeviceRegistry, event::AudioEvent, wire};
use jinnxd_audio::{
    device::{DeviceError, RendererOutput},
    renderer::{
        AudioMemory, DeviceChannels, RenderFault, RendererConfiguration, RendererDsp,
        RendererPlatform, RendererServer, RendererState,
    },
    result::{
        INVALID_EXECUTION_CONTEXT_OPERATION, OPERATION_FAILED, UNSUPPORTED_OPERATION,
        UNSUPPORTED_REVISION,
    },
};
use jinnxd_common::host_time::HostInstant;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{RetainedProcessMemory, service_host::HostedServer};
use jinnxd_memory::GuestMemoryError;
pub use processor::RendererControl;
use processor::{AudioProcessor, CommandLists, SubmittedCommands};
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
};

const SESSION_COUNT_MAX: usize = 2;

/// Opens a renderer output with the host layout's channel count.
pub type RendererOpener =
    Arc<dyn Fn(u32) -> Result<Arc<dyn RendererOutput>, DeviceError> + Send + Sync>;

/// Guest timer ticks used in renderer performance frames. Pacing uses a
/// separate host monotonic clock.
pub type RendererTickSource = Arc<dyn Fn() -> u64 + Send + Sync>;

/// A standalone renderer follows monotonic time at the target's guest timer
/// frequency.
pub fn monotonic_renderer_ticks(target: jinnxd_content::GuestTarget) -> RendererTickSource {
    let origin = HostInstant::now();
    let platform = jinnxd_kernel::GuestPlatform::for_target(target);
    Arc::new(move || platform.nanoseconds_to_ticks(origin.elapsed().as_nanos() as u64))
}

/// Session allocation and shutdown state guarded by the manager lock.
struct RuntimeState {
    shutdown: bool,
    free: Vec<usize>,
    sessions: [Option<Arc<RendererSession>>; SESSION_COUNT_MAX],
}

impl RuntimeState {
    fn release_session_id(&mut self, id: usize) {
        self.free.push(id);
        log::info!(target: "AudioRenderer", "ReleaseSessionId: Unregistered renderer ({id})");
    }
}

/// What the manager thread reads: sessions, running state, shared pause
/// control, and the tick source sessions stamp with.
struct Shared {
    state: Mutex<RuntimeState>,
    is_running: AtomicBool,
    control: Arc<RendererControl>,
    ticks: RendererTickSource,
}

/// On the manager thread, each quantum, every active session
/// generates its command list under the session table lock, then the
/// processor runs them while this thread waits for it and for the next
/// quantum.
fn send_commands(shared: &Shared, processor: &AudioProcessor) {
    log::info!(target: "AudioRenderer", "SendCommands: Starting audio renderer");
    processor.wait();
    while shared.is_running.load(Ordering::Acquire) {
        {
            let state = shared.state.lock().unwrap();
            for session in state.sessions.iter().flatten() {
                session.send_commands(processor.command_lists());
            }
        }
        processor.signal();
        processor.wait();
    }
}

/// A started renderer: the manager thread and the processor it drives.
struct Running {
    manager: JoinHandle<()>,
    processor: Arc<AudioProcessor>,
}

/// Owns renderer sessions and the threads that generate and execute commands.
pub struct RendererRuntime {
    events: [Arc<AudioEvent>; SESSION_COUNT_MAX],
    opener: RendererOpener,
    layout: DeviceChannels,
    shared: Arc<Shared>,
    /// Guards the lifetime of the running threads.
    running: Mutex<Option<Running>>,
}
impl RendererRuntime {
    /// Outputs open through `opener` with `layout`'s channel count, and every
    /// session mixes for `layout`.
    pub fn with_control(
        host: &HostedServer,
        opener: RendererOpener,
        layout: DeviceChannels,
        control: Arc<RendererControl>,
        ticks: RendererTickSource,
    ) -> Result<Arc<Self>, ServiceFault> {
        let events = [
            AudioEvent::new(&host.scheduler_wake()),
            AudioEvent::new(&host.scheduler_wake()),
        ];
        for event in &events {
            event.attach(host)?;
        }
        Ok(Arc::new(Self {
            events,
            opener,
            layout,
            shared: Arc::new(Shared {
                state: Mutex::new(RuntimeState {
                    shutdown: false,
                    free: vec![1, 0],
                    sessions: [None, None],
                }),
                is_running: AtomicBool::new(false),
                control,
                ticks,
            }),
            running: Mutex::new(None),
        }))
    }
    /// A session's graph, mixing for the host layout from its first quantum.
    fn open_graph(
        &self,
        configuration: RendererConfiguration,
        platform: RendererPlatform,
        work_size: u64,
    ) -> Result<RendererState, RenderFault> {
        let mut graph = RendererState::new(configuration, platform, work_size)?;
        graph.set_device_channels(self.layout);
        Ok(graph)
    }
    fn acquire(&self) -> Result<usize, ServiceFault> {
        let mut state = self.shared.state.lock().unwrap();
        if state.shutdown {
            return Err(wire::native("renderer manager is shut down"));
        }
        let id = state
            .free
            .pop()
            .ok_or_else(|| wire::native("renderer session capacity exhausted"))?;
        log::info!(target: "AudioRenderer", "AcquireSessionId: Registered new renderer ({id})");
        Ok(id)
    }
    fn release_configuration_failure(&self, id: usize) {
        self.shared.state.lock().unwrap().release_session_id(id);
    }
    /// The first session starts the processor and manager thread.
    fn register(&self, session: Arc<RendererSession>) -> Result<(), ServiceFault> {
        {
            let mut state = self.shared.state.lock().unwrap();
            if state.shutdown {
                return Err(wire::native("renderer manager is shut down"));
            }
            let id = session.id;
            state.sessions[id] = Some(session);
        }
        let mut running = self.running.lock().unwrap();
        if running.is_none() {
            *running = Some(self.start_locked()?);
        }
        Ok(())
    }
    fn start_locked(&self) -> Result<Running, ServiceFault> {
        let processor =
            AudioProcessor::start(&self.opener, self.layout, self.shared.control.clone())?;
        self.shared.is_running.store(true, Ordering::Release);
        let shared = self.shared.clone();
        let manager_processor = processor.clone();
        match std::thread::Builder::new()
            .name("AudioRendererManager.Worker".into())
            .spawn(move || send_commands(&shared, &manager_processor))
        {
            Ok(manager) => Ok(Running { manager, processor }),
            Err(error) => {
                self.shared.is_running.store(false, Ordering::Release);
                // Consume the response intended for the manager thread's first wait.
                processor.wait();
                processor.stop()?;
                Err(ServiceFault::Native(Box::new(error)))
            }
        }
    }
    fn stop_locked(&self, running: Running) -> Result<(), ServiceFault> {
        self.shared.is_running.store(false, Ordering::Release);
        let manager = running.manager.join();
        let processor = running.processor.stop();
        log::info!(target: "AudioRenderer", "StopLocked: Stopped audio renderer");
        if manager.is_err() {
            return Err(wire::native("renderer manager thread failed"));
        }
        processor
    }
    /// The last session stops the threads.
    fn unregister(&self, id: usize) -> Result<(), ServiceFault> {
        {
            let mut state = self.shared.state.lock().unwrap();
            if state.sessions[id].take().is_some() {
                state.release_session_id(id);
            }
        }
        let mut running = self.running.lock().unwrap();
        if running.is_some() && !self.has_any_active_renderer() {
            return self.stop_locked(running.take().unwrap());
        }
        Ok(())
    }
    /// Read under the processor lock so that a
    /// concurrent `register` either finds the threads running or starts them.
    fn has_any_active_renderer(&self) -> bool {
        let state = self.shared.state.lock().unwrap();
        state.sessions.iter().any(Option::is_some)
    }
    pub fn shutdown(&self) -> Result<(), ServiceFault> {
        let sessions = {
            let mut state = self.shared.state.lock().unwrap();
            state.shutdown = true;
            state.sessions.clone()
        };
        let mut failure = None;
        for session in sessions.into_iter().flatten() {
            if let Err(error) = session.close() {
                failure.get_or_insert(error);
            }
        }
        if let Some(running) = self.running.lock().unwrap().take()
            && let Err(error) = self.stop_locked(running)
        {
            failure.get_or_insert(error);
        }
        for event in &self.events {
            event.close();
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for RendererRuntime {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
fn device_fault(error: DeviceError) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}

pub struct RendererManager {
    runtime: Arc<RendererRuntime>,
    devices: Arc<AudioDeviceRegistry>,
    /// Selects the revisions the manager opens renderers for.
    platform: RendererPlatform,
}
impl RendererManager {
    pub fn new(
        runtime: Arc<RendererRuntime>,
        devices: Arc<AudioDeviceRegistry>,
        platform: RendererPlatform,
    ) -> Arc<Self> {
        Arc::new(Self {
            runtime,
            devices,
            platform,
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if matches!(c.command_id, 2 | 4) {
            let (revision, applet) = if c.command_id == 2 {
                (
                    u32::from_le_bytes(*b"REV1"),
                    u64::from_le_bytes(wire::input(c, 0)?),
                )
            } else {
                (
                    u32::from_le_bytes(wire::input(c, 0)?),
                    u64::from_le_bytes(wire::input(c, 8)?),
                )
            };
            let host = crate::receiving_host(c.host)?;
            return Ok(ServiceReply {
                objects: vec![Some(self.devices.service(host, applet, revision)?)],
                ..ServiceReply::default()
            });
        }
        let configuration = RendererConfiguration::parse(c.data)
            .ok_or_else(|| wire::native("renderer configuration is truncated"))?;
        let valid_revision = configuration.valid_revision_for(self.platform);
        if c.command_id == 1 {
            return Ok(if valid_revision {
                let size = configuration.work_buffer_size();
                log::debug!(
                    target: "ServiceAudio",
                    "GetWorkBufferSize: WorkBufferSize is 0x{size:016x}."
                );
                wire::data(size.to_le_bytes())
            } else {
                log::warn!(
                    target: "ServiceAudio",
                    "GetWorkBufferSize: Library Revision REV{} is not supported!",
                    configuration.revision_number()
                );
                ServiceReply::error(UNSUPPORTED_REVISION)
            });
        }
        let mut handles = c.message.copy_handles();
        let work_handle = if c.command_id == 0 {
            handles.next().unwrap()
        } else {
            0
        };
        let process_handle = handles.next().unwrap();
        let host = crate::receiving_host(c.host)?;
        let memory = host
            .process_from_handle(process_handle)
            .ok_or_else(|| wire::native("renderer process handle invalid"))?
            .resources
            .memory
            .clone();
        // Work storage lives in host memory, so the work buffer address and the
        // applet resource user ID are unused. The work handle is only retained
        // and closed, whatever its object type.
        let work_size =
            u64::from_le_bytes(wire::input(c, if c.command_id == 0 { 56 } else { 64 })?);
        // The renderer state checks the Switch rule itself, after the work
        // buffer size; the Switch 2 server refuses first.
        if self.platform == RendererPlatform::Switch2 && !valid_revision {
            close_request_handles(host, work_handle, process_handle)?;
            return Ok(ServiceReply::error(UNSUPPORTED_REVISION));
        }
        let id = self.runtime.acquire()?;
        let graph = match self
            .runtime
            .open_graph(configuration, self.platform, work_size)
        {
            Ok(graph) => graph,
            Err(error) => {
                if let Some(result) = error.result_code() {
                    self.runtime.release_configuration_failure(id);
                    close_request_handles(host, work_handle, process_handle)?;
                    return Ok(ServiceReply::error(result));
                }
                return Err(ServiceFault::Native(Box::new(error)));
            }
        };
        let session = Arc::new(RendererSession::new(
            id,
            &self.runtime,
            host,
            graph,
            memory,
            work_handle,
            process_handle,
        ));
        self.runtime.register(session.clone())?;
        Ok(ServiceReply {
            objects: vec![Some(session)],
            ..ServiceReply::default()
        })
    }
}
/// Closes the handles an open request copied when no renderer keeps them.
fn close_request_handles(
    host: &HostedServer,
    work_handle: u32,
    process_handle: u32,
) -> Result<(), ServiceFault> {
    if work_handle != 0 {
        host.close_handle(work_handle)?;
    }
    host.close_handle(process_handle)
}
impl Service for RendererManager {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p == Protocol::Cmif {
            super::contracts::renderer_manager(id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}

struct SessionState {
    graph: Option<RendererServer>,
    memory: Option<RetainedProcessMemory>,
    closed: bool,
    work_handle: u32,
    process_handle: u32,
    /// Set when a quantum's generation or execution faults. The session then
    /// renders nothing and every command reports the fault.
    retired: Option<Arc<RenderFault>>,
}
impl SessionState {
    /// Only open, non-retired sessions with active graphs render.
    fn renders(&self) -> bool {
        !self.closed && self.retired.is_none() && self.graph.as_ref().unwrap().active()
    }
}

/// Each access takes the process memory guard only for its own range, so guest
/// map/unmap and CPU views are not held off for a whole quantum. Admission and
/// the reads that follow are separate accesses: an unmap between them fails
/// the read, as an unmap before the quantum would.
struct RendererAudioMemory<'a>(&'a RetainedProcessMemory);
impl AudioMemory for RendererAudioMemory<'_> {
    fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.0.device_view().validate_mapped_range(address, size)
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.0.device_view().read_untracked(address, output)
    }
    /// Circular buffer sinks write guest memory as the device: CPU permissions
    /// do not apply and tracked ranges observe the write.
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.0.device_view().write(address, input)
    }
}

fn retired_fault(fault: &Arc<RenderFault>) -> ServiceFault {
    ServiceFault::Native(Box::new(fault.clone()))
}
/// Lock order: `inner`, then `dsp`, then an effect's slot, then the DSP result
/// states. The manager thread generates commands holding `inner` and `dsp`;
/// the processor thread executes holding only `dsp`, taking a slot per effect
/// command and the result states for a limiter or compressor command with
/// statistics enabled. Update and Close
/// take `inner` and never `dsp`: commands keep references to the state they
/// run on. Effect states are shared slots captured at quantum generation,
/// and an update grows spare command storage for the next list. An update
/// takes one slot or the result states, never both. It waits at most for the
/// command executing on them; the processor waits at most for the Update's
/// line-storage allocation.
struct RendererSession {
    id: usize,
    runtime: Weak<RendererRuntime>,
    /// The server whose table holds the work and process handles.
    host: Weak<HostedServer>,
    event: Arc<AudioEvent>,
    /// Kept independently of the runtime: upgrading its weak reference on
    /// the manager thread could drop the last runtime owner there and join
    /// itself.
    ticks: RendererTickSource,
    inner: Mutex<SessionState>,
    /// What a generated command list executes on.
    dsp: Mutex<RendererDsp>,
}
impl RendererSession {
    fn new(
        id: usize,
        runtime: &Arc<RendererRuntime>,
        host: &HostedServer,
        graph: RendererState,
        memory: RetainedProcessMemory,
        work_handle: u32,
        process_handle: u32,
    ) -> Self {
        let (graph, dsp) = graph.into_parts();
        Self {
            id,
            runtime: Arc::downgrade(runtime),
            host: host.downgrade(),
            event: runtime.events[id].clone(),
            ticks: runtime.shared.ticks.clone(),
            inner: Mutex::new(SessionState {
                graph: Some(graph),
                memory: Some(memory),
                closed: false,
                work_handle,
                process_handle,
                retired: None,
            }),
            dsp: Mutex::new(dsp),
        }
    }
    /// On the manager thread, an active session generates its
    /// next command list unless the processor has not finished the last one,
    /// hands it to the processor and signals its system event. A generation
    /// fault retires the session.
    fn send_commands(self: &Arc<Self>, command_lists: &CommandLists) {
        let mut state = self.inner.lock().unwrap();
        if !state.renders() {
            return;
        }
        let SessionState {
            graph,
            memory,
            retired,
            ..
        } = &mut *state;
        let graph = graph.as_mut().unwrap();
        if command_lists.has_remaining_commands(self.id) {
            graph.mark_dsp_running_behind();
            return;
        }
        let generated = graph.generate(&mut self.dsp.lock().unwrap(), (self.ticks)());
        if let Err(error) = generated {
            *retired = Some(Arc::new(error));
            return;
        }
        command_lists.send(
            self.id,
            SubmittedCommands {
                session: self.clone(),
                memory: memory.clone().unwrap(),
            },
        );
        self.event.writable.signal();
    }
    /// The processor thread runs the command list on the session's output
    /// device. Native output state never reaches the guest; outputs follow the
    /// default device without failing. A list sent before Close runs over the
    /// guest memory it retains. An execution fault retires the session once
    /// the DSP state is released, unless an Update recorded a fault first.
    fn process_command_list(&self, memory: &RetainedProcessMemory, output: &dyn RendererOutput) {
        let fault = {
            let mut dsp = self.dsp.lock().unwrap();
            let fault = dsp.execute(&RendererAudioMemory(memory)).err();
            dsp.append_device_output(output);
            fault
        };
        if let Some(fault) = fault {
            self.inner
                .lock()
                .unwrap()
                .retired
                .get_or_insert(Arc::new(fault));
        }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut state = self.inner.lock().unwrap();
        if state.closed {
            return Ok(ServiceReply::error(OPERATION_FAILED));
        }
        if let Some(fault) = &state.retired {
            return Err(retired_fault(fault));
        }
        let graph = state.graph.as_mut().unwrap();
        let config = graph.configuration();
        Ok(match c.command_id {
            0 => wire::data(config.sample_rate.to_le_bytes()),
            1 => wire::data(config.sample_count.to_le_bytes()),
            2 => wire::data(config.mix_buffer_count.to_le_bytes()),
            3 => wire::data(u32::from(!graph.active()).to_le_bytes()),
            4 | 10 => {
                let output = wire::buffer(c, 0);
                let performance = wire::buffer(c, 1);
                let input = wire::buffer(c, 2);
                let host = crate::receiving_host(c.host)?;
                let mut output_region = host
                    .acquire_writable_region(output.address, buffers::checked_size(output.size)?)?;
                let mut performance_region = None;
                let faults = buffers::ViewFaults::default();
                let update = (|| {
                    let performance_region =
                        performance_region.insert(host.acquire_writable_region(
                            performance.address,
                            buffers::checked_size(performance.size)?,
                        )?);
                    let input = buffers::Input::new(
                        host.acquire_read_only_sequence(
                            input.address,
                            buffers::checked_size(input.size)?,
                        )?,
                        &faults,
                    );
                    let mut output = buffers::Output::new(&mut output_region, &faults);
                    let mut performance = buffers::Output::new(performance_region, &faults);
                    // An update failure affects only this request. Sections applied
                    // before the failure keep rendering.
                    let result = graph
                        .update_buffers(&input, &mut output, &mut performance)
                        .map_err(|error| faults.service_fault(error))?;
                    if result == 0 {
                        self.event.writable.clear();
                    }
                    Ok::<_, ServiceFault>(result)
                })();
                // Commit both writable regions even if acquisition, update or
                // the first commit fails.
                let performance_commit =
                    performance_region.map_or(Ok(()), |region| region.commit());
                let output_commit = output_region.commit();
                output_commit?;
                performance_commit?;
                ServiceReply {
                    result: update?,
                    ..ServiceReply::default()
                }
            }
            5 => {
                graph.start();
                ServiceReply::default()
            }
            6 => {
                graph.stop();
                ServiceReply::default()
            }
            7 => {
                if config.execution_mode == 1 {
                    ServiceReply::error(UNSUPPORTED_OPERATION)
                } else {
                    ServiceReply {
                        copy_handles: vec![
                            self.event
                                .handle()
                                .ok_or_else(|| wire::native("renderer event is not attached"))?,
                        ],
                        ..ServiceReply::default()
                    }
                }
            }
            8 => {
                graph.set_rendering_time_limit(u32::from_le_bytes(wire::input(c, 0)?));
                ServiceReply::default()
            }
            9 => wire::data(graph.rendering_time_limit().to_le_bytes()),
            11 => ServiceReply::error(
                if config.execution_mode == 1 && config.rendering_device == 1 {
                    INVALID_EXECUTION_CONTEXT_OPERATION
                } else {
                    UNSUPPORTED_OPERATION
                },
            ),
            12 => {
                graph.set_voice_drop_parameter(f32::from_le_bytes(wire::input(c, 0)?));
                ServiceReply::default()
            }
            13 => wire::data(graph.voice_drop_parameter().to_le_bytes()),
            _ => unreachable!(),
        })
    }
}
impl Service for RendererSession {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p == Protocol::Cmif {
            super::contracts::renderer(id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        {
            let mut state = self.inner.lock().unwrap();
            if state.closed {
                return Ok(());
            }
            state.closed = true;
            state.graph.as_mut().unwrap().stop();
        }
        let result = self
            .runtime
            .upgrade()
            .map_or(Ok(()), |runtime| runtime.unregister(self.id));
        let mut state = self.inner.lock().unwrap();
        state.graph.take();
        state.memory.take();
        if let Some(host) = self.host.upgrade() {
            for handle in [state.work_handle, state.process_handle] {
                if handle != 0 {
                    drop(host.close_handle(handle));
                }
            }
        }
        result
    }
}
