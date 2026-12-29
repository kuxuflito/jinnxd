//! The processor thread executes session command lists on their output devices.
//! A mailbox keeps it in lockstep with the manager thread, which also waits
//! on the processor's pacing deadline.
use super::mailbox::{Disconnected, Mailbox, MailboxReceiver, mailbox};
use super::{RendererOpener, RendererSession, SESSION_COUNT_MAX, device_fault, wire};
use jinnxd_audio::{
    device::{DeviceError, RendererOutput},
    pacing::QuantumPacer,
    renderer::DeviceChannels,
};
use jinnxd_common::host_time::HostInstant;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::RetainedProcessMemory;
use std::{
    sync::{Arc, Condvar, Mutex},
    thread::JoinHandle,
    time::Duration,
};

const AUDIO_PROCESSOR_MAX_UPDATE_TIME_NS: u128 = 5_760_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MailboxMessage {
    Start,
    Stop,
    RenderStart,
    RenderEnd,
}

/// Runtime pause state. The processor waits for resume before taking its
/// next message, including a stop message.
#[derive(Default)]
pub struct RendererControl {
    paused: Mutex<bool>,
    changed: Condvar,
}

impl RendererControl {
    pub fn set_paused(&self, paused: bool) {
        *self.paused.lock().unwrap() = paused;
        self.changed.notify_all();
    }

    fn wait_resumed(&self) {
        let mut paused = self.paused.lock().unwrap();
        while *paused {
            paused = self.changed.wait(paused).unwrap();
        }
    }
}

/// A generated command list handed to the processor: its session, whose DSP
/// state holds the commands, and the guest memory it renders from.
#[derive(Clone)]
pub(super) struct SubmittedCommands {
    pub(super) session: Arc<RendererSession>,
    pub(super) memory: RetainedProcessMemory,
}

/// Per session, the command list the processor has not finished yet.
#[derive(Default)]
pub(super) struct CommandLists(Mutex<[Option<SubmittedCommands>; SESSION_COUNT_MAX]>);

impl CommandLists {
    pub(super) fn send(&self, session_id: usize, commands: SubmittedCommands) {
        self.0.lock().unwrap()[session_id] = Some(commands);
    }

    pub(super) fn has_remaining_commands(&self, session_id: usize) -> bool {
        self.0.lock().unwrap()[session_id].is_some()
    }

    /// Each submitted list runs on its session's
    /// output device, and its slot clears once it has run.
    pub(super) fn process(&self, output_devices: &[Arc<dyn RendererOutput>; SESSION_COUNT_MAX]) {
        for (session_id, output) in output_devices.iter().enumerate() {
            let Some(commands) = self.0.lock().unwrap()[session_id].clone() else {
                continue;
            };
            commands
                .session
                .process_command_list(&commands.memory, &**output);
            self.0.lock().unwrap()[session_id] = None;
        }
    }
}

/// What the processor thread shares with its owner.
struct Shared {
    command_lists: CommandLists,
    output_devices: [Arc<dyn RendererOutput>; SESSION_COUNT_MAX],
    control: Arc<RendererControl>,
}

/// A started processor. Waiting runs on the manager thread, and start and stop
/// on the thread that registers or unregisters a session; the pacing state is
/// locked because these threads share the processor.
pub(super) struct AudioProcessor {
    shared: Arc<Shared>,
    mailbox: Mailbox<MailboxMessage>,
    origin: HostInstant,
    pacer: Mutex<QuantumPacer>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl AudioProcessor {
    /// Opens one output device per session with the host layout's
    /// channel count and starts the processor thread.
    pub(super) fn start(
        opener: &RendererOpener,
        layout: DeviceChannels,
        control: Arc<RendererControl>,
    ) -> Result<Arc<Self>, ServiceFault> {
        let output_devices = open_output_devices(opener, layout).map_err(device_fault)?;
        let shared = Arc::new(Shared {
            command_lists: CommandLists::default(),
            output_devices,
            control,
        });
        let (mailbox, receiver) = mailbox();
        let worker_shared = shared.clone();
        let worker = match std::thread::Builder::new()
            .name("AudioProcessor.Worker".into())
            .spawn(move || work(&worker_shared, &receiver).expect("audio processor owner is gone"))
        {
            Ok(worker) => worker,
            Err(error) => {
                close_output_devices(&shared.output_devices);
                return Err(ServiceFault::Native(Box::new(error)));
            }
        };
        let processor = Arc::new(Self {
            shared,
            mailbox,
            origin: HostInstant::now(),
            pacer: Mutex::new(QuantumPacer::new(0)),
            worker: Mutex::new(Some(worker)),
        });
        if let Err(error) = processor.start_handshake() {
            close_output_devices(&processor.shared.output_devices);
            return Err(error);
        }
        Ok(processor)
    }

    fn start_handshake(&self) -> Result<(), ServiceFault> {
        self.mailbox
            .send_message(MailboxMessage::Start)
            .map_err(native)?;
        if self.mailbox.receive_response().map_err(native)? != MailboxMessage::Start {
            return Err(wire::native("Audio Processor Start response was invalid!"));
        }
        Ok(())
    }

    /// The command lists the manager thread hands over.
    pub(super) fn command_lists(&self) -> &CommandLists {
        &self.shared.command_lists
    }

    /// The processor thread answers and ends, then the output
    /// devices close. The manager thread must have ended; its last wait
    /// took the processor's last response. Joining the processor thread
    /// releases its references before `stop` returns.
    pub(super) fn stop(&self) -> Result<(), ServiceFault> {
        let stopped = self
            .mailbox
            .send_message(MailboxMessage::Stop)
            .and_then(|()| self.mailbox.receive_response());
        let joined = self.worker.lock().unwrap().take().map(JoinHandle::join);
        close_output_devices(&self.shared.output_devices);
        if stopped.map_err(native)? != MailboxMessage::Stop {
            return Err(wire::native("Audio Processor Stop response was invalid!"));
        }
        if let Some(Err(_)) = joined {
            return Err(wire::native("audio processor thread failed"));
        }
        Ok(())
    }

    /// The manager thread hands the generated lists over.
    pub(super) fn signal(&self) {
        self.mailbox
            .send_message(MailboxMessage::RenderStart)
            .expect("audio processor is gone");
    }

    /// The manager thread waits for the processor to finish, then
    /// for the next quantum of the host-clock grid.
    pub(super) fn wait(&self) {
        let response = self
            .mailbox
            .receive_response()
            .expect("audio processor is gone");
        if response != MailboxMessage::RenderEnd {
            panic!("Audio Processor Wait response was invalid!");
        }
        let deadline = self.pacer.lock().unwrap().next_deadline(self.now());
        while let ahead @ 1.. = deadline - self.now() {
            std::thread::sleep(Duration::from_nanos(ahead as u64));
        }
    }

    fn now(&self) -> i64 {
        self.origin.elapsed().as_nanos() as i64
    }
}

/// Runs the processor thread.
fn work(shared: &Shared, mailbox: &MailboxReceiver<MailboxMessage>) -> Result<(), Disconnected> {
    if mailbox.receive_message()? != MailboxMessage::Start {
        panic!("Audio Processor Start message was invalid!");
    }
    mailbox.send_response(MailboxMessage::Start)?;
    mailbox.send_response(MailboxMessage::RenderEnd)?;
    log::info!(target: "AudioRenderer", "Work: Starting audio processor");
    loop {
        shared.control.wait_resumed();
        match mailbox.receive_message()? {
            MailboxMessage::Stop => break,
            MailboxMessage::RenderStart => {
                let start = HostInstant::now();
                shared.command_lists.process(&shared.output_devices);
                let elapsed = start.elapsed().as_nanos();
                if elapsed > AUDIO_PROCESSOR_MAX_UPDATE_TIME_NS {
                    log::debug!(target: "AudioRenderer", "Work: DSP too slow (exceeded by {}ns)",
                        elapsed - AUDIO_PROCESSOR_MAX_UPDATE_TIME_NS);
                }
                mailbox.send_response(MailboxMessage::RenderEnd)?;
            }
            MailboxMessage::Start | MailboxMessage::RenderEnd => {}
        }
    }
    log::info!(target: "AudioRenderer", "Work: Stopping audio processor");
    mailbox.send_response(MailboxMessage::Stop)
}

fn open_output_devices(
    opener: &RendererOpener,
    layout: DeviceChannels,
) -> Result<[Arc<dyn RendererOutput>; SESSION_COUNT_MAX], DeviceError> {
    let mut devices: [Option<Arc<dyn RendererOutput>>; SESSION_COUNT_MAX] = Default::default();
    for slot in &mut devices {
        match open_output_device(opener, layout) {
            Ok(device) => *slot = Some(device),
            Err(error) => {
                for device in devices.iter().flatten() {
                    device.close();
                }
                return Err(error);
            }
        }
    }
    Ok(devices.map(|device| device.expect("every output device opened")))
}

fn open_output_device(
    opener: &RendererOpener,
    layout: DeviceChannels,
) -> Result<Arc<dyn RendererOutput>, DeviceError> {
    let device = opener(layout.count())?;
    if let Err(error) = device.start() {
        device.close();
        return Err(error);
    }
    Ok(device)
}

fn close_output_devices(devices: &[Arc<dyn RendererOutput>; SESSION_COUNT_MAX]) {
    for device in devices {
        device.close();
    }
}

fn native(error: Disconnected) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
