//! A job's CPU part: the CPU precompile session of the runtime, on its own
//! thread so the services keep answering while it runs.
use super::super::{LaunchSnapshot, store::Result};
use jinnxd_content::keys::KeySet;
use jinnxd_runtime::SessionControl;
use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread::JoinHandle,
};

enum Message {
    Started(SessionControl),
    Progress { done: u64, total: u64 },
    Finished(Result<()>),
}

/// What a running pass reported since the last poll.
#[derive(Default)]
pub(super) struct Report {
    /// The latest fraction of the units found so far that are done.
    pub progress: Option<f64>,
    /// The pass ended: its result. The launch lease is released by then.
    pub finished: Option<Result<()>>,
}

pub(super) struct CpuPass {
    messages: Receiver<Message>,
    control: Option<SessionControl>,
    stop_requested: bool,
    thread: Option<JoinHandle<()>>,
}
impl CpuPass {
    pub(super) fn start(snapshot: LaunchSnapshot, keys: KeySet) -> Result<Self> {
        let (sender, messages) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("Precompile.Cpu".into())
            .spawn(move || {
                let result = run(snapshot, keys, &sender);
                // The worker that waits for the result may have closed.
                drop(sender.send(Message::Finished(result)));
            })
            .map_err(|error| format!("Couldn't start precompiling: {error}"))?;
        Ok(Self {
            messages,
            control: None,
            stop_requested: false,
            thread: Some(thread),
        })
    }
    /// Ends the pass at its next check; the work so far is kept.
    pub(super) fn stop(&mut self) {
        self.stop_requested = true;
        if let Some(control) = &self.control {
            control.stop();
        }
    }
    pub(super) fn poll(&mut self) -> Report {
        let mut report = Report::default();
        loop {
            match self.messages.try_recv() {
                Ok(Message::Started(control)) => {
                    if self.stop_requested {
                        control.stop();
                    }
                    self.control = Some(control);
                }
                Ok(Message::Progress { done, total }) if total > 0 => {
                    report.progress = Some(done as f64 / total as f64);
                }
                Ok(Message::Progress { .. }) => {}
                Ok(Message::Finished(result)) => {
                    if let Some(thread) = self.thread.take() {
                        // A panic was reported by the panic hook.
                        drop(thread.join());
                    }
                    report.finished = Some(result);
                    return report;
                }
                Err(TryRecvError::Empty) => return report,
                Err(TryRecvError::Disconnected) => {
                    report.finished = Some(Err("Precompiling stopped unexpectedly.".into()));
                    return report;
                }
            }
        }
    }
}
impl Drop for CpuPass {
    /// A pass still running when the services close is stopped and joined.
    fn drop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        self.stop();
        // Ends when the thread drops its sender.
        for message in self.messages.iter() {
            if let Message::Started(control) = message {
                control.stop();
            }
        }
        drop(thread.join());
    }
}

fn run(snapshot: LaunchSnapshot, keys: KeySet, sender: &Sender<Message>) -> Result<()> {
    let config = &snapshot.config;
    let options = config.runtime_options()?;
    let mut policy = jinnxd_runtime::application_state_options(&options);
    if let Some(path) = &config.paths.mods_directory {
        policy.mods_directory = path.clone();
    }
    policy.mod_selections = config.launch.mods.as_ref().map(|entries| {
        entries
            .iter()
            .map(|entry| jinnxd_catalog::ModSelection {
                name: None,
                path: entry.path.to_string_lossy().into_owned(),
                enabled: entry.enabled,
            })
            .collect()
    });
    policy.enabled_cheats = config.launch.enabled_cheats.clone();
    let state = Arc::new(jinnxd_runtime::ApplicationState::new(policy));
    let mut request = config.launch_request()?;
    request.mode = jinnxd_runtime::LaunchMode::PrecompileCpu;
    let providers = jinnxd_runtime::RuntimeProviders {
        accounts: Some(snapshot.accounts.clone()),
        keys: Some(keys),
        application: Some(state.clone()),
        romfs_mods: Some(state.romfs_mods()),
        nro_patches: Some(state.nro_patches()),
        selection_overrides: Some(config.selection_overrides()),
        ..Default::default()
    };
    let mut session = jinnxd_runtime::Session::prepare(options, request, providers)
        .map_err(|error| error.to_string())?;
    // The worker that would stop the pass may have closed.
    drop(sender.send(Message::Started(session.control())));
    let progress = sender.clone();
    session
        .precompile_cpu_reporting(move |done, total| {
            drop(progress.send(Message::Progress { done, total }));
        })
        .map_err(|error| error.to_string())
}
