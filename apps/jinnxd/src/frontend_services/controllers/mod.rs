//! The controller worker: it writes the controller settings the input owner
//! plays (setups, the order, shortcuts), reads and writes what the
//! Controllers screen edits, and keeps the profile files. SDL operations go
//! to the input owner as [`Event::InputOperation`].
use super::store::{ConfigStore, Result};
use jinnxd_host::{frontend::services::*, native_input::*};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
    time::Duration,
};
use writes::Writes;

mod profiles;
mod shortcuts;
#[cfg(test)]
mod tests;
mod writes;

type Waker = Arc<dyn Fn() + Send + Sync>;
struct Port {
    send: SyncSender<Command>,
    events: Mutex<VecDeque<Event>>,
    waker: Mutex<Option<Waker>>,
    closed: AtomicBool,
}
impl Port {
    fn emit(&self, event: Event) {
        let mut events = self.events.lock().unwrap();
        // A new owner request follows acknowledgement of the previous one.
        if let Event::InputOperation { .. } = &event {
            events.retain(|e| !matches!(e, Event::InputOperation { .. }));
        }
        if events.len() >= 64 {
            events.retain(|e| {
                matches!(
                    e,
                    Event::InputOperation { .. }
                        | Event::ControllerOrderApplied { .. }
                        | Event::Controllers(_)
                )
            });
        }
        events.push_back(event);
        drop(events);
        let wake = self.waker.lock().unwrap().clone();
        if let Some(wake) = wake {
            wake();
        }
    }
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(SendError::Closed);
        }
        self.send.try_send(command).map_err(|e| match e {
            TrySendError::Full(_) => SendError::Full,
            TrySendError::Disconnected(_) => SendError::Closed,
        })
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().pop_front()
    }
    fn set_waker(&self, wake: Option<Waker>) {
        *self.waker.lock().unwrap() = wake.clone();
        if !self.events.lock().unwrap().is_empty()
            && let Some(wake) = wake
        {
            wake();
        }
    }
}
pub(crate) struct ControllerService {
    port: Arc<Port>,
    worker: Option<JoinHandle<()>>,
}
impl ControllerService {
    pub(crate) fn new(store: ConfigStore) -> Result<Self> {
        let (send, receive) = mpsc::sync_channel(32);
        let port = Arc::new(Port {
            send,
            events: Mutex::new(VecDeque::new()),
            waker: Mutex::new(None),
            closed: AtomicBool::new(false),
        });
        let output = port.clone();
        let worker = thread::Builder::new()
            .name("controller-services".into())
            .spawn(move || {
                let mut editor = Editor::new(store);
                editor.writes.check(&editor.store, &output);
                while !output.closed.load(Ordering::Acquire) {
                    match receive.recv_timeout(Duration::from_millis(60)) {
                        Ok(command) => editor.command(command, &output),
                        Err(mpsc::RecvTimeoutError::Timeout) => editor.tick(&output),
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            port,
            worker: Some(worker),
        })
    }
    pub(crate) fn port(&self) -> Services {
        self.port.clone()
    }
}
impl Drop for ControllerService {
    fn drop(&mut self) {
        self.port.closed.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            drop(worker.join());
        }
    }
}

const UNEXPECTED: &str = "The input owner returned an unexpected response.";
/// What the outstanding input owner request is for.
enum Pending {
    /// A Controllers screen's setup change of `identity`, answered with its
    /// request.
    Edit { request: u64, identity: String },
    /// A Controllers screen's reset, answered with its request.
    Reset(u64),
    /// A Controllers screen's setup read, answered with its request.
    Read(u64),
    /// A controller screen's order, answered with its request.
    Order(u64),
}
struct Editor {
    store: ConfigStore,
    serial: u64,
    pending: Option<(u64, Pending)>,
    writes: Writes,
}
impl Editor {
    fn new(store: ConfigStore) -> Self {
        Self {
            store,
            serial: 0,
            pending: None,
            writes: Writes::default(),
        }
    }
    /// Asks the input owner for `operation`, unless a request is outstanding.
    fn request(
        &mut self,
        operation: InputOperation,
        pending: Pending,
        output: &Port,
    ) -> Result<()> {
        if self.pending.is_some() {
            return Err("Wait for the input owner to finish the current operation.".into());
        }
        self.serial += 1;
        self.pending = Some((self.serial, pending));
        output.emit(Event::InputOperation {
            request: self.serial,
            operation,
        });
        Ok(())
    }
    fn command(&mut self, command: Command, output: &Port) {
        match command {
            Command::InputCompleted { request, result } => {
                if self.pending.as_ref().is_some_and(|(id, _)| *id == request) {
                    let (_, pending) = self.pending.take().unwrap();
                    self.completed(pending, result, output);
                }
            }
            Command::Controllers { request, operation } => {
                self.screen_operation(request, operation, output)
            }
            Command::ControllerOrder {
                request,
                scope,
                players,
            } => {
                let operation = InputOperation::Reorder {
                    players: players
                        .iter()
                        .map(|player| (player.info.id.clone(), player.style))
                        .collect(),
                    game: scope == OrderScope::Game,
                };
                if let Err(error) = self.request(operation, Pending::Order(request), output) {
                    output.emit(Event::ControllerOrderApplied {
                        request,
                        result: Err(error),
                    });
                }
            }
            Command::SaveControllers(save) => {
                self.writes.controllers(save);
                self.writes.flush(&self.store, output);
            }
            command => {
                log::warn!(target: "Configuration", "The controller service ignores {command:?}.")
            }
        }
    }
    fn completed(
        &mut self,
        pending: Pending,
        result: std::result::Result<InputOperationResult, String>,
        output: &Port,
    ) {
        match pending {
            Pending::Order(request) => {
                let result = match result {
                    Ok(InputOperationResult::Reordered(saved)) => {
                        if let Some(order) = saved {
                            self.writes.order(order);
                            self.writes.flush(&self.store, output);
                        }
                        Ok(())
                    }
                    Ok(_) => Err(UNEXPECTED.to_owned()),
                    Err(error) => Err(error),
                };
                output.emit(Event::ControllerOrderApplied { request, result });
            }
            Pending::Edit { request, identity } => {
                let result = match result {
                    Ok(InputOperationResult::SetupSaved(change)) => {
                        self.saved(identity, change, output);
                        Ok(())
                    }
                    Ok(_) => Err(UNEXPECTED.to_owned()),
                    Err(error) => Err(error),
                };
                output.emit(Event::Controllers(ControllersEvent::Done {
                    request,
                    result,
                }));
            }
            Pending::Read(request) => {
                let result = match result {
                    Ok(InputOperationResult::Setup(body)) => Ok(body),
                    Ok(_) => Err(UNEXPECTED.to_owned()),
                    Err(error) => Err(error),
                };
                output.emit(Event::Controllers(ControllersEvent::Read {
                    request,
                    result,
                }));
            }
            Pending::Reset(request) => {
                let result = match result {
                    Ok(InputOperationResult::ControllersReset) => Ok(()),
                    Ok(_) => Err(UNEXPECTED.to_owned()),
                    Err(error) => Err(error),
                };
                output.emit(Event::Controllers(ControllersEvent::Done {
                    request,
                    result,
                }));
            }
        }
    }
    /// The input owner plays an edited setup: it is written, unless the
    /// settings can't be (`None`).
    fn saved(&mut self, identity: String, change: Option<SetupChange>, output: &Port) {
        if let Some(change) = change {
            self.writes.setup(identity, change);
            self.writes.flush(&self.store, output);
        }
    }
    /// A Controllers screen request.
    fn screen_operation(&mut self, request: u64, operation: ControllersOperation, output: &Port) {
        let edit = |identity: String, edit| {
            (
                InputOperation::EditSetup {
                    identity: identity.clone(),
                    edit,
                },
                Pending::Edit { request, identity },
            )
        };
        let (operation, pending) = match operation {
            ControllersOperation::SetName { identity, name } => {
                edit(identity, SetupEdit::Name(name))
            }
            ControllersOperation::SetType { identity, style } => {
                edit(identity, SetupEdit::Style(style))
            }
            // The settings are cleared first; a failed write changes nothing.
            ControllersOperation::Reset => {
                if let Err(error) = self.writes.reset(&self.store, output) {
                    log::error!(target: "Configuration", "Couldn't reset the controller settings: {error}");
                    output.emit(Event::Controllers(ControllersEvent::Done {
                        request,
                        result: Err("Couldn't reset controller settings.".into()),
                    }));
                    return;
                }
                (InputOperation::ResetControllers, Pending::Reset(request))
            }
            ControllersOperation::Read(MappingTarget::Setup(identity)) => {
                (InputOperation::Setup(identity), Pending::Read(request))
            }
            ControllersOperation::Read(MappingTarget::Shortcuts) => {
                let result = shortcuts::read(&self.store);
                output.emit(Event::Controllers(ControllersEvent::Read {
                    request,
                    result,
                }));
                return;
            }
            ControllersOperation::Write {
                target: MappingTarget::Setup(identity),
                value,
            } => edit(identity, SetupEdit::Body(value)),
            ControllersOperation::Write {
                target: MappingTarget::Shortcuts,
                value,
            } => {
                let result = shortcuts::write(&self.store, value);
                output.emit(Event::Controllers(ControllersEvent::Done {
                    request,
                    result,
                }));
                return;
            }
            ControllersOperation::RestoreDefaults(identity) => edit(identity, SetupEdit::Remove),
            ControllersOperation::Profiles {
                keyboard,
                operation,
            } => {
                output.emit(Event::Controllers(profiles::run(
                    &self.store,
                    request,
                    keyboard,
                    operation,
                )));
                return;
            }
        };
        if let Err(error) = self.request(operation, pending, output) {
            output.emit(Event::Controllers(ControllersEvent::Done {
                request,
                result: Err(error),
            }));
        }
    }
    fn tick(&mut self, output: &Port) {
        self.writes.retry(&self.store, output);
    }
}
