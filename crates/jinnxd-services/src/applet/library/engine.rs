//! Library applet state machines and the session that serializes their events.
//!
//! An applet reacts to three kinds of events: `Start`, interactive input from
//! the guest and provider answers. All of them enter through one session lock,
//! so applets never block a service thread on a provider. Answers that arrive
//! while the lock is held (a provider answering inside its call) are queued and
//! applied before the current operation releases the lock, so output is queued
//! and events are signalled before `Start` returns.
use super::super::{
    context::AppletContext,
    layers::{IndirectLayerSource, LayerSurface},
    provider::{Cancellable, ProviderAnswer, Reply, ReplyLifetime},
    storage::StorageData,
};
use crate::{
    application::wire,
    guest_event::{self, GuestEvent},
};
use jinnxd_ipc::ServiceFault;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, TryLockError, Weak},
};

pub(crate) trait LibraryApplet: Send {
    /// Starts the applet. `Ok` carries the result code returned to the guest.
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault>;
    /// The guest pushed interactive data after `Start`; pop it from `io`.
    fn interactive(&mut self, _io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        Ok(())
    }
    /// A provider answered an earlier request.
    fn answer(
        &mut self,
        _answer: ProviderAnswer,
        _io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        Ok(())
    }
    /// The result code `GetResult` returns to the guest.
    fn result(&mut self, _context: &AppletContext) -> Result<u32, ServiceFault> {
        Ok(0)
    }
    /// Draws the applet into the indirect layer; false when it has no image.
    fn draw(&mut self, _surface: &LayerSurface, _pixels: &mut [u8]) -> bool {
        false
    }
}

#[derive(Default)]
struct Channels {
    normal_in: VecDeque<StorageData>,
    interactive_in: VecDeque<StorageData>,
    normal_out: VecDeque<Vec<u8>>,
    interactive_out: VecDeque<Vec<u8>>,
}
pub(super) struct Events {
    pub(super) state_changed: GuestEvent,
    pub(super) normal_out: GuestEvent,
    pub(super) interactive_out: GuestEvent,
    /// The event of accessor command 170, which Switch 2 titles open; what
    /// signals it on the console is unknown, so it never signals.
    pub(super) command_170: GuestEvent,
}

/// The applet's view of its session during one event.
pub(crate) struct AppletIo<'a> {
    channels: &'a mut Channels,
    session: &'a Arc<AppletSession>,
}
impl AppletIo<'_> {
    pub(crate) fn context(&self) -> &AppletContext {
        &self.session.context
    }
    /// Oldest normal input, copied out of its storage. Applets read their input
    /// within the current session event, so the copy holds what the storage
    /// holds then.
    pub(crate) fn pop_normal(&mut self) -> Option<Vec<u8>> {
        let data = self.channels.normal_in.pop_front()?;
        let bytes = data.lock().unwrap().clone();
        Some(bytes)
    }
    /// Oldest normal input; an empty queue is a host fault.
    pub(crate) fn require_normal(&mut self) -> Result<Vec<u8>, ServiceFault> {
        self.pop_normal()
            .ok_or_else(|| wire::native("library applet normal input queue is empty"))
    }
    pub(crate) fn pop_interactive(&mut self) -> Option<Vec<u8>> {
        let data = self.channels.interactive_in.pop_front()?;
        let bytes = data.lock().unwrap().clone();
        Some(bytes)
    }
    pub(crate) fn push_normal(&mut self, data: Vec<u8>) {
        self.channels.normal_out.push_back(data);
        self.session.events.normal_out.signal();
    }
    pub(crate) fn push_interactive(&mut self, data: Vec<u8>) {
        self.channels.interactive_out.push_back(data);
        self.session.events.interactive_out.signal();
    }
    /// Signals the state-changed event.
    pub(crate) fn complete(&self) {
        self.session.events.state_changed.signal();
    }
    pub(crate) fn return_focus(&self) {
        self.session.context.focus.return_focus();
    }
    /// A reusable sink whose answers re-enter this session through
    /// `LibraryApplet::answer`, for frontends that report more than once.
    pub(crate) fn poster(&self) -> impl Fn(ProviderAnswer) + Send + Sync + 'static {
        let session = Arc::downgrade(self.session);
        move |answer| {
            if let Some(session) = session.upgrade() {
                session.post(answer);
            }
        }
    }
    /// A reply whose answer re-enters this session through `LibraryApplet::answer`.
    pub(crate) fn reply<T: Cancellable + Into<ProviderAnswer>>(&self) -> Reply<T> {
        let session = Arc::downgrade(self.session);
        Reply::new(move |answer: T| {
            if let Some(session) = session.upgrade() {
                session.post(answer.into());
            }
        })
        .with_lifetime(&self.session.alive)
    }
}

struct Inner {
    applet: Option<Box<dyn LibraryApplet>>,
    channels: Channels,
    started: bool,
}

/// One accessor's applet, queues and events.
pub(crate) struct AppletSession {
    alive: Arc<ReplyLifetime>,
    pub(super) context: Arc<AppletContext>,
    pub(super) events: Events,
    inner: Mutex<Inner>,
    answers: Mutex<VecDeque<ProviderAnswer>>,
}
impl AppletSession {
    pub(super) fn new(context: Arc<AppletContext>, applet: Box<dyn LibraryApplet>) -> Arc<Self> {
        Arc::new(Self {
            alive: ReplyLifetime::new(),
            context: context.clone(),
            events: Events {
                state_changed: GuestEvent::new(&context.wake),
                normal_out: GuestEvent::new(&context.wake),
                interactive_out: GuestEvent::new(&context.wake),
                command_170: GuestEvent::new(&context.wake),
            },
            inner: Mutex::new(Inner {
                applet: Some(applet),
                channels: Channels::default(),
                started: false,
            }),
            answers: Mutex::new(VecDeque::new()),
        })
    }

    pub(super) fn start(self: &Arc<Self>) -> Result<u32, ServiceFault> {
        self.run(|inner, session| {
            inner.started = true;
            let (applet, mut io) = split(inner, session)?;
            applet.start(&mut io)
        })
    }
    pub(super) fn push_normal(self: &Arc<Self>, data: StorageData) -> Result<(), ServiceFault> {
        self.run(|inner, _| {
            live(inner)?;
            inner.channels.normal_in.push_back(data);
            Ok(())
        })
    }
    /// A started applet handles the data within this push; before `Start` the
    /// data only waits in the queue.
    pub(super) fn push_interactive(
        self: &Arc<Self>,
        data: StorageData,
    ) -> Result<(), ServiceFault> {
        self.run(|inner, session| {
            inner.channels.interactive_in.push_back(data);
            if !inner.started {
                return live(inner);
            }
            let (applet, mut io) = split(inner, session)?;
            applet.interactive(&mut io)
        })
    }
    pub(super) fn pop_normal(self: &Arc<Self>) -> Result<Option<Vec<u8>>, ServiceFault> {
        self.run(|inner, _| {
            live(inner)?;
            Ok(inner.channels.normal_out.pop_front())
        })
    }
    pub(super) fn pop_interactive(self: &Arc<Self>) -> Result<Option<Vec<u8>>, ServiceFault> {
        self.run(|inner, _| {
            live(inner)?;
            Ok(inner.channels.interactive_out.pop_front())
        })
    }
    pub(super) fn result(self: &Arc<Self>) -> Result<u32, ServiceFault> {
        self.run(|inner, session| {
            let (applet, _) = split(inner, session)?;
            applet.result(&session.context)
        })
    }
    /// Drops the applet and its queues and closes the events' handles. Later
    /// answers are discarded.
    pub(super) fn close(&self) -> Result<(), ServiceFault> {
        let applet = self.inner.lock().unwrap().applet.take();
        self.alive.close();
        // Dropping the applet can drop pending replies, which post cancel
        // outcomes; they find the session closed.
        drop(applet);
        self.answers.lock().unwrap().clear();
        guest_event::close_all(
            "ServiceAm",
            [
                ("state_changed", &self.events.state_changed),
                ("normal_out", &self.events.normal_out),
                ("interactive_out", &self.events.interactive_out),
                ("command_170", &self.events.command_170),
            ],
        )
    }

    /// Runs one guest operation, then applies answers posted meanwhile.
    fn run<R>(
        self: &Arc<Self>,
        operation: impl FnOnce(&mut Inner, &Arc<Self>) -> Result<R, ServiceFault>,
    ) -> Result<R, ServiceFault> {
        let mut inner = self.inner.lock().unwrap();
        let result = operation(&mut inner, self);
        let drained = self.drain(&mut inner);
        drop(inner);
        self.drain_released();
        let value = result?;
        drained.map(|()| value)
    }
    fn post(self: &Arc<Self>, answer: ProviderAnswer) {
        self.answers.lock().unwrap().push_back(answer);
        self.drain_released();
    }
    /// Applies queued answers unless another thread holds the session; that
    /// holder checks the queue again after releasing it.
    fn drain_released(self: &Arc<Self>) {
        while !self.answers.lock().unwrap().is_empty() {
            let mut inner = match self.inner.try_lock() {
                Ok(inner) => inner,
                Err(TryLockError::WouldBlock) => return,
                Err(TryLockError::Poisoned(error)) => error.into_inner(),
            };
            if let Err(fault) = self.drain(&mut inner) {
                log::error!(target: "ServiceAm", "Library applet answer failed: {fault:?}");
            }
        }
    }
    fn drain(self: &Arc<Self>, inner: &mut Inner) -> Result<(), ServiceFault> {
        loop {
            let Some(answer) = self.answers.lock().unwrap().pop_front() else {
                return Ok(());
            };
            if inner.applet.is_none() {
                continue;
            }
            let (applet, mut io) = split(inner, self)?;
            applet.answer(answer, &mut io)?;
        }
    }
}
impl Drop for AppletSession {
    fn drop(&mut self) {
        self.alive.close();
    }
}
fn live(inner: &Inner) -> Result<(), ServiceFault> {
    if inner.applet.is_some() {
        Ok(())
    } else {
        Err(wire::native("library applet accessor is closed"))
    }
}
fn split<'a>(
    inner: &'a mut Inner,
    session: &'a Arc<AppletSession>,
) -> Result<(&'a mut dyn LibraryApplet, AppletIo<'a>), ServiceFault> {
    let Inner {
        applet, channels, ..
    } = inner;
    let applet = applet
        .as_deref_mut()
        .ok_or_else(|| wire::native("library applet accessor is closed"))?;
    Ok((applet, AppletIo { channels, session }))
}

/// The indirect-layer entry for an accessor: draws through its applet.
pub(super) struct SessionLayer(pub(super) Weak<AppletSession>);
impl IndirectLayerSource for SessionLayer {
    fn draw(&self, surface: &LayerSurface, pixels: &mut [u8]) -> bool {
        let Some(session) = self.0.upgrade() else {
            return false;
        };
        session
            .run(|inner, _| {
                Ok(inner
                    .applet
                    .as_deref_mut()
                    .is_some_and(|applet| applet.draw(surface, pixels)))
            })
            .unwrap_or_else(|fault| {
                log::error!(target: "ServiceAm", "Library applet answer failed: {fault:?}");
                false
            })
    }
}
