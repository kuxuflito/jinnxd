//! Nonblocking guest applet transport. Replies and inline events run outside mailbox locks.
use jinnxd_services::applet::provider::*;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

const WAITERS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiRequestId {
    pub guest: u64,
    pub serial: u64,
    pub generation: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prompt {
    User(UserSelectRequest),
    Controllers(ControllerSupportRequest),
    Text(TextInputRequest),
    Error(ErrorReport),
    Web(WebRequest),
    Cabinet(AmiiboSettingsRequest),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptView {
    pub id: UiRequestId,
    pub request: Prompt,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineView {
    pub id: UiRequestId,
    pub view: InlineKeyboardView,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppletSnapshot {
    pub prompt: Option<PromptView>,
    pub inline: Option<InlineView>,
    pub captures_input: bool,
    pub pauses_game: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppletAnswer {
    User(UserSelection),
    Controllers(ControllerSupportAnswer),
    Text(TextInputAnswer),
    Error(ErrorAcknowledgement),
    Web(WebExit),
    Cabinet(AmiiboSettingsAnswer),
}
enum Response {
    User(Reply<UserSelection>),
    Controllers(Reply<ControllerSupportAnswer>),
    Text(Reply<TextInputAnswer>),
    Error(Reply<ErrorAcknowledgement>),
    Web(Reply<WebExit>),
    Cabinet(Reply<AmiiboSettingsAnswer>),
}
impl Response {
    fn is_live(&self) -> bool {
        match self {
            Self::User(r) => r.is_live(),
            Self::Controllers(r) => r.is_live(),
            Self::Text(r) => r.is_live(),
            Self::Error(r) => r.is_live(),
            Self::Web(r) => r.is_live(),
            Self::Cabinet(r) => r.is_live(),
        }
    }
    fn on_close(&mut self, callback: Arc<dyn Fn() + Send + Sync>) {
        match self {
            Self::User(r) => r.on_close(callback),
            Self::Controllers(r) => r.on_close(callback),
            Self::Text(r) => r.on_close(callback),
            Self::Error(r) => r.on_close(callback),
            Self::Web(r) => r.on_close(callback),
            Self::Cabinet(r) => r.on_close(callback),
        }
    }
    fn accepts(&self, answer: &AppletAnswer) -> bool {
        matches!(
            (self, answer),
            (Self::User(_), AppletAnswer::User(_))
                | (Self::Controllers(_), AppletAnswer::Controllers(_))
                | (Self::Text(_), AppletAnswer::Text(_))
                | (Self::Error(_), AppletAnswer::Error(_))
                | (Self::Web(_), AppletAnswer::Web(_))
                | (Self::Cabinet(_), AppletAnswer::Cabinet(_))
        )
    }
    fn send(self, answer: AppletAnswer) {
        match (self, answer) {
            (Self::User(r), AppletAnswer::User(a)) => r.send(a),
            (Self::Controllers(r), AppletAnswer::Controllers(a)) => r.send(a),
            (Self::Text(r), AppletAnswer::Text(a)) => r.send(a),
            (Self::Error(r), AppletAnswer::Error(a)) => r.send(a),
            (Self::Web(r), AppletAnswer::Web(a)) => r.send(a),
            (Self::Cabinet(r), AppletAnswer::Cabinet(a)) => r.send(a),
            _ => unreachable!("answer type checked before removing reply"),
        }
    }
}
struct Pending {
    view: PromptView,
    alive: Arc<AtomicBool>,
    response: Response,
}
impl Pending {
    fn live(&self) -> bool {
        self.alive.load(Ordering::Acquire) && self.response.is_live()
    }
}
struct Inline {
    id: UiRequestId,
    alive: Arc<AtomicBool>,
    view: InlineKeyboardView,
    events: Option<InlineEvents>,
}
#[derive(Default)]
struct State {
    guests: Vec<std::sync::Weak<AtomicBool>>,
    closed: bool,
    active: Option<Pending>,
    waiting: VecDeque<Pending>,
    inline: Vec<Inline>,
}
impl State {
    /// Return removed replies to the caller, which drops them after unlocking.
    fn prune(&mut self) -> Vec<Pending> {
        let mut removed = Vec::new();
        if self.active.as_ref().is_some_and(|p| !p.live()) {
            removed.extend(self.active.take());
        }
        let mut kept = VecDeque::new();
        for p in self.waiting.drain(..) {
            if p.live() {
                kept.push_back(p);
            } else {
                removed.push(p);
            }
        }
        self.waiting = kept;
        self.inline.retain(|i| i.alive.load(Ordering::Acquire));
        if self.active.is_none() {
            self.active = self.waiting.pop_front();
        }
        removed
    }
}
#[derive(Default)]
pub struct InteractiveApplets {
    state: Mutex<State>,
    next: AtomicU64,
    wake: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}
impl InteractiveApplets {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    pub fn set_wake(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.wake.lock().unwrap() = wake;
    }
    fn wake(&self) {
        let wake = self.wake.lock().unwrap().clone();
        if let Some(wake) = wake {
            wake();
        }
    }
    /// Retain the returned guard for the preparation/guest lifetime. Drop cancels its requests.
    pub fn guest(self: &Arc<Self>) -> GuestApplets {
        let alive = Arc::new(AtomicBool::new(true));
        let mut state = self.state.lock().unwrap();
        state.guests.retain(|guest| guest.strong_count() > 0);
        state.guests.push(Arc::downgrade(&alive));
        drop(state);
        GuestApplets {
            provider: Arc::new(GuestProvider {
                mailbox: self.clone(),
                guest: self.serial(),
                alive,
            }),
        }
    }
    fn serial(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed) + 1
    }
    pub fn snapshot(&self) -> AppletSnapshot {
        let mut state = self.state.lock().unwrap();
        let removed = state.prune();
        let prompt = state.active.as_ref().map(|p| p.view.clone());
        let inline = state
            .inline
            .iter()
            .rev()
            .find(|i| i.view.active)
            .map(|i| InlineView {
                id: i.id,
                view: i.view.clone(),
            });
        let pauses_game = prompt.as_ref().is_some_and(|p| {
            matches!(
                p.request,
                Prompt::Error(_) | Prompt::Cabinet(_) | Prompt::User(_)
            )
        });
        let snapshot = AppletSnapshot {
            captures_input: prompt.is_some() || inline.is_some(),
            pauses_game,
            prompt,
            inline,
        };
        drop(state);
        drop(removed);
        snapshot
    }
    pub fn answer(&self, id: UiRequestId, answer: AppletAnswer) -> bool {
        let mut state = self.state.lock().unwrap();
        let removed = state.prune();
        let matches = state
            .active
            .as_ref()
            .is_some_and(|p| p.view.id == id && p.response.accepts(&answer));
        let pending = if matches { state.active.take() } else { None };
        if state.active.is_none() {
            state.active = state.waiting.pop_front();
        }
        drop(state);
        drop(removed);
        if let Some(p) = pending {
            p.response.send(answer);
            self.wake();
            true
        } else {
            false
        }
    }
    pub fn inline_event(&self, id: UiRequestId, event: InlineKeyboardEvent) -> bool {
        let mut state = self.state.lock().unwrap();
        // A foreground prompt covers the inline keyboard and owns its input.
        let events = if state.active.is_none() {
            state
                .inline
                .iter_mut()
                .find(|i| i.id == id && i.view.active && i.alive.load(Ordering::Acquire))
                .and_then(|i| {
                    let events = i.events.clone()?;
                    match &event {
                        InlineKeyboardEvent::TextChanged { text, cursor } => {
                            i.view.text = text.clone();
                            i.view.cursor = *cursor;
                        }
                        InlineKeyboardEvent::DecidedEnter | InlineKeyboardEvent::DecidedCancel => {
                            i.view.active = false
                        }
                    }
                    Some(events)
                })
        } else {
            None
        };
        drop(state);
        if let Some(events) = events {
            match event {
                InlineKeyboardEvent::TextChanged { text, cursor } => {
                    events.change_text(&text, cursor)
                }
                InlineKeyboardEvent::DecidedEnter => events.decide_enter(),
                InlineKeyboardEvent::DecidedCancel => events.decide_cancel(),
            }
            self.wake();
            true
        } else {
            false
        }
    }
    /// Invalidate all current guest generations without closing the persistent shell.
    pub fn cancel_guests(&self) {
        let mut state = self.state.lock().unwrap();
        for guest in state.guests.drain(..).filter_map(|guest| guest.upgrade()) {
            guest.store(false, Ordering::Release);
        }
        let removed = state.prune();
        drop(state);
        drop(removed);
        self.wake();
    }
    pub fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        let active = state.active.take();
        let waiting = std::mem::take(&mut state.waiting);
        state.inline.clear();
        drop(state);
        drop(active);
        drop(waiting);
        self.wake();
    }
    fn enqueue(&self, pending: Pending) {
        let mut state = self.state.lock().unwrap();
        let removed = state.prune();
        let accepted = !state.closed && pending.live() && state.waiting.len() < WAITERS;
        let rejected = if accepted {
            if state.active.is_none() {
                state.active = Some(pending);
            } else {
                state.waiting.push_back(pending);
            }
            None
        } else {
            Some(pending)
        };
        drop(state);
        drop(removed);
        drop(rejected);
        self.wake();
    }
    fn prune(&self) {
        let removed = self.state.lock().unwrap().prune();
        drop(removed);
        self.wake();
    }
}
/// Explicit lifetime owner. Provider clones never keep a stopped guest's prompts open.
pub struct GuestApplets {
    provider: Arc<GuestProvider>,
}
impl GuestApplets {
    pub fn provider(&self) -> Arc<dyn AppletProvider> {
        self.provider.clone()
    }
    pub fn generation(&self) -> u64 {
        self.provider.guest
    }
    pub fn close(&self) {
        self.provider.alive.store(false, Ordering::Release);
        self.provider.mailbox.prune();
    }
}
impl Drop for GuestApplets {
    fn drop(&mut self) {
        self.close();
    }
}
struct GuestProvider {
    mailbox: Arc<InteractiveApplets>,
    guest: u64,
    alive: Arc<AtomicBool>,
}
impl GuestProvider {
    fn id(&self) -> UiRequestId {
        UiRequestId {
            guest: self.guest,
            serial: self.mailbox.serial(),
            generation: 0,
        }
    }
    fn request(&self, request: Prompt, mut response: Response) {
        let mailbox = Arc::downgrade(&self.mailbox);
        response.on_close(Arc::new(move || {
            if let Some(mailbox) = mailbox.upgrade() {
                mailbox.prune();
            }
        }));
        self.mailbox.enqueue(Pending {
            view: PromptView {
                id: self.id(),
                request,
            },
            alive: self.alive.clone(),
            response,
        });
    }
}
impl AppletProvider for GuestProvider {
    fn creates_users(&self) -> bool {
        true
    }
    fn select_user(&self, r: UserSelectRequest, reply: Reply<UserSelection>) {
        self.request(Prompt::User(r), Response::User(reply));
    }
    fn controller_support(
        &self,
        r: ControllerSupportRequest,
        reply: Reply<ControllerSupportAnswer>,
    ) {
        self.request(Prompt::Controllers(r), Response::Controllers(reply));
    }
    fn text_input(&self, r: TextInputRequest, reply: Reply<TextInputAnswer>) {
        self.request(Prompt::Text(r), Response::Text(reply));
    }
    fn show_error(&self, r: ErrorReport, reply: Reply<ErrorAcknowledgement>) {
        self.request(Prompt::Error(r), Response::Error(reply));
    }
    fn web_session(&self, r: WebRequest, reply: Reply<WebExit>) {
        self.request(Prompt::Web(r), Response::Web(reply));
    }
    fn amiibo_settings(&self, r: AmiiboSettingsRequest, reply: Reply<AmiiboSettingsAnswer>) {
        self.request(Prompt::Cabinet(r), Response::Cabinet(reply));
    }
    fn inline_keyboard(&self, _: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend> {
        let id = self.id();
        let mut state = self.mailbox.state.lock().unwrap();
        if !state.closed && self.alive.load(Ordering::Acquire) && state.inline.len() < WAITERS {
            state.inline.push(Inline {
                id,
                alive: self.alive.clone(),
                view: InlineKeyboardView::default(),
                events: None,
            });
        }
        Box::new(InlineFrontend {
            mailbox: self.mailbox.clone(),
            id,
        })
    }
}
struct InlineFrontend {
    mailbox: Arc<InteractiveApplets>,
    id: UiRequestId,
}
impl InlineKeyboardFrontend for InlineFrontend {
    fn update(&mut self, view: &InlineKeyboardView, events: &InlineEvents) {
        let mut state = self.mailbox.state.lock().unwrap();
        if let Some(i) = state
            .inline
            .iter_mut()
            .find(|i| i.id.serial == self.id.serial)
        {
            if view.active && !i.view.active {
                i.id.generation += 1;
            }
            i.view = view.clone();
            i.events = Some(events.clone());
        } else if view.active {
            // A closed/full frontend must not leave an inline guest waiting forever.
            drop(state);
            events.decide_cancel();
            self.mailbox.wake();
            return;
        }
        drop(state);
        self.mailbox.wake();
    }
}
impl Drop for InlineFrontend {
    fn drop(&mut self) {
        self.mailbox
            .state
            .lock()
            .unwrap()
            .inline
            .retain(|i| i.id.serial != self.id.serial);
        self.mailbox.wake();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn users() -> UserSelectRequest {
        UserSelectRequest {
            mode: UserSelectMode::Select,
            invalid_users: Vec::new(),
            permit_creation: false,
            show_skip: false,
        }
    }
    #[test]
    fn fifo_is_deferred_bounded_and_closes_outside_locks() {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let seen = Arc::new(Mutex::new(Vec::new()));
        for n in 0..10 {
            let seen = seen.clone();
            let again = mailbox.clone();
            guest.provider().select_user(
                users(),
                Reply::new(move |a| {
                    let _ = again.snapshot();
                    seen.lock().unwrap().push((n, a));
                }),
            );
        }
        assert_eq!(*seen.lock().unwrap(), [(9, UserSelection::Cancelled)]);
        let id = mailbox.snapshot().prompt.unwrap().id;
        assert!(mailbox.answer(id, AppletAnswer::User(UserSelection::Skipped)));
        assert!(!mailbox.answer(id, AppletAnswer::User(UserSelection::Cancelled)));
        assert_eq!(seen.lock().unwrap()[1], (0, UserSelection::Skipped));
        guest.close();
        assert_eq!(seen.lock().unwrap().len(), 10);
        assert!(!mailbox.snapshot().captures_input);
        assert_ne!(guest.generation(), mailbox.guest().generation());
    }
    #[test]
    fn inline_reopen_rejects_stale_decisions_and_drop_hides() {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let events = InlineEvents::new(move |event| sink.lock().unwrap().push(event));
        let mut frontend = guest.provider().inline_keyboard(InlineKeyboardOpen {
            lib_mode: 0,
            five_plus: false,
        });
        let mut view = InlineKeyboardView {
            active: true,
            ..Default::default()
        };
        frontend.update(&view, &events);
        let old = mailbox.snapshot().inline.unwrap().id;
        view.active = false;
        frontend.update(&view, &events);
        view.active = true;
        frontend.update(&view, &events);
        let new = mailbox.snapshot().inline.unwrap().id;
        assert_ne!(old, new);
        assert!(!mailbox.inline_event(old, InlineKeyboardEvent::DecidedEnter));
        assert!(mailbox.inline_event(new, InlineKeyboardEvent::DecidedEnter));
        assert_eq!(seen.lock().unwrap().len(), 1);
        drop(frontend);
        assert!(!mailbox.snapshot().captures_input);
    }
    #[test]
    fn answers_allow_reentrant_followup_and_shutdown_rejects_it() {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let provider = guest.provider();
        let provider2 = provider.clone();
        provider.select_user(
            users(),
            Reply::new(move |_| provider2.select_user(users(), Reply::new(|_| {}))),
        );
        let id = mailbox.snapshot().prompt.unwrap().id;
        assert!(mailbox.answer(id, AppletAnswer::User(UserSelection::Cancelled)));
        assert!(mailbox.snapshot().captures_input);
        mailbox.close();
        assert!(!mailbox.snapshot().captures_input);
        provider.select_user(
            users(),
            Reply::new(|a| assert_eq!(a, UserSelection::Cancelled)),
        );
        assert!(!mailbox.snapshot().captures_input);
    }
    #[test]
    fn closed_frontend_cancels_new_inline_keyboard_requests() {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        mailbox.close();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let events = InlineEvents::new(move |e| sink.lock().unwrap().push(e));
        let mut keyboard = guest.provider().inline_keyboard(InlineKeyboardOpen {
            lib_mode: 0,
            five_plus: false,
        });
        keyboard.update(
            &InlineKeyboardView {
                active: true,
                ..Default::default()
            },
            &events,
        );
        assert_eq!(*seen.lock().unwrap(), [InlineKeyboardEvent::DecidedCancel]);
        assert!(!mailbox.snapshot().captures_input);
    }
}

#[cfg(test)]
mod ipc_tests {
    use super::*;
    use jinnxd_ipc::{Message, Protocol, RequestContext, Service, ServiceReply};
    use jinnxd_services::{
        applet::{
            context::{AppletContext, AppletFocus},
            library::{AppletId, LibraryAppletCreator},
            storage::StorageService,
        },
        application::AccountStore,
    };
    #[expect(
        dead_code,
        reason = "applet IPC tests use the shared receiver without its network dispatch and buffer helpers"
    )]
    mod receiver {
        include!("../../../jinnxd-services/tests/support/network_receiver.rs");
    }
    struct Focus;
    impl AppletFocus for Focus {
        fn return_focus(&self) {}
    }
    fn call(
        receiver: &mut receiver::Receiver,
        service: &dyn Service,
        id: u32,
        data: &[u8],
    ) -> ServiceReply {
        call_with(receiver, service, id, data, Vec::new())
    }
    fn call_with(
        receiver: &mut receiver::Receiver,
        service: &dyn Service,
        id: u32,
        data: &[u8],
        objects: Vec<Option<jinnxd_ipc::ServiceObject>>,
    ) -> ServiceReply {
        let mut bytes = [0; 0x100];
        bytes[..4].copy_from_slice(&4u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&16u32.to_le_bytes());
        let message = Message::decode(&bytes).unwrap();
        let reply = service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects,
            buffers: Vec::new(),
            receive_buffers: Vec::new(),
            host: receiver,
            publication: None,
        });
        assert!(reply.fault.is_none(), "{:?}", reply.fault);
        reply
    }
    /// Pushes the common arguments and `PselUiSettings` for a selection.
    fn push_select(receiver: &mut receiver::Receiver, accessor: &dyn Service) {
        let mut common = vec![0; 0x20];
        common[8..12].copy_from_slice(&0x20000u32.to_le_bytes());
        for input in [common, vec![0; 0xa0]] {
            let storage = Arc::new(StorageService::new(input, false));
            call_with(receiver, accessor, 100, &[], vec![Some(storage)]);
        }
    }
    #[test]
    fn accessor_defers_output_and_close_prunes_without_ui_tick() {
        let mut receiver = receiver::Receiver::new();
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let path = std::env::temp_dir().join(format!("host-applet-ipc-{}", std::process::id()));
        let accounts = Arc::new(AccountStore::open(&path, None).unwrap());
        let creator = LibraryAppletCreator::new(AppletContext::new(
            &receiver.server,
            guest.provider(),
            accounts,
            Arc::new(Focus),
        ));
        let create = || {
            let mut data = AppletId::PLAYER_SELECT.0.to_le_bytes().to_vec();
            data.extend(0u32.to_le_bytes());
            data
        };
        let accessor = call(&mut receiver, &creator, 0, &create())
            .objects
            .remove(0)
            .unwrap();
        push_select(&mut receiver, &*accessor);
        assert_eq!(call(&mut receiver, &*accessor, 10, &[]).result, 0);
        assert_eq!(
            call(&mut receiver, &*accessor, 101, &[]).result,
            jinnxd_services::applet::result::NOT_AVAILABLE
        );
        let id = mailbox.snapshot().prompt.unwrap().id;
        assert!(mailbox.answer(id, AppletAnswer::User(UserSelection::Skipped)));
        let storage = call(&mut receiver, &*accessor, 101, &[])
            .objects
            .remove(0)
            .unwrap();
        let storage = (storage.as_ref() as &dyn std::any::Any)
            .downcast_ref::<StorageService>()
            .unwrap();
        assert_eq!(*storage.data().lock().unwrap(), vec![0; 0x18]);
        let accessor = call(&mut receiver, &creator, 0, &create())
            .objects
            .remove(0)
            .unwrap();
        push_select(&mut receiver, &*accessor);
        call(&mut receiver, &*accessor, 10, &[]);
        let old = mailbox.snapshot().prompt.unwrap().id;
        let woke = Arc::new(AtomicBool::new(false));
        let flag = woke.clone();
        mailbox.set_wake(Some(Arc::new(move || {
            flag.store(true, Ordering::Release);
        })));
        accessor.close().unwrap();
        assert!(woke.load(Ordering::Acquire));
        assert!(mailbox.state.lock().unwrap().active.is_none());
        assert!(!mailbox.answer(old, AppletAnswer::User(UserSelection::Cancelled)));
        drop(creator);
        drop(accessor);
        drop(guest);
        std::fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn cancel_preparation_invalidates_only_prior_guest_providers() {
        let mailbox = InteractiveApplets::new();
        let users = || UserSelectRequest {
            mode: UserSelectMode::Select,
            invalid_users: Vec::new(),
            permit_creation: false,
            show_skip: false,
        };
        let old = mailbox.guest();
        old.provider().select_user(
            users(),
            Reply::new(|answer| assert_eq!(answer, UserSelection::Cancelled)),
        );
        mailbox.cancel_guests();
        assert!(!mailbox.snapshot().captures_input);
        old.provider().select_user(
            users(),
            Reply::new(|answer| assert_eq!(answer, UserSelection::Cancelled)),
        );
        assert!(!mailbox.snapshot().captures_input);
        let new = mailbox.guest();
        new.provider().select_user(users(), Reply::new(|_| {}));
        assert!(mailbox.snapshot().captures_input);
    }
}
