//! Users, avatar selection and guest user prompts. Services own the users;
//! this model owns the screens and their focus.
mod markup;
mod picker;
#[cfg(test)]
mod tests;

use super::{
    input::Action,
    keyboard::{Keyboard, Labels, Typed},
    prompts::Prompts,
    saves::Pictures,
    services::queue_failed,
    view::{Group, Slot, View},
};
use crate::frontend::{
    applets::UiRequestId,
    editor::{EditorOptions, TextEditor},
    services::{
        Command, FileChoice, PickerFor, Services, UserCard, UsersDone, UsersEvent, UsersOperation,
        UsersView,
    },
};
use jinnxd_services::{
    applet::provider::{UserSelectMode, UserSelectRequest, UserSelection},
    application::UserId,
};
use picker::{Outcome, Picker};

/// The user page's rows; Delete user shows only when the user can be
/// deleted, and Saves follows the last of them.
const PLAY_ROW: usize = 0;
const NAME_ROW: usize = 1;
const AVATAR_ROW: usize = 2;
const DELETE_ROW: usize = 3;

/// Where the Users page is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    List,
    User(UserId),
    /// The delete confirmation over the user page.
    Confirm(UserId),
    /// The avatar picker, for this user or, with `None`, the user being added.
    Avatar(Option<UserId>),
}
struct PageState {
    page: Page,
    focus: usize,
    /// The first users view since the page opened has come: until then
    /// the page shows no users and Add user disabled.
    listed: bool,
    error: Option<String>,
}

/// Whose avatar picker is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Page,
    /// Setup's Avatar row, for this user.
    Setup(UserId),
    Prompt,
}
/// What the open name keyboard is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Naming {
    Rename(UserId),
    Add,
    Setup(UserId),
}

/// A guest's user prompt and how far it is.
struct Prompt {
    id: UiRequestId,
    request: UserSelectRequest,
    stage: Stage,
    /// Select a user's focus while its cards show.
    focus: usize,
    /// The card focused before Down moved to Skip; Up returns to it.
    column: usize,
    /// Why the last add failed, shown under the cards.
    error: Option<String>,
}
#[expect(
    clippy::large_enum_variant,
    reason = "the single Users prompt stores its keyboard inline without a separate allocation"
)]
enum Stage {
    Selector,
    Name(Keyboard),
    /// A name was sent, or the picker asked for: the services work.
    Waiting,
    Picker,
}

/// A request in flight and what its answer is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// The Users page's own requests; a failure shows on the page.
    Page,
    /// Setup's rename; a failure shows on the step.
    SetupRename,
    OpenPicker(Owner),
    Picker,
    Use,
    /// The nickname editor's rename.
    PromptRename,
}

/// What the frontend does for the Users screens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Effect {
    /// The Saves screen's page of this user, over the Users page.
    Saves(UserId),
}

pub(super) struct UsersScreens {
    port: Option<Services>,
    view: Option<UsersView>,
    page: Option<PageState>,
    naming: Option<(Naming, Keyboard)>,
    prompt: Option<Prompt>,
    picker: Option<(Owner, Picker)>,
    /// Setup's Avatar row waits for its picker.
    setup_waiting: bool,
    setup_error: Option<String>,
    /// The storage browser is open for Choose image.
    choosing: bool,
    asked: Vec<(u64, Asked)>,
    requests: u64,
    /// The answer for the guest, taken by the frontend.
    answer: Option<(UiRequestId, UserSelection)>,
    pictures: Pictures,
}
impl UsersScreens {
    pub(super) fn new() -> Self {
        Self {
            port: None,
            view: None,
            page: None,
            naming: None,
            prompt: None,
            picker: None,
            setup_waiting: false,
            setup_error: None,
            choosing: false,
            asked: Vec::new(),
            requests: 0,
            answer: None,
            pictures: Pictures::new("avatars"),
        }
    }
    pub(super) fn connect(&mut self, port: Option<Services>) {
        self.port = port;
    }
    fn send(&mut self, operation: UsersOperation, asked: Asked) -> Result<(), String> {
        let port = self.port.as_ref().ok_or("The users are unavailable.")?;
        self.requests += 1;
        let request = self.requests;
        port.try_send(Command::Users { request, operation })
            .map_err(queue_failed)?;
        self.asked.push((request, asked));
        Ok(())
    }
    fn user(&self, id: UserId) -> Option<&UserCard> {
        self.view.as_ref()?.users.iter().find(|user| user.id == id)
    }
    fn users(&self) -> &[UserCard] {
        self.view.as_ref().map_or(&[], |view| &view.users)
    }
    fn playing_index(&self) -> usize {
        self.users().iter().position(|user| user.plays).unwrap_or(0)
    }
    fn index_of(&self, id: UserId) -> Option<usize> {
        self.users().iter().position(|user| user.id == id)
    }

    // ---- What shows ----

    /// The Users page, setup's name keyboard or setup's picker takes input.
    pub(super) fn shown(&self) -> bool {
        self.page.is_some()
            || matches!(self.naming, Some((Naming::Setup(_), _)))
            || matches!(self.picker, Some((Owner::Setup(_), _)))
    }
    pub(super) fn prompt_shown(&self) -> bool {
        self.prompt.is_some()
    }
    /// The name keyboard of the Users page or of setup, else of the prompt.
    pub(super) fn keyboard(&self, prompt: bool) -> Option<&Keyboard> {
        if prompt {
            match &self.prompt.as_ref()?.stage {
                Stage::Name(keyboard) => Some(keyboard),
                _ => None,
            }
        } else {
            self.naming.as_ref().map(|(_, keyboard)| keyboard)
        }
    }
    pub(super) fn keyboard_mut(&mut self, prompt: bool) -> Option<&mut Keyboard> {
        if prompt {
            match &mut self.prompt.as_mut()?.stage {
                Stage::Name(keyboard) => Some(keyboard),
                _ => None,
            }
        } else {
            self.naming.as_mut().map(|(_, keyboard)| keyboard)
        }
    }
    /// The open picker belongs to the screen asked about and shows.
    fn picker_of(&self, prompt: bool) -> Option<&Picker> {
        let (owner, picker) = self.picker.as_ref()?;
        let shown = match owner {
            Owner::Prompt => {
                prompt && matches!(self.prompt.as_ref().map(|p| &p.stage), Some(Stage::Picker))
            }
            Owner::Page => {
                !prompt && matches!(self.page.as_ref().map(|p| p.page), Some(Page::Avatar(_)))
            }
            Owner::Setup(_) => !prompt,
        };
        shown.then_some(picker)
    }
    /// L / R switch the picker's source.
    pub(super) fn group_keys(&self, prompt: bool) -> bool {
        self.picker_of(prompt).is_some()
    }
    pub(super) fn setup_error(&self) -> Option<&str> {
        self.setup_error.as_deref()
    }

    // ---- The Users page ----

    /// The menu's Users: the page opens on the user who plays.
    pub(super) fn open(&mut self) {
        let mut page = PageState {
            page: Page::List,
            focus: 0,
            listed: false,
            error: None,
        };
        if let Err(error) = self.send(UsersOperation::Open, Asked::Page) {
            page.error = Some(error);
        }
        if matches!(self.picker, Some((Owner::Page, _))) {
            self.picker = None;
        }
        self.naming = None;
        self.page = Some(page);
    }
    /// Add user shows (disabled) until the first view, then while the view
    /// allows it.
    fn shows_add(&self) -> bool {
        let listed = self.page.as_ref().is_some_and(|page| page.listed);
        !listed || self.view.as_ref().is_some_and(|view| view.can_add)
    }
    fn listed_users(&self) -> &[UserCard] {
        if self.page.as_ref().is_some_and(|page| page.listed) {
            self.users()
        } else {
            &[]
        }
    }
    fn page_count(&self) -> usize {
        let Some(page) = &self.page else {
            return 0;
        };
        match page.page {
            Page::List => self.listed_users().len() + usize::from(self.shows_add()),
            Page::User(user) => saves_row(self.user(user)) + 1,
            Page::Confirm(_) => 2,
            Page::Avatar(_) => 1,
        }
    }
    pub(super) fn prompts(&self) -> Prompts {
        if self.picker_of(false).is_some() {
            return Picker::prompts();
        }
        let back = match self.page.as_ref().map(|page| page.page) {
            Some(Page::Confirm(_)) => "Cancel",
            _ => "Back",
        };
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some(back),
            ..Default::default()
        }
    }
    pub(super) fn act(&mut self, action: Action) -> Option<Effect> {
        if let Some((naming, keyboard)) = &mut self.naming {
            let naming = *naming;
            if let Some(typed) = keyboard.act(action) {
                self.naming = None;
                self.named(naming, typed);
            }
            return None;
        }
        if self.picker_of(false).is_some() {
            self.picker_action(action, false);
            return None;
        }
        let count = self.page_count();
        let page = self.page.as_ref()?;
        let (state, listed) = (page.page, page.listed);
        let selected = page.focus.min(count.saturating_sub(1));
        let mut moved = None;
        match (state, action) {
            (Page::List, Action::Back) => self.page = None,
            (Page::List, Action::Left | Action::Right | Action::Up | Action::Down) => {
                moved = move_in_cards(action, selected, count).map(|next| (state, next));
            }
            (Page::List, Action::Accept) if listed => match self.users().get(selected) {
                Some(user) => moved = Some((Page::User(user.id), PLAY_ROW)),
                None if self.shows_add() => self.open_naming(Naming::Add),
                None => {}
            },
            (Page::Confirm(user), Action::Back) => moved = Some((Page::User(user), DELETE_ROW)),
            (Page::Confirm(_), Action::Up | Action::Down | Action::Left | Action::Right) => {
                moved = Some((state, 1 - selected))
            }
            (Page::Confirm(user), Action::Accept) => {
                moved = Some((Page::User(user), DELETE_ROW));
                if selected == 0 {
                    self.page_request(UsersOperation::Delete(user));
                }
            }
            (Page::User(user), Action::Back) => {
                moved = Some((Page::List, self.index_of(user).unwrap_or(0)))
            }
            (Page::User(_), Action::Up) => moved = Some((state, (selected + count - 1) % count)),
            (Page::User(_), Action::Down) => moved = Some((state, (selected + 1) % count)),
            (Page::User(user), Action::Accept) if selected == saves_row(self.user(user)) => {
                return Some(Effect::Saves(user));
            }
            (Page::User(user), Action::Accept) => match selected {
                PLAY_ROW => self.page_request(UsersOperation::Play(user)),
                NAME_ROW => self.open_naming(Naming::Rename(user)),
                AVATAR_ROW => {
                    let picker = UsersOperation::OpenPicker(PickerFor::User(user));
                    self.page_request_as(picker, Asked::OpenPicker(Owner::Page));
                }
                _ => moved = Some((Page::Confirm(user), 1)),
            },
            _ => {}
        }
        if let (Some((next, focus)), Some(page)) = (moved, &mut self.page) {
            page.page = next;
            page.focus = focus;
        }
        None
    }
    fn page_request(&mut self, operation: UsersOperation) {
        self.page_request_as(operation, Asked::Page);
    }
    /// Sends a page request; the page's error clears, or says why the
    /// request was not sent.
    fn page_request_as(&mut self, operation: UsersOperation, asked: Asked) {
        let sent = self.send(operation, asked);
        if let Some(page) = &mut self.page {
            page.error = sent.err();
        }
    }
    /// The name keyboard: 1 to 32 UTF-8 bytes, not blank; the name it gives
    /// is trimmed.
    fn open_naming(&mut self, naming: Naming) {
        let initial = match naming {
            Naming::Rename(user) | Naming::Setup(user) => self
                .user(user)
                .map(|user| user.name.clone())
                .unwrap_or_default(),
            Naming::Add => String::new(),
        };
        self.naming = Some((
            naming,
            name_keyboard(!matches!(naming, Naming::Add), &initial),
        ));
    }
    fn named(&mut self, naming: Naming, typed: Typed) {
        let name = match typed {
            Typed::Submit(text) => Some(text.trim().to_owned()),
            Typed::Cancel => None,
        };
        match naming {
            Naming::Setup(user) => {
                if let Some(name) = name {
                    self.setup_error = self
                        .send(UsersOperation::Rename { user, name }, Asked::SetupRename)
                        .err();
                }
            }
            Naming::Rename(user) => {
                let known = self.user(user).is_some();
                let playing = self.playing_index();
                if let Some(page) = &mut self.page {
                    (page.page, page.focus) = if known {
                        (Page::User(user), NAME_ROW)
                    } else {
                        (Page::List, playing)
                    };
                }
                if let Some(name) = name.filter(|_| known) {
                    self.page_request(UsersOperation::Rename { user, name });
                }
            }
            Naming::Add => {
                self.focus_add();
                // The services open the picker for the name; backing out creates nothing.
                if let Some(name) = name {
                    let picker = UsersOperation::OpenPicker(PickerFor::NewUser(name));
                    self.page_request_as(picker, Asked::OpenPicker(Owner::Page));
                }
            }
        }
    }

    // ---- Setup's Name and avatar rows ----

    /// Name: the name keyboard on `user`, which its submit renames.
    pub(super) fn setup_name(&mut self, user: UserId, name: &str) {
        self.setup_error = None;
        self.naming = Some((Naming::Setup(user), name_keyboard(true, name)));
    }
    /// Avatar: the picker for `user` over the step, once the services open it.
    pub(super) fn setup_avatar(&mut self, user: UserId) {
        self.setup_error = None;
        let picker = UsersOperation::OpenPicker(PickerFor::User(user));
        match self.send(picker, Asked::OpenPicker(Owner::Setup(user))) {
            Ok(()) => self.setup_waiting = true,
            Err(error) => self.setup_error = Some(error),
        }
    }
    /// Setup closed: its keyboard and picker go with it.
    pub(super) fn setup_closed(&mut self) {
        if matches!(self.naming, Some((Naming::Setup(_), _))) {
            self.naming = None;
        }
        if matches!(self.picker, Some((Owner::Setup(_), _))) {
            self.close_picker();
        }
        self.setup_waiting = false;
        self.setup_error = None;
    }

    // ---- The picker ----

    fn picker_action(&mut self, action: Action, prompt: bool) {
        let Some((owner, picker)) = &mut self.picker else {
            return;
        };
        let (owner, id) = (*owner, picker.id());
        match picker.act(action) {
            Some(Outcome::Back) => {
                if prompt {
                    self.prompt_back();
                } else {
                    self.close_picker();
                    self.left_picker(owner, None);
                }
            }
            Some(Outcome::Operation(operation)) => {
                let picker = UsersOperation::Picker {
                    picker: id,
                    operation,
                };
                let sent = self.send(picker, Asked::Picker);
                self.picker_error(sent);
            }
            Some(Outcome::Use(source)) => {
                let sent = self.send(UsersOperation::Use { picker: id, source }, Asked::Use);
                self.picker_error(sent);
            }
            Some(Outcome::ChooseFile) => {
                let sent = self
                    .port
                    .as_ref()
                    .ok_or_else(|| "The users are unavailable.".to_owned())
                    .and_then(|port| {
                        port.try_send(Command::ChooseFile(FileChoice::AvatarImage))
                            .map_err(queue_failed)
                    });
                self.choosing = sent.is_ok();
                self.picker_error(sent);
            }
            None => {}
        }
    }
    fn picker_error(&mut self, sent: Result<(), String>) {
        if let (Err(error), Some((_, picker))) = (sent, &mut self.picker) {
            picker.error = Some(error);
        }
    }
    /// The storage browser's answer to Choose image is the picker's.
    pub(super) fn claims_file(&self) -> bool {
        self.choosing
    }
    pub(super) fn file_chosen(&mut self, path: Option<std::path::PathBuf>) {
        self.choosing = false;
        if let Some(path) = path
            && let Some((_, picker)) = &self.picker
        {
            let operation = UsersOperation::Picker {
                picker: picker.id(),
                operation: crate::frontend::services::PickerOperation::PickFile(path),
            };
            let sent = self.send(operation, Asked::Picker);
            self.picker_error(sent);
        }
    }
    /// Closes the open picker; the services drop theirs.
    fn close_picker(&mut self) {
        if let Some((_, picker)) = self.picker.take() {
            self.drop_services_picker(picker.id());
        }
    }
    /// Tells the services to drop `picker` if it is still their open one.
    /// Nothing waits on the answer.
    fn drop_services_picker(&mut self, picker: u64) {
        if let Err(error) = self.send(UsersOperation::ClosePicker(picker), Asked::Picker) {
            log::warn!(target: "Application", "Couldn't close the avatar picker: {error}");
        }
    }
    /// Where the page's picker returns: the user page on Avatar, the Users
    /// page on the added user or, without one, on Add user.
    fn left_picker(&mut self, owner: Owner, added: Option<UserId>) {
        let Some(Page::Avatar(user)) = self.page.as_ref().map(|page| page.page) else {
            return;
        };
        if owner != Owner::Page {
            return;
        }
        let (next, focus) = match user {
            Some(user) if self.user(user).is_some() => (Page::User(user), AVATAR_ROW),
            Some(_) => (Page::List, self.playing_index()),
            None => match added.and_then(|added| self.index_of(added)) {
                Some(index) => (Page::List, index),
                None => {
                    self.focus_add();
                    return;
                }
            },
        };
        let page = self.page.as_mut().expect("page");
        page.page = next;
        page.focus = focus;
    }
    /// The Users page with focus on Add user, or its last card.
    fn focus_add(&mut self) {
        if let Some(page) = &mut self.page {
            page.page = Page::List;
        }
        let last = self.page_count().saturating_sub(1);
        if let Some(page) = &mut self.page {
            page.focus = last;
        }
    }

    // ---- The guest's prompts ----

    /// Follows the guest's user request: a new one starts, a gone one ends.
    /// The editors and the creator start at once; without users to edit,
    /// room for a new one or the services, they are answered cancelled.
    pub(super) fn follow_prompt(&mut self, request: Option<(UiRequestId, &UserSelectRequest)>) {
        match (&self.prompt, request) {
            (Some(prompt), Some((id, _))) if prompt.id == id => return,
            (None, None) => return,
            _ => {}
        }
        if self.prompt.take().is_some() && matches!(self.picker, Some((Owner::Prompt, _))) {
            self.close_picker();
        }
        let Some((id, request)) = request else {
            return;
        };
        let mut prompt = Prompt {
            id,
            request: request.clone(),
            stage: Stage::Selector,
            focus: 0,
            column: 0,
            error: None,
        };
        let full = !self.view.as_ref().is_some_and(|view| view.can_add);
        let cancelled = self.port.is_none()
            || match request.mode {
                UserSelectMode::Select => false,
                UserSelectMode::Create => full,
                UserSelectMode::IconEditor(user) | UserSelectMode::NicknameEditor(user) => {
                    self.user(user).is_none()
                }
            };
        if cancelled {
            self.answer = Some((id, UserSelection::Cancelled));
            return;
        }
        match request.mode {
            UserSelectMode::Select => prompt.focus = self.initial_select_focus(&prompt.request),
            UserSelectMode::Create => prompt.stage = Stage::Name(name_keyboard(false, "")),
            UserSelectMode::NicknameEditor(user) => {
                let name = self
                    .user(user)
                    .map(|user| user.name.clone())
                    .unwrap_or_default();
                prompt.stage = Stage::Name(name_keyboard(true, &name));
            }
            UserSelectMode::IconEditor(user) => {
                prompt.stage = Stage::Waiting;
                let picker = UsersOperation::OpenPicker(PickerFor::User(user));
                if self.send(picker, Asked::OpenPicker(Owner::Prompt)).is_err() {
                    self.answer = Some((id, UserSelection::Cancelled));
                    return;
                }
            }
        }
        self.prompt = Some(prompt);
    }
    /// The guest's answer, once the prompt has one.
    pub(super) fn take_answer(&mut self) -> Option<(UiRequestId, UserSelection)> {
        self.answer.take()
    }
    fn finish(&mut self, selection: UserSelection) {
        if let Some(prompt) = &self.prompt
            && self.answer.is_none()
        {
            self.answer = Some((prompt.id, selection));
        }
    }
    fn selectable(&self, request: &UserSelectRequest, user: &UserCard) -> bool {
        !request.invalid_users.contains(&user.id)
    }
    fn select_can_add(&self, request: &UserSelectRequest) -> bool {
        request.permit_creation && self.view.as_ref().is_some_and(|view| view.can_add)
    }
    /// The cards, then Add user.
    fn select_cards(&self, request: &UserSelectRequest) -> usize {
        self.users().len() + usize::from(self.select_can_add(request))
    }
    fn select_controls(&self, request: &UserSelectRequest) -> usize {
        self.select_cards(request) + usize::from(request.show_skip)
    }
    /// The user who plays if selectable, else the first selectable user,
    /// else Add user, else Skip.
    fn initial_select_focus(&self, request: &UserSelectRequest) -> usize {
        let users = self.users();
        users
            .iter()
            .position(|user| user.plays && self.selectable(request, user))
            .or_else(|| users.iter().position(|user| self.selectable(request, user)))
            .unwrap_or_else(|| {
                if self.select_can_add(request) {
                    users.len()
                } else if request.show_skip {
                    self.select_cards(request)
                } else {
                    0
                }
            })
    }
    pub(super) fn prompt_prompts(&self) -> Prompts {
        let Some(prompt) = &self.prompt else {
            return Prompts::default();
        };
        match prompt.stage {
            Stage::Picker => Picker::prompts(),
            // The wait's only control is Cancel: A on it is B.
            Stage::Waiting => Prompts {
                accept: Some("Cancel"),
                back: Some("Cancel"),
                ..Default::default()
            },
            _ => Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Cancel"),
                ..Default::default()
            },
        }
    }
    pub(super) fn prompt_act(&mut self, action: Action) {
        let Some(prompt) = &mut self.prompt else {
            return;
        };
        match &mut prompt.stage {
            Stage::Name(keyboard) => {
                if let Some(typed) = keyboard.act(action) {
                    self.prompt_named(typed);
                }
            }
            Stage::Waiting => {
                if matches!(action, Action::Back | Action::Accept) {
                    self.prompt_back();
                }
            }
            Stage::Picker => self.picker_action(action, true),
            Stage::Selector => self.select_action(action),
        }
    }
    fn select_action(&mut self, action: Action) {
        let prompt = self.prompt.as_ref().expect("prompt");
        let request = prompt.request.clone();
        let cards = self.select_cards(&request);
        let skip = request.show_skip.then_some(cards);
        let selected = prompt.focus;
        // Without users, Add user or Skip the screen shows only Cancel: A on it is B.
        if action == Action::Back || action == Action::Accept && self.select_controls(&request) == 0
        {
            self.finish(UserSelection::Cancelled);
            return;
        }
        if Some(selected) == skip {
            if action == Action::Up && cards > 0 {
                let prompt = self.prompt.as_mut().expect("prompt");
                prompt.focus = prompt.column.min(cards - 1);
            } else if action == Action::Accept {
                self.finish(UserSelection::Skipped);
            }
            return;
        }
        if cards == 0 {
            return;
        }
        let selected = selected.min(cards - 1);
        if matches!(
            action,
            Action::Left | Action::Right | Action::Up | Action::Down
        ) {
            let prompt = self.prompt.as_mut().expect("prompt");
            match move_in_cards(action, selected, cards) {
                Some(next) => prompt.focus = next,
                None => {
                    if let Some(skip) = skip {
                        prompt.column = selected;
                        prompt.focus = skip;
                    }
                }
            }
            return;
        }
        if action != Action::Accept {
            return;
        }
        if let Some(user) = self.users().get(selected) {
            // Users the game marks invalid can't be chosen.
            if self.selectable(&request, user) {
                self.finish(UserSelection::Selected(user.id));
            }
            return;
        }
        let prompt = self.prompt.as_mut().expect("prompt");
        prompt.error = None;
        prompt.stage = Stage::Name(name_keyboard(false, ""));
    }
    fn prompt_named(&mut self, typed: Typed) {
        let Typed::Submit(text) = typed else {
            self.prompt_back();
            return;
        };
        let name = text.trim().to_owned();
        let prompt = self.prompt.as_mut().expect("prompt");
        prompt.stage = Stage::Waiting;
        let mode = prompt.request.mode;
        let sent = match mode {
            UserSelectMode::NicknameEditor(user) => {
                self.send(UsersOperation::Rename { user, name }, Asked::PromptRename)
            }
            _ => self.send(
                UsersOperation::OpenPicker(PickerFor::NewUser(name)),
                Asked::OpenPicker(Owner::Prompt),
            ),
        };
        if let Err(error) = sent {
            self.add_failed(error);
        }
    }
    /// B in a prompt's keyboard, wait or picker: Select a user returns to
    /// its cards on Add user, an editor is answered cancelled.
    fn prompt_back(&mut self) {
        let Some(prompt) = &mut self.prompt else {
            return;
        };
        if prompt.request.mode != UserSelectMode::Select {
            self.finish(UserSelection::Cancelled);
            return;
        }
        prompt.stage = Stage::Selector;
        let request = prompt.request.clone();
        let focus = if self.select_can_add(&request) {
            self.users().len()
        } else {
            self.initial_select_focus(&request)
        };
        self.prompt.as_mut().expect("prompt").focus = focus;
        if matches!(self.picker, Some((Owner::Prompt, _))) {
            self.close_picker();
        }
    }
    /// An add in a prompt failed: Select a user shows why under its cards,
    /// the creator is answered cancelled.
    fn add_failed(&mut self, error: String) {
        let Some(prompt) = &mut self.prompt else {
            return;
        };
        if prompt.request.mode != UserSelectMode::Select {
            self.finish(UserSelection::Cancelled);
            return;
        }
        self.prompt_back();
        if let Some(prompt) = &mut self.prompt {
            prompt.error = Some(error);
        }
    }

    // ---- The services' answers ----

    pub(super) fn event(&mut self, event: UsersEvent) {
        match event {
            UsersEvent::Users(view) => self.listed(view),
            UsersEvent::Done { request, result } => {
                let Some(index) = self.asked.iter().position(|(id, _)| *id == request) else {
                    return;
                };
                let (_, asked) = self.asked.remove(index);
                self.done(asked, result);
            }
        }
    }
    /// A new users view. Focus stays on the same user; a user page whose
    /// user is gone returns to the list, and the confirmation closes when the
    /// user can no longer be deleted.
    fn listed(&mut self, view: UsersView) {
        let old = self.view.replace(view);
        let (old_users, old_can_add) =
            old.map_or((Vec::new(), false), |view| (view.users, view.can_add));
        self.relist_page(&old_users);
        self.relist_prompt(&old_users, old_can_add);
    }
    fn relist_page(&mut self, old: &[UserCard]) {
        let Some(page) = &self.page else {
            return;
        };
        let (state, focus, listed) = (page.page, page.focus, page.listed);
        let on_list = listed && state == Page::List;
        let focused = old.get(focus).filter(|_| on_list).map(|user| user.id);
        let on_add = on_list && focus == old.len();
        let gone = |user| self.user(user).is_none();
        let (next, focus) = match state {
            Page::User(user) | Page::Confirm(user) | Page::Avatar(Some(user)) if gone(user) => {
                if matches!(state, Page::Avatar(_)) {
                    self.close_picker();
                }
                (Page::List, self.playing_index())
            }
            Page::Confirm(user) if !self.user(user).is_some_and(|user| user.deletable) => {
                (Page::User(user), DELETE_ROW)
            }
            Page::List if !listed => (Page::List, self.playing_index()),
            Page::List => {
                let kept = focused.and_then(|id| self.index_of(id));
                let add = on_add.then(|| self.users().len());
                (Page::List, kept.or(add).unwrap_or(focus))
            }
            other => (other, focus),
        };
        let page = self.page.as_mut().expect("page");
        page.page = next;
        page.listed = true;
        let count = self.page_count();
        let page = self.page.as_mut().expect("page");
        page.focus = focus.min(count.saturating_sub(1));
    }
    /// Select a user keeps focus on the same user, Add user or Skip, else
    /// returns to its start focus.
    fn relist_prompt(&mut self, old: &[UserCard], old_can_add: bool) {
        let Some(prompt) = &self.prompt else {
            return;
        };
        if !matches!(prompt.stage, Stage::Selector) {
            return;
        }
        let request = prompt.request.clone();
        let focus = prompt.focus;
        let old_add = request.permit_creation && old_can_add;
        let old_cards = old.len() + usize::from(old_add);
        let next = if let Some(user) = old.get(focus) {
            self.index_of(user.id)
        } else if old_add && focus == old.len() {
            self.select_can_add(&request).then(|| self.users().len())
        } else if request.show_skip && focus == old_cards {
            Some(self.select_cards(&request))
        } else {
            None
        };
        let focus = next.unwrap_or_else(|| self.initial_select_focus(&request));
        self.prompt.as_mut().expect("prompt").focus = focus;
    }
    fn done(&mut self, asked: Asked, result: Result<UsersDone, String>) {
        match (asked, result) {
            (Asked::Page, Err(error)) => {
                if let Some(page) = &mut self.page {
                    page.error = Some(error);
                }
            }
            (Asked::SetupRename, Err(error)) => self.setup_error = Some(error),
            (Asked::Page | Asked::SetupRename, Ok(_)) => {}
            (Asked::OpenPicker(owner), Ok(UsersDone::Picker(view))) => {
                self.picker_opened(owner, view)
            }
            (Asked::OpenPicker(owner), result) => {
                let error = result.err().unwrap_or_default();
                match owner {
                    Owner::Page => {
                        if let Some(page) = &mut self.page {
                            page.error = Some(error);
                        }
                    }
                    Owner::Setup(_) => {
                        if self.setup_waiting {
                            self.setup_waiting = false;
                            self.setup_error = Some(error);
                        }
                    }
                    Owner::Prompt => {
                        if self
                            .prompt
                            .as_ref()
                            .is_some_and(|p| matches!(p.stage, Stage::Waiting))
                        {
                            self.add_failed(error);
                        }
                    }
                }
            }
            (Asked::Picker, Ok(UsersDone::Picker(view))) => {
                if let Some((_, picker)) = &mut self.picker
                    && picker.id() == view.picker
                {
                    picker.update(view);
                }
            }
            (Asked::Picker | Asked::Use, Err(error)) => {
                if let Some((_, picker)) = &mut self.picker {
                    picker.error = Some(error);
                }
            }
            (Asked::Use, Ok(UsersDone::Saved(user))) => self.saved(user),
            (Asked::PromptRename, result) => {
                let edited = match self.prompt.as_ref().map(|prompt| prompt.request.mode) {
                    Some(UserSelectMode::NicknameEditor(user)) if result.is_ok() => {
                        UserSelection::Selected(user)
                    }
                    _ => UserSelection::Cancelled,
                };
                self.finish(edited);
            }
            (Asked::Picker | Asked::Use, Ok(_)) => {}
        }
    }
    /// The services opened a picker: it shows for its owner if the owner
    /// still waits for it. A prompt's picker replaces the page's, which
    /// returns as if B had been pressed in it.
    fn picker_opened(&mut self, owner: Owner, view: crate::frontend::services::AvatarView) {
        let wanted = match owner {
            Owner::Page => {
                self.page.as_ref().is_some_and(|page| {
                    matches!(page.page, Page::List | Page::User(_)) && self.naming.is_none()
                }) && self.prompt.is_none()
            }
            Owner::Setup(_) => std::mem::take(&mut self.setup_waiting),
            Owner::Prompt => self
                .prompt
                .as_ref()
                .is_some_and(|prompt| matches!(prompt.stage, Stage::Waiting)),
        };
        if !wanted {
            // The services hold a picker nobody shows; one shown keeps its own.
            self.drop_services_picker(view.picker);
            return;
        }
        if let Some((Owner::Page, _)) = self.picker.take() {
            self.left_picker(Owner::Page, None);
        }
        match owner {
            Owner::Page => {
                let page = self.page.as_mut().expect("page");
                let user = match page.page {
                    Page::User(user) => Some(user),
                    _ => None,
                };
                page.page = Page::Avatar(user);
            }
            Owner::Prompt => self.prompt.as_mut().expect("prompt").stage = Stage::Picker,
            Owner::Setup(_) => {}
        }
        self.picker = Some((owner, Picker::new(view)));
    }
    /// Use saved the avatar: the picker closes to where it was opened from,
    /// and a prompt is answered with the user.
    fn saved(&mut self, user: UserId) {
        let Some((owner, _)) = self.picker.take() else {
            return;
        };
        match owner {
            Owner::Prompt => {
                let edited = match self.prompt.as_ref().map(|prompt| prompt.request.mode) {
                    Some(UserSelectMode::IconEditor(target)) => target,
                    _ => user,
                };
                self.finish(UserSelection::Selected(edited));
            }
            owner => self.left_picker(owner, Some(user)),
        }
    }

    // ---- Drawing ----

    /// Draws the Users page or setup's picker (`prompt` false), or the
    /// guest's prompt; `game` names the running game.
    pub(super) fn render(
        &mut self,
        view: &mut View,
        prompt: bool,
        game: &str,
    ) -> jinnxd_vulkan::Result<()> {
        let shown: Vec<_> = self.shown_pictures(prompt).into_iter().cloned().collect();
        self.pictures.show(view, &shown)?;
        let mut focus = None;
        view.slot(Slot::UsersSheet, |out| {
            focus = self.write(out, prompt, game);
        })?;
        view.focus(Group::UsersControls, focus)?;
        self.pictures.release_hidden(view)
    }
    /// Releases every picture once the Users screens are gone.
    pub(super) fn hide(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        if self.pictures.is_empty() {
            return Ok(());
        }
        view.slot(Slot::UsersSheet, |_| {})?;
        self.pictures.release_all(view)
    }
    fn shown_pictures(&self, prompt: bool) -> Vec<&std::sync::Arc<[u8]>> {
        if let Some(picker) = self.picker_of(prompt) {
            return picker.pictures();
        }
        let users = if prompt {
            self.users()
        } else {
            self.listed_users()
        };
        users.iter().map(|user| &user.picture).collect()
    }
}

/// Focus in a row of cards; five or more wrap into rows of five. `None`
/// when Down leaves the last row.
fn move_in_cards(action: Action, selected: usize, count: usize) -> Option<usize> {
    let columns = if count <= 4 { count } else { 5 };
    Some(match action {
        Action::Left => selected.saturating_sub(1),
        Action::Right => (selected + 1).min(count.saturating_sub(1)),
        Action::Up if selected >= columns => selected - columns,
        Action::Down if columns > 0 && selected / columns < (count - 1) / columns => {
            (selected + columns).min(count - 1)
        }
        Action::Down => return None,
        _ => selected,
    })
}

/// The Saves row: after Delete user, or after Avatar.
fn saves_row(user: Option<&UserCard>) -> usize {
    if user.is_some_and(|user| user.deletable) {
        DELETE_ROW + 1
    } else {
        AVATAR_ROW + 1
    }
}

/// The name keyboard of the Users screens and the user prompts: 32 UTF-8
/// bytes (the console's nickname field), not blank.
fn name_keyboard(rename: bool, initial: &str) -> Keyboard {
    let options = EditorOptions {
        minimum: 1,
        maximum: 32,
        maximum_bytes: 32,
        utf8: true,
        trimmed_minimum: true,
        count_bytes: true,
        ..Default::default()
    };
    let editor = TextEditor::new(options, initial).expect("a name fits the name keyboard");
    Keyboard::new(
        editor,
        Labels {
            title: if rename { "Name" } else { "Add user" }.into(),
            subtitle: String::new(),
            guide: String::new(),
            submit: "Done".into(),
        },
    )
}
