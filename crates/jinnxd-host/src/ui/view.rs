//! The retained frontend documents. Each screen owns one RmlUi document with
//! fixed slots; a screen writes a slot's markup, and only changed slots reach
//! the native session. Focus moves the `selected` class without rebuilding
//! markup, so scroll offsets and transitions survive updates.
use super::library::{LaunchTile, Library, tiles::Tiles};
use jinnxd_rmlui::{FocusScroll, Session};
use jinnxd_vulkan::{Error, Result};
use std::{
    path::Path,
    time::{Duration, Instant},
};

listed_enum! {
/// The documents in stacking order. Each is `<name>.rml` in the assets
/// directory and links `style.rcss` and its own `<name>.rcss`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Doc {
    /// The status bar under a running game, below everything else.
    StatusBar,
    /// Backdrop and library.
    Shell,
    Pause,
    /// The running game's controls, opened from the pause menu.
    GameControls,
    Services,
    Content,
    /// The library's own sheets: Details, the launch prompts, Precompile.
    Sheets,
    Saves,
    /// The Users screens and the guest's user prompts.
    Users,
    /// Game folders and the storage browser.
    Storage,
    /// The mapping sheet of a controller or of the keyboard shortcuts.
    Mappings,
    /// The startup and setup sheets: the data-folder message, the setup
    /// steps and the game-start fix prompt.
    Setup,
    Applets,
    Amiibo,
    /// The full-screen keyboard, over the screen that opened it.
    Keyboard,
    /// The compact dialog over any of the others.
    Dialog,
}
}
impl Doc {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::StatusBar => "status-bar",
            Self::Shell => "shell",
            Self::Pause => "pause",
            Self::GameControls => "game-controls",
            Self::Services => "services",
            Self::Content => "content",
            Self::Sheets => "sheets",
            Self::Saves => "saves",
            Self::Users => "users",
            Self::Storage => "storage",
            Self::Mappings => "mappings",
            Self::Setup => "setup",
            Self::Applets => "applets",
            Self::Amiibo => "amiibo",
            Self::Keyboard => "keyboard",
            Self::Dialog => "dialog",
        }
    }
    /// A modal document holds one `#modal` sheet and shows in Modal mode.
    fn is_modal(self) -> bool {
        matches!(
            self,
            Self::GameControls
                | Self::Content
                | Self::Services
                | Self::Sheets
                | Self::Saves
                | Self::Users
                | Self::Storage
                | Self::Mappings
                | Self::Setup
                | Self::Applets
                | Self::Amiibo
                | Self::Keyboard
        )
    }
}

/// The screen shown by the shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Nothing; the game shows through.
    Game,
    /// The pause panel.
    Menu,
    Library,
    /// A sheet above the library or the game.
    Modal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// The buttons at the row's ends and over the selected tile.
    RowHints,
    /// What the row says when it has no tiles.
    RowNotice,
    Lists,
    /// The library's news over the card.
    LibraryStatus,
    /// The tip of the card under the selected tile.
    CardPointer,
    /// The selected game's card.
    Card,
    /// The buttons under the card.
    Cues,
    /// What the game loads, under its tile.
    LaunchStage,
    /// The button under the tile while its game loads.
    LaunchCue,
    /// The key-install and local server advisory at the top of the library.
    SetupBanner,
    /// The playing user's picture at the top of the library.
    PlayingUser,
    /// The disconnect notice over the running game.
    ControllerNotice,
    RunningTitle,
    /// The playing user's picture beside the running title.
    MenuUser,
    /// The pause menu's Stop game row, which shows a pending stop.
    StopLabel,
    /// The pause menu's Full screen row, which names what it does and the
    /// shortcut's key.
    FullscreenLabel,
    /// The pause menu's Status bar row, which names what it does.
    StatusBarLabel,
    /// The game's resolution and the size it is shown at, under the running
    /// title.
    PausePicture,
    /// The Game controls title and scope line.
    GameControlsHeading,
    GameControlsRows,
    GameControlsHelp,
    GameControlsHint,
    ContentSheet,
    ServicesSheet,
    Sheet,
    SavesHeading,
    SavesBody,
    SavesNotes,
    SavesHint,
    /// The sheet `users.rml` shows.
    UsersSheet,
    StorageHeading,
    StorageList,
    StorageHelp,
    StorageHint,
    /// The sheet `mappings.rml` shows.
    MappingSheet,
    /// The sheet `setup.rml` shows.
    SetupSheet,
    AppletBody,
    AmiiboSheet,
    AmiiboSide,
    AmiiboHint,
    AppletHint,
    /// What shows over the running game: the inline keyboard's dock.
    AppletLayer,
    /// The full-screen keyboard's sheet.
    Keyboard,
    DialogHeading,
    DialogBody,
}
const SLOTS: usize = Slot::DialogBody as usize + 1;
impl Slot {
    fn place(self) -> (Doc, &'static str) {
        match self {
            Self::RowHints => (Doc::Shell, "row-hints"),
            Self::RowNotice => (Doc::Shell, "row-notice"),
            Self::Lists => (Doc::Shell, "lists"),
            Self::LibraryStatus => (Doc::Shell, "library-status"),
            Self::CardPointer => (Doc::Shell, "card-pointer"),
            Self::LaunchStage => (Doc::Shell, "launch-stage"),
            Self::LaunchCue => (Doc::Shell, "launch-cue"),
            Self::Card => (Doc::Shell, "card-info"),
            Self::Cues => (Doc::Shell, "cues"),
            Self::SetupBanner => (Doc::Shell, "setup-banner"),
            Self::PlayingUser => (Doc::Shell, "playing-user"),
            Self::ControllerNotice => (Doc::Shell, "controller-notice"),
            Self::RunningTitle => (Doc::Pause, "running-title"),
            Self::MenuUser => (Doc::Pause, "menu-user"),
            Self::StopLabel => (Doc::Pause, "menu2"),
            Self::FullscreenLabel => (Doc::Pause, "menu7"),
            Self::StatusBarLabel => (Doc::Pause, "menu8"),
            Self::PausePicture => (Doc::Pause, "pause-picture"),
            Self::GameControlsHeading => (Doc::GameControls, "game-controls-heading"),
            Self::GameControlsRows => (Doc::GameControls, "settings-list"),
            Self::GameControlsHelp => (Doc::GameControls, "game-controls-help"),
            Self::GameControlsHint => (Doc::GameControls, "game-controls-hint"),
            Self::ContentSheet => (Doc::Content, "content-sheet"),
            Self::ServicesSheet => (Doc::Services, "services-sheet"),
            Self::Sheet => (Doc::Sheets, "sheet"),
            Self::SavesHeading => (Doc::Saves, "saves-heading"),
            Self::SavesBody => (Doc::Saves, "saves-body"),
            Self::SavesNotes => (Doc::Saves, "saves-notes"),
            Self::SavesHint => (Doc::Saves, "saves-hint"),
            Self::UsersSheet => (Doc::Users, "modal"),
            Self::StorageHeading => (Doc::Storage, "storage-heading"),
            Self::StorageList => (Doc::Storage, "settings-list"),
            Self::StorageHelp => (Doc::Storage, "storage-help"),
            Self::StorageHint => (Doc::Storage, "storage-hint"),
            Self::MappingSheet => (Doc::Mappings, "modal"),
            Self::SetupSheet => (Doc::Setup, "modal"),
            Self::AppletBody => (Doc::Applets, "applet-body"),
            Self::AmiiboSheet => (Doc::Amiibo, "amiibo-sheet"),
            Self::AmiiboSide => (Doc::Amiibo, "amiibo-side"),
            Self::AmiiboHint => (Doc::Amiibo, "amiibo-hint"),
            Self::AppletHint => (Doc::Applets, "applet-hint"),
            Self::AppletLayer => (Doc::Applets, "applet-layer"),
            Self::Keyboard => (Doc::Keyboard, "keyboard"),
            Self::DialogHeading => (Doc::Dialog, "dialog-heading"),
            Self::DialogBody => (Doc::Dialog, "dialog-body"),
        }
    }
}

listed_enum! {
/// A set of focusable elements: the elements with `class` inside a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    PauseRows,
    GameControlRows,
    ContentControls,
    ServiceControls,
    SheetControls,
    SavesRows,
    UsersControls,
    StorageControls,
    MappingControls,
    SetupControls,
    AppletControls,
    AmiiboControls,
    /// The last focused figure, retained while a side control takes input.
    AmiiboAnchors,
    /// The inline keyboard's keys or the error screen's buttons, over the game.
    LayerControls,
    KeyboardControls,
    DialogControls,
}
}
const GROUPS: usize = Group::ALL.len();
impl Group {
    fn place(self) -> (Doc, &'static str, &'static str) {
        match self {
            Self::PauseRows => (Doc::Pause, "overlay", "menu-item"),
            Self::GameControlRows => (Doc::GameControls, "settings-list", "control"),
            Self::ContentControls => (Doc::Content, "content-sheet", "control"),
            Self::ServiceControls => (Doc::Services, "services-sheet", "control"),
            Self::SheetControls => (Doc::Sheets, "sheet", "control"),
            Self::SavesRows => (Doc::Saves, "saves-body", "control"),
            Self::UsersControls => (Doc::Users, "modal", "control"),
            Self::StorageControls => (Doc::Storage, "settings-list", "control"),
            Self::MappingControls => (Doc::Mappings, "modal", "control"),
            Self::SetupControls => (Doc::Setup, "modal", "control"),
            Self::AppletControls => (Doc::Applets, "applet-body", "control"),
            Self::AmiiboControls => (Doc::Amiibo, "amiibo-sheet", "control"),
            Self::AmiiboAnchors => (Doc::Amiibo, "amiibo-grid", "amiibo-anchor"),
            Self::LayerControls => (Doc::Applets, "applet-layer", "control"),
            Self::KeyboardControls => (Doc::Keyboard, "keyboard", "control"),
            Self::DialogControls => (Doc::Dialog, "dialog-body", "control"),
        }
    }
    /// The slot whose markup holds this group's elements.
    fn slot(self) -> Option<Slot> {
        match self {
            Self::PauseRows => None,
            Self::GameControlRows => Some(Slot::GameControlsRows),
            Self::ContentControls => Some(Slot::ContentSheet),
            Self::ServiceControls => Some(Slot::ServicesSheet),
            Self::SheetControls => Some(Slot::Sheet),
            Self::SavesRows => Some(Slot::SavesBody),
            Self::UsersControls => Some(Slot::UsersSheet),
            Self::StorageControls => Some(Slot::StorageList),
            Self::MappingControls => Some(Slot::MappingSheet),
            Self::SetupControls => Some(Slot::SetupSheet),
            Self::AppletControls => Some(Slot::AppletBody),
            Self::AmiiboControls | Self::AmiiboAnchors => Some(Slot::AmiiboSheet),
            Self::LayerControls => Some(Slot::AppletLayer),
            Self::KeyboardControls => Some(Slot::Keyboard),
            Self::DialogControls => Some(Slot::DialogBody),
        }
    }
}

/// Which way the focus moves to reach the item under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Toward {
    /// The pointer is over the focused item.
    Here,
    Up,
    Down,
    Left,
    Right,
}

/// A pointer target's direction and the size of its navigation group.
pub(super) struct Target {
    pub(super) toward: Toward,
    pub(super) controls: usize,
}

/// A button of the library, by its place among those its slot shows.
pub(super) enum LibraryTarget {
    Banner,
    List(usize),
    RowHint(usize),
    Cue(usize),
}

/// Which modal document is up, and whether it covers the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layers {
    pub mode: Mode,
    /// The document drawn in `#modal`, if any.
    pub modal: Option<Doc>,
    /// The compact dialog shows over the mode's screen, in this look. It
    /// appears and disappears without a transition inside an open sheet.
    pub dialog: Option<Look>,
}
impl Layers {
    /// The library is on screen, alone or beside one of its own sheets.
    pub(super) fn library_shown(self) -> bool {
        self.mode == Mode::Library || self.mode == Mode::Modal && self.modal == Some(Doc::Sheets)
    }
}

/// What lies behind the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Behind {
    /// The game's last frame, dimmed and blurred under every mode but Game.
    Game,
    /// The library's mist, which covers the game.
    Mist,
}

/// The compact dialog's look. Saves dialogs dim with `.mods-dim`
/// and take the `.saves-dialog` rules; the other dialogs dim with `.setup-dim`.
/// The notices and the keys and firmware dialogs take their own sheet rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    Plain,
    Saves,
    SavesProgress,
    SettingsRestored,
    SettingsDefaults,
    SettingsNewer,
    SettingsUnreadable,
    GameFailed,
    SystemFilesConfirm,
    SystemFilesProgress,
}
impl Look {
    /// The dim's class and the classes the sheet adds to `sheet mods-confirm`.
    fn classes(self) -> (&'static str, &'static [&'static str]) {
        match self {
            Self::Plain => ("setup-dim", &[]),
            Self::Saves => ("mods-dim", &["saves-dialog"]),
            Self::SavesProgress => ("mods-dim", &["saves-dialog", "saves-progress"]),
            Self::SettingsRestored => ("setup-dim", &["notice", "settings-notice-restored"]),
            Self::SettingsDefaults => ("setup-dim", &["notice", "settings-notice-defaults"]),
            Self::SettingsNewer => ("setup-dim", &["notice", "settings-notice-newer"]),
            Self::SettingsUnreadable => ("setup-dim", &["notice", "settings-notice-unreadable"]),
            Self::GameFailed => ("setup-dim", &["notice", "game-failed"]),
            Self::SystemFilesConfirm => (
                "setup-dim",
                &["system-files-dialog", "system-files-confirm"],
            ),
            Self::SystemFilesProgress => (
                "setup-dim",
                &["system-files-dialog", "system-files-progress"],
            ),
        }
    }
}

/// Duration of opacity and slide transitions for overlays, modals and the backdrop.
const TRANSITION: Duration = Duration::from_millis(180);
const DOCUMENTS: usize = Doc::ALL.len();
/// The window size, in pixels, the documents are laid out for: there a dp is
/// one pixel.
pub(super) const LAYOUT_WIDTH: f32 = 1280.;
pub(super) const LAYOUT_HEIGHT: f32 = 720.;
/// The pixels of a dp in a window `width` by `height` pixels large. The
/// layout fits both ways; a window of another shape leaves room beside it or
/// above and below it.
pub(crate) fn dp_ratio([width, height]: [u32; 2]) -> f32 {
    (width as f32 / LAYOUT_WIDTH).min(height as f32 / LAYOUT_HEIGHT)
}

/// Maximum animation time advanced per RmlUi update; slow frames stretch
/// a transition beyond its nominal duration.
const ANIMATION_STEP: Duration = Duration::from_millis(100);

/// An open or close transition, on RmlUi's animation clock: it starts at the
/// first render after its class changes and advances with each render.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fade {
    /// A class changed; the next render starts the transition.
    Requested,
    Running {
        remaining: Duration,
        last: Instant,
    },
}
impl Fade {
    /// The transition after the render at `now`, `None` once that render
    /// draws its end.
    fn rendered(self, now: Instant) -> Option<Self> {
        match self {
            Self::Requested => Some(Self::Running {
                remaining: TRANSITION,
                last: now,
            }),
            Self::Running { remaining, last } => {
                let step = now.saturating_duration_since(last).min(ANIMATION_STEP);
                let remaining = remaining.saturating_sub(step);
                (!remaining.is_zero()).then_some(Self::Running {
                    remaining,
                    last: now,
                })
            }
        }
    }
}

pub(crate) struct View {
    session: Session,
    /// The clock of RmlUi's animations and the marquees.
    started: Instant,
    slots: [String; SLOTS],
    scratch: String,
    focus: [Option<Option<usize>>; GROUPS],
    layers: Option<(Layers, Behind)>,
    /// The dialog's look in its document, `dialog.rml`'s own at first.
    look: Look,
    /// Each closing document's fade; it is hidden once the fade has run.
    closing: [Option<Fade>; DOCUMENTS],
    /// The latest open or close transition.
    transition: Option<Fade>,
    /// The classes `classes` set on each element, by document and id.
    classes: Vec<(Doc, &'static str, &'static [&'static str])>,
    /// Counts the focus, content and scroll changes sent to the documents.
    revision: u64,
    tiles: Tiles,
    focus_scroll: FocusScroll,
    status_bar: super::status_bar::BarDocument,
}
impl View {
    pub fn new(assets: &Path) -> Result<Self> {
        let files: Vec<_> = Doc::ALL
            .iter()
            .map(|document| format!("{}.rml", document.name()))
            .collect();
        let files: Vec<_> = files.iter().map(String::as_str).collect();
        let mut session = Session::new(assets, &files).map_err(native_error)?;
        let tiles = Tiles::new(&mut session, Doc::Shell as usize)?;
        // Only the shell shows until a mode needs another document.
        for &document in Doc::ALL.iter().filter(|&&document| document != Doc::Shell) {
            session
                .show(document as usize, false)
                .map_err(native_error)?;
        }
        Ok(Self {
            session,
            started: Instant::now(),
            slots: std::array::from_fn(|_| String::new()),
            scratch: String::new(),
            focus: [None; GROUPS],
            layers: None,
            look: Look::Plain,
            closing: [None; DOCUMENTS],
            transition: None,
            classes: Vec::new(),
            revision: 0,
            tiles,
            focus_scroll: FocusScroll::Reveal,
            status_bar: super::status_bar::BarDocument::new(Doc::StatusBar as usize),
        })
    }
    pub fn session(&mut self) -> &mut Session {
        &mut self.session
    }
    /// Writes a slot through `write`; the native element changes only when the markup does.
    pub fn slot(&mut self, slot: Slot, write: impl FnOnce(&mut String)) -> Result<()> {
        self.scratch.clear();
        write(&mut self.scratch);
        let cached = &mut self.slots[slot as usize];
        if *cached == self.scratch {
            return Ok(());
        }
        let (document, id) = slot.place();
        self.session
            .set_content(document as usize, id, &self.scratch)
            .map_err(native_error)?;
        std::mem::swap(cached, &mut self.scratch);
        self.revision += 1;
        if slot == Slot::AmiiboSheet {
            for child in [Slot::AmiiboSide, Slot::AmiiboHint] {
                self.slots[child as usize].clear();
            }
        }
        for &group in Group::ALL {
            if group.slot() == Some(slot)
                || (slot == Slot::AmiiboSide && group == Group::AmiiboControls)
            {
                self.focus[group as usize] = None;
            }
        }
        Ok(())
    }
    /// Sets `classes` on the element `id` of `document`, removing those set
    /// there before.
    pub(crate) fn classes(
        &mut self,
        document: Doc,
        id: &'static str,
        classes: &'static [&'static str],
    ) -> Result<()> {
        let at = self
            .classes
            .iter()
            .position(|&(doc, element, _)| doc == document && element == id);
        let previous = at.map_or(&[][..], |at| self.classes[at].2);
        if previous == classes {
            return Ok(());
        }
        for (class, enabled) in previous
            .iter()
            .map(|class| (*class, false))
            .chain(classes.iter().map(|class| (*class, true)))
        {
            self.session
                .set_class(document as usize, id, class, enabled)
                .map_err(native_error)?;
        }
        match at {
            Some(at) => self.classes[at].2 = classes,
            None => self.classes.push((document, id, classes)),
        }
        Ok(())
    }
    pub fn focus(&mut self, group: Group, index: Option<usize>) -> Result<()> {
        if self.focus[group as usize] == Some(index) {
            return Ok(());
        }
        let (document, container, class) = group.place();
        self.session
            .focus(
                document as usize,
                container,
                class,
                index,
                self.focus_scroll,
            )
            .map_err(native_error)?;
        self.focus[group as usize] = Some(index);
        self.revision += 1;
        Ok(())
    }
    /// Pointer focus traversal leaves the viewport under its target stationary.
    pub(crate) fn preserve_scroll(
        &mut self,
        update: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let previous = std::mem::replace(&mut self.focus_scroll, FocusScroll::Preserve);
        let result = update(self);
        self.focus_scroll = previous;
        result
    }
    /// Changes when focus, content or scroll position changes.
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }
    /// Where the item under pixel `point` lies from the focus, in the focused
    /// group of the document that takes input; `None` when the point is
    /// over no item of it, or the item lies nowhere the focus can step to.
    pub(super) fn pick(&mut self, point: [f32; 2]) -> Result<Option<Target>> {
        let Some(document) = self.input_document() else {
            return Ok(None);
        };
        if document == Doc::Shell {
            return Ok(None);
        }
        for &group in Group::ALL {
            if group == Group::AmiiboAnchors {
                continue;
            }
            let (owner, container, class) = group.place();
            let Some(Some(focused)) = self.focus[group as usize] else {
                continue;
            };
            if owner != document {
                continue;
            }
            let Some(pick) = self
                .session
                .pick(document as usize, container, class, point)
                .map_err(native_error)?
            else {
                continue;
            };
            if usize::try_from(pick.index) == Ok(focused) {
                return Ok(Some(Target {
                    toward: Toward::Here,
                    controls: pick.count,
                }));
            }
            let toward = match (pick.vertical, pick.horizontal) {
                (vertical, _) if vertical < 0 => Some(Toward::Up),
                (vertical, _) if vertical > 0 => Some(Toward::Down),
                (_, horizontal) if horizontal < 0 => Some(Toward::Left),
                (_, horizontal) if horizontal > 0 => Some(Toward::Right),
                _ => None,
            };
            return Ok(toward.map(|toward| Target {
                toward,
                controls: pick.count,
            }));
        }
        Ok(None)
    }
    /// Scrolls what is at `point` of the document that takes input.
    pub(crate) fn scroll(&mut self, point: [f32; 2], delta: [f32; 2]) -> Result<()> {
        let Some(document) = self.input_document() else {
            return Ok(());
        };
        if self
            .session
            .scroll(document as usize, point, delta)
            .map_err(native_error)?
        {
            self.revision += 1;
        }
        Ok(())
    }
    /// Keyboard and controller input bring their selected row back into view
    /// after pointer scrolling, even when an edit keeps the same selection.
    pub(crate) fn reveal_focus(&mut self) -> Result<()> {
        let Some(document) = self.input_document() else {
            return Ok(());
        };
        for &group in Group::ALL {
            let (owner, container, class) = group.place();
            if owner == document
                && let Some(Some(index)) = self.focus[group as usize]
            {
                self.session
                    .focus(
                        document as usize,
                        container,
                        class,
                        Some(index),
                        FocusScroll::Reveal,
                    )
                    .map_err(native_error)?;
            }
        }
        Ok(())
    }
    /// Shows the tiles of `library` where they are now. `focused` is false
    /// while the banner has the focus.
    pub(super) fn tiles(
        &mut self,
        library: &Library,
        away: Option<&LaunchTile>,
        focused: bool,
    ) -> Result<()> {
        if self.tiles.show(&mut self.session, library, away, focused)? {
            self.revision += 1;
        }
        Ok(())
    }
    /// The library's button under pixel `point`, among those in `slots`.
    pub(super) fn pick_library(
        &mut self,
        slots: &[Slot],
        point: [f32; 2],
    ) -> Result<Option<LibraryTarget>> {
        if self.input_document() != Some(Doc::Shell) {
            return Ok(None);
        }
        for &slot in slots {
            let class = match slot {
                Slot::SetupBanner => "setup-banner",
                _ => "button",
            };
            let (document, container) = slot.place();
            let hit = self
                .session
                .pick(document as usize, container, class, point)
                .map_err(native_error)?;
            if let Some(index) = hit.and_then(|hit| usize::try_from(hit.index).ok()) {
                return Ok(Some(match slot {
                    Slot::Lists => LibraryTarget::List(index),
                    Slot::RowHints => LibraryTarget::RowHint(index),
                    Slot::Cues | Slot::LaunchCue => LibraryTarget::Cue(index),
                    _ => LibraryTarget::Banner,
                }));
            }
        }
        Ok(None)
    }
    /// The library's own sheet takes input and pixel `point` is outside it.
    pub(super) fn beside_sheet(&mut self, point: [f32; 2]) -> Result<bool> {
        if self.input_document() != Some(Doc::Sheets) {
            return Ok(false);
        }
        self.session
            .pick(Doc::Sheets as usize, "modal", "sheet-dim", point)
            .map(|hit| hit.is_some())
            .map_err(native_error)
    }
    /// The document whose focus input moves: the dialog over everything,
    /// then the open modal, the pause panel or the library.
    fn input_document(&self) -> Option<Doc> {
        let (layers, _) = self.layers?;
        if layers.dialog.is_some() {
            return Some(Doc::Dialog);
        }
        match layers.mode {
            Mode::Modal | Mode::Game => layers.modal,
            Mode::Menu => Some(Doc::Pause),
            Mode::Library => Some(Doc::Shell),
        }
    }
    /// Shows the documents and shell regions for `layers`: the library alone
    /// or under its own sheets, the pause panel only in Menu mode, and the
    /// backdrop, blurred, over a game whenever the mode is not Game.
    pub(crate) fn layers(&mut self, layers: Layers, behind: Behind) -> Result<()> {
        if self.layers == Some((layers, behind)) {
            return Ok(());
        }
        let covers_game =
            |layers: Layers, behind| layers.mode != Mode::Game && behind == Behind::Game;
        let backdrop = covers_game(layers, behind);
        let had_backdrop = self
            .layers
            .map(|(layers, behind)| covers_game(layers, behind));
        let previous = self
            .layers
            .replace((layers, behind))
            .map(|(layers, _)| layers);
        let session = &mut self.session;
        let shell = Doc::Shell as usize;
        session
            .set_property(
                shell,
                "library",
                "display",
                Some(if layers.library_shown() {
                    "block"
                } else {
                    "none"
                }),
            )
            .map_err(native_error)?;
        session
            .set_class(shell, "backdrop", "active", backdrop)
            .map_err(native_error)?;
        session
            .set_property(
                shell,
                "backdrop",
                "backdrop-filter",
                backdrop.then_some("blur(12dp)"),
            )
            .map_err(native_error)?;
        // The backdrop fades in or out as the game is covered or uncovered.
        if had_backdrop != Some(backdrop) {
            self.transition = Some(Fade::Requested);
        }
        let menu = layers.mode == Mode::Menu;
        if previous.is_none_or(|previous| (previous.mode == Mode::Menu) != menu) {
            self.open(Doc::Pause, "overlay", "open", menu)?;
        }
        for &document in Doc::ALL.iter().filter(|document| document.is_modal()) {
            let shown = layers.modal == Some(document);
            let modal = shown && layers.mode == Mode::Modal;
            // A modal over the running game in Game mode (the inline keyboard)
            // shows and goes at once, without the transition and backdrop.
            let inline = shown && layers.mode == Mode::Game;
            let was = previous.filter(|previous| previous.modal == Some(document));
            let was_modal = was.is_some_and(|previous| previous.mode == Mode::Modal);
            if inline || (!shown && !was_modal) {
                self.closing[document as usize] = None;
                self.session
                    .show(document as usize, shown)
                    .map_err(native_error)?;
                self.session
                    .set_class(document as usize, "modal", "open", false)
                    .map_err(native_error)?;
            } else if modal != was_modal {
                self.open(document, "modal", "open", modal)?;
            }
            self.session
                .set_class(document as usize, "modal", "inline", inline)
                .map_err(native_error)?;
        }
        if let Some(look) = layers.dialog
            && look != self.look
        {
            self.look(look)?;
        }
        let dialog = layers.dialog.is_some();
        if previous.is_none_or(|previous| previous.dialog.is_some() != dialog) {
            self.session
                .show(Doc::Dialog as usize, dialog)
                .map_err(native_error)?;
        }
        Ok(())
    }
    /// Shows the status bar with `line`, or hides it, at once.
    pub(crate) fn status_bar(&mut self, line: Option<&super::StatusLine<'_>>) -> Result<()> {
        self.status_bar.show(&mut self.session, line)
    }
    fn look(&mut self, look: Look) -> Result<()> {
        let document = Doc::Dialog as usize;
        for (look, enabled) in [(self.look, false), (look, true)] {
            let (dim, sheet) = look.classes();
            self.session
                .set_class(document, "dialog-dim", dim, enabled)
                .map_err(native_error)?;
            for class in sheet {
                self.session
                    .set_class(document, "dialog-sheet", class, enabled)
                    .map_err(native_error)?;
            }
        }
        self.look = look;
        Ok(())
    }
    /// Shows `document` and sets `class` on `#id` to start its opening
    /// transition, or removes the class and hides the document once the
    /// closing transition has run.
    fn open(&mut self, document: Doc, id: &str, class: &str, open: bool) -> Result<()> {
        let index = document as usize;
        self.transition = Some(Fade::Requested);
        if open {
            self.closing[index] = None;
            self.session.show(index, true).map_err(native_error)?;
        } else {
            self.closing[index] = Some(Fade::Requested);
        }
        self.session
            .set_class(index, id, class, open)
            .map_err(native_error)
    }
    /// An open or close transition is requested or runs, or a marquee moves:
    /// frames must keep coming, also over the game, until the frame that
    /// draws its end. A marquee that holds still asks for frames again when
    /// its hold ends.
    pub fn animating(&self) -> bool {
        let now = Instant::now();
        self.transition.is_some()
            || self
                .session
                .marquee_motion()
                .is_some_and(|due| now.duration_since(self.started).as_secs_f64() >= due)
    }
    pub(crate) fn frame(&mut self, [width, height]: [u32; 2]) -> Result<jinnxd_rmlui::Frame> {
        let now = Instant::now();
        for (index, closing) in self.closing.iter_mut().enumerate() {
            if let Some(fade) = *closing {
                *closing = fade.rendered(now);
                if closing.is_none() {
                    self.session.show(index, false).map_err(native_error)?;
                }
            }
        }
        self.transition = self.transition.and_then(|fade| fade.rendered(now));
        self.status_bar.fit(&mut self.session, height)?;
        let elapsed = now.duration_since(self.started).as_secs_f64();
        self.session
            .render(width, height, dp_ratio([width, height]), elapsed)
            .map_err(native_error)
    }
}
pub(crate) fn native_error(error: jinnxd_rmlui::Error) -> Error {
    Error::Message(format!("UI document: {error}"))
}
