//! The frontend's screens and their dispatch. The host acknowledges effects
//! after changing guest ownership.
use super::{
    Entry, Library,
    amiibo::Amiibo,
    applets::{AppletModel, Presence},
    content::Content,
    controller_applet::{ControllerApplet, DisconnectNotice, Outcome},
    controllers::{self, ControllersScreen},
    focus::{Ends, step},
    game_controls::{GameControls, GameOperation, GameStatus, Request},
    hints::Device,
    input::{Action, InputContext, LibraryInput, UiInput},
    keyboard::Keyboard,
    library::{
        Departure, LaunchTile, List, MotionEffects, Move, Place,
        card::{self, Cue},
    },
    markup::{ActionIcon, push_colour, push_escaped, spaced},
    prompts::Prompts,
    saves::{Pictures, Playing, SavesModel},
    services::ServiceModel,
    settings::{self, Settings},
    setup::{self, FixAnswer, FixPrompt, SetupModel},
    sheets::{self, Context, Effect, Sheets, same_game},
    startup::{self, DataFolder},
    status_bar,
    storage::StorageScreens,
    users::{self, UsersScreens},
    view::{Behind, Doc, Group, Layers, LibraryTarget, Look, Mode, Slot, View},
};
use crate::native_input::{ConnectedController, ControllerEvent, ControllerList, NavigationEvent};
use crate::{
    frontend::{applets::InteractiveApplets, services},
    input::Input,
};
use jinnxd_services::applet::provider::ControllerSupportAnswer;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontendPage {
    Library,
    /// A launch is pending; the library stays up until the guest presents
    /// its first frame.
    Launching,
    Gameplay,
    Pause,
}

#[derive(Clone, Debug)]
pub enum FrontendAction {
    Launch(Entry),
    PrepareShaders(services::ShaderPart),
    Resume,
    ShowLibrary,
    Stop,
    GameOperation(GameOperation),
    /// Enter full screen, or leave it.
    ToggleFullscreen,
    /// Close jinnxd, as closing its window does.
    Exit,
    /// Show or hide the status bar, in a window and in full screen.
    ShowStatusBar(crate::frontend::StatusBarChoice),
}

#[derive(Clone, Debug)]
pub enum FrontendUpdate {
    Preparing(Entry),
    PreparingShaders(services::ShaderPart),
    PreparationProgress(crate::ShaderProgress),
    PreparationFinished(std::result::Result<String, String>),
    /// A retired shader guest's failure, independent of a queued launch.
    PreparationFailed {
        path: std::path::PathBuf,
        error: String,
    },
    Attached(Entry),
    GuestFrameReady(Option<crate::ConfirmedLaunch>),
    Menu,
    Library,
    /// The running game goes on once its tile has left the library.
    Resuming,
    /// The running game shows.
    Resumed,
    /// What the starting game loads, whenever it changes.
    Loading(Option<crate::LoadStage>),
    /// The library shows the tile again that left it.
    TileReturned,
    Stopped,
    Failed(String),
    /// A failure whose owner supplies the source path.
    FailedAt {
        path: std::path::PathBuf,
        error: String,
    },
    /// The running game's state, whenever it changes.
    GameStatus(GameStatus),
    /// The last [`FrontendAction::GameOperation`]'s notice, or its error.
    GameOperationDone(std::result::Result<Option<String>, String>),
    /// The start failed on a key the installed keys lack.
    MissingKey(String),
    /// The game stopped because one of its session's threads failed; the
    /// update carries the failure.
    GameFailed {
        message: String,
        /// The typed host-driver failure's cause, without restart advice.
        host_driver: Option<String>,
    },
    /// The GPU the frontend renders with.
    Gpu(crate::frontend::services::GpuIdentity),
    /// The window's state, whenever it changes.
    Window(WindowState),
}

/// The window as the frontend loop reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowState {
    pub(crate) fullscreen: bool,
    /// The Full screen shortcut's key name, none while it is unbound.
    pub(crate) fullscreen_key: Option<&'static str>,
    /// How presentation draws the running game's image, none without a
    /// game frame.
    pub(crate) picture: Option<jinnxd_vulkan::GamePicture>,
    /// Where the status bar shows with a running game.
    pub(crate) status_bar: crate::frontend::StatusBarChoice,
}
impl WindowState {
    /// What the Full screen controls do.
    fn fullscreen_label(&self) -> &'static str {
        if self.fullscreen {
            "Leave full screen"
        } else {
            "Full screen"
        }
    }
    /// What the Status bar row does in the window's current mode.
    fn status_bar_label(&self) -> &'static str {
        if self.status_bar.shown(self.fullscreen) {
            "Hide status bar"
        } else {
            "Show status bar"
        }
    }
}

/// A message the pause menu shows on its picture line until it closes after
/// showing it.
struct UnsavedNotice {
    message: String,
    shown: bool,
}

/// The screen that takes input, in dispatch order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layer {
    /// The L + R screen: a game's controller request or Reorder controllers.
    ControllerApplet,
    /// The data folder cannot be written; nothing else takes input.
    DataFolder,
    Applet,
    Amiibo,
    /// The inline keyboard over the running game.
    InlineKeyboard,
    /// The guest's error screen over the paused game.
    ErrorScreen,
    /// Game folders and the storage browser.
    Storage,
    /// The guest's user prompts: Select a user, the creator and the editors.
    UserPrompt,
    Saves,
    /// The Users page, and setup's name keyboard and avatar picker.
    Users,
    /// The menu, a game's details, a launch prompt, Problems or the Precompile
    /// page: over the library, under setup's screens and under the screens a
    /// sheet opens.
    Sheet,
    Services,
    Content,
    /// Settings > Controllers, under the controller pages it opens.
    Controllers,
    /// Settings, under the services pages it opens.
    Settings,
    /// A setup page, while the library is the screen.
    Setup,
    /// A fix offered after a game failure.
    FixPrompt,
    /// A game stopped because of an error.
    GameFailed,
    /// How the settings were loaded, once the library is the screen.
    SettingsNotice,
    Library,
    Launching,
    Pause,
    GameControls,
    Gameplay,
}

/// The notice of a game that stopped because of an error.
struct GameFailure {
    /// The game's name.
    game: String,
    failure: String,
}
impl GameFailure {
    fn render(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        startup::render_dialog(
            view,
            |out| {
                push_escaped(out, &self.game);
                out.push_str(" stopped because of an error.");
            },
            &self.failure,
        )
    }
}

/// The playing user's picture: its texture, or the name's first grapheme
/// when the picture could not be shown.
pub(super) struct UserPicture {
    pub(super) id: jinnxd_services::application::UserId,
    pub(super) name: String,
    pub(super) texture: Option<String>,
}
impl UserPicture {
    pub(super) fn write(&self, out: &mut String) {
        match &self.texture {
            Some(texture) => {
                out.push_str("<img class=\"user-picture\" src=\"");
                push_escaped(out, texture);
                out.push_str("\" />");
            }
            None => {
                out.push_str("<span class=\"user-placeholder\">");
                push_escaped(out, self.name.graphemes(true).next().unwrap_or(""));
                out.push_str("</span>");
            }
        }
    }
}

/// Pause menu rows, in `pause.rml` order.
const PAUSE_ROWS: usize = 9;
const PAUSE_LIBRARY: usize = 1;
const PAUSE_STOP: usize = 2;
const PAUSE_SETTINGS: usize = 3;
const PAUSE_GAME_CONTROLS: usize = 4;
const PAUSE_CONTROLLERS: usize = 5;
const PAUSE_CHEATS: usize = 6;
const PAUSE_FULLSCREEN: usize = 7;
const PAUSE_STATUS_BAR: usize = 8;

/// The artwork asked for, for what the library shows.
#[derive(Default)]
struct ArtworkRequests {
    /// The catalog and the place in the library they were asked for.
    shown: Option<(u64, Place)>,
    asked: BTreeSet<(PathBuf, u64)>,
    /// The latest request has no answer yet.
    waiting: bool,
    /// Every game there has its artwork or was asked for.
    complete: bool,
}

pub struct FrontendModel {
    library: Library,
    page: FrontendPage,
    active: Option<Entry>,
    pending: Option<Entry>,
    /// The current preparation's source for its token-checked result.
    launch_path: Option<std::path::PathBuf>,
    /// Back was pressed during the pending launch; the stop is on its way.
    launch_cancelling: bool,
    /// The tile whose game starts or goes on, until the game shows or the
    /// tile is back in the library.
    launch_tile: Option<LaunchTile>,
    pause_row: usize,
    /// Stop game was chosen; the guest is retiring.
    stopping: bool,
    game_controls: GameControls,
    /// The last launch's failure, until the next launch or a refresh.
    status: Option<String>,
    /// The running library scan.
    scan: Option<super::library::Scan>,
    /// The services started a game without scanning the library; the scan
    /// is asked for when the library shows.
    scan_deferred: bool,
    /// The services start a game at once; its start shows until their
    /// [`services::Event::Start`] or [`services::Event::StartFailed`]
    /// answers it.
    awaiting_start: bool,
    /// Why the last library scan failed.
    catalog_error: Option<String>,
    playing_user: Option<UserPicture>,
    has_frame: bool,
    services: Option<ServiceModel>,
    content: Option<Content>,
    content_requests: u64,
    content_found: Option<(usize, usize)>,
    /// The Saves screens, from their open until Back closes the page.
    saves: Option<SavesModel>,
    saves_pictures: Pictures,
    users: UsersScreens,
    sheets: Sheets,
    storage: StorageScreens,
    settings: Option<Settings>,
    /// Settings > Controllers, from its open until Back closes it.
    controllers: Option<ControllersScreen>,
    applets: Option<AppletModel>,
    amiibo: Amiibo,
    /// The connected controllers, as the input owner last reported them.
    roster: Vec<ConnectedController>,
    /// Settings > Controllers' rows, as the input owner last reported them.
    controller_list: Option<ControllerList>,
    /// Why the controller settings can't be saved, as the worker last
    /// reported.
    controller_write_problem: services::WriteProblem,
    controller_applet: Option<ControllerApplet>,
    /// The serial of the last controller order sent.
    controller_orders: u64,
    notice: Option<DisconnectNotice>,
    data_folder: Option<DataFolder>,
    setup: Option<SetupModel>,
    /// The installed keys and firmware as the services read them last;
    /// `None` before the first read.
    system_files: Option<services::SystemFilesStatus>,
    /// This computer runs Switch 2 games; true until the services say.
    nx2_supported: bool,
    /// Up from the first list focused the banner.
    banner_focused: bool,
    /// What the player used last; `None` before the first input.
    device: Option<Device>,
    fix_prompt: Option<FixPrompt>,
    /// Shown once, when nothing else is.
    settings_notice: Option<services::SettingsNotice>,
    /// The game that stopped because of an error, and the error.
    game_failure: Option<GameFailure>,
    /// Why the pause menu's status bar choice wasn't saved.
    status_bar_unsaved: Option<UnsavedNotice>,
    pub(super) catalog_generation: u64,
    artwork_requests: ArtworkRequests,
    input: UiInput,
    /// After a binding capture ends, held input acts only once released.
    input_drain: bool,
    /// The shortcuts the mapping sheet last saved.
    saved_hotkeys: Option<crate::HotkeyBindings>,
    window: WindowState,
    actions: Vec<Action>,
    /// The view needs rendering after a state change.
    changed: bool,
}
impl FrontendModel {
    pub fn new(library: Library) -> Self {
        log_library_problems(library.problems(), &[]);
        Self {
            library,
            page: FrontendPage::Library,
            active: None,
            pending: None,
            launch_path: None,
            launch_cancelling: false,
            launch_tile: None,
            pause_row: 0,
            stopping: false,
            game_controls: GameControls::default(),
            status: None,
            scan: None,
            scan_deferred: false,
            awaiting_start: false,
            catalog_error: None,
            playing_user: None,
            has_frame: false,
            services: None,
            content: None,
            content_requests: 0,
            content_found: None,
            saves: None,
            saves_pictures: Pictures::new("saves"),
            users: UsersScreens::new(),
            sheets: Sheets::default(),
            storage: StorageScreens::default(),
            settings: None,
            controllers: None,
            applets: None,
            amiibo: Amiibo::default(),
            roster: Vec::new(),
            controller_list: None,
            controller_write_problem: services::WriteProblem::None,
            controller_applet: None,
            controller_orders: 0,
            notice: None,
            data_folder: None,
            setup: None,
            system_files: None,
            nx2_supported: true,
            banner_focused: false,
            device: None,
            fix_prompt: None,
            settings_notice: None,
            game_failure: None,
            status_bar_unsaved: None,
            catalog_generation: 0,
            artwork_requests: ArtworkRequests::default(),
            input: UiInput::default(),
            input_drain: false,
            saved_hotkeys: None,
            window: WindowState::default(),
            actions: Vec::new(),
            changed: true,
        }
    }
    pub fn connect(
        &mut self,
        services: Option<services::Services>,
        applets: Option<Arc<InteractiveApplets>>,
    ) {
        self.users.connect(services.clone());
        self.services = services.map(ServiceModel::new);
        self.applets = applets.map(AppletModel::new);
        self.changed = true;
    }
    pub(crate) fn connect_amiibo(&mut self, nfc: Option<Arc<jinnxd_services::nfc::NfcState>>) {
        self.amiibo.connect(nfc);
        self.changed = true;
    }
    /// How the guest applet in front draws, while it shows. The inline
    /// keyboard and the error screen draw over the game, so the pause menu
    /// hides them.
    fn applet_shown(&self) -> Option<Presence> {
        let presence = self.applets.as_ref()?.presence()?;
        if self.amiibo.shown() && presence == Presence::Inline {
            return None;
        }
        (presence == Presence::Sheet || !self.menu_visible()).then_some(presence)
    }
    /// The L + R screen in front. A game's own waits under the pause menu,
    /// which stays reachable however often the game asks.
    fn controller_screen(&self) -> Option<&ControllerApplet> {
        self.controller_applet
            .as_ref()
            .filter(|applet| applet.reorders() || !self.menu_visible())
    }
    fn menu_visible(&self) -> bool {
        matches!(self.page, FrontendPage::Pause | FrontendPage::Library)
    }
    pub(crate) fn layer(&self) -> Layer {
        if self.data_folder.is_some() {
            Layer::DataFolder
        } else if self.controller_screen().is_some() {
            Layer::ControllerApplet
        } else if let Some(presence) = self.applet_shown() {
            match presence {
                Presence::Sheet => Layer::Applet,
                Presence::Inline => Layer::InlineKeyboard,
                Presence::ErrorScreen => Layer::ErrorScreen,
            }
        } else if self.storage.shown() {
            Layer::Storage
        } else if self.users.prompt_shown() {
            Layer::UserPrompt
        } else if self.amiibo.shown() {
            Layer::Amiibo
        } else if self
            .saves
            .as_ref()
            .is_some_and(|saves| saves.shown() || saves.opening())
        {
            Layer::Saves
        } else if self.users.shown() {
            Layer::Users
        } else if self.content.as_ref().is_some_and(Content::shown) {
            Layer::Content
        } else if self.services.as_ref().is_some_and(ServiceModel::visible) {
            Layer::Services
        } else if self.controllers.is_some() {
            Layer::Controllers
        } else if self.settings.is_some() {
            Layer::Settings
        } else {
            match self.page {
                FrontendPage::Library if self.library_is_the_screen() => self.library_layer(),
                FrontendPage::Library if self.sheets.over_library() => Layer::Sheet,
                FrontendPage::Library => Layer::Library,
                FrontendPage::Launching => Layer::Launching,
                FrontendPage::Gameplay => Layer::Gameplay,
                FrontendPage::Pause if self.game_controls.shown() => Layer::GameControls,
                FrontendPage::Pause => Layer::Pause,
            }
        }
    }
    /// The library takes input itself: no game runs over it.
    fn library_is_the_screen(&self) -> bool {
        self.page == FrontendPage::Library && self.active.is_none()
    }
    /// What shows over the library while it is the screen.
    fn library_layer(&self) -> Layer {
        if self.setup.is_some() {
            Layer::Setup
        } else if self.fix_prompt.is_some() {
            Layer::FixPrompt
        } else if self.game_failure.is_some() {
            Layer::GameFailed
        } else if self.settings_notice.is_some() {
            Layer::SettingsNotice
        } else if self.sheets.over_library() {
            Layer::Sheet
        } else {
            Layer::Library
        }
    }
    pub fn visible(&self) -> bool {
        self.layer() != Layer::Gameplay
    }
    /// The running game waits while a screen covers it. A shader part the
    /// frontend runs for the precompile queue is no game and never waits.
    pub fn pauses_game(&self) -> bool {
        if self.active.is_none() {
            false
        } else if self.amiibo.shown() {
            true
        // The game's own L + R screen keeps it running; Reorder pauses it.
        } else if let Some(applet) = self.controller_screen() {
            applet.reorders()
        } else if matches!(
            self.applets.as_ref().and_then(AppletModel::presence),
            Some(Presence::Sheet | Presence::ErrorScreen)
        ) || self.users.prompt_shown()
        {
            self.applets.as_ref().is_some_and(AppletModel::pauses_game)
        } else {
            self.menu_visible()
                || self.resuming()
                || self.amiibo.shown()
                || self.users.shown()
                || self.services.as_ref().is_some_and(ServiceModel::visible)
                || self.saves.as_ref().is_some_and(SavesModel::shown)
                || self.storage.shown()
                || self.settings.is_some()
                || self.controllers.is_some()
                || self.content.as_ref().is_some_and(Content::shown)
        }
    }
    pub fn text_input(&self) -> bool {
        self.context().text_entry
    }
    /// The full-screen keyboard of the focused screen, with the screen's
    /// reason its text was not taken.
    fn keyboard(&self) -> Option<(&Keyboard, Option<&str>)> {
        let keyboard = match self.layer() {
            Layer::Amiibo => self.amiibo.keyboard(),
            Layer::Storage => self.storage.keyboard(),
            Layer::Settings => return self.settings.as_ref()?.keyboard(),
            Layer::Controllers => self.controllers.as_ref()?.keyboard(),
            Layer::Sheet => self.sheets.keyboard(),
            Layer::Applet => self.applets.as_ref()?.keyboard(),
            Layer::Users => self.users.keyboard(false),
            Layer::UserPrompt => self.users.keyboard(true),
            _ => None,
        };
        keyboard.map(|keyboard| (keyboard, None))
    }
    /// The full-screen keyboard of the screen `layer` names.
    fn keyboard_mut(&mut self, layer: Layer) -> Option<&mut Keyboard> {
        match layer {
            Layer::Amiibo => self.amiibo.keyboard_mut(),
            Layer::Storage => self.storage.keyboard_mut(),
            Layer::Settings => self.settings.as_mut()?.keyboard_mut(),
            Layer::Controllers => self.controllers.as_mut()?.keyboard_mut(),
            Layer::Sheet => self.sheets.keyboard_mut(),
            Layer::Applet => self.applets.as_mut()?.keyboard_mut(),
            Layer::Users => self.users.keyboard_mut(false),
            Layer::UserPrompt => self.users.keyboard_mut(true),
            _ => None,
        }
    }
    fn context(&self) -> InputContext {
        if let Some((keyboard, _)) = self.keyboard() {
            return InputContext {
                text_entry: keyboard.text_entry(),
                composing: keyboard.composing(),
                ..Default::default()
            };
        }
        match self.layer() {
            Layer::Amiibo => InputContext {
                group_keys: self.amiibo.grid(),
                ..Default::default()
            },
            Layer::ErrorScreen => InputContext {
                group_keys: self.applets.as_ref().is_some_and(AppletModel::error_paged),
                ..Default::default()
            },
            Layer::Users | Layer::UserPrompt => InputContext {
                group_keys: self.users.group_keys(self.layer() == Layer::UserPrompt),
                ..Default::default()
            },
            Layer::Controllers => InputContext {
                group_keys: self
                    .controllers
                    .as_ref()
                    .is_some_and(ControllersScreen::group_keys),
                ..Default::default()
            },
            Layer::InlineKeyboard => InputContext {
                text_entry: true,
                composing: self
                    .applets
                    .as_ref()
                    .and_then(AppletModel::inline)
                    .is_some_and(|inline| inline.composing()),
                inline_keyboard: true,
                chord_opens_menu: true,
                ..Default::default()
            },
            Layer::ControllerApplet => InputContext {
                chord_opens_menu: self
                    .controller_screen()
                    .is_some_and(|applet| !applet.reorders()),
                ..Default::default()
            },
            Layer::Library => InputContext {
                library: LibraryInput::Row,
                ..Default::default()
            },
            Layer::Sheet if self.sheets.panel_shown() => InputContext {
                library: LibraryInput::Panel,
                ..Default::default()
            },
            _ => InputContext::default(),
        }
    }
    pub fn poll(&mut self) -> Vec<services::Event> {
        self.sheets.retry(self.services.as_mut());
        let layer = self.layer();
        if let Some(applets) = &mut self.applets {
            self.changed |= applets.refresh();
        }
        self.follow_controller_request();
        self.follow_user_request();
        if self
            .notice
            .as_ref()
            .is_some_and(|notice| notice.expired(Instant::now()))
        {
            self.notice = None;
            self.changed = true;
        }
        if self.layer() != layer {
            // A screen that takes over starts from released input, and the
            // covered keyboard drops its composition.
            self.input.clear();
            if let Some(keyboard) = self.keyboard_mut(layer) {
                keyboard.input(&Input::Capture(false));
            }
            if let Some(applets) = &mut self.applets {
                applets.input(&Input::Capture(false));
            }
        }
        let mut effects = Vec::new();
        for _ in 0..64 {
            let Some(event) = self.services.as_ref().and_then(|s| s.port.poll()) else {
                break;
            };
            self.changed = true;
            match event {
                services::Event::GameTools(event) => {
                    let valid = self.services.as_ref().is_some_and(|services| {
                        !services.opening()
                            || (self.layer() == Layer::Sheet
                                && services.opening_over(
                                    self.sheets.details_entry(),
                                    self.sheets.menu_shown(),
                                ))
                    });
                    let services = self.services.as_mut().expect("services");
                    if valid {
                        services.event(services::Event::GameTools(event));
                    } else {
                        services.close_tools();
                    }
                }
                services::Event::GameContent(event) => {
                    let valid = self.content.as_ref().is_some_and(|content| {
                        content.shown()
                            || if content.live() {
                                self.layer() == Layer::Pause
                                    && self
                                        .active
                                        .as_ref()
                                        .is_some_and(|game| content.matches_game(game))
                            } else {
                                self.layer() == Layer::Sheet
                                    && self
                                        .sheets
                                        .details_entry()
                                        .is_some_and(|game| content.matches_game(game))
                            }
                    });
                    if valid {
                        let content = self.content.as_mut().expect("content reply");
                        content.done(event);
                        if !content.shown() && !content.opening() {
                            self.content = None;
                        }
                    } else {
                        self.content = None;
                    }
                }
                services::Event::ContentFound { updates, dlc } => {
                    self.content_found = (updates > 0 || dlc > 0).then_some((updates, dlc));
                }
                services::Event::Users(event) => self.users.event(event),
                services::Event::Amiibo(event) => self.amiibo.event(event),
                services::Event::FileChosen(path) if self.users.claims_file() => {
                    self.users.file_chosen(path)
                }
                services::Event::Storage(event) => {
                    let port = &self.services.as_ref().expect("services").port;
                    self.storage.storage_event(port, event);
                }
                services::Event::Folders(event) => self.storage.folders_event(event),
                services::Event::Settings(event) => self.settings_event(event),
                services::Event::Controllers(event) => self.controllers_event(event),
                event
                    if self
                        .saves
                        .as_ref()
                        .is_some_and(|saves| saves.claims(&event)) =>
                {
                    self.saves.as_mut().expect("saves").event(event)
                }
                services::Event::Catalog {
                    generation,
                    library,
                } => {
                    if generation >= self.catalog_generation {
                        self.catalog_generation = generation;
                        log_library_problems(library.problems(), self.library.problems());
                        self.library.replace(*library);
                        self.sheets.library_changed(&self.library);
                    }
                }
                services::Event::LibraryScan(progress) => {
                    self.content_found = None;
                    self.scan_deferred = false;
                    let cancelling = self
                        .scan
                        .is_some_and(|scan| scan.cancelling && scan.progress.job == progress.job);
                    self.scan = Some(super::library::Scan {
                        progress,
                        cancelling,
                    });
                    self.catalog_error = None;
                }
                services::Event::JobFinished { job, result } => {
                    if self.scan.is_some_and(|scan| scan.progress.job == job) {
                        self.scan = None;
                        if let Err(error) = &result {
                            log::warn!(target: "Application", "Library scan failed: {error}");
                        }
                        self.catalog_error = result.as_ref().err().cloned();
                    }
                    self.services
                        .as_mut()
                        .unwrap()
                        .event(services::Event::JobFinished { job, result });
                }
                services::Event::PrepareShaders(_) => effects.push(event),
                services::Event::Preparation(preparation) => {
                    self.sheets.preparation_changed(preparation)
                }
                services::Event::LocalServers(servers) => self.sheets.servers_changed(servers),
                services::Event::ReleaseStatus { server_only, sync } => {
                    self.library.mark_server_only(server_only);
                    self.library.mark_sync(sync);
                }
                services::Event::FavoriteSet { title, result } => {
                    if let Err(error) = self.sheets.favorite_set(title, result) {
                        self.status = Some(error);
                    }
                }
                services::Event::StatusBarSaved(Err(error)) => {
                    let message = format!("Couldn't save the status bar choice: {error}");
                    log::error!(target: "Configuration", "{message}");
                    self.status_bar_unsaved = Some(UnsavedNotice {
                        message,
                        shown: false,
                    });
                }
                services::Event::StatusBarSaved(Ok(())) => {}
                services::Event::EmulatedGpuSet { entry, result } => {
                    self.status = Some(match result {
                        Ok(()) => format!(
                            "{} will use Emulated GPU. Change it in Game settings.",
                            entry.name
                        ),
                        Err(error) => {
                            let message =
                                format!("GPU path for {} wasn't changed: {error}", entry.name);
                            log::error!(target: "Configuration", "{message}");
                            message
                        }
                    });
                }
                services::Event::Artwork { .. } => {
                    self.artwork_requests.waiting = false;
                    effects.push(event)
                }
                services::Event::PlayingUser(_) => effects.push(event),
                services::Event::InputOperation { .. } | services::Event::Quit => {
                    effects.push(event)
                }
                services::Event::DataFolder(message) => {
                    self.data_folder = message.map(DataFolder::new);
                }
                services::Event::SettingsNotice(notice) => self.settings_notice = Some(notice),
                services::Event::Setup(view) => match (&mut self.setup, view) {
                    (Some(setup), Some(view)) => setup.show(view),
                    (setup, view) => {
                        if view.is_none() {
                            self.users.setup_closed();
                        }
                        *setup = view.map(SetupModel::new)
                    }
                },
                services::Event::SystemFiles(status) => self.system_files = Some(status),
                services::Event::Switch2Supported(supported) => self.nx2_supported = supported,
                services::Event::SystemFilesPage(view) => {
                    if let Some(settings) = &mut self.settings {
                        settings.show_system_files(view);
                    }
                }
                event @ (services::Event::Launch(_) | services::Event::Start { .. }) => {
                    // A start that cannot be requested is dropped with its
                    // selector, so it cannot affect a later menu launch.
                    let awaited = std::mem::take(&mut self.awaiting_start);
                    if awaited || self.library_is_the_screen() {
                        self.banner_focused = false;
                        effects.push(event);
                    }
                }
                // The services scan the library themselves after it.
                services::Event::StartFailed(error) => {
                    log::error!(target: "Application", "Couldn't start the game: {error}");
                    self.awaiting_start = false;
                    self.scan_deferred = false;
                    self.show(FrontendPage::Library);
                    self.status = Some(error);
                }
                services::Event::ControllerOrderApplied { request, result } => {
                    self.order_applied(request, result)
                }
                event => self.services.as_mut().unwrap().event(event),
            }
        }
        self.answer_user_prompt();
        self.follow_amiibo();
        self.request_deferred_scan();
        self.request_artwork();
        effects
    }
    /// Asks for the artwork the window needs, the nearest games first. The
    /// services work on one request at a time and keep only the latest of
    /// those that wait, so the next follows the answer unless the window
    /// needs other games by then.
    fn request_artwork(&mut self) {
        let Some(services) = self
            .services
            .as_ref()
            .filter(|_| self.catalog_generation > 0)
        else {
            return;
        };
        let requests = &mut self.artwork_requests;
        let shown = (self.catalog_generation, self.library.shown_place());
        if requests.shown != Some(shown) {
            *requests = ArtworkRequests {
                shown: Some(shown),
                ..Default::default()
            };
        }
        if requests.waiting || requests.complete {
            return;
        }
        let entries = self.library.missing_artwork(&requests.asked);
        if entries.is_empty() {
            requests.complete = true;
            return;
        }
        let command = services::Command::LoadArtwork {
            generation: self.catalog_generation,
            entries: entries.clone(),
        };
        if services.port.try_send(command).is_ok() {
            requests.asked.extend(entries);
            requests.waiting = true;
        }
    }
    /// Asks for the scan a game start deferred once the library shows, over
    /// a running game too; a full queue leaves it for the next poll.
    fn request_deferred_scan(&mut self) {
        if self.scan_deferred
            && self.page == FrontendPage::Library
            && let Some(services) = &self.services
        {
            self.scan_deferred = services
                .port
                .try_send(services::Command::RefreshLibrary)
                .is_err();
        }
    }
    /// The services start a game at once: its start shows in place of the
    /// library, whose scan waits until the library shows.
    pub(crate) fn await_start(&mut self) {
        self.awaiting_start = true;
        self.scan_deferred = true;
        self.show(FrontendPage::Launching);
    }
    /// The start of the game the services start at once shows; nothing
    /// else is starting yet.
    pub(crate) fn awaiting_start(&self) -> bool {
        self.awaiting_start
    }
    pub(super) fn library_mut(&mut self) -> &mut Library {
        self.changed = true;
        &mut self.library
    }
    fn follow_amiibo(&mut self) {
        let was_open = self.amiibo.shown();
        let previous = self.layer();
        let cabinet = self.applets.as_ref().and_then(AppletModel::cabinet_request);
        let foreground = self.page == FrontendPage::Gameplay
            && !self.stopping
            && matches!(
                self.layer(),
                Layer::Gameplay | Layer::InlineKeyboard | Layer::Amiibo
            );
        self.changed |= self.amiibo.follow(
            self.services.as_ref().map(|services| services.port.clone()),
            self.active.as_ref(),
            foreground,
            cabinet,
        );
        if was_open && !self.amiibo.shown() {
            self.storage.cancel_browser();
        }
        self.answer_amiibo();
        if previous != self.layer() {
            self.input.clear();
        }
    }
    fn answer_amiibo(&mut self) {
        if let Some((id, answer)) = self.amiibo.take_answer()
            && let Some(applets) = &mut self.applets
        {
            applets.answer_cabinet(id, answer);
        }
    }
    pub(super) fn set_playing_user(&mut self, user: Option<UserPicture>) {
        self.changed = true;
        self.playing_user = user;
    }
    /// Window input for the focused screen: keys are recorded as held, typed
    /// text and compositions go to the open text field.
    pub fn input(&mut self, input: &Input) {
        match input {
            Input::Key(_, true) => self.use_device(Device::Keyboard),
            Input::Touch => self.use_device(Device::Touch),
            _ => {}
        }
        self.input.key(input);
        let typed = matches!(input, Input::Text(_)) && self.input.control_held();
        self.changed |= match input {
            Input::Focus(false) | Input::Capture(false) => true,
            Input::Text(_) | Input::Composition(_) => !typed,
            _ => false,
        };
        let focus_lost = matches!(input, Input::Focus(false) | Input::Capture(false));
        let text = matches!(input, Input::Text(_) | Input::Composition(_)) && !typed;
        if !focus_lost && !text {
            return;
        }
        let layer = self.layer();
        if let Some(keyboard) = self.keyboard_mut(layer) {
            keyboard.input(input);
        } else if let Some(applets) = &mut self.applets
            && (focus_lost || layer == Layer::InlineKeyboard)
        {
            applets.input(input);
        }
    }
    pub fn navigation(&mut self, event: NavigationEvent) {
        if matches!(event, NavigationEvent::Press(_)) {
            self.use_device(Device::Controller);
        }
        self.input.navigation(event);
    }
    fn use_device(&mut self, device: Device) {
        self.changed |= self.device != Some(device);
        self.device = Some(device);
    }
    /// The device whose buttons the library shows. Before the first input a
    /// connected controller is taken to be the one in use.
    fn device(&self) -> Device {
        self.device.unwrap_or(if self.roster.is_empty() {
            Device::Keyboard
        } else {
            Device::Controller
        })
    }
    /// Follows what is pressed and released while the menu takes no input,
    /// so it knows what is held when it takes input again. Nothing acts: what
    /// is held now waits for its release, as at a screen change.
    pub(super) fn follow_held_input(&mut self, raw: &[Input], events: &[NavigationEvent]) {
        for input in raw {
            self.input.key(input);
        }
        for &event in events {
            self.input.navigation(event);
        }
        self.input.clear();
    }
    /// Turns held input into actions for the focused screen, including
    /// repeats that are due. True when an action was applied.
    pub fn poll_input(&mut self, now: Instant, effects: &mut Vec<FrontendAction>) -> bool {
        if self.input.idle() {
            self.input_drain = false;
            return false;
        }
        let mut actions = std::mem::take(&mut self.actions);
        let context = self.context();
        self.input.poll(now, context, |action| actions.push(action));
        if self.input_drain {
            actions.clear();
        }
        let acted = !actions.is_empty();
        for action in actions.drain(..) {
            effects.extend(self.act(action));
        }
        self.actions = actions;
        self.changed |= acted;
        acted
    }
    /// The screen that takes input is the one drawn. While Saves opens, the
    /// page that opened it stays drawn and the pointer would steer Saves by
    /// that page's items.
    pub(crate) fn pointer_follows_drawing(&self) -> bool {
        self.layer() != Layer::Saves || !self.saves.as_ref().is_some_and(SavesModel::opening)
    }
    /// Applies an action the pointer produced, as a key press would.
    pub(crate) fn pointer_action(&mut self, action: Action, effects: &mut Vec<FrontendAction>) {
        effects.extend(self.act(action));
        self.changed = true;
    }
    /// The row of tiles takes the pointer's input.
    pub(super) fn row_has_input(&self) -> bool {
        matches!(self.layer(), Layer::Library | Layer::Launching)
    }
    /// The pointer went down. True when that stopped a moving row.
    pub(super) fn press_row(&mut self, now: Instant) -> bool {
        self.layer() == Layer::Library && self.library.press(now)
    }
    /// The held pointer moved by `delta` dp. False when the row does not
    /// follow it.
    pub(super) fn drag_row(&mut self, delta: [f32; 2], now: Instant) -> bool {
        if self.layer() != Layer::Library {
            return false;
        }
        self.move_row(|library| library.drag(delta, now));
        self.banner_focused = false;
        true
    }
    /// The pointer's press ended, or was `cancelled`.
    pub(super) fn release_row(&mut self, cancelled: bool, now: Instant) {
        self.move_row(|library| library.release(cancelled, now));
    }
    /// The wheel moved by `delta` dp, positive towards the end of the list.
    /// False when the row does not take it.
    pub(super) fn wheel_row(&mut self, delta: f32, now: Instant) -> bool {
        if self.layer() != Layer::Library {
            return false;
        }
        self.move_row(|library| library.wheel(delta, now));
        true
    }
    /// Lays the row out `width` dp wide and moves it to `now`.
    pub(super) fn advance_row(&mut self, width: f32, now: Instant) {
        self.move_row(|library| {
            library.set_width(width);
            library.advance(now);
        });
    }
    /// Moves the row; what depends on its place is written again only when
    /// that changed.
    fn move_row(&mut self, change: impl FnOnce(&mut Library)) {
        let before = self.library.shown_place();
        change(&mut self.library);
        self.changed |= before != self.library.shown_place();
    }
    /// A click `at` dp from the row's centre selects the tile there. True for
    /// the tile that was selected already.
    pub(super) fn click_tile(&mut self, at: [f32; 2], now: Instant) -> bool {
        if self.layer() != Layer::Library {
            return false;
        }
        let Some(place) = self.library.tile_at(at) else {
            return false;
        };
        self.changed = true;
        self.banner_focused = false;
        !self.library.select_place(place, now)
    }
    /// A click on one of the library's buttons.
    pub(super) fn press_library_button(
        &mut self,
        target: LibraryTarget,
        now: Instant,
        effects: &mut Vec<FrontendAction>,
    ) {
        self.changed = true;
        let action = match target {
            LibraryTarget::Banner => {
                self.banner_focused = true;
                Some(Action::Accept)
            }
            LibraryTarget::List(place) => {
                if self.layer() == Layer::Library {
                    self.library.show_list(List::ALL[place], now);
                }
                None
            }
            LibraryTarget::RowHint(place) => card::page_buttons(&self.library)
                .nth(place)
                .map(|(action, _)| action),
            LibraryTarget::Cue(place) => self.cues().get(place).map(|cue| cue.action),
        };
        // The buttons act on the selected game, whatever has the focus.
        if !matches!(target, LibraryTarget::Banner) {
            self.banner_focused = false;
        }
        effects.extend(action.and_then(|action| self.act(action)));
    }
    /// What the input owner reports about the controllers; false for a
    /// motion reading that shows nothing new.
    pub(crate) fn controller_event(&mut self, event: ControllerEvent) -> bool {
        match event {
            ControllerEvent::Roster(roster) => {
                self.roster = roster;
                if let Some(applet) = &mut self.controller_applet {
                    applet.roster_changed(&self.roster);
                    self.changed = true;
                }
            }
            ControllerEvent::Controllers(list) => {
                if let Some(screen) = &mut self.controllers {
                    screen.list_changed(self.controller_list.as_ref(), &list);
                }
                self.controller_list = Some(list);
                self.changed = true;
            }
            ControllerEvent::Joined(id) => {
                if let Some(applet) = &mut self.controller_applet {
                    applet.joined(&id, &self.roster);
                    self.changed = true;
                }
            }
            ControllerEvent::Disconnected(player) => {
                if self.active.is_some() {
                    DisconnectNotice::disconnected(&mut self.notice, player, Instant::now());
                    self.changed = true;
                }
            }
            ControllerEvent::Save(save) => {
                let sent = self.services.as_mut().is_some_and(|services| {
                    services.send(services::Command::SaveControllers(save))
                });
                if !sent {
                    log::error!(target: "Configuration", "Couldn't save the controller settings: the controller service is unavailable.");
                }
            }
            ControllerEvent::Capture { sequence, state } => {
                if let Some(screen) = &mut self.controllers {
                    self.input_drain |=
                        screen.capture_update(sequence, state, self.controller_list.as_ref());
                    self.changed = true;
                }
            }
            ControllerEvent::Motion {
                sequence,
                reading,
                at,
            } => {
                let shown = self.controllers.as_mut().is_some_and(|screen| {
                    screen.motion_reading(sequence, reading, at, self.controller_list.as_ref())
                });
                self.changed |= shown;
                return shown;
            }
            ControllerEvent::InputUpdated => {
                if self
                    .controller_applet
                    .as_mut()
                    .is_some_and(ControllerApplet::input_updated)
                {
                    self.close_controller_applet(ControllerSupportAnswer::Continued);
                }
            }
        }
        true
    }
    /// A controller screen is open, so L + R joins are watched.
    pub(crate) fn watches_joins(&self) -> bool {
        self.controller_screen().is_some()
    }
    /// The mapping sheet's capture or input test, while the sheet is the
    /// focused screen; a guest prompt covering it suspends the request.
    pub(crate) fn binding_capture(&self) -> Option<crate::native_input::CaptureRequest> {
        if self.layer() != Layer::Controllers {
            return None;
        }
        self.controllers.as_ref()?.capture_request().cloned()
    }
    /// The controller the Motion page reads, while the page is the focused
    /// screen.
    pub(crate) fn motion_monitor(&self) -> Option<crate::native_input::MotionRequest> {
        if self.layer() != Layer::Controllers {
            return None;
        }
        self.controllers.as_ref()?.motion_request().cloned()
    }
    /// The shortcuts the mapping sheet last saved, for the game's window.
    pub(crate) fn saved_hotkeys(&self) -> Option<crate::HotkeyBindings> {
        self.saved_hotkeys
    }
    /// The disconnect notice shows over the running game.
    pub(super) fn notice_shown(&self) -> bool {
        self.notice.is_some() && self.layer() == Layer::Gameplay
    }
    /// Opens the L + R screen for the guest's controller request, and closes
    /// a game's screen whose request is gone. A request that comes while
    /// Reorder controllers is open waits for it.
    fn follow_controller_request(&mut self) {
        let request = self
            .applets
            .as_ref()
            .and_then(AppletModel::controller_request);
        match (&self.controller_applet, request) {
            (Some(applet), _) if applet.reorders() => {}
            (Some(applet), Some((id, _))) if applet.guest_request() == Some(id) => {}
            (_, Some((id, request))) => {
                let game = self.active.as_ref().map_or("", |entry| entry.name.as_str());
                self.controller_applet =
                    Some(ControllerApplet::game(id, request, game, &self.roster));
                self.changed = true;
            }
            (Some(_), None) => {
                self.controller_applet = None;
                self.changed = true;
            }
            (None, None) => {}
        }
    }
    /// The Users screens follow the guest's user request.
    fn follow_user_request(&mut self) {
        let request = self.applets.as_ref().and_then(AppletModel::user_request);
        self.users.follow_prompt(request);
        self.answer_user_prompt();
    }
    /// Gives the guest the user prompt's answer, once it has one.
    fn answer_user_prompt(&mut self) {
        if let Some((id, answer)) = self.users.take_answer()
            && let Some(applets) = &mut self.applets
        {
            applets.answer_user(id, answer);
            self.follow_user_request();
        }
    }
    fn controller_applet_action(&mut self, action: Action) {
        let applet = self
            .controller_applet
            .as_mut()
            .expect("controller applet layer");
        let outcome = if action == Action::PauseMenu {
            Some(Outcome::Menu)
        } else {
            applet.act(action, &self.roster)
        };
        match outcome {
            Some(Outcome::Apply) => {
                let scope = if applet.reorders() {
                    services::OrderScope::Reorder
                } else {
                    services::OrderScope::Game
                };
                self.controller_orders += 1;
                let request = self.controller_orders;
                let command = services::Command::ControllerOrder {
                    request,
                    scope,
                    players: applet.players(&self.roster),
                };
                if self.services.as_mut().is_some_and(|s| s.send(command)) {
                    applet.applying(request);
                } else {
                    applet.failed();
                }
            }
            Some(Outcome::Cancel) => {
                self.close_controller_applet(ControllerSupportAnswer::Cancelled)
            }
            Some(Outcome::Menu) => self.update(FrontendUpdate::Menu),
            None => {}
        }
    }
    fn order_applied(&mut self, request: u64, result: Result<(), String>) {
        let Some(applet) = self
            .controller_applet
            .as_mut()
            .filter(|applet| applet.awaits(request))
        else {
            return;
        };
        match result {
            Ok(()) => {
                if applet.order_applied() {
                    self.close_controller_applet(ControllerSupportAnswer::Continued);
                }
            }
            Err(error) => {
                log::error!(target: "Hid", "Couldn't save the controller order: {error}");
                applet.failed();
            }
        }
    }
    /// Closes the L + R screen and gives a game's request its answer.
    fn close_controller_applet(&mut self, answer: ControllerSupportAnswer) {
        let guest = self
            .controller_applet
            .take()
            .and_then(|applet| applet.guest_request());
        if let (Some(id), Some(applets)) = (guest, &mut self.applets) {
            applets.answer_controllers(id, answer);
        }
    }
    #[cfg(feature = "test-support")]
    pub(crate) fn view_title(&self) -> String {
        if let Some((keyboard, _)) = self.keyboard() {
            return keyboard.labels.title.clone();
        }
        if let Some(view) = self.applets.as_ref().and_then(AppletModel::view)
            && self.applet_shown() == Some(Presence::Sheet)
        {
            return view.title;
        }
        if matches!(self.layer(), Layer::Users | Layer::UserPrompt) {
            // The topmost sheet's title: the confirmation's over the user page.
            let mut sheet = String::new();
            self.users
                .write(&mut sheet, self.layer() == Layer::UserPrompt, "");
            let title = sheet.rsplit_once("<h1>").map_or("", |(_, title)| title);
            return title.split("</h1>").next().unwrap_or_default().into();
        }
        if self.layer() == Layer::Saves && self.saves.as_ref().is_some_and(SavesModel::shown) {
            return "Saves".into();
        }
        // Details, a launch prompt, the menu, Problems or the Precompile
        // page.
        if self.layer() == Layer::Sheet {
            return "Sheet".into();
        }
        if self.layer() == Layer::GameFailed {
            return "GameFailed".into();
        }
        if self.layer() == Layer::Controllers {
            return "Controllers".into();
        }
        if self.layer() == Layer::Amiibo {
            return self.amiibo.title().into();
        }
        if self.layer() == Layer::Settings {
            let settings = self.settings.as_ref().expect("settings layer");
            return match settings.pending {
                Some((_, settings::Asked::Open)) => "Loading settings".into(),
                Some(_) => "Updating settings".into(),
                None => settings.heading().into_owned(),
            };
        }
        if self.layer() == Layer::Services {
            return self.services.as_ref().expect("services").title().into();
        }
        format!("{:?}", self.page)
    }
    /// The frontend runs a precompile job's shader part.
    pub(crate) fn preparing_shaders(&self) -> bool {
        self.sheets.preparing_shaders()
    }
    pub fn library(&self) -> &Library {
        &self.library
    }
    pub fn update(&mut self, update: FrontendUpdate) {
        match &update {
            FrontendUpdate::Preparing(entry) | FrontendUpdate::Attached(entry) => {
                self.launch_path = Some(entry.path.clone());
            }
            FrontendUpdate::PreparingShaders(part) => {
                self.launch_path = Some(part.entry.path.clone());
            }
            FrontendUpdate::FailedAt { path, error }
            | FrontendUpdate::PreparationFailed { path, error } => {
                log::error!(target: "Application", "Couldn't start or run {}: {error}", path.display());
            }
            FrontendUpdate::Failed(error)
            | FrontendUpdate::MissingKey(error)
            | FrontendUpdate::GameFailed { message: error, .. }
            | FrontendUpdate::PreparationFinished(Err(error)) => {
                if let Some(path) = &self.launch_path {
                    log::error!(target: "Application", "Couldn't start or run {}: {error}", path.display());
                }
            }
            _ => {}
        }
        self.changed = true;
        match update {
            // The shader part runs behind the library: it changes no page.
            FrontendUpdate::PreparingShaders(part) => self.sheets.shaders_started(&part),
            FrontendUpdate::Gpu(gpu) => self.sheets.gpu_opened(gpu, self.services.as_mut()),
            FrontendUpdate::PreparationProgress(progress) => self
                .sheets
                .shader_progress(progress, self.services.as_mut()),
            FrontendUpdate::PreparationFinished(result) => self
                .sheets
                .shaders_finished(result.map(drop), self.services.as_mut()),
            FrontendUpdate::PreparationFailed { error, .. } => self
                .sheets
                .shaders_finished(Err(error), self.services.as_mut()),
            FrontendUpdate::Attached(_) if self.sheets.preparing_shaders() => {}
            FrontendUpdate::Failed(error)
            | FrontendUpdate::FailedAt { error, .. }
            | FrontendUpdate::GameFailed { message: error, .. }
                if self.sheets.preparing_shaders() =>
            {
                self.sheets
                    .shaders_finished(Err(error), self.services.as_mut())
            }
            FrontendUpdate::Preparing(entry) => {
                if let Some(services) = &mut self.services {
                    services.close_tools();
                }
                self.end_game_session();
                self.pending = Some(entry);
                self.launch_cancelling = false;
                self.launch_with_tile();
                self.show(FrontendPage::Launching);
                self.status = None;
                self.has_frame = false;
            }
            FrontendUpdate::Attached(entry) => {
                if let Some(services) = &mut self.services {
                    services.close_tools();
                }
                self.end_game_session();
                self.pending = Some(entry.clone());
                self.active = Some(entry);
                self.show(FrontendPage::Launching);
                self.has_frame = false;
            }
            FrontendUpdate::GuestFrameReady(launch) => {
                // A late notification cannot resurrect a stopped or cancelled
                // guest, and a guest stopping for another launch keeps the
                // launch in view.
                if let Some(active) = &self.active {
                    if let Some(launch) = launch {
                        self.library.record_launch(&launch);
                    }
                    self.has_frame = true;
                    let launched = self
                        .pending
                        .as_ref()
                        .is_some_and(|entry| same_game(entry, active));
                    if self.page == FrontendPage::Launching && launched {
                        self.pending = None;
                        // The tile burns first.
                        if self.launch_tile.is_none() {
                            self.show(FrontendPage::Gameplay);
                        }
                    }
                }
            }
            FrontendUpdate::Menu => {
                if self.active.is_some() {
                    self.show(FrontendPage::Pause);
                    self.pause_row = 0;
                }
            }
            FrontendUpdate::Library => self.show(FrontendPage::Library),
            FrontendUpdate::Resuming => {
                self.launch_tile = self.resumed_tile();
                self.show(FrontendPage::Launching);
            }
            FrontendUpdate::Loading(stage) => {
                if let Some(tile) = &mut self.launch_tile {
                    tile.stage = stage;
                }
            }
            FrontendUpdate::TileReturned => self.launch_tile = None,
            FrontendUpdate::Resumed => {
                self.status = None;
                self.launch_tile = None;
                if self.active.is_some() {
                    self.show(if self.has_frame {
                        FrontendPage::Gameplay
                    } else {
                        FrontendPage::Launching
                    });
                }
            }
            FrontendUpdate::Stopped => self.end_game(None),
            FrontendUpdate::Failed(error) | FrontendUpdate::FailedAt { error, .. } => {
                self.end_game(Some(error));
            }
            FrontendUpdate::GameFailed {
                message,
                host_driver,
            } => {
                let entry = self.active.as_ref().or(self.pending.as_ref()).cloned();
                let game = entry
                    .as_ref()
                    .map_or_else(|| "The game".into(), |entry| entry.name.clone());
                let offer = !self.launch_cancelling
                    && self.services.is_some()
                    && self
                        .active
                        .as_ref()
                        .zip(self.pending.as_ref())
                        .is_none_or(|(active, pending)| same_game(active, pending));
                self.end_game(None);
                if let Some(entry) = entry.filter(|entry| offer && entry.application_id != 0)
                    && let Some(cause) = host_driver
                {
                    self.game_failure = None;
                    self.fix_prompt = Some(FixPrompt::emulated_gpu(cause, entry));
                } else {
                    self.game_failure = Some(GameFailure {
                        game,
                        failure: message,
                    });
                }
            }
            FrontendUpdate::GameStatus(status) => self.game_controls.set_status(status),
            FrontendUpdate::Window(window) => self.window = window,
            FrontendUpdate::GameOperationDone(result) => self.game_controls.done(result),
            FrontendUpdate::MissingKey(error) if self.sheets.preparing_shaders() => self
                .sheets
                .shaders_finished(Err(error), self.services.as_mut()),
            FrontendUpdate::MissingKey(error) => {
                let game = self.pending.clone().filter(|_| !self.launch_cancelling);
                self.end_game(Some(error.clone()));
                // During setup, setup is the fix.
                if let Some(entry) = game
                    && self.setup.is_none()
                    && self.library_is_the_screen()
                {
                    self.fix_prompt = Some(FixPrompt::new(error, entry));
                }
            }
        }
    }
    /// Ends the active game state and shows any failure or launch cancellation
    /// in the library.
    fn end_game(&mut self, failure: Option<String>) {
        if failure.is_some()
            && let Some(services) = &mut self.services
        {
            services.close_tools();
        }
        self.end_game_session();
        self.end_game_controllers();
        self.active = None;
        self.pending = None;
        self.has_frame = false;
        self.show(FrontendPage::Library);
        self.status = if std::mem::take(&mut self.launch_cancelling) {
            Some("Launch cancelled.".into())
        } else {
            failure
        };
    }
    /// A game starts or ends: its pending stop and its Game controls state go.
    fn end_game_session(&mut self) {
        self.stopping = false;
        self.game_controls = GameControls::default();
        if self.content.as_ref().is_some_and(Content::live) {
            self.content = None;
        }
    }
    /// The game is gone: its disconnect notice, and Reorder controllers
    /// opened over its menu, go with it.
    fn end_game_controllers(&mut self) {
        self.notice = None;
        if self
            .controller_applet
            .as_ref()
            .is_some_and(ControllerApplet::reorders)
        {
            self.controller_applet = None;
        }
    }
    fn show(&mut self, page: FrontendPage) {
        if self.page != page {
            self.page = page;
            self.input.clear();
            if page != FrontendPage::Library {
                self.sheets.leave_library();
            }
        }
    }
    /// What the focused screen accepts, as shown in its hint.
    pub(crate) fn prompts(&self) -> Prompts {
        if let Some((keyboard, _)) = self.keyboard() {
            return keyboard.prompts();
        }
        match self.layer() {
            Layer::Amiibo => self.amiibo.prompts(),
            Layer::ControllerApplet => self
                .controller_applet
                .as_ref()
                .expect("controller applet layer")
                .prompts(),
            Layer::DataFolder => DataFolder::prompts(),
            Layer::SettingsNotice | Layer::GameFailed => startup::notice_prompts(),
            Layer::Setup => self.setup.as_ref().expect("setup layer").prompts(),
            Layer::FixPrompt => FixPrompt::prompts(),
            Layer::Applet | Layer::InlineKeyboard | Layer::ErrorScreen => {
                self.applets.as_ref().expect("applet layer").prompts()
            }
            Layer::Content => self.content.as_ref().expect("content layer").prompts(),
            Layer::Services => self.services.as_ref().expect("services layer").prompts(),
            Layer::Storage => self.storage.prompts(),
            Layer::UserPrompt => self.users.prompt_prompts(),
            Layer::Users => self.users.prompts(),
            Layer::Settings => self.settings.as_ref().expect("settings layer").prompts(),
            Layer::Controllers => self
                .controllers
                .as_ref()
                .expect("controllers layer")
                .prompts(),
            Layer::Saves => self.saves.as_ref().expect("saves layer").prompts(),
            Layer::Sheet => self.sheets.prompts(),
            // The library's hint is its cues.
            Layer::Library => Prompts {
                moves: true,
                accept: Some("Play"),
                back: self.active.as_ref().map(|_| "Back"),
                ..Default::default()
            },
            Layer::Launching => Prompts {
                back: (!self.launch_cancelling && !self.awaiting_start).then_some("Cancel launch"),
                ..Default::default()
            },
            // The pause hint is fixed text in pause.rml.
            Layer::Pause => Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Back"),
                ..Default::default()
            },
            Layer::GameControls => GameControls::prompts(),
            Layer::Gameplay => Prompts {
                back: Some("Menu"),
                ..Default::default()
            },
        }
    }
    fn selected_entry(&self) -> Option<&Entry> {
        self.library.selected_entry()
    }
    /// The library's buttons under the card, which its hints name.
    fn cues(&self) -> Vec<Cue> {
        let cue = |action, icon, label| Cue {
            action,
            icon,
            label,
            gold: false,
        };
        if self.page == FrontendPage::Launching {
            return if self.launch_cancelling || self.awaiting_start || self.resuming() {
                Vec::new()
            } else {
                vec![cue(Action::Back, None, Some("Cancel"))]
            };
        }
        if self.banner_has_focus() {
            return vec![cue(Action::Accept, None, Some("Select"))];
        }
        let mut cues = Vec::new();
        let services = self.services.is_some();
        if let Some(entry) = self.selected_entry() {
            let play = if self.library.needs_download(&entry.path) {
                "Download"
            } else if self.is_active(entry) {
                "Resume"
            } else {
                "Play"
            };
            cues.push(cue(Action::Accept, Some(ActionIcon::Play), Some(play)));
            if services {
                cues.push(Cue {
                    gold: entry.facts.favorite,
                    ..cue(Action::Favorite, Some(ActionIcon::Favorite), None)
                });
                cues.push(cue(Action::Details, Some(ActionIcon::Info), None));
            }
        }
        if services {
            cues.push(cue(Action::Menu, Some(ActionIcon::Menu), None));
        }
        cues
    }
    /// The running game and the one being started, whose saves stay as they are.
    fn playing(&self) -> Playing {
        Playing {
            running: self.active.as_ref().map(|entry| entry.application_id),
            starting: self.pending.as_ref().map(|entry| entry.application_id),
        }
    }
    fn is_active(&self, entry: &Entry) -> bool {
        self.active
            .as_ref()
            .is_some_and(|active| same_game(active, entry))
    }
    /// Applies one action to the focused screen. Buttons the screen does not
    /// offer in its prompts do nothing.
    pub(crate) fn act(&mut self, action: Action) -> Option<FrontendAction> {
        let layer = self.layer();
        if !self.prompts().accepts(action) {
            return None;
        }
        // While a game is stopping, only the data-folder message and guest
        // prompts accept input.
        if self.stopping
            && !matches!(
                layer,
                Layer::DataFolder | Layer::ControllerApplet | Layer::Applet | Layer::UserPrompt
            )
        {
            return None;
        }
        match layer {
            Layer::Amiibo => {
                self.amiibo.act(action);
                self.answer_amiibo();
                None
            }
            Layer::DataFolder => {
                let services = &mut self.services;
                self.data_folder
                    .as_mut()
                    .expect("data folder layer")
                    .act(action, |answer| {
                        services.as_mut().is_some_and(|services| {
                            services.send(services::Command::DataFolder(answer))
                        })
                    });
                None
            }
            Layer::Setup => {
                let services = &mut self.services;
                let row = self
                    .setup
                    .as_mut()
                    .expect("setup layer")
                    .act(action, |command| {
                        services.as_mut().is_some_and(|services| {
                            services.send(services::Command::Setup(command))
                        })
                    });
                if let (Some(row), Some(user)) = (row, &self.playing_user) {
                    match row {
                        setup::UserRow::Name => self.users.setup_name(user.id, &user.name),
                        setup::UserRow::Avatar => self.users.setup_avatar(user.id),
                    }
                }
                None
            }
            Layer::FixPrompt => {
                let prompt = self.fix_prompt.as_mut().expect("fix prompt layer");
                match prompt.act(action) {
                    Some(FixAnswer::Close) => self.fix_prompt = None,
                    Some(FixAnswer::Fix(command)) => {
                        if self
                            .services
                            .as_mut()
                            .is_some_and(|services| services.send(command))
                        {
                            self.fix_prompt = None;
                        }
                    }
                    None => {}
                }
                None
            }
            Layer::SettingsNotice => {
                if matches!(action, Action::Accept | Action::Back) {
                    self.settings_notice = None;
                }
                None
            }
            Layer::GameFailed => {
                if matches!(action, Action::Accept | Action::Back) {
                    self.game_failure = None;
                }
                None
            }
            Layer::Launching | Layer::Gameplay if action != Action::Back => None,
            Layer::ControllerApplet => {
                self.controller_applet_action(action);
                None
            }
            Layer::InlineKeyboard if action == Action::PauseMenu => {
                self.applets
                    .as_mut()
                    .expect("applet layer")
                    .input(&Input::Capture(false));
                self.update(FrontendUpdate::Menu);
                None
            }
            Layer::Applet | Layer::InlineKeyboard | Layer::ErrorScreen => {
                self.applets.as_mut().expect("applet layer").act(action);
                None
            }
            Layer::Content => {
                if self
                    .content
                    .as_mut()
                    .expect("content layer")
                    .act(action, &mut self.content_requests)
                {
                    self.content = None;
                }
                None
            }
            Layer::Services => {
                self.services.as_mut().expect("services layer").act(action);
                None
            }
            Layer::Storage => {
                self.storage.act(action);
                None
            }
            Layer::UserPrompt => {
                self.users.prompt_act(action);
                self.answer_user_prompt();
                None
            }
            Layer::Users => {
                if let Some(users::Effect::Saves(user)) = self.users.act(action) {
                    let port = self.services.as_ref()?.port.clone();
                    let page = services::SavesPage::User(user);
                    self.saves = Some(SavesModel::open(port, page, None));
                }
                None
            }
            Layer::Settings => {
                self.settings_action(action);
                None
            }
            Layer::Controllers => {
                self.controllers_action(action);
                None
            }
            Layer::Saves => {
                let playing = self.playing();
                if self
                    .saves
                    .as_mut()
                    .expect("saves layer")
                    .act(action, playing)
                {
                    self.saves = None;
                }
                None
            }
            Layer::Sheet => {
                let mut context = Context {
                    services: self.services.as_mut(),
                    active: self.active.as_ref(),
                    scanning: self.scan.is_some(),
                    library: &self.library,
                    nx2_supported: self.nx2_supported,
                };
                match self.sheets.act(action, &mut context)? {
                    Effect::Frontend(action) => Some(action),
                    Effect::GameTools(game) => {
                        self.services.as_mut()?.open_tools(game);
                        None
                    }
                    Effect::Content(entry, page) => {
                        self.open_content(entry, page);
                        None
                    }
                    Effect::Saves(entry) => {
                        let port = self.services.as_ref()?.port.clone();
                        let page = services::SavesPage::Game(entry.application_id);
                        self.saves = Some(SavesModel::open(port, page, Some(entry.name)));
                        None
                    }
                    Effect::Refresh => {
                        self.refresh_library();
                        None
                    }
                    Effect::Folders => {
                        if let Some(services) = &self.services {
                            self.storage.open_folders(&services.port);
                        }
                        None
                    }
                    Effect::Users => {
                        self.users.open();
                        None
                    }
                    Effect::Controllers => {
                        self.open_controllers();
                        None
                    }
                }
            }
            Layer::Library => self.library_action(action),
            // The start the services make at once cannot be cancelled
            // before it reaches the frontend.
            Layer::Launching if self.awaiting_start => None,
            Layer::Launching if self.resuming() => {
                self.update(FrontendUpdate::Library);
                None
            }
            Layer::Launching => {
                self.launch_cancelling = true;
                Some(FrontendAction::Stop)
            }
            Layer::Pause => self.pause_action(action),
            Layer::GameControls => match self.game_controls.act(action)? {
                Request::Operation(operation) => Some(FrontendAction::GameOperation(operation)),
                Request::ReturnToGame => self.return_to_game(),
                Request::Close => {
                    self.game_controls.close();
                    self.pause_row = PAUSE_GAME_CONTROLS;
                    None
                }
            },
            Layer::Gameplay => {
                self.update(FrontendUpdate::Menu);
                None
            }
        }
    }
    fn library_action(&mut self, action: Action) -> Option<FrontendAction> {
        if self.banner_action(action) {
            return None;
        }
        let now = Instant::now();
        match action {
            Action::Left => self.library.navigate(Move::Previous, now),
            Action::Right => self.library.navigate(Move::Next, now),
            Action::PreviousPage => self.library.navigate(Move::PreviousPage, now),
            Action::NextPage => self.library.navigate(Move::NextPage, now),
            Action::First => self.library.navigate(Move::First, now),
            Action::Last => self.library.navigate(Move::Last, now),
            Action::PreviousLetter if self.library.list() == List::Names => {
                self.library.navigate(Move::PreviousLetter, now)
            }
            Action::NextLetter if self.library.list() == List::Names => {
                self.library.navigate(Move::NextLetter, now)
            }
            Action::Up => self.library.switch_list(-1, now),
            Action::Down => self.library.switch_list(1, now),
            Action::Back => return self.return_to_game(),
            // The host stops a running game before it launches another.
            Action::Accept => {
                let entry = self.selected_entry()?.clone();
                if self.library.needs_download(&entry.path) {
                    if let Some(services) = &mut self.services {
                        services.send(services::Command::DownloadRelease(entry.path));
                    }
                    return None;
                }
                if self.is_active(&entry) {
                    return self.return_to_game();
                }
                let mut context = Context {
                    services: self.services.as_mut(),
                    active: self.active.as_ref(),
                    scanning: self.scan.is_some(),
                    library: &self.library,
                    nx2_supported: self.nx2_supported,
                };
                return self.sheets.launch(entry, &mut context);
            }
            Action::Refresh => {
                self.status = None;
                self.refresh_library();
            }
            Action::Menu if self.services.is_some() => self.sheets.open_menu(),
            Action::Details if self.services.is_some() => {
                let entry = self.selected_entry()?.clone();
                self.sheets.open_details(entry);
            }
            Action::Favorite => {
                let entry = self.selected_entry()?;
                let command = services::Command::SetFavorite {
                    title: entry.application_id,
                    favorite: !entry.facts.favorite,
                };
                if let Some(services) = &mut self.services {
                    services.send(command);
                }
            }
            _ => {}
        }
        None
    }
    /// While a scan runs, stops it instead of queueing another; else scans.
    fn refresh_library(&mut self) {
        let Some(services) = &mut self.services else {
            return;
        };
        match &mut self.scan {
            Some(scan) => {
                if !scan.cancelling {
                    scan.cancelling =
                        services.send(services::Command::CancelJob(scan.progress.job));
                }
            }
            None => {
                services.send(services::Command::RefreshLibrary);
            }
        }
    }
    fn keys_banner(&self) -> bool {
        self.system_files
            .as_ref()
            .is_some_and(|status| !status.keys)
            && self.library.needs_keys()
    }
    /// Only while the library is the screen: never over a running game.
    fn banner_has_focus(&self) -> bool {
        self.banner_focused && self.library_banner() && self.library_is_the_screen()
    }
    fn library_banner(&self) -> bool {
        self.keys_banner() || self.sheets.unpaired_server().is_some()
    }
    /// Library input for the banner: Up from the first list focuses it, Down
    /// leaves it, A opens its step. True when the banner took the action.
    fn banner_action(&mut self, action: Action) -> bool {
        if !self.library_banner() || !self.library_is_the_screen() {
            self.banner_focused = false;
            return false;
        }
        if !self.banner_focused {
            self.banner_focused = action == Action::Up && self.library.list() == List::ALL[0];
            return self.banner_focused;
        }
        match action {
            Action::Down => self.banner_focused = false,
            Action::Accept => {
                if self.sheets.unpaired_server().is_some() {
                    self.sheets.open_servers();
                } else if let Some(services) = &mut self.services {
                    services.send(services::Command::Setup(services::SetupCommand::BannerOpen));
                }
            }
            Action::Up | Action::Left | Action::Right => {}
            _ => return false,
        }
        true
    }
    fn pause_action(&mut self, action: Action) -> Option<FrontendAction> {
        match action {
            Action::Up | Action::Down => {
                let delta = if action == Action::Up { -1 } else { 1 };
                self.pause_row = step(self.pause_row, PAUSE_ROWS, delta, Ends::Wrap);
                None
            }
            Action::Back => self.return_to_game(),
            Action::Accept => match self.pause_row {
                PAUSE_LIBRARY => Some(FrontendAction::ShowLibrary),
                PAUSE_STOP => {
                    self.end_game_session();
                    self.stopping = true;
                    Some(FrontendAction::Stop)
                }
                // The running game's own settings; All games opens from the
                // library only.
                PAUSE_SETTINGS => {
                    if let Some(game) = self.active.clone() {
                        self.open_services(services::Screen::Settings { title: Some(game) });
                    }
                    None
                }
                PAUSE_GAME_CONTROLS => {
                    self.game_controls.open();
                    None
                }
                // The same screen as All games > Controllers; Reorder
                // controllers is its first row.
                PAUSE_CONTROLLERS => {
                    self.open_controllers();
                    None
                }
                PAUSE_CHEATS => {
                    if let Some(game) = self.active.clone() {
                        self.open_content(game, services::GameContentPage::LiveCheats);
                    }
                    None
                }
                PAUSE_FULLSCREEN => Some(FrontendAction::ToggleFullscreen),
                // Shown or hidden at once in the window's current mode, and
                // saved as the All games setting.
                PAUSE_STATUS_BAR => {
                    let choice = self.window.status_bar.toggled(self.window.fullscreen);
                    self.window.status_bar = choice;
                    if let Some(services) = &mut self.services {
                        services.send(services::Command::SaveStatusBar(choice));
                    }
                    Some(FrontendAction::ShowStatusBar(choice))
                }
                _ => self.return_to_game(),
            },
            _ => None,
        }
    }
    /// Back to the running game; Game controls close with the menu.
    fn return_to_game(&mut self) -> Option<FrontendAction> {
        self.game_controls.close();
        Some(FrontendAction::Resume)
    }
    fn open_content(&mut self, entry: Entry, page: services::GameContentPage) {
        if self
            .content
            .as_ref()
            .is_some_and(|content| content.opening() && content.matches_open(&entry, page))
        {
            return;
        }
        if let Some(services) = &self.services {
            self.content = Some(Content::open(
                services.port.clone(),
                entry,
                page,
                &mut self.content_requests,
            ));
        }
    }
    fn open_services(&mut self, screen: services::Screen) {
        if let Some(services) = &mut self.services {
            services.send(services::Command::Open(screen));
        }
    }
    /// Opens Reorder controllers over the screen, unless a game's request for
    /// the L + R screen is waiting. True when it opened.
    fn reorder_controllers(&mut self) -> bool {
        let requested = self
            .applets
            .as_ref()
            .and_then(AppletModel::controller_request)
            .is_some();
        let opens = self.controller_applet.is_none() && !requested;
        if opens {
            self.controller_applet = Some(ControllerApplet::reorder(&self.roster));
        }
        opens
    }
    /// Settings opens on the services' word; the answers go to it.
    fn settings_event(&mut self, event: services::SettingsEvent) {
        match event {
            services::SettingsEvent::Open(game) => {
                if let Some(services) = &mut self.services {
                    services.close_tools();
                }
                let port = self.services.as_ref().expect("services").port.clone();
                self.settings = Some(Settings::open(port, game));
            }
            services::SettingsEvent::Done { request, result } => {
                if self
                    .settings
                    .as_mut()
                    .is_some_and(|settings| settings.done(request, result))
                {
                    self.settings = None;
                }
            }
        }
    }
    fn settings_action(&mut self, action: Action) {
        let settings = self.settings.as_mut().expect("settings layer");
        match settings.act(action) {
            Some(settings::Outcome::Close) => self.settings = None,
            Some(settings::Outcome::Controllers) => self.open_controllers(),
            Some(settings::Outcome::RestartGame) => {
                self.settings = None;
                if self.active.is_some() {
                    self.show(FrontendPage::Pause);
                    self.game_controls.confirm_restart();
                }
            }
            None => {}
        }
    }
    /// Opens Controllers over the screen; Back shows the screen again.
    fn open_controllers(&mut self) {
        if let Some(services) = &self.services {
            self.controllers = Some(ControllersScreen::open(
                services.port.clone(),
                self.controller_write_problem,
            ));
        }
    }
    /// The controller worker's answers to Settings > Controllers.
    fn controllers_event(&mut self, event: services::ControllersEvent) {
        match event {
            services::ControllersEvent::Done { request, result } => {
                if let Some(screen) = &mut self.controllers {
                    screen.done(request, result, self.controller_list.as_ref(), &self.roster);
                    if let Some(hotkeys) = screen.take_saved_shortcuts() {
                        self.saved_hotkeys = Some(hotkeys);
                    }
                }
            }
            services::ControllersEvent::Read { request, result } => {
                if let Some(screen) = &mut self.controllers {
                    screen.read(request, result, self.controller_list.as_ref());
                }
            }
            services::ControllersEvent::Profiles { request, result } => {
                if let Some(screen) = &mut self.controllers {
                    screen.profiles_listed(request, result);
                }
            }
            services::ControllersEvent::Problem(problem) => {
                self.controller_write_problem = problem;
                if let Some(screen) = &mut self.controllers {
                    screen.problem_changed(problem, self.controller_list.as_ref());
                }
            }
        }
    }
    fn controllers_action(&mut self, action: Action) {
        let screen = self.controllers.as_mut().expect("controllers layer");
        match screen.act(action, self.controller_list.as_ref(), &self.roster) {
            Some(controllers::Outcome::Close) => self.controllers = None,
            Some(controllers::Outcome::Reorder) => {
                if !self.reorder_controllers() {
                    let screen = self.controllers.as_mut().expect("controllers layer");
                    screen.reorder_refused();
                }
            }
            None => {}
        }
    }
    /// The shell mode and the modal document for the focused screen.
    fn layers(&self) -> Layers {
        if self.keyboard().is_some() {
            return Layers {
                mode: Mode::Modal,
                modal: Some(Doc::Keyboard),
                dialog: None,
            };
        }
        let (mode, modal) = match self.layer() {
            Layer::Amiibo => (Mode::Modal, Some(Doc::Amiibo)),
            Layer::ControllerApplet | Layer::Applet => (Mode::Modal, Some(Doc::Applets)),
            Layer::DataFolder | Layer::FixPrompt => (Mode::Modal, Some(Doc::Setup)),
            Layer::Setup => {
                return Layers {
                    mode: Mode::Modal,
                    modal: Some(Doc::Setup),
                    dialog: self.setup.as_ref().expect("setup layer").dialog_look(),
                };
            }
            Layer::InlineKeyboard | Layer::ErrorScreen => (Mode::Game, Some(Doc::Applets)),
            Layer::Content => (Mode::Modal, Some(Doc::Content)),
            Layer::Services => return self.services_layers(),
            // The page that opened the screens stays drawn until they list.
            Layer::Saves
                if self.saves.as_ref().is_some_and(SavesModel::opening)
                    && !self.services.as_ref().is_some_and(ServiceModel::visible)
                    && self.sheets.over_library() =>
            {
                (Mode::Modal, Some(Doc::Sheets))
            }
            Layer::Settings => return self.settings.as_ref().expect("settings layer").layers(),
            Layer::Controllers
                if self
                    .controllers
                    .as_ref()
                    .is_some_and(ControllersScreen::mapping_shown) =>
            {
                (Mode::Modal, Some(Doc::Mappings))
            }
            Layer::Storage | Layer::Controllers => (Mode::Modal, Some(Doc::Storage)),
            Layer::Saves if self.saves.as_ref().is_some_and(SavesModel::opening) => {
                return self.services_layers();
            }
            Layer::Sheet => (Mode::Modal, Some(Doc::Sheets)),
            Layer::Users | Layer::UserPrompt => (Mode::Modal, Some(Doc::Users)),
            Layer::Saves => {
                return Layers {
                    mode: Mode::Modal,
                    modal: Some(Doc::Saves),
                    dialog: self.saves.as_ref().expect("saves layer").dialog_look(),
                };
            }
            Layer::SettingsNotice => {
                return Layers {
                    mode: Mode::Modal,
                    modal: None,
                    dialog: Some(startup::notice_look(
                        self.settings_notice.expect("settings notice layer"),
                    )),
                };
            }
            Layer::GameFailed => {
                return Layers {
                    mode: Mode::Modal,
                    modal: None,
                    dialog: Some(Look::GameFailed),
                };
            }
            Layer::Library | Layer::Launching => (Mode::Library, None),
            Layer::Pause => (Mode::Menu, None),
            Layer::GameControls => (Mode::Modal, Some(Doc::GameControls)),
            Layer::Gameplay => (Mode::Game, None),
        };
        Layers {
            mode,
            modal,
            dialog: None,
        }
    }
    /// The service sheet, with its dialog over it. A dialog without a sheet
    /// is Modal too: it hides the library under the backdrop.
    fn services_layers(&self) -> Layers {
        let services = self.services.as_ref().expect("services layer");
        Layers {
            mode: Mode::Modal,
            modal: services.sheet_shown().then_some(Doc::Services),
            dialog: None,
        }
    }
    /// The library and the screens over it show over mist, also while a game
    /// waits under them, and so does a tile that left it.
    pub(crate) fn mist_shown(&self) -> bool {
        self.page == FrontendPage::Library || self.tile_launches()
    }
    /// The tile of the game being started leaves with it, when the library
    /// shows the tile. A tile that left already stays with its game.
    fn launch_with_tile(&mut self) {
        let Some(entry) = &self.pending else {
            return;
        };
        match self.page {
            FrontendPage::Library => {
                self.launch_tile = LaunchTile::new(&self.library, entry, Departure::Start)
            }
            _ => drop(self.launch_tile.take_if(|tile| !tile.shows(entry))),
        }
    }
    /// The running game's tile, when the game can go on with it: the library
    /// shows the tile, and the game has a frame to show under the fire.
    fn resumed_tile(&self) -> Option<LaunchTile> {
        let entry = self.active.as_ref()?;
        (self.page == FrontendPage::Library && self.has_frame)
            .then(|| LaunchTile::new(&self.library, entry, Departure::Resume))?
    }
    pub(crate) fn resumes_with_tile(&self) -> bool {
        self.resumed_tile().is_some()
    }
    /// The running game waits for its tile.
    fn resuming(&self) -> bool {
        self.tile_launches()
            && self
                .launch_tile
                .as_ref()
                .is_some_and(|tile| tile.departure == Departure::Resume)
    }
    /// The tile that left the library.
    pub(crate) fn launch_tile(&self) -> Option<&LaunchTile> {
        self.launch_tile.as_ref()
    }
    /// A tile left the library and its game does not show yet.
    pub(crate) fn tile_launches(&self) -> bool {
        self.page == FrontendPage::Launching && self.launch_tile.is_some()
    }
    pub(crate) fn page(&self) -> FrontendPage {
        self.page
    }
    /// The slots whose buttons the library shows.
    pub(super) fn library_buttons(&self) -> &'static [Slot] {
        if self.tile_launches() {
            &[Slot::LaunchCue]
        } else {
            &[Slot::SetupBanner, Slot::Lists, Slot::RowHints, Slot::Cues]
        }
    }
    pub(crate) fn set_motion_effects(&mut self, effects: MotionEffects) {
        self.library.set_effects(effects);
    }
    fn behind(&self) -> Behind {
        if self.mist_shown() {
            Behind::Mist
        } else {
            Behind::Game
        }
    }
    /// The library is on screen; hidden, its slots keep their last content.
    pub(crate) fn library_shown(&self) -> bool {
        self.layers().library_shown()
    }
    /// Writes the slots and focus of the screens on show, when anything
    /// changed since the last call. Unchanged slots cost a comparison.
    pub(crate) fn render(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        if self.library_shown() {
            view.tiles(
                &self.library,
                self.launch_tile.as_ref(),
                !self.banner_has_focus(),
            )?;
        }
        if !std::mem::take(&mut self.changed) {
            return Ok(());
        }
        let playing = self.playing();
        match &mut self.saves {
            Some(saves) => saves.follow(playing),
            // Closed screens keep no picture: their slots are emptied first,
            // since RmlUi keeps a texture while a document names it. The
            // screens hold the input over the library and the pause menu, so
            // they close before a guest starts or resumes.
            None if !self.saves_pictures.is_empty() => {
                for slot in [
                    Slot::SavesHeading,
                    Slot::SavesBody,
                    Slot::SavesNotes,
                    Slot::SavesHint,
                ] {
                    view.slot(slot, |_| {})?;
                }
                self.saves_pictures.release_all(view)?;
            }
            None => {}
        }
        let layers = self.layers();
        self.amiibo.hide(view)?;
        let prompts = self.prompts();
        if layers.library_shown() {
            self.render_library(view)?;
        }
        if layers.mode == Mode::Menu {
            let title = self.active.as_ref().map_or("", |entry| entry.name.as_str());
            view.slot(Slot::RunningTitle, |out| push_escaped(out, title))?;
            view.slot(Slot::StopLabel, |out| {
                out.push_str(if self.stopping {
                    "Stopping…"
                } else {
                    "Stop game"
                })
            })?;
            let unsaved = self.status_bar_unsaved.as_mut();
            view.slot(Slot::PausePicture, |out| {
                if let Some(unsaved) = unsaved {
                    unsaved.shown = true;
                    push_escaped(out, &unsaved.message);
                } else if let Some(picture) = self.window.picture {
                    status_bar::write_game_resolution(out, picture);
                    out.push_str(" · ");
                    status_bar::write_shown(out, picture);
                }
            })?;
            view.slot(Slot::FullscreenLabel, |out| {
                out.push_str(self.window.fullscreen_label());
                if let Some(key) = self.window.fullscreen_key {
                    out.push_str("<span class=\"prompt-key\">");
                    push_escaped(out, &spaced(key));
                    out.push_str("</span>");
                }
            })?;
            view.slot(Slot::StatusBarLabel, |out| {
                out.push_str(self.window.status_bar_label());
            })?;
            view.focus(Group::PauseRows, Some(self.pause_row))?;
        } else if self
            .status_bar_unsaved
            .as_ref()
            .is_some_and(|unsaved| unsaved.shown)
        {
            // Seen in the pause menu, which has closed.
            self.status_bar_unsaved = None;
        }
        // Both pictures follow the user at once, shown or not, so a replaced
        // picture's texture is named by no document when it is released.
        for slot in [Slot::PlayingUser, Slot::MenuUser] {
            view.slot(slot, |out| {
                if let Some(user) = &self.playing_user {
                    user.write(out);
                }
            })?;
        }
        // The Users screens' pictures go once neither they nor a user prompt show.
        if !matches!(self.layer(), Layer::Users | Layer::UserPrompt) {
            self.users.hide(view)?;
        }
        if let Some((keyboard, error)) = self.keyboard() {
            keyboard.render(view, error)?;
            return view.layers(layers, self.behind());
        }
        let game = self.active.as_ref().map_or("", |entry| entry.name.as_str());
        match self.layer() {
            Layer::Amiibo => self.amiibo.render(view)?,
            Layer::DataFolder => self
                .data_folder
                .as_ref()
                .expect("data folder layer")
                .render(view)?,
            Layer::Setup => self.setup.as_ref().expect("setup layer").render(
                view,
                self.playing_user.as_ref(),
                self.users.setup_error(),
            )?,
            Layer::Users => self.users.render(view, false, game)?,
            Layer::UserPrompt => self.users.render(view, true, game)?,
            Layer::FixPrompt => self
                .fix_prompt
                .as_ref()
                .expect("fix prompt layer")
                .render(view)?,
            Layer::SettingsNotice => {
                startup::render_notice(view, self.settings_notice.expect("settings notice layer"))?
            }
            Layer::GameFailed => self
                .game_failure
                .as_ref()
                .expect("game failure layer")
                .render(view)?,
            Layer::Services => self
                .services
                .as_ref()
                .expect("services layer")
                .render(view, &prompts)?,
            Layer::Content => self
                .content
                .as_ref()
                .expect("content layer")
                .render(view, self.active.as_ref().map(|game| game.application_id))?,
            Layer::Storage => self.storage.render(view, &prompts)?,
            Layer::Settings => self.settings.as_ref().expect("settings layer").render(
                view,
                &prompts,
                self.system_files.as_ref(),
            )?,
            Layer::Controllers => self
                .controllers
                .as_ref()
                .expect("controllers layer")
                .render(view, self.controller_list.as_ref(), &self.roster, &prompts)?,
            Layer::Saves => self.saves.as_ref().expect("saves layer").render(
                view,
                &prompts,
                playing,
                &mut self.saves_pictures,
            )?,
            Layer::Sheet => self.sheets.render(
                view,
                &prompts,
                &sheets::Shown {
                    library: &self.library,
                    active: self.active.as_ref(),
                    scanning: self.scan.is_some(),
                    nx2_supported: self.nx2_supported,
                    device: self.device(),
                    fullscreen_label: self.window.fullscreen_label(),
                    fullscreen_key: self.window.fullscreen_key,
                },
            )?,
            Layer::Applet | Layer::InlineKeyboard | Layer::ErrorScreen => self
                .applets
                .as_ref()
                .expect("applet layer")
                .render(view, &prompts)?,
            Layer::GameControls => self.game_controls.render(view, game, &prompts)?,
            Layer::ControllerApplet => {
                let applet = self
                    .controller_applet
                    .as_ref()
                    .expect("controller applet layer");
                view.slot(Slot::AppletBody, |out| applet.write(out, &self.roster))?;
                view.slot(Slot::AppletHint, |_| {})?;
                view.focus(Group::AppletControls, Some(applet.focus()))?;
            }
            _ => {}
        }
        let notice = self.notice.as_ref().filter(|_| self.notice_shown());
        view.slot(Slot::ControllerNotice, |out| {
            if let Some(notice) = notice {
                notice.write(out);
            }
        })?;
        view.layers(layers, self.behind())
    }
    fn render_library(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        let library = &self.library;
        let device = self.device();
        let banner = self.banner_has_focus();
        let launching = self.page == FrontendPage::Launching;
        let touch: &[&str] = if device == Device::Touch {
            &["touch"]
        } else {
            &[]
        };
        view.classes(Doc::Shell, "library", touch)?;
        // What the tile leaves keeps its content while it fades.
        if self.tile_launches() {
            view.classes(Doc::Shell, "browse", &["away"])?;
            return self.render_launch(view);
        }
        view.classes(Doc::Shell, "browse", &[])?;
        view.classes(Doc::Shell, "launch", &[])?;
        view.slot(Slot::Lists, |out| card::write_lists(out, library, device))?;
        view.slot(Slot::RowHints, |out| {
            if !launching && !banner {
                card::write_row_hints(out, library, device);
            }
        })?;
        let selected = self.selected_entry();
        view.slot(Slot::RowNotice, |out| {
            if selected.is_none() {
                out.push_str("<p class=\"row-notice\">");
                self.write_empty_row(out);
                out.push_str("</p>");
            }
        })?;
        view.slot(Slot::LibraryStatus, |out| {
            push_escaped(out, &self.library_status())
        })?;
        view.slot(Slot::CardPointer, |out| {
            if selected.is_some() && !banner {
                out.push_str("<div class=\"card-pointer\" style=\"background-color: ");
                push_colour(out, library.selected_highlight());
                out.push_str("\"></div>");
            }
        })?;
        view.slot(Slot::Card, |out| {
            if let Some(entry) = selected {
                card::write_card(out, library, self.sheets.preparation(), entry);
            }
        })?;
        let list = library.list();
        let place = selected.map(|_| (library.place(list), library.games(list).len()));
        view.slot(Slot::Cues, |out| {
            card::write_cues(out, &self.cues(), device, place)
        })?;
        view.slot(Slot::SetupBanner, |out| {
            if let Some(server) = self.sheets.unpaired_server() {
                out.push_str("<div class=\"setup-banner");
                if banner {
                    out.push_str(" focused");
                }
                out.push_str("\"><span class=\"setup-banner-text\">Found ");
                push_escaped(out, &server.name);
                out.push_str(
                    "</span><span class=\"setup-banner-action\">Local servers</span></div>",
                );
            } else if self.keys_banner() {
                setup::write_banner(out, banner);
            }
        })
    }
    /// What the tile's game loads and the button under it. They fade when the
    /// game is ready, with their last content.
    fn render_launch(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        let Some(tile) = self.launch_tile.as_ref().filter(|_| !self.has_frame) else {
            return view.classes(Doc::Shell, "launch", &[]);
        };
        view.classes(Doc::Shell, "launch", &["shown"])?;
        view.slot(Slot::LaunchStage, |out| {
            if self.launch_cancelling {
                out.push_str("<span>Cancelling…</span>");
            } else {
                tile.write_stage(out);
            }
        })?;
        view.slot(Slot::LaunchCue, |out| {
            card::write_cues(out, &self.cues(), self.device(), None)
        })
    }
    /// Why the shown list has no games.
    fn write_empty_row(&self, out: &mut String) {
        let query = self.library.query();
        if self.library.catalog_is_empty() {
            // The status line reports a scan.
            if self.scan.is_none() {
                out.push_str("No games found");
            }
        } else if !self.library.entries().is_empty() {
            out.push_str("No favorites yet. Add one from another list with ");
            match self.device() {
                Device::Touch => ActionIcon::Favorite.write(out, "notice-icon"),
                device => device.write_button(out, Action::Favorite),
            }
            out.push('.');
        } else if query.text.is_empty() {
            out.push_str("No games for this console");
        } else {
            out.push_str("No matching games");
        }
    }
    /// The line over the card: what the library does, else what happened, and
    /// what limits the shown games.
    fn library_status(&self) -> String {
        if self.page == FrontendPage::Launching {
            if self.launch_cancelling {
                return "Cancelling launch…".into();
            }
            let name = self.pending.as_ref().map_or("", |entry| &entry.name);
            return format!("Starting {name}…");
        }
        let mut parts = vec![self.library_news()];
        let query = self.library.query();
        if !query.text.is_empty() {
            parts.push(Some(format!("Search: {}", query.text)));
        }
        parts.push(query.target.map(|target| target.to_string()));
        parts.into_iter().flatten().collect::<Vec<_>>().join(" · ")
    }
    /// The first that applies: the launch's failure, the scan and its
    /// failure, the running game, the precompile jobs, the content the scan
    /// found, then the selected game's precompile note.
    fn library_news(&self) -> Option<String> {
        if let Some(error) = self.status.as_ref().or(self.catalog_error.as_ref()) {
            return Some(error.clone());
        }
        if let Some(scan) = self.scan {
            let (loaded, found) = (scan.progress.loaded, scan.progress.found);
            return Some(if scan.cancelling {
                "Cancelling scan…".into()
            } else if found > 0 {
                format!("Scanning · {loaded} of {found}")
            } else {
                "Scanning…".into()
            });
        }
        if let Some(active) = &self.active {
            let state = if self.pauses_game() {
                "is paused"
            } else {
                "is running"
            };
            return Some(format!("{} {state}", active.name));
        }
        let jobs = sheets::prep::job_summary(
            self.sheets.preparation(),
            sheets::prep::StoppedQueue::LeftOut,
        );
        if !jobs.is_empty() {
            return Some(jobs);
        }
        if let Some((updates, dlc)) = self.content_found {
            let updates = match updates {
                0 => None,
                1 => Some("1 update".into()),
                _ => Some(format!("{updates} updates")),
            };
            let dlc = (dlc > 0).then(|| format!("{dlc} DLC"));
            let found: Vec<String> = [updates, dlc].into_iter().flatten().collect();
            return Some(format!("{} found", found.join(", ")));
        }
        let entry = self.selected_entry()?;
        sheets::prep::library_note(self.sheets.preparation(), entry.application_id)
    }
}

fn log_library_problems(problems: &[super::LibraryProblem], previous: &[super::LibraryProblem]) {
    for problem in problems {
        if !previous.contains(problem) {
            log::warn!(target: "Application", "Couldn't read library path {}: {}", problem.location, problem.reason);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn entry(id: u64) -> Entry {
        Entry {
            path: "same-package.nsp".into(),
            application_id: id,
            name: format!("App <{id}>"),
            publisher: String::new(),
            display_version: "1".into(),
            file_size: 1,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        }
    }
    fn model() -> FrontendModel {
        FrontendModel::new(Library::new(vec![entry(1), entry(2)], vec![]))
    }
    #[test]
    fn confirmed_driver_badges_survive_catalog_replacement() {
        use crate::ui::library::DriverBadge;

        let mut model = model();
        let game = entry(1);
        for gpu_path in [crate::ActiveGpuPath::Host, crate::ActiveGpuPath::Emulated] {
            model.update(FrontendUpdate::Attached(game.clone()));
            model.update(FrontendUpdate::GuestFrameReady(Some(
                crate::ConfirmedLaunch {
                    game: crate::LaunchedGame::Title(game.application_id),
                    gpu_path,
                },
            )));
            model.update(FrontendUpdate::Stopped);
        }
        model
            .library
            .replace(Library::new(vec![entry(2), game.clone()], vec![]));
        assert!(model.library.driver_badges(&entry(2)).next().is_none());
        assert_eq!(
            model.library.driver_badges(&game).collect::<Vec<_>>(),
            [DriverBadge::Host, DriverBadge::Emulated],
        );
    }
    #[test]
    fn ui_load_failures_log_their_paths_once() {
        use jinnxd_diagnostics::logging::{LogOptions, Logger};
        use services::Event;
        let directory = std::env::temp_dir().join(format!(
            "ui-load-logs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock is after the epoch")
                .as_nanos()
        ));
        let mut logger = Logger::new(LogOptions {
            console: false,
            file_directory: Some(directory.clone()),
            redact_home: None,
            ..Default::default()
        })
        .expect("create test log");
        let bridge = logger
            .install_host_bridge()
            .expect("install test log bridge");
        let (port, mut model) = Recorder::connected();
        let mut game = entry(1);
        game.path = "/load-log-test/base.nsp".into();
        let failure = jinnxd_content::nca::NcaError::InvalidLayout.to_string();
        model.update(FrontendUpdate::Preparing(game.clone()));
        model.update(FrontendUpdate::Failed(failure.clone()));
        assert_eq!(model.status.as_deref(), Some(failure.as_str()));
        model.update(FrontendUpdate::Preparing(game.clone()));
        model.update(FrontendUpdate::MissingKey("missing NCA title key".into()));
        model.update(FrontendUpdate::Attached(game.clone()));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::Failed("guest execution failed".into()));
        let mut retiring = game.clone();
        retiring.path = "/load-log-test/retiring.nsp".into();
        let mut replacement = game.clone();
        replacement.path = "/load-log-test/replacement.nsp".into();
        model.update(FrontendUpdate::Attached(retiring.clone()));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::Preparing(replacement.clone()));
        model.update(FrontendUpdate::FailedAt {
            path: retiring.path,
            error: "retiring guest failed".into(),
        });
        assert_eq!(model.page, FrontendPage::Library);
        model.update(FrontendUpdate::Preparing(replacement.clone()));
        assert_eq!(
            model.pending.as_ref().map(|entry| &entry.path),
            Some(&replacement.path)
        );
        model.update(FrontendUpdate::Failed(
            "replacement preparation failed".into(),
        ));
        assert_eq!(
            model.status.as_deref(),
            Some("replacement preparation failed")
        );
        let mut shader = game.clone();
        shader.path = "/load-log-test/shader.nsp".into();
        model.update(FrontendUpdate::PreparingShaders(services::ShaderPart {
            entry: shader,
            job: 98,
        }));
        model.update(FrontendUpdate::PreparationFinished(Err(
            "shader load failed".into(),
        )));
        model.update(FrontendUpdate::PreparingShaders(services::ShaderPart {
            entry: Entry {
                path: "/load-log-test/retiring-shader.nsp".into(),
                ..game.clone()
            },
            job: 100,
        }));
        model.update(FrontendUpdate::Preparing(replacement.clone()));
        model.update(FrontendUpdate::PreparationFailed {
            path: "/load-log-test/retiring-shader.nsp".into(),
            error: "retiring shader failed".into(),
        });
        assert_eq!(model.page, FrontendPage::Launching);
        assert_eq!(
            model.pending.as_ref().map(|entry| &entry.path),
            Some(&replacement.path)
        );
        model.update(FrontendUpdate::Failed("next preparation failed".into()));
        let problem = super::super::LibraryProblem {
            location: "/load-log-test/bad.xci".into(),
            reason: "invalid partition table or entry range".into(),
        };
        for generation in [1, 2] {
            port.deliver(
                &mut model,
                Event::Catalog {
                    generation,
                    library: Box::new(Library::new(vec![], vec![problem.clone()])),
                },
            );
        }
        port.deliver(
            &mut model,
            Event::LibraryScan(services::LibraryScan {
                job: 99,
                loaded: 0,
                found: 0,
            }),
        );
        model.update(FrontendUpdate::FailedAt {
            path: "/load-log-test/refused.nsp".into(),
            error: "preparation worker is busy".into(),
        });
        assert!(
            model.pending.is_none(),
            "refusal does not start preparation"
        );
        assert_eq!(model.page, FrontendPage::Library);
        assert_eq!(model.status.as_deref(), Some("preparation worker is busy"));
        let scan_error = "/load-log-test/games: permission denied";
        port.deliver(
            &mut model,
            Event::JobFinished {
                job: 99,
                result: Err(scan_error.into()),
            },
        );
        assert_eq!(model.catalog_error.as_deref(), Some(scan_error));
        port.deliver(
            &mut model,
            Event::Error {
                message: "/load-log-test/queried.nsp: metadata read failed".into(),
            },
        );
        for _ in 0..5 {
            model.poll();
        }
        logger.flush().expect("flush test log");
        drop(bridge);
        logger.shutdown().expect("close test log");
        let contents = std::fs::read_dir(&directory)
            .expect("list test logs")
            .map(|entry| {
                std::fs::read_to_string(entry.expect("read log entry").path())
                    .expect("read test log")
            })
            .collect::<String>();
        for (path, reason, level) in [
            ("base.nsp", failure.as_str(), "|E|"),
            ("base.nsp", "missing NCA title key", "|E|"),
            ("base.nsp", "guest execution failed", "|E|"),
            ("shader.nsp", "shader load failed", "|E|"),
            ("bad.xci", problem.reason.as_str(), "|W|"),
            ("games", "permission denied", "|W|"),
            ("refused.nsp", "preparation worker is busy", "|E|"),
            ("retiring.nsp", "retiring guest failed", "|E|"),
            ("replacement.nsp", "replacement preparation failed", "|E|"),
            ("retiring-shader.nsp", "retiring shader failed", "|E|"),
            ("replacement.nsp", "next preparation failed", "|E|"),
            ("queried.nsp", "metadata read failed", "|W|"),
        ] {
            let lines = contents
                .lines()
                .filter(|line| {
                    line.contains(&format!("/load-log-test/{path}")) && line.contains(reason)
                })
                .collect::<Vec<_>>();
            assert_eq!(lines.len(), 1, "{path}: {reason}: {contents}");
            assert!(lines[0].contains(level), "wrong level: {}", lines[0]);
        }
        for reason in [
            "retiring guest failed",
            "replacement preparation failed",
            "retiring shader failed",
            "next preparation failed",
        ] {
            assert_eq!(
                contents
                    .lines()
                    .filter(|line| line.contains(reason))
                    .count(),
                1,
                "failure logged more than once: {reason}: {contents}"
            );
        }
        std::fs::remove_dir_all(directory).expect("remove test logs");
    }
    #[test]
    fn launch_uses_selected_identity_and_waits_for_actual_pixels() {
        let mut model = model();
        model.act(Action::Right);
        let Some(FrontendAction::Launch(selected)) = model.act(Action::Accept) else {
            panic!("launch")
        };
        assert_eq!(selected.application_id, 2);
        model.update(FrontendUpdate::Preparing(selected.clone()));
        assert_eq!(model.page, FrontendPage::Launching);
        model.update(FrontendUpdate::Attached(selected));
        assert_eq!(model.page, FrontendPage::Launching);
        model.update(FrontendUpdate::GuestFrameReady(None));
        assert_eq!(model.page, FrontendPage::Gameplay);
    }
    #[test]
    fn pause_library_resume_and_stop_keep_selection() {
        let mut model = model();
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.act(Action::Back);
        assert_eq!(model.page, FrontendPage::Pause);
        model.act(Action::Up);
        assert_eq!(model.pause_row, PAUSE_STATUS_BAR, "the pause rows wrap");
        model.act(Action::Down);
        model.act(Action::Down);
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::ShowLibrary)
        ));
        model.update(FrontendUpdate::Library);
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::Resume)
        ));
        model.act(Action::Right);
        assert!(
            matches!(model.act(Action::Accept), Some(FrontendAction::Launch(e)) if e.application_id == 2),
            "another game launches over the running one"
        );
        assert!(matches!(
            model.act(Action::Back),
            Some(FrontendAction::Resume)
        ));
        model.update(FrontendUpdate::Menu);
        model.act(Action::Down);
        model.act(Action::Down);
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::Stop)
        ));
        model.update(FrontendUpdate::Stopped);
        assert_eq!(model.library.selected(), Some(1));
        assert!(
            model.act(Action::Back).is_none(),
            "Back stays on the library"
        );
    }
    #[test]
    fn pending_stop_holds_input_and_cancelled_launch_keeps_status() {
        let mut model = model();
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.act(Action::Back);
        model.act(Action::Down);
        model.act(Action::Down);
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::Stop)
        ));
        for action in [Action::Up, Action::Accept, Action::Back] {
            assert!(model.act(action).is_none());
        }
        assert_eq!(
            (model.layer(), model.pause_row),
            (Layer::Pause, PAUSE_STOP),
            "nothing moves until the game has stopped"
        );
        model.update(FrontendUpdate::Stopped);
        assert_eq!(model.layer(), Layer::Library);
        assert!(model.status.is_none());
        let Some(FrontendAction::Launch(selected)) = model.act(Action::Accept) else {
            panic!("launch")
        };
        model.update(FrontendUpdate::Preparing(selected));
        assert!(matches!(
            model.act(Action::Back),
            Some(FrontendAction::Stop)
        ));
        assert!(model.act(Action::Back).is_none(), "one cancel");
        model.update(FrontendUpdate::Failed("late failure".into()));
        assert_eq!(model.layer(), Layer::Library);
        assert!(
            model.status.is_some() && model.status.as_deref() != Some("late failure"),
            "the cancel, not the failure, ends the launch"
        );
    }
    #[test]
    fn game_controls_serialize_operations_and_restore_row_focus() {
        let mut model = model();
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.act(Action::Back);
        for _ in 0..PAUSE_GAME_CONTROLS {
            model.act(Action::Down);
        }
        model.act(Action::Accept);
        assert_eq!(model.layer(), Layer::GameControls);
        assert!(model.pauses_game());
        let paused = GameStatus {
            paused: true,
            ..Default::default()
        };
        model.update(FrontendUpdate::GameStatus(paused));
        let operation = |model: &mut FrontendModel| match model.act(Action::Accept) {
            Some(FrontendAction::GameOperation(operation)) => Some(operation),
            _ => None,
        };
        model.act(Action::Down);
        model.act(Action::Down);
        model.act(Action::Down);
        assert_eq!(operation(&mut model), Some(GameOperation::Screenshot));
        // While it is pending the page offers its working row and Back.
        assert_eq!(operation(&mut model), None);
        model.act(Action::Down);
        model.act(Action::Down);
        assert_eq!(operation(&mut model), None, "the working row again");
        model.update(FrontendUpdate::GameOperationDone(Ok(None)));
        assert_eq!(
            operation(&mut model),
            Some(GameOperation::Screenshot),
            "focus returns to the row that asked"
        );
        model.update(FrontendUpdate::GameOperationDone(Err("busy".into())));
        // Restart asks first, with the focus on cancel; cancel and Back both
        // return to the restart row.
        model.act(Action::Down);
        assert_eq!(operation(&mut model), None);
        assert_eq!(operation(&mut model), None, "cancel");
        assert_eq!(operation(&mut model), None);
        model.act(Action::Back);
        assert_eq!(model.layer(), Layer::GameControls);
        assert_eq!(operation(&mut model), None);
        model.act(Action::Up);
        assert_eq!(operation(&mut model), Some(GameOperation::Restart));
        model.update(FrontendUpdate::GameOperationDone(Ok(None)));
        model.act(Action::Left);
        assert_eq!(model.layer(), Layer::Pause);
        assert_eq!(model.pause_row, PAUSE_GAME_CONTROLS);
        // Resume game returns to the game, as Resume does.
        model.act(Action::Accept);
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::Resume)
        ));
        assert_eq!(model.layer(), Layer::Pause);
    }
    #[test]
    fn errors_are_text_and_cancelled_guests_cannot_supply_pixels() {
        let mut model = model();
        model.update(FrontendUpdate::Preparing(entry(1)));
        assert!(matches!(
            model.act(Action::Back),
            Some(FrontendAction::Stop)
        ));
        model.update(FrontendUpdate::Stopped);
        model.update(FrontendUpdate::GuestFrameReady(None));
        assert_eq!(model.page, FrontendPage::Library);
        model.update(FrontendUpdate::Failed("<error> & reason".into()));
        assert_eq!(model.status.as_deref(), Some("<error> & reason"));
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::Menu);
        model.update(FrontendUpdate::GuestFrameReady(None));
        assert_eq!(model.page, FrontendPage::Pause);
    }
    #[test]
    fn foreground_prompt_suspends_menu_pause_and_restores_selection() {
        use jinnxd_services::applet::provider::*;
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let mut model = model();
        model.connect(None, Some(mailbox.clone()));
        model.act(Action::Right);
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::Menu);
        assert!(model.pauses_game());
        guest.provider().text_input(
            TextInputRequest {
                keyboard_mode: 0,
                header: "Name".into(),
                subtitle: String::new(),
                guide: String::new(),
                submit: "Done".into(),
                initial_text: "a👩‍🚀".into(),
                min_length: 0,
                max_length: 20,
                invalid_chars: 0,
                password: false,
                utf8: true,
                max_encoded_bytes: 80,
                start_at_beginning: false,
                numeric_symbols: String::new(),
                text_box: false,
                multiline: false,
                cancel_disabled: false,
                validation_attempt: 0,
            },
            Reply::new(|answer| assert_eq!(answer, TextInputAnswer::Accepted("a界👩‍🚀".into()))),
        );
        model.poll();
        assert!(model.visible());
        assert!(!model.pauses_game());
        model.act(Action::CaretLeft);
        model.input(&Input::Text("界".into()));
        assert_eq!(model.library.selected(), Some(1));
        model.act(Action::Submit);
        assert!(model.pauses_game());
        assert_eq!(model.page, FrontendPage::Pause);
        assert_eq!(model.library.selected(), Some(1));
    }
    #[test]
    fn catalog_changes_keep_selected_path_and_application_identity() {
        let mut model = model();
        model.act(Action::Right);
        model
            .library
            .replace(Library::new(vec![entry(2), entry(3), entry(1)], vec![]));
        assert_eq!(model.library.selected(), Some(0));
        assert!(
            matches!(model.act(Action::Accept),Some(FrontendAction::Launch(e)) if e.application_id==2)
        );
    }
    #[test]
    fn menu_covers_inline_keyboard_and_resume_restores_its_lifetime() {
        use jinnxd_services::applet::provider::*;
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let mut keyboard = guest.provider().inline_keyboard(InlineKeyboardOpen {
            lib_mode: 0,
            five_plus: false,
        });
        let events = InlineEvents::new(|_| {});
        keyboard.update(
            &InlineKeyboardView {
                active: true,
                text: "persist".into(),
                cursor: 7,
                ..Default::default()
            },
            &events,
        );
        let mut model = model();
        model.connect(None, Some(mailbox.clone()));
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.poll();
        assert!(model.applet_shown().is_some());
        assert!(!model.pauses_game());
        let id = mailbox.snapshot().inline.unwrap().id;
        model.act(Action::PauseMenu);
        assert_eq!(model.page, FrontendPage::Pause);
        assert!(model.pauses_game());
        assert!(model.applet_shown().is_none());
        assert_eq!(mailbox.snapshot().inline.unwrap().id, id);
        model.update(FrontendUpdate::Resumed);
        assert!(model.applet_shown().is_some());
        assert!(!model.pauses_game());
        assert_eq!(model.layer(), Layer::InlineKeyboard);
        model.act(Action::Backspace);
        assert_eq!(mailbox.snapshot().inline.unwrap().view.text, "persis");
        mailbox.cancel_guests();
        model.poll();
        assert!(model.applet_shown().is_none());
    }
    #[test]
    fn reorder_acks_gate_input_and_defer_pause_notice() {
        use crate::native_input::{ConnectedController, ControllerInfo, KEYBOARD_ID};
        use jinnxd_services::applet::provider::*;
        use services::{Command, Event, OrderScope, SendError, ServicePort};
        use std::{collections::VecDeque, sync::Mutex};
        #[derive(Default)]
        struct Port {
            commands: Mutex<Vec<Command>>,
            events: Mutex<VecDeque<Event>>,
        }
        impl ServicePort for Port {
            fn try_send(&self, command: Command) -> Result<(), SendError> {
                self.commands.lock().unwrap().push(command);
                Ok(())
            }
            fn poll(&self) -> Option<Event> {
                self.events.lock().unwrap().pop_front()
            }
        }
        let port = Arc::new(Port::default());
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let mut model = model();
        model.connect(Some(port.clone()), Some(mailbox));
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        let connected = |id: &str| ConnectedController {
            info: ControllerInfo {
                id: id.into(),
                name: id.into(),
                vendor_id: None,
                identity: String::new(),
                model_identity: String::new(),
            },
            playing: None,
        };
        model.controller_event(ControllerEvent::Roster(vec![
            connected(KEYBOARD_ID),
            connected("a"),
        ]));
        let answers = Arc::new(Mutex::new(Vec::new()));
        let sink = answers.clone();
        guest.provider().controller_support(
            ControllerSupportRequest {
                min_players: 1,
                max_players: 1,
                single_mode: true,
                supported_styles: 1,
                supported_players: vec![0],
                docked: true,
                identification_colors: vec![],
                explain_texts: vec![],
            },
            Reply::new(move |answer| sink.lock().unwrap().push(answer)),
        );
        model.poll();
        assert_eq!(model.layer(), Layer::ControllerApplet);
        assert!(
            !model.pauses_game(),
            "the game's own screen keeps it running"
        );
        // The pause menu covers the request, which waits unanswered: a game
        // that asks again and again can still be stopped.
        model.act(Action::PauseMenu);
        assert_eq!(model.layer(), Layer::Pause);
        assert!(model.pauses_game());
        model.update(FrontendUpdate::Resumed);
        assert_eq!(model.layer(), Layer::ControllerApplet);
        assert!(answers.lock().unwrap().is_empty());
        model.controller_event(ControllerEvent::Joined("a".into()));
        model.act(Action::Left);
        model.act(Action::Accept);
        let request = match port.commands.lock().unwrap().last() {
            Some(Command::ControllerOrder {
                request,
                scope: OrderScope::Game,
                players,
            }) => {
                assert_eq!(players.len(), 1);
                assert_eq!(players[0].info.id, "a");
                *request
            }
            command => panic!("unexpected command {command:?}"),
        };
        assert!(
            answers.lock().unwrap().is_empty(),
            "answered before the order applied"
        );
        port.events
            .lock()
            .unwrap()
            .push_back(Event::ControllerOrderApplied {
                request,
                result: Ok(()),
            });
        model.poll();
        assert!(
            answers.lock().unwrap().is_empty(),
            "answered before the game's input was updated"
        );
        model.controller_event(ControllerEvent::InputUpdated);
        assert_eq!(
            *answers.lock().unwrap(),
            [ControllerSupportAnswer::Continued]
        );
        assert_eq!(model.layer(), Layer::Gameplay);
        // Reorder controllers is the first row of the pause menu's
        // Controllers, which Back leaves for the pause menu.
        model.update(FrontendUpdate::Menu);
        model.controller_event(ControllerEvent::Controllers(Default::default()));
        for _ in 0..4 {
            model.act(Action::Up);
        }
        model.act(Action::Accept);
        assert_eq!(model.layer(), Layer::Controllers);
        model.act(Action::Accept);
        assert_eq!(model.layer(), Layer::ControllerApplet);
        assert!(model.pauses_game());
        model.act(Action::Back);
        assert_eq!(model.layer(), Layer::Controllers);
        model.act(Action::Back);
        assert_eq!(model.layer(), Layer::Pause);
        // A disconnect's notice waits for the game to show again.
        model.controller_event(ControllerEvent::Disconnected(2));
        assert!(!model.notice_shown());
        model.update(FrontendUpdate::Resumed);
        assert_eq!(model.layer(), Layer::Gameplay);
        assert!(model.notice_shown());
    }
    /// A services port that records commands and serves queued events.
    #[derive(Default)]
    struct Recorder {
        commands: std::sync::Mutex<Vec<services::Command>>,
        events: std::sync::Mutex<std::collections::VecDeque<services::Event>>,
    }
    impl services::ServicePort for Recorder {
        fn try_send(&self, command: services::Command) -> Result<(), services::SendError> {
            self.commands.lock().unwrap().push(command);
            Ok(())
        }
        fn poll(&self) -> Option<services::Event> {
            self.events.lock().unwrap().pop_front()
        }
    }
    impl Recorder {
        fn connected() -> (Arc<Self>, FrontendModel) {
            let port = Arc::new(Self::default());
            let mut model = model();
            model.connect(Some(port.clone()), None);
            (port, model)
        }
        fn deliver(&self, model: &mut FrontendModel, event: services::Event) {
            self.events.lock().unwrap().push_back(event);
            model.poll();
        }
        fn sent(&self) -> usize {
            self.commands.lock().unwrap().len()
        }
    }
    #[test]
    fn deferred_scan_is_asked_once_when_library_shows() {
        use services::{Command, Event};
        // Over the running game from the pause menu, or once the game ends.
        for in_game in [false, true] {
            let (port, mut model) = Recorder::connected();
            model.await_start();
            assert_eq!(model.layer(), Layer::Launching, "the start shows first");
            let refreshes = |port: &Recorder| {
                port.commands
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|command| matches!(command, Command::RefreshLibrary))
                    .count()
            };
            port.deliver(
                &mut model,
                Event::Start {
                    entry: entry(1),
                    application_id: 0,
                },
            );
            model.update(FrontendUpdate::Preparing(entry(1)));
            model.update(FrontendUpdate::Attached(entry(1)));
            model.update(FrontendUpdate::GuestFrameReady(None));
            model.poll();
            assert_eq!(refreshes(&port), 0, "no scan while the game shows");
            if in_game {
                model.update(FrontendUpdate::Library);
                model.poll();
                assert_eq!(refreshes(&port), 1, "the library over the game");
            }
            model.update(FrontendUpdate::Stopped);
            model.poll();
            model.update(FrontendUpdate::Stopped);
            model.poll();
            assert_eq!(refreshes(&port), 1, "in game: {in_game}");
        }
    }
    #[test]
    fn dropped_startup_selectors_leave_menu_launches_unchanged() {
        use services::Event;
        for application_id in [0, 99] {
            let (port, mut model) = Recorder::connected();
            model.update(FrontendUpdate::Preparing(entry(1)));
            port.events.lock().unwrap().push_back(Event::Start {
                entry: entry(2),
                application_id,
            });
            assert!(
                model.poll().is_empty(),
                "a launch in progress drops the startup request"
            );
            model.update(FrontendUpdate::Stopped);
            let Some(FrontendAction::Launch(selected)) = model.act(Action::Accept) else {
                panic!("the menu did not request a launch");
            };
            assert_eq!(
                selected.application_id, 1,
                "dropped selector {application_id}"
            );
        }
    }
    #[test]
    fn stop_keeps_game_tools_open_and_new_launch_closes_them() {
        use services::{
            Command, Event, GameToolsDocument, GameToolsEvent, GameToolsRow, GameToolsView,
        };
        let (port, mut model) = Recorder::connected();
        model.update(FrontendUpdate::Attached(entry(0)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::Library);
        model.act(Action::Details);
        for _ in 0..6 {
            model.act(Action::Down);
        }
        model.act(Action::Accept);
        let (visit, request) = match port.commands.lock().unwrap().last().unwrap() {
            Command::GameTools { visit, request, .. } => (*visit, *request),
            other => panic!("unexpected command: {other:?}"),
        };
        let enabled = GameToolsRow {
            enabled: true,
            reason: None,
        };
        let document = GameToolsDocument::Game(GameToolsView {
            game: "Game".into(),
            cpu_bytes: 1,
            shader_bytes: 1,
            decompressed_bytes: 0,
            file: services::GameFileKind::Other,
            bytes_freed: 0,
            clear_cpu: enabled.clone(),
            clear_shaders: enabled.clone(),
            clear_decompressed: enabled.clone(),
            trim: enabled.clone(),
            untrim: enabled.clone(),
            verify: enabled,
            progress: None,
            notice: None,
            error: None,
        });
        port.deliver(
            &mut model,
            Event::GameTools(GameToolsEvent {
                visit,
                request: Some(request),
                result: Ok(document),
            }),
        );
        assert_eq!(model.layer(), Layer::Services);
        let sent = port.sent();
        model.update(FrontendUpdate::Stopped);
        assert_eq!(model.layer(), Layer::Services);
        assert_eq!(port.sent(), sent);
        model.update(FrontendUpdate::Preparing(entry(1)));
        assert_eq!(model.layer(), Layer::Launching);
        assert!(matches!(
            port.commands.lock().unwrap().last(),
            Some(Command::GameTools {
                operation: services::GameToolsCommand::Close,
                ..
            })
        ));
    }
    #[test]
    fn content_opens_only_for_its_current_details_request() {
        use services::{Command, ContentDocument, Event, GameContentDocument, GameContentEvent};
        let (port, mut model) = Recorder::connected();
        let open = |model: &mut FrontendModel| {
            model.act(Action::Details);
            for _ in 0..3 {
                model.act(Action::Down);
            }
            model.act(Action::Accept);
        };
        let request = |port: &Recorder| match port.commands.lock().unwrap().last().unwrap() {
            Command::GameContent { request, .. } => *request,
            other => panic!("unexpected request: {other:?}"),
        };
        let reply = |request| {
            Event::GameContent(GameContentEvent {
                request,
                result: Ok(GameContentDocument::Updates(ContentDocument {
                    updates: vec![],
                    active: None,
                    dlc: vec![],
                })),
                error: None,
            })
        };
        open(&mut model);
        let stale = request(&port);
        assert_eq!(model.layer(), Layer::Sheet);
        model.act(Action::Back);
        port.deliver(&mut model, reply(stale));
        assert_eq!(model.layer(), Layer::Library);
        assert!(model.content.is_none());
        open(&mut model);
        let current = request(&port);
        assert_ne!(current, stale);
        port.deliver(&mut model, reply(stale));
        assert_eq!(model.layer(), Layer::Sheet);
        port.deliver(&mut model, reply(current));
        assert_eq!(model.layer(), Layer::Content);
        model.act(Action::Back);
        assert_eq!(model.layer(), Layer::Sheet);
    }

    #[test]
    fn data_folder_error_blocks_input_and_defers_settings_notice() {
        use services::{Command, DataFolderAnswer, DataFolderMessage, Event, SettingsNotice};
        let (port, mut model) = Recorder::connected();
        port.deliver(&mut model, Event::SettingsNotice(SettingsNotice::Newer));
        port.deliver(
            &mut model,
            Event::DataFolder(Some(DataFolderMessage {
                folder: "data".into(),
                retry_failed: false,
            })),
        );
        assert_eq!(model.layer(), Layer::DataFolder);
        for action in [Action::Back, Action::Y, Action::X, Action::Details] {
            model.act(action);
        }
        assert_eq!(port.sent(), 0, "only moves and A act");
        model.act(Action::Right);
        model.act(Action::Accept);
        model.act(Action::Left);
        model.act(Action::Accept);
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [Command::DataFolder(DataFolderAnswer::Quit)]
        ));
        port.deliver(&mut model, Event::DataFolder(None));
        assert_eq!(model.layer(), Layer::SettingsNotice);
        model.update(FrontendUpdate::Attached(entry(1)));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::Library);
        assert_eq!(
            model.layer(),
            Layer::Library,
            "the notice waits while a game runs"
        );
        model.update(FrontendUpdate::Stopped);
        assert_eq!(model.layer(), Layer::SettingsNotice);
        model.act(Action::Back);
        assert_eq!(model.layer(), Layer::Library);
        assert_eq!(port.sent(), 1, "closing the notice sends nothing");
    }
    #[test]
    fn setup_sends_one_command_per_answer_and_focuses_step_action() {
        use services::{Command, Event, SetupCommand as Sent, SetupDialog, SetupStep, SetupView};
        let (port, mut model) = Recorder::connected();
        let show = |model: &mut FrontendModel, step, keys_installed, dialog| {
            port.deliver(
                model,
                Event::Setup(Some(SetupView {
                    step,
                    first_run: true,
                    keys_installed,
                    dialog,
                    line: None,
                })),
            )
        };
        show(&mut model, SetupStep::Keys, false, None);
        assert_eq!(model.layer(), Layer::Setup);
        model.act(Action::Back);
        assert_eq!(
            port.sent(),
            0,
            "the first step of the first run has no Back"
        );
        model.act(Action::Down);
        model.act(Action::Accept);
        model.act(Action::Accept);
        assert_eq!(
            port.sent(),
            1,
            "the next answer waits for the services' view"
        );
        show(&mut model, SetupStep::Firmware, false, None);
        model.act(Action::Accept);
        let confirm = || SetupDialog::Confirm {
            version: "20.1.1".into(),
            replaces: None,
            file: "firmware.zip".into(),
        };
        show(&mut model, SetupStep::Firmware, true, Some(confirm()));
        model.act(Action::Accept);
        show(&mut model, SetupStep::Firmware, true, Some(confirm()));
        model.act(Action::Left);
        model.act(Action::Accept);
        show(
            &mut model,
            SetupStep::Firmware,
            true,
            Some(SetupDialog::InstallingFirmware {
                version: "20.1.1".into(),
                percent: 40,
            }),
        );
        for action in [Action::Accept, Action::Back, Action::Down] {
            model.act(action);
        }
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [
                Command::Setup(Sent::Next),
                Command::Setup(Sent::InstallKeys),
                Command::Setup(Sent::Cancel),
                Command::Setup(Sent::Install),
            ]
        ));
        port.deliver(&mut model, Event::Setup(None));
        assert_eq!(model.layer(), Layer::Library);
    }
    #[test]
    fn keys_banner_offers_setup_without_blocking_nup_launch() {
        use services::{Command, Event, SetupCommand as Sent, SystemFilesStatus};
        let (port, mut model) = Recorder::connected();
        let game = Entry {
            path: "game.nup".into(),
            ..entry(1)
        };
        let mut plaintext = Library::new(vec![game.clone()], vec![]);
        plaintext.mark_needs_keys(false);
        model.library_mut().replace(plaintext);
        port.deliver(&mut model, Event::SystemFiles(SystemFilesStatus::default()));
        assert!(!model.keys_banner());
        assert!(matches!(
            model.act(Action::Accept),
            Some(FrontendAction::Launch(entry)) if entry.path == game.path
        ));
        assert_eq!(model.layer(), Layer::Library);
        model
            .library_mut()
            .replace(Library::new(vec![game.clone(), entry(2)], vec![]));
        assert!(model.keys_banner());
        model.act(Action::Up);
        assert!(model.banner_has_focus());
        model.act(Action::Right);
        assert_eq!(model.library.selected(), Some(0));
        model.act(Action::Accept);
        model.act(Action::Down);
        assert!(!model.banner_has_focus());
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [Command::Setup(Sent::BannerOpen)]
        ));
        port.deliver(
            &mut model,
            Event::SystemFiles(SystemFilesStatus {
                keys: true,
                ..SystemFilesStatus::default()
            }),
        );
        assert!(!model.keys_banner());
        port.events.lock().unwrap().push_back(Event::Launch(game));
        assert!(matches!(model.poll().as_slice(), [Event::Launch(_)]));
    }
    #[test]
    fn missing_key_launch_failure_offers_key_setup_and_key_names() {
        use services::{Command, Event, SetupCommand as Sent, SystemFilesStatus};
        let (port, mut model) = Recorder::connected();
        port.deliver(
            &mut model,
            Event::SystemFiles(SystemFilesStatus {
                keys: true,
                ..SystemFilesStatus::default()
            }),
        );
        model.update(FrontendUpdate::Preparing(entry(1)));
        let error =
            jinnxd_content::nca::NcaError::MissingKey(jinnxd_content::nca::NcaKeyKind::Title)
                .to_string();
        model.update(FrontendUpdate::MissingKey(error.clone()));
        assert_eq!(model.status.as_deref(), Some(error.as_str()));
        assert_eq!(model.layer(), Layer::FixPrompt);
        model.act(Action::Accept);
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [Command::Setup(Sent::FixKeys { .. })]
        ));
    }
    #[test]
    fn host_driver_failure_offers_emulated_gpu_for_the_failed_game() {
        let (port, mut model) = Recorder::connected();
        let game = entry(1);
        model.update(FrontendUpdate::Preparing(game.clone()));
        model.update(FrontendUpdate::Attached(game.clone()));
        model.update(FrontendUpdate::GuestFrameReady(None));
        model.update(FrontendUpdate::GameFailed {
            message: "driver failure with restart advice".into(),
            host_driver: Some("driver failure".into()),
        });
        assert_eq!(model.page, FrontendPage::Library);
        assert_eq!(model.layer(), Layer::FixPrompt);
        assert!(model.act(Action::Accept).is_none());
        assert_eq!(model.layer(), Layer::Library);
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [services::Command::UseEmulatedGpu { entry }]
                if same_game(entry, &game)
        ));
    }
    #[test]
    fn refresh_during_a_scan_cancels_it_once() {
        use services::{Command, Event, LibraryScan, SendError, ServicePort};
        use std::{collections::VecDeque, sync::Mutex};
        #[derive(Default)]
        struct Port {
            commands: Mutex<Vec<Command>>,
            events: Mutex<VecDeque<Event>>,
        }
        impl ServicePort for Port {
            fn try_send(&self, command: Command) -> Result<(), SendError> {
                self.commands.lock().unwrap().push(command);
                Ok(())
            }
            fn poll(&self) -> Option<Event> {
                self.events.lock().unwrap().pop_front()
            }
        }
        let port = Arc::new(Port::default());
        let mut model = model();
        model.connect(Some(port.clone()), None);
        let progress = |loaded| {
            Event::LibraryScan(LibraryScan {
                job: 9,
                loaded,
                found: 4,
            })
        };
        port.events.lock().unwrap().push_back(progress(1));
        model.poll();
        model.act(Action::Refresh);
        model.act(Action::Refresh);
        port.events.lock().unwrap().push_back(progress(2));
        model.poll();
        assert!(model.scan.is_some_and(|scan| scan.cancelling));
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [Command::CancelJob(9)]
        ));
        port.events.lock().unwrap().push_back(Event::JobFinished {
            job: 9,
            result: Ok(String::new()),
        });
        model.poll();
        assert!(model.scan.is_none());
        model.act(Action::Refresh);
        assert!(matches!(
            port.commands.lock().unwrap().as_slice(),
            [Command::CancelJob(9), Command::RefreshLibrary]
        ));
    }
}
