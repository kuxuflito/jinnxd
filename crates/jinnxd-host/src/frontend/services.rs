//! Owned service messages containing no native UI or SDL objects.
mod amiibo;
use crate::{
    ShaderProgress,
    native_input::{ControllerInfo, ControllerSave, InputOperation, InputOperationResult},
    ui::{Entry, Library, LibraryQuery, ReleaseSync},
};
pub use amiibo::*;
use jinnxd_common::input::ControllerStyle;
use jinnxd_content::GuestTarget;
use jinnxd_diagnostics::saves::{BackupRecord, SaveKey, SaveRecord};
use jinnxd_services::application::UserId;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
};

mod game_tools;
pub(crate) mod highlight;
pub use game_tools::*;

mod game_content;
pub use game_content::*;

pub type JobId = u64;

#[derive(Clone, Debug)]
pub enum Screen {
    Settings { title: Option<Entry> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Debug, Default)]
pub struct LocalServers {
    pub nearby: Vec<LocalServer>,
    pub status: Option<String>,
    pub pairing: bool,
    pub paired: bool,
}

#[derive(Clone, Debug)]
pub struct LocalServer {
    pub instance: String,
    pub name: String,
    pub endpoint: String,
    pub fingerprint: String,
    pub can_pair: bool,
}

#[derive(Clone, Debug)]
pub enum ServerAddress {
    Nearby(String),
    Manual(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub enum SaveResolution {
    KeepLocal,
    UseServer,
}
#[derive(Clone, Debug)]
pub enum Command {
    GameTools {
        visit: u64,
        request: u64,
        operation: GameToolsCommand,
    },
    GameContent {
        request: u64,
        operation: GameContentOperation,
    },
    Amiibo {
        visit: u64,
        operation: AmiiboCommand,
    },
    Open(Screen),
    /// Downloads a published release selected in the Library.
    DownloadRelease(PathBuf),
    /// Queues synchronization for a published release.
    SyncRelease(PathBuf, u64),
    ResolveSave(PathBuf, u64, SaveResolution),
    PairServer {
        address: ServerAddress,
        fingerprint: String,
    },
    CancelJob(JobId),
    /// Scan the game folders again; ignored while a precompile job runs.
    RefreshLibrary,
    /// The games the library shows from now on, and their order.
    LibraryQuery(LibraryQuery),
    InputCompleted {
        request: u64,
        result: Result<InputOperationResult, String>,
    },
    LoadArtwork {
        generation: u64,
        entries: Vec<(PathBuf, u64)>,
    },
    Saves(SavesCommand),
    /// A controller screen's Continue or Done: `players` in player order.
    /// Answered with [`Event::ControllerOrderApplied`].
    ControllerOrder {
        request: u64,
        scope: OrderScope,
        players: Vec<OrderedController>,
    },
    /// Controller settings the input owner asks to write.
    SaveControllers(ControllerSave),
    /// Settings > Controllers' changes. Answered with
    /// [`ControllersEvent::Done`] for the same `request`.
    Controllers {
        request: u64,
        operation: ControllersOperation,
    },
    DataFolder(DataFolderAnswer),
    Setup(SetupCommand),
    SystemFiles(SystemFilesCommand),
    /// Opens the storage browser over the screen; the choice comes back as
    /// [`Event::FileChosen`].
    ChooseFile(FileChoice),
    /// Marks a game as a favourite or not; answered with [`Event::FavoriteSet`].
    SetFavorite {
        title: u64,
        favorite: bool,
    },
    /// Saves the game's GPU path as emulated; answered with [`Event::EmulatedGpuSet`].
    UseEmulatedGpu {
        entry: Entry,
    },
    /// Saves where the status bar shows, for all games; answered with
    /// [`Event::StatusBarSaved`].
    SaveStatusBar(crate::frontend::StatusBarChoice),
    Precompile(PrecompileCommand),
    Storage(StorageCommand),
    /// Answered with a [`FoldersEvent`] for the same `request`.
    Folders {
        request: u64,
        operation: FoldersOperation,
    },
    /// Answered with [`SettingsEvent::Done`] for the same `request`.
    Settings {
        request: u64,
        operation: SettingsOperation,
    },
    /// The Users screens' and the guest's user prompts' requests. Answered
    /// with [`UsersEvent::Done`] for the same `request`.
    Users {
        request: u64,
        operation: UsersOperation,
    },
}
/// What a Users screen or a user prompt asks of the users.
#[derive(Clone, Debug)]
pub enum UsersOperation {
    /// The Users page opens: the users are sent again.
    Open,
    /// Games start with this user; while a game runs, once it stops.
    Play(UserId),
    Rename {
        user: UserId,
        name: String,
    },
    /// Deletes the user and their saves.
    Delete(UserId),
    /// Opens the avatar picker, answered with its view. One picker is open
    /// at a time: opening one closes any other. The picker is known by the
    /// request that opened it ([`AvatarView::picker`]).
    OpenPicker(PickerFor),
    /// Changes the picker, if it is still the open one; answered with its
    /// view.
    Picker {
        picker: u64,
        operation: PickerOperation,
    },
    /// Saves the picker's avatar from this source, if it is still the open
    /// one, creating the user it was opened for a name; answered with
    /// [`UsersDone::Saved`].
    Use {
        picker: u64,
        source: AvatarSource,
    },
    /// Closes the picker if it is still the open one.
    ClosePicker(u64),
}
/// Whose avatar the picker chooses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickerFor {
    User(UserId),
    /// A user being added with this name, created by Use.
    NewUser(String),
}
/// The avatar picker's sources, in tab order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvatarSource {
    Switch,
    Generated,
    ImageFile,
}
#[derive(Clone, Debug, PartialEq)]
pub enum PickerOperation {
    /// The source the picker shows now.
    Source(AvatarSource),
    /// A firmware avatar, by its index in [`AvatarView::switch`].
    PickSwitch(usize),
    /// A generated style, by its index in [`AvatarView::styles`].
    Style(usize),
    /// A background, by its index in [`AvatarView::backgrounds`].
    Background(usize),
    /// A new seed for the generated avatars.
    Shuffle,
    /// An image file the storage browser chose.
    PickFile(PathBuf),
}
/// The avatar picker as the services hold it.
#[derive(Clone, Debug, PartialEq)]
pub struct AvatarView {
    /// The request that opened the picker; its operations name it.
    pub picker: u64,
    /// The subtitle: the user's name, or the name being added.
    pub name: String,
    /// The source the previews below were made for.
    pub source: AvatarSource,
    /// The firmware avatars as straight-alpha TGA pictures; empty without
    /// firmware.
    pub switch: Vec<Arc<[u8]>>,
    pub switch_chosen: Option<usize>,
    pub styles: Vec<&'static str>,
    /// One SVG per style, with the picker's seed and background.
    pub style_svgs: Vec<Arc<str>>,
    pub style: usize,
    /// The chosen firmware avatar or image file's encoded picture.
    pub picture: Option<Arc<[u8]>>,
    /// The chosen image file's name.
    pub file_name: String,
    /// Colours as 0xRRGGBB.
    pub backgrounds: &'static [u32],
    pub background: usize,
}
/// A user as the Users screens show it.
#[derive(Clone, Debug, PartialEq)]
pub struct UserCard {
    pub id: UserId,
    pub name: String,
    /// The user's encoded picture.
    pub picture: Arc<[u8]>,
    /// Games start with this user (a choice made while a game runs counts).
    pub plays: bool,
    /// Not the default user, and no game runs.
    pub deletable: bool,
}
/// The users, the default user first, then in creation order.
#[derive(Clone, Debug, PartialEq)]
pub struct UsersView {
    pub users: Vec<UserCard>,
    /// Fewer than the console's limit of users exist.
    pub can_add: bool,
}
#[derive(Clone, Debug)]
pub enum UsersDone {
    Changed,
    Picker(AvatarView),
    /// The avatar is saved for this user; a user added by the picker is new.
    Saved(UserId),
}
#[derive(Clone, Debug)]
pub enum UsersEvent {
    /// The answer to [`Command::Users`]: what changed, or the glossary
    /// message for why nothing did.
    Done {
        request: u64,
        result: Result<UsersDone, String>,
    },
    /// The users as they are: at startup and after every change.
    Users(UsersView),
}
/// Whose settings the Settings screen edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsScope {
    /// All games, with the application's own settings.
    AllGames,
    /// The defaults of one console's games, over All games.
    Console(GuestTarget),
    /// One game's own settings, over its console's defaults.
    Game { title: u64, target: GuestTarget },
}
impl SettingsScope {
    /// The settings of the game `entry`.
    pub fn of_game(entry: &Entry) -> Self {
        Self::Game {
            title: entry.application_id,
            target: entry.target,
        }
    }
    /// The game whose settings these are.
    pub const fn title(self) -> Option<u64> {
        match self {
            Self::Game { title, .. } => Some(title),
            Self::AllGames | Self::Console(_) => None,
        }
    }
    /// The console whose games these settings are for.
    pub const fn target(self) -> Option<GuestTarget> {
        match self {
            Self::Console(target) | Self::Game { target, .. } => Some(target),
            Self::AllGames => None,
        }
    }
}

/// What the Settings screen asks of the settings it edits.
#[derive(Clone, Debug)]
pub enum SettingsOperation {
    /// Begins editing the settings of this scope.
    Open(SettingsScope),
    Set {
        key: &'static str,
        value: SettingValue,
    },
    /// Gives a field that offers one a new value: the private network code.
    Generate(&'static str),
    /// The date and time games see, in this computer's time zone.
    SetClock(ClockParts),
    Save,
    Discard,
    /// Removes the console's or the game's own settings, so the scope it
    /// lies over applies.
    ResetDefaults,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettingValue {
    /// An option's value, or typed text.
    Text(String),
    /// The chosen options of a multiple choice, in option order.
    Selection(Vec<String>),
}
/// Year, month, day, hour, minute and second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockParts(pub [u32; 6]);
/// The settings being edited, as the worker answers each request.
#[derive(Clone, Debug)]
pub struct SettingsDocument {
    /// The console or the game has settings of its own.
    pub has_override: bool,
    /// The consoles whose defaults differ from All games; listed in All
    /// games only.
    pub custom_consoles: Vec<GuestTarget>,
    /// Fields changed since the settings were opened, saved or discarded.
    pub changes: usize,
    /// A game runs whose settings these are, or lie under.
    pub game_running: bool,
    /// Saved changes reach the running game when it restarts.
    pub restart_game: bool,
    /// In category order.
    pub fields: Vec<SettingField>,
    /// The line under the categories.
    pub notice: String,
}
#[derive(Clone, Debug)]
pub struct SettingField {
    pub key: &'static str,
    pub category: &'static str,
    pub label: &'static str,
    /// What `Set` takes for the stored value: an option's value or the text.
    pub value: String,
    pub display: String,
    pub help: String,
    pub editor: SettingEditor,
    /// When a saved change applies; none for a fact shown read only.
    pub applies: Option<SettingApplies>,
}
/// When a saved change of a setting applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingApplies {
    /// When it is saved: it is read each time it is used.
    Saved,
    /// When it is saved, to the running game too.
    RunningGame,
    /// When a game starts.
    GameStart,
    /// When jinnxd starts.
    JinnxdStart,
}
#[derive(Clone, Debug)]
pub enum SettingEditor {
    /// Shows its value only.
    Fixed,
    Choices {
        options: Vec<Choice>,
        /// The options are filtered by a search.
        searchable: bool,
    },
    /// Any number of the options; none chosen means all.
    Multiple {
        options: Vec<Choice>,
        /// The stored entries, also those that are no option.
        selected: Vec<String>,
    },
    Text(TextField),
    Clock {
        parts: ClockParts,
        /// The stored date could be read.
        valid: bool,
    },
    /// Opens the Keys and firmware page.
    SystemFiles,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextField {
    /// Characters, as UTF-16 units.
    pub maximum: usize,
    pub numeric: bool,
    pub password: bool,
    /// Offers Generate code and Use public network.
    pub generates: bool,
}
#[derive(Clone, Debug)]
pub enum SettingsEvent {
    /// The player asked for Settings: of all games, or of this game.
    Open(Option<Entry>),
    /// The answer to [`Command::Settings`]: the settings, or why the request failed.
    Done {
        request: u64,
        result: Result<SettingsDocument, String>,
    },
}
/// The precompile queue's commands. Each change publishes a new
/// [`Event::Preparation`].
#[derive(Clone, Debug)]
pub enum PrecompileCommand {
    /// Queues a game and starts the queue; `front` puts it first. While a game
    /// is `playing` it is only queued and the queue stops.
    Prepare {
        title: u64,
        front: bool,
        playing: bool,
    },
    /// Takes a game off the queue, stopping it when it runs.
    Remove(u64),
    /// Stops the running job, which goes back to the front of the queue, and
    /// stops the queue.
    Pause,
    Resume,
    /// The shader part's progress, from the frontend that runs it.
    ShaderProgress {
        job: u64,
        progress: ShaderProgress,
    },
    /// The shader part ended: its preparation result, or why it did not run.
    ShadersFinished {
        job: u64,
        result: Result<(), String>,
    },
    /// The GPU the frontend renders with, sent once its device opens; shader
    /// parts are compiled for it.
    Gpu(GpuIdentity),
}
/// A precompile job's shader part. Its launch, progress and end carry the
/// job's token, so the answers of a job that has ended are told apart.
#[derive(Clone, Debug)]
pub struct ShaderPart {
    pub entry: Entry,
    pub job: u64,
}
/// A GPU and its driver, as precompiled shaders depend on them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuIdentity {
    /// `<vendor>:<device>:<driver identity>`: the part before the last `:`
    /// names the GPU, the last part changes with the driver.
    pub key: String,
    pub driver: String,
    pub driver_version: String,
}
/// The storage browser's commands.
#[derive(Clone, Debug)]
pub enum StorageCommand {
    /// Answered with [`StorageEvent::Page`].
    List(StorageRequest),
    /// The pick ended: the file or folder chosen, `None` when cancelled.
    Chosen(Option<PathBuf>),
}
/// What a storage browser picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageSelect {
    File,
    Folder,
    FolderOrFile,
}
impl StorageSelect {
    /// The browser lists files and a file can be chosen.
    pub fn takes_files(self) -> bool {
        self != Self::Folder
    }
}
/// A place the storage browser offers under Locations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageLocation {
    pub label: String,
    pub path: PathBuf,
}
/// What the storage browser opens with.
#[derive(Clone, Debug)]
pub struct StorageOptions {
    pub title: String,
    pub start: PathBuf,
    pub select: StorageSelect,
    /// The file extensions listed, with their dot; empty lists every file.
    pub extensions: Vec<String>,
    pub locations: Vec<StorageLocation>,
}
/// One page of a folder's entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageRequest {
    pub sequence: u64,
    pub folder: PathBuf,
    pub select: StorageSelect,
    pub extensions: Vec<String>,
    /// Lists only the names that contain it, ignoring case.
    pub query: String,
    pub show_hidden: bool,
    /// The last entry of the page before; `None` for the first page.
    pub after: Option<StorageEntry>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageEntry {
    pub name: String,
    pub path: PathBuf,
    pub folder: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoragePage {
    /// The request's sequence.
    pub sequence: u64,
    /// The folder listed, as an absolute path.
    pub folder: PathBuf,
    pub parent: Option<PathBuf>,
    pub entries: Vec<StorageEntry>,
    /// More entries follow the last one.
    pub more: bool,
    pub error: Option<StorageError>,
}
/// Why a folder was not listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageError {
    /// The location is not an absolute path.
    NotAFolder,
    CouldNotOpen,
}
#[derive(Clone, Debug)]
pub enum StorageEvent {
    Close,
    Open(StorageOptions),
    Page(StoragePage),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoldersOperation {
    /// Reads the game folders.
    Open,
    /// Picks a folder in the storage browser and adds it.
    Add,
    Remove(PathBuf),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameFolder {
    pub path: PathBuf,
    /// The folder exists.
    pub available: bool,
}
/// What the last change to the game folders did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldersNotice {
    Added,
    AlreadyThere,
    Removed,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldersDocument {
    /// In the order they were added.
    pub folders: Vec<GameFolder>,
    pub notice: Option<FoldersNotice>,
}
/// The answer to [`Command::Folders`]: the folders, or the reason the
/// request failed.
#[derive(Clone, Debug)]
pub struct FoldersEvent {
    pub request: u64,
    pub result: Result<FoldersDocument, String>,
}
/// A setup page's commands. Every one is answered with [`Event::Setup`].
#[derive(Clone, Debug)]
pub enum SetupCommand {
    InstallKeys,
    InstallFirmware,
    AddFolder,
    /// Skip, or Done on the last step.
    Next,
    Back,
    /// Install on the firmware confirmation.
    Install,
    /// Cancel on the firmware confirmation.
    Cancel,
    /// A on the library banner: its step on its own.
    BannerOpen,
    /// Installs keys after a missing-key failure, then retries the game.
    FixKeys {
        entry: Entry,
    },
}
/// The Keys and firmware page's commands. Every one is answered with
/// [`Event::SystemFilesPage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemFilesCommand {
    /// The page opened: an earlier result or confirmation is gone.
    Open,
    InstallKeys,
    InstallFirmware,
    /// Install on the firmware confirmation.
    Install,
    /// Cancel on the firmware confirmation.
    Cancel,
}
/// The Keys and firmware page as the services show it.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemFilesView {
    pub status: SystemFilesStatus,
    /// The firmware confirmation or the progress over the page.
    pub dialog: Option<SetupDialog>,
    /// The line under the rows.
    pub result: Option<SystemFilesResult>,
}
/// How the page's last install ended.
#[derive(Clone, Debug, PartialEq)]
pub enum SystemFilesResult {
    KeysInstalled,
    FirmwareInstalled,
    /// With the picked file or folder the failure is about.
    Failed(SystemFilesFailure, Option<PathBuf>),
}
/// The setup steps, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupStep {
    Keys,
    Firmware,
    GamesFolder,
    NameAndAvatar,
}
/// The installed keys and firmware, as read last.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemFilesStatus {
    /// `prod.keys` is installed.
    pub keys: bool,
    /// The installed firmware's version.
    pub firmware: Option<String>,
}
/// Why this computer cannot run Switch 2 games.
pub const SWITCH2_CPU_REQUIRED: &str = "Switch 2 games require a CPU with AVX2 support.";
/// A setup page as the services show it.
#[derive(Clone, Debug, PartialEq)]
pub struct SetupView {
    pub step: SetupStep,
    /// The first run, which shows the step dots; a step on its own has none.
    pub first_run: bool,
    pub keys_installed: bool,
    pub dialog: Option<SetupDialog>,
    /// The line under the rows.
    pub line: Option<SetupLine>,
}
/// The firmware confirmation or the progress over a step.
#[derive(Clone, Debug, PartialEq)]
pub enum SetupDialog {
    /// Install firmware `version`? Under it the firmware it replaces, or the
    /// package's file name.
    Confirm {
        version: String,
        replaces: Option<String>,
        file: String,
    },
    InstallingKeys,
    ReadingFirmware,
    InstallingFirmware {
        version: String,
        /// 0..=100.
        percent: u8,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub enum SetupLine {
    KeysInstalled,
    FirmwareInstalled(String),
    /// Firmware cannot be installed before keys.
    KeysFirst,
    /// An install failed, with the file or folder it was about.
    Failed(SystemFilesFailure, Option<PathBuf>),
    /// Adding the games folder failed.
    FolderFailed(String),
}
/// Why a key or firmware install did not happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemFilesFailure {
    NoProdKeys,
    CouldNotReadKeys,
    KeysNeeded,
    CouldNotReadFirmware,
    NotEnoughSpace,
    CouldNotInstallKeys,
    CouldNotInstallFirmware,
    /// A game holds the system files.
    GameRunning,
}
/// The data-folder message's answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataFolderAnswer {
    /// Check the folder again.
    Retry,
    /// End the application.
    Quit,
}
/// The data folder cannot be written. Nothing else runs until a Retry finds
/// it writable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataFolderMessage {
    pub folder: PathBuf,
    /// The last Retry found the folder still unwritable.
    pub retry_failed: bool,
}
/// What the storage browser chooses for a screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileChoice {
    /// A save to import: a folder or a `.zip` file.
    SaveImport,
    /// The folder a save is exported to.
    SaveExport,
    /// A `.png`, `.jpg` or `.jpeg` picture for the avatar picker.
    AvatarImage,
}
/// A change Settings > Controllers makes; it plays at once and is saved.
#[derive(Clone, Debug, PartialEq)]
pub enum ControllersOperation {
    SetName {
        identity: String,
        name: String,
    },
    SetType {
        identity: String,
        style: ControllerStyle,
    },
    /// Forgets every controller's setup and the player order: the way out
    /// of damaged controller settings.
    Reset,
    /// Answered with [`ControllersEvent::Read`].
    Read(MappingTarget),
    /// Replaces what the mapping sheet edits with `value`, checked where it is
    /// kept.
    Write {
        target: MappingTarget,
        value: serde_json::Value,
    },
    /// Forgets the setup saved under this identity: the controller plays its
    /// model's setup, or the defaults.
    RestoreDefaults(String),
    /// The keyboard's or the controllers' profile files.
    Profiles {
        keyboard: bool,
        operation: ProfileOperation,
    },
}
/// A change to the profile files, or a read of them.
#[derive(Clone, Debug, PartialEq)]
pub enum ProfileOperation {
    /// Answered with [`ControllersEvent::Profiles`].
    List,
    /// Answered with [`ControllersEvent::Read`]: the profile without its
    /// calibration.
    Load(String),
    /// Saves `body` as the profile `name`: a new one, or over the existing one
    /// when `replace`.
    Save {
        name: String,
        body: serde_json::Value,
        replace: bool,
    },
    Rename {
        from: String,
        to: String,
    },
    Delete(String),
}
/// What the mapping sheet edits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappingTarget {
    /// The setup body of the controller with this identity.
    Setup(String),
    /// The `window.hotkeys` settings.
    Shortcuts,
}
#[derive(Clone, Debug, PartialEq)]
pub enum ControllersEvent {
    /// The answer to [`Command::Controllers`]: done, or why not.
    Done {
        request: u64,
        result: Result<(), String>,
    },
    /// The answer to [`ControllersOperation::Read`]: the setup body or the
    /// shortcuts as saved.
    Read {
        request: u64,
        result: Result<serde_json::Value, String>,
    },
    /// The answer to [`ProfileOperation::List`]: the profile names in order.
    Profiles {
        request: u64,
        result: Result<Vec<String>, String>,
    },
    /// Why the controller settings can't be saved now, sent when the
    /// worker starts and on each change: changes then last until the
    /// application quits.
    Problem(WriteProblem),
}
/// Why controller settings cannot be saved. Damaged settings are reported
/// separately by the input owner with the controller rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WriteProblem {
    #[default]
    None,
    /// The settings file is kept as it is: nothing is written.
    ReadOnly,
    /// The last write failed; it is tried again.
    CannotWrite,
}
/// What a controller screen's order applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderScope {
    /// A game's L + R screen: the order is saved, the types apply for that
    /// game only, and the controllers that didn't join sit it out.
    Game,
    /// Reorder controllers: the order is saved and every player plays.
    Reorder,
}
#[derive(Clone, Debug)]
pub struct OrderedController {
    pub info: ControllerInfo,
    /// The type the slot asked for.
    pub style: ControllerStyle,
}
/// The Saves screens' commands. Listings are answered with [`SavesEvent`];
/// the other commands are jobs that report [`Event::Progress`] and end with
/// [`Event::JobFinished`]: `Ok` with the file written or removed (empty when
/// none), `Err` with the reason to show. Every job but `Export` ends with
/// `SaveError::StopTheGameFirst` while the game holds a launch lease, and holds
/// the game's launch while it runs.
#[derive(Clone, Debug)]
pub enum SavesCommand {
    /// A game's page: its saves, then the users and the device with backups
    /// but no save.
    ListGame(u64),
    /// A user's page: their saves, newest change first.
    ListUser(UserId),
    ListBackups(SaveKey),
    BackUp(SaveKey),
    /// Restores the backup with this file name, after an automatic backup.
    Restore {
        save: SaveKey,
        backup: String,
    },
    DeleteBackup {
        save: SaveKey,
        backup: String,
    },
    /// Copies the save's newest backup into the folder.
    Export {
        save: SaveKey,
        folder: PathBuf,
    },
    /// Imports a save zip or folder into the save, creating the save when the
    /// game has none.
    Import {
        save: SaveKey,
        source: PathBuf,
    },
    Delete(SaveKey),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavesPage {
    Game(u64),
    User(UserId),
}
#[derive(Clone, Debug)]
pub struct SaveRow {
    pub record: SaveRecord,
    pub game: String,
    /// The owner's name, the user ID for a user who is gone, `None` for the
    /// device save.
    pub owner: Option<String>,
    /// The encoded picture beside the name: the owner's on a game's page, the
    /// game's icon on a user's page; `None` for the device save and when
    /// there is none.
    pub picture: Option<Arc<[u8]>>,
}
/// A user a save can be imported into.
#[derive(Clone, Debug)]
pub struct SavesUser {
    pub id: UserId,
    pub name: String,
    /// The encoded picture, `None` when the user has none.
    pub picture: Option<Arc<[u8]>>,
}
#[derive(Clone, Debug)]
pub struct SavesListing {
    pub page: SavesPage,
    /// The game's or the user's name.
    pub title: String,
    pub rows: Vec<SaveRow>,
    /// Every user, in the account store's order.
    pub users: Vec<SavesUser>,
    /// A game page's Import goes to the device save rather than a user save.
    pub imports_device: bool,
}
#[derive(Clone, Debug)]
pub enum SavesEvent {
    /// The player asked for this page; the frontend opens the Saves screen
    /// and lists it.
    Listing(SavesListing),
    /// A save's backups, newest first.
    Backups {
        save: SaveKey,
        backups: Vec<BackupRecord>,
    },
    /// A Saves command failed instead of answering: a listing, the backups,
    /// or a job that did not start. The reason to show.
    Failed(String),
}
/// The parts of a precompile job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrecompileParts {
    pub cpu: bool,
    pub shaders: bool,
}
impl PrecompileParts {
    pub fn any(self) -> bool {
        self.cpu || self.shaders
    }
    /// The parts games of `target` precompile: Switch 2 games compile their
    /// shaders during play.
    pub const fn supported(target: GuestTarget) -> Self {
        Self {
            cpu: true,
            shaders: matches!(target, GuestTarget::Nx1),
        }
    }
}
/// A game's precompile state as the library shows it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecompileState {
    /// Never precompiled.
    #[default]
    None,
    Queued,
    Running,
    /// A part was stopped before it finished.
    Partial,
    Prepared,
    /// Needs precompiling again, for the reason given.
    Stale,
    Failed,
}
/// Why a precompiled game needs precompiling again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaleReason {
    /// The same GPU has another driver.
    DriverChanged,
    /// The shaders were precompiled on another GPU.
    GpuChanged,
    /// The game's version differs from the one it was precompiled for.
    GameUpdated,
    /// The game's mods, or which of them are on, changed.
    ModsChanged,
    /// The emulator's cache formats changed.
    EmulatorUpdated,
    /// The CPU code was precompiled for another CPU.
    CpuChanged,
    /// The memory mode or call flags setting changed.
    SettingsChanged,
    /// A precompiled part's cache files are gone.
    CacheMissing,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PrecompileGame {
    /// The catalog's name, which the queue shows for a game the library's
    /// query hides; empty when the catalog has none.
    pub name: String,
    pub target: GuestTarget,
    pub state: PrecompileState,
    pub reason: Option<StaleReason>,
    /// The values before and after the change, when the reason has them.
    pub reason_detail: Option<(String, String)>,
    /// The parts the next job runs, or the running job runs.
    pub parts: PrecompileParts,
    /// The running job's part progress, from 0 to 1; `None` until known.
    pub cpu: Option<f64>,
    pub shaders: Option<f64>,
}
/// The precompile queue and every game's state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Preparation {
    /// By title ID; games without an entry are never precompiled.
    pub games: BTreeMap<u64, PrecompileGame>,
    /// Cache state by Library path and title for titles with multiple entries.
    pub library_states: BTreeMap<PathBuf, BTreeMap<u64, PrecompileState>>,
    /// The queued games in order, without the running one.
    pub queue: Vec<u64>,
    pub running: Option<u64>,
    /// The queue is stopped: it starts no job until resumed.
    pub paused: bool,
}
#[derive(Clone, Debug)]
pub struct Progress {
    pub job: JobId,
    pub label: String,
    pub current: u64,
    pub total: Option<u64>,
    pub cancellable: bool,
}
/// The library scan's progress, for the count line: `loaded` of the `found`
/// game files are read. The scan is job `job` and ends with its
/// [`Event::JobFinished`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibraryScan {
    pub job: JobId,
    pub loaded: u64,
    pub found: u64,
}
/// The user in effect: the one the running game started with, otherwise the
/// one the next game starts with.
#[derive(Clone, Debug, PartialEq)]
pub struct PlayingUser {
    pub id: UserId,
    pub name: String,
    /// The user's encoded picture.
    pub picture: Arc<[u8]>,
}
#[derive(Clone, Debug)]
pub struct Artwork {
    pub identity: u64,
    pub path: PathBuf,
    pub application_id: u64,
    pub(crate) texture: Arc<jinnxd_rmlui::Texture>,
    /// The artwork's strongest colour, at full brightness.
    pub(crate) colour: [u8; 3],
}

impl Artwork {
    pub fn decode(
        identity: u64,
        path: PathBuf,
        application_id: u64,
        encoded: &[u8],
    ) -> Option<Self> {
        let texture = jinnxd_rmlui::Texture::decode(encoded).ok()?;
        const MAX_ARTWORK_DIMENSION: u32 = 512;
        (texture.width <= MAX_ARTWORK_DIMENSION && texture.height <= MAX_ARTWORK_DIMENSION).then(
            || Self {
                identity,
                path,
                application_id,
                colour: highlight::strongest_colour(&texture.rgba),
                texture: Arc::new(texture),
            },
        )
    }
}
#[derive(Clone, Debug)]
pub enum Event {
    GameTools(GameToolsEvent),
    GameContent(GameContentEvent),
    ContentFound {
        updates: usize,
        dlc: usize,
    },
    Amiibo(AmiiboEvent),
    /// Runs the shader part of the running precompile job.
    PrepareShaders(ShaderPart),
    /// A [`Command::ControllerOrder`] is saved and the input owner plays it,
    /// or why it is not.
    ControllerOrderApplied {
        request: u64,
        result: Result<(), String>,
    },
    Progress(Progress),
    JobFinished {
        job: JobId,
        result: Result<String, String>,
    },
    Error {
        message: String,
    },
    Catalog {
        generation: u64,
        library: Box<Library>,
    },
    LocalServers(LocalServers),
    ReleaseStatus {
        server_only: BTreeSet<PathBuf>,
        sync: BTreeMap<PathBuf, BTreeMap<u64, ReleaseSync>>,
    },
    LibraryScan(LibraryScan),
    /// `None` when there are no users.
    PlayingUser(Option<PlayingUser>),
    InputOperation {
        request: u64,
        operation: InputOperation,
    },
    Artwork {
        generation: u64,
        entries: Vec<Artwork>,
    },
    Saves(SavesEvent),
    /// The data-folder message, shown or shown again; `None` closes it.
    DataFolder(Option<DataFolderMessage>),
    /// The application ends, as when its window is closed.
    Quit,
    /// How the settings were loaded at startup; shown once on the library.
    SettingsNotice(SettingsNotice),
    /// A setup page, shown or updated; `None` closes it.
    Setup(Option<SetupView>),
    SystemFiles(SystemFilesStatus),
    /// Whether this computer runs Switch 2 games; sent once at startup.
    Switch2Supported(bool),
    /// The Keys and firmware page, shown or updated.
    SystemFilesPage(SystemFilesView),
    /// Start a game whose missing files a fix installed.
    Launch(Entry),
    /// The game jinnxd starts with and its original application selector,
    /// owned by this request. Zero retains automatic selection through an
    /// ExeFS fallback. The services skip their start-up library scan for it:
    /// the frontend sends [`Command::RefreshLibrary`] when the library first
    /// shows, over the running game or after it.
    Start {
        entry: Entry,
        application_id: u64,
    },
    /// The game jinnxd starts with could not start: why. The services scan
    /// the library themselves after it.
    StartFailed(String),
    /// The answer to [`Command::ChooseFile`]: the location used, or `None`
    /// when the browser was closed.
    FileChosen(Option<PathBuf>),
    /// The answer to [`Command::SetFavorite`]: the favourite state saved, or
    /// why it was not.
    FavoriteSet {
        title: u64,
        result: Result<bool, String>,
    },
    /// The answer to [`Command::UseEmulatedGpu`], including any settings write failure.
    EmulatedGpuSet {
        entry: Entry,
        result: Result<(), String>,
    },
    /// The answer to [`Command::SaveStatusBar`].
    StatusBarSaved(Result<(), String>),
    Preparation(Preparation),
    Storage(StorageEvent),
    Folders(FoldersEvent),
    Settings(SettingsEvent),
    Users(UsersEvent),
    Controllers(ControllersEvent),
}
/// Why the settings in use at startup are not the settings file's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsNotice {
    /// The file could not be read; the last good copy, saved at this time,
    /// replaced it.
    Restored(std::time::SystemTime),
    /// Neither the file nor a last good copy could be read; defaults replaced it.
    Defaults,
    /// The file is from a newer version. It is kept and nothing is saved.
    Newer,
    /// The file could not be read nor set aside: defaults, and nothing is saved.
    Unreadable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SendError {
    Full,
    Closed,
    Invalid,
}

/// Both methods return promptly. File work belongs to the implementation's worker.
pub trait ServicePort: Send + Sync {
    fn try_send(&self, command: Command) -> Result<(), SendError>;
    fn poll(&self) -> Option<Event>;
    /// Install a wake-only callback. Implementations call it outside their locks.
    fn set_waker(&self, _waker: Option<Arc<dyn Fn() + Send + Sync>>) {}
}
pub type Services = Arc<dyn ServicePort>;
