//! Worker-owned views and mutations for a game's installed content.
use crate::ui::Entry;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameContentPage {
    Updates,
    Mods,
    LiveCheats,
}
#[derive(Clone, Debug)]
pub enum GameContentOperation {
    Open {
        entry: Entry,
        page: GameContentPage,
    },
    SelectUpdate(Option<String>),
    SetDlc {
        key: String,
        enabled: bool,
    },
    AllDlc(bool),
    SetMod {
        key: String,
        enabled: bool,
    },
    AllMods(bool),
    SetCheat {
        key: String,
        enabled: bool,
    },
    AllCheats(bool),
    AddFile,
    AddMod,
    DeleteMod(String),
    /// Enables a repository mod, or one variant of it, installing it first when it is not.
    SelectMod {
        id: String,
        variant: Option<String>,
    },
    /// Disables every folder of a repository mod.
    DeselectMod(String),
    /// Updates an installed repository mod to the repository's version.
    UpdateMod(String),
    RemoveMod(String),
    /// Reads the repository's index again.
    RefreshRepository,
    /// Writes the settings the last enabled mod suggests, or leaves them.
    AnswerModSettings(bool),
    Close,
}
#[derive(Clone, Debug)]
pub struct GameContentEvent {
    pub request: u64,
    pub result: Result<GameContentDocument, String>,
    /// A failed operation can leave a refreshed page after a partial filesystem change.
    pub error: Option<String>,
}
#[derive(Clone, Debug)]
pub enum GameContentDocument {
    Updates(ContentDocument),
    Mods(ModsDocument),
    Closed,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentUpdate {
    pub key: String,
    pub version: String,
    pub unreadable: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentDlc {
    pub key: String,
    pub name: String,
    pub enabled: bool,
    pub unreadable: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentDocument {
    pub updates: Vec<ContentUpdate>,
    pub active: Option<String>,
    pub dlc: Vec<ContentDlc>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameMod {
    pub key: String,
    pub name: String,
    pub enabled: bool,
    pub deletable: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheatFileState {
    Current,
    OtherVersion,
    Unreadable,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameCheat {
    pub key: String,
    pub name: String,
    pub enabled: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheatFile {
    pub name: String,
    pub state: CheatFileState,
    pub cheats: Vec<GameCheat>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheatGroup {
    pub name: String,
    pub mod_enabled: bool,
    pub files: Vec<CheatFile>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModsDocument {
    /// The mods added by hand, and installed repository mods the repository no longer lists for
    /// this game.
    pub mods: Vec<GameMod>,
    pub cheats: Vec<CheatGroup>,
    pub live: bool,
    pub repository: RepositoryView,
}
/// The mod repository's mods for a game.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepositoryView {
    pub state: RepositoryState,
    /// The categories with a mod for the game's version, in the repository's order.
    pub categories: Vec<RepositoryCategory>,
    /// The names of the repository's mods for other versions of the game, each with the
    /// versions it is for.
    pub other_versions: Vec<String>,
    /// The settings the last enabled mod suggests, until they are answered.
    pub settings_offer: Option<SettingsOffer>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RepositoryState {
    /// The `mods.repository` setting is empty.
    #[default]
    Off,
    Current,
    /// The repository could not be read; the list is the last one read.
    OutOfDate,
    /// The repository could not be read, with the reason.
    Unavailable(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepositoryCategory {
    pub name: String,
    /// At most one of the category's mods is enabled.
    pub exclusive: bool,
    pub mods: Vec<RepositoryMod>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepositoryMod {
    pub id: String,
    pub name: String,
    pub summary: String,
    pub authors: String,
    pub licence: String,
    /// The repository's version.
    pub version: String,
    /// The installed version.
    pub installed: Option<String>,
    /// The mod replaces GPU programs, which only the host driver runs.
    pub host_driver_only: bool,
    /// The names of the fitting mods whose `conflicts` link them with this one, which enabling it
    /// disables.
    pub conflicts: Vec<String>,
    /// The mod's variants, or the mod itself when it has none.
    pub options: Vec<ModOption>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModOption {
    pub variant: Option<String>,
    pub name: String,
    pub enabled: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsOffer {
    pub mod_name: String,
    pub changes: Vec<SuggestedSetting>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuggestedSetting {
    pub label: String,
    pub current: String,
    pub suggested: String,
}
