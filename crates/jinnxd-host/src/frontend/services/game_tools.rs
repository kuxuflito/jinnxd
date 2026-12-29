//! Game file and cache work exchanged with the application owner.
use crate::ui::Entry;

#[derive(Clone, Debug)]
pub enum GameToolsCommand {
    Open(Entry),
    OpenBatch,
    Run(GameToolsTask),
    Set { title: u64, on: bool },
    All(bool),
    StartBatch,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameToolsTask {
    ClearCpu,
    ClearShaders,
    /// Removes the NCAs decompressed from the game's NSZ and XCZ packages.
    ClearDecompressed,
    Trim,
    Untrim,
    /// Verifies the SHA-256 of every file in a NUP package.
    VerifyPackage,
}

/// The kind of game file the tools act on, which decides the tasks they
/// offer beyond the caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameFileKind {
    /// A game card image, which can be trimmed.
    Cartridge,
    /// A NUP package, whose files can be verified.
    Nup,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameToolsReason {
    NothingToClear,
    NotTrimmed,
    ReadOnly,
    Running,
    AlreadyTrimmed,
    CannotTrim,
    Working,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameToolsRow {
    pub enabled: bool,
    pub reason: Option<GameToolsReason>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GameToolsProgress {
    pub task: GameToolsTask,
    pub fraction: f64,
    /// The job Stop ends, for a task that can stop.
    pub job: Option<super::JobId>,
    /// Stop was asked.
    pub stopping: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GameToolsView {
    pub game: String,
    pub cpu_bytes: u64,
    pub shader_bytes: u64,
    pub decompressed_bytes: u64,
    pub file: GameFileKind,
    pub bytes_freed: u64,
    pub clear_cpu: GameToolsRow,
    pub clear_shaders: GameToolsRow,
    pub clear_decompressed: GameToolsRow,
    pub trim: GameToolsRow,
    pub untrim: GameToolsRow,
    pub verify: GameToolsRow,
    pub progress: Option<GameToolsProgress>,
    pub notice: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrimGame {
    pub title: u64,
    pub name: String,
    pub file_size: u64,
    pub bytes_freed: u64,
    pub on: bool,
    pub reason: Option<GameToolsReason>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrimGamesProgress {
    pub job: super::JobId,
    pub index: usize,
    pub count: usize,
    pub game: Option<String>,
    pub fraction: f64,
    pub stopping: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrimGamesResult {
    pub trimmed: usize,
    pub failed: usize,
    pub skipped: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrimGamesView {
    pub games: Vec<TrimGame>,
    pub progress: Option<TrimGamesProgress>,
    pub result: Option<TrimGamesResult>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GameToolsDocument {
    Game(GameToolsView),
    Batch(TrimGamesView),
}

#[derive(Clone, Debug, PartialEq)]
pub struct GameToolsEvent {
    pub visit: u64,
    /// Acknowledges a command; progress and lifecycle refreshes have no request.
    pub request: Option<u64>,
    pub result: Result<GameToolsDocument, String>,
}
