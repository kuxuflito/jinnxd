//! The user channel used by `IApplicationFunctions`. Program transitions and
//! system content are the AM seams in `applet/seams.rs`.
use crate::applet::storage::StorageData;
use std::sync::Mutex;

/// `ProgramSpecifyKind`: how `ExecuteProgram` selects the next program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgramSpecifyKind {
    ExecuteProgram,
    SubApplicationProgram,
    RestartProgram,
}
impl ProgramSpecifyKind {
    pub fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            0 => Self::ExecuteProgram,
            1 => Self::SubApplicationProgram,
            2 => Self::RestartProgram,
            _ => return None,
        })
    }
}

/// A `ProgramSpecifyKind` that `ExecuteProgram` does not support. The channel
/// state is updated before this error is returned.
#[derive(Debug)]
pub struct UnsupportedProgramKind(pub u32);
impl std::fmt::Display for UnsupportedProgramKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match ProgramSpecifyKind::from_raw(self.0) {
            Some(kind) => write!(f, "{kind:?} not implemented"),
            None => write!(f, "{} not implemented", self.0),
        }
    }
}
impl std::error::Error for UnsupportedProgramKind {}

/// Shared storage buffers and program index carried across guest switches.
/// The in-memory default lives for one emulator session.
pub trait UserChannel: Send + Sync {
    fn push(&self, data: StorageData);
    /// Most recently pushed storage first.
    fn pop(&self) -> Option<StorageData>;
    fn clear(&self);
    fn previous_index(&self) -> i32;
    /// Records the switch requested by `ExecuteProgram` before the host restarts.
    fn execute_program(&self, kind: u32, value: u64) -> Result<(), UnsupportedProgramKind>;
}

#[derive(Debug)]
struct ChannelState {
    storages: Vec<StorageData>,
    previous_index: i32,
    index: i32,
    kind: u32,
    should_restart: bool,
}

/// The user channel kept in memory for the emulator session.
#[derive(Debug)]
pub struct InMemoryUserChannel {
    state: Mutex<ChannelState>,
}
impl Default for InMemoryUserChannel {
    fn default() -> Self {
        Self {
            state: Mutex::new(ChannelState {
                storages: Vec::new(),
                previous_index: -1,
                index: 0,
                kind: ProgramSpecifyKind::ExecuteProgram as u32,
                should_restart: false,
            }),
        }
    }
}
impl InMemoryUserChannel {
    /// Program index the host loads next.
    pub fn index(&self) -> i32 {
        self.state.lock().unwrap().index
    }
    /// Raw `ProgramSpecifyKind` of the last switch.
    pub fn kind(&self) -> u32 {
        self.state.lock().unwrap().kind
    }
    pub fn should_restart(&self) -> bool {
        self.state.lock().unwrap().should_restart
    }
    pub fn set_should_restart(&self, restart: bool) {
        self.state.lock().unwrap().should_restart = restart;
    }
    pub fn is_empty(&self) -> bool {
        self.state.lock().unwrap().storages.is_empty()
    }
}
impl UserChannel for InMemoryUserChannel {
    fn push(&self, data: StorageData) {
        self.state.lock().unwrap().storages.push(data);
    }
    fn pop(&self) -> Option<StorageData> {
        self.state.lock().unwrap().storages.pop()
    }
    fn clear(&self) {
        self.state.lock().unwrap().storages.clear();
    }
    fn previous_index(&self) -> i32 {
        self.state.lock().unwrap().previous_index
    }
    fn execute_program(&self, kind: u32, value: u64) -> Result<(), UnsupportedProgramKind> {
        let mut state = self.state.lock().unwrap();
        state.kind = kind;
        state.previous_index = state.index;
        state.should_restart = true;
        match ProgramSpecifyKind::from_raw(kind) {
            Some(ProgramSpecifyKind::ExecuteProgram) => state.index = value as i32,
            Some(ProgramSpecifyKind::RestartProgram) => {}
            _ => return Err(UnsupportedProgramKind(kind)),
        }
        Ok(())
    }
}
