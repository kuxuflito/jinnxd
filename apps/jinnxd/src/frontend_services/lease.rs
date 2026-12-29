use super::running_game::{RunningGame, RunningGameLease};
use crate::config::Config;
use crate::remote::Cancellation;
use jinnxd_services::application::AccountStore;
use std::{
    collections::BTreeMap,
    sync::{Arc, Condvar, Mutex},
};

/// The base application of a title: its ID with the update and add-on bits
/// cleared. Launch leases and save holds are keyed by it.
pub(super) fn base_title(id: u64) -> u64 {
    id & !0x1fff
}

/// The title and absolute library file used for admission and alias matching.
#[derive(Clone, Debug)]
pub(super) struct Target {
    pub(super) title: u64,
    path: std::path::PathBuf,
}
impl Target {
    pub(super) fn new(title: u64, path: &std::path::Path) -> Result<Self, String> {
        let path = std::path::absolute(path).map_err(|error| error.to_string())?;
        Ok(Self {
            title: base_title(title),
            path,
        })
    }
    pub(super) fn same_file(&self, other: &Self) -> std::io::Result<bool> {
        jinnxd_filesystem::host_paths_equal(&self.path, &other.path).inspect_err(|error| {
            log::warn!(target: "Application", "Couldn't compare game paths: {error}");
        })
    }
    pub(super) fn covers(&self, other: &Self) -> bool {
        self.title == other.title || self.same_file(other).unwrap_or(true)
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LaunchPurpose {
    Guest,
    Precompile,
}

struct Launch {
    id: u64,
    target: Target,
    prepared: bool,
    purpose: LaunchPurpose,
}
#[derive(Default)]
struct State {
    next: u64,
    launches: Vec<Launch>,
    saves: BTreeMap<u64, SaveHold>,
    tools: BTreeMap<u64, Vec<Target>>,
    background: BTreeMap<u64, Cancellation>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SaveHold {
    Tool,
    Background,
}

#[derive(Debug, thiserror::Error)]
#[error("Stop the game first.")]
pub(crate) struct SaveHoldError;

#[derive(Default)]
pub(crate) struct Resources {
    state: Mutex<State>,
    save_released: Condvar,
    running_game: RunningGame,
}
impl Resources {
    /// Launch admission and registration share the lock with file/save holds.
    pub(super) fn acquire(
        self: &Arc<Self>,
        target: Target,
        purpose: LaunchPurpose,
    ) -> Result<LaunchLease, String> {
        let mut state = self.state.lock().unwrap();
        if state.saves.get(&target.title) == Some(&SaveHold::Tool)
            || state
                .tools
                .values()
                .flatten()
                .any(|held| held.covers(&target))
        {
            return Err("Couldn't start the game. Its files are still in use.".into());
        }
        for cancel in state.background.values() {
            cancel.cancel();
        }
        state.next += 1;
        let id = state.next;
        state.launches.push(Launch {
            id,
            target: target.clone(),
            prepared: false,
            purpose,
        });
        while state.saves.get(&target.title) == Some(&SaveHold::Background) {
            state = self.save_released.wait(state).unwrap();
        }
        Ok(LaunchLease {
            resources: self.clone(),
            id,
            title: target.title,
            purpose,
            running_game: None,
        })
    }
    pub(super) fn running_game(&self) -> RunningGame {
        self.running_game.clone()
    }
    pub(super) fn ensure_idle(&self, title: Option<u64>) -> Result<(), String> {
        let state = self.state.lock().unwrap();
        if state
            .launches
            .iter()
            .any(|launch| title.is_none_or(|title| title == launch.target.title))
        {
            Err("Stop the game first.".into())
        } else {
            Ok(())
        }
    }
    /// Pending admission does not prevent the deferred user from being applied
    /// to its own launch snapshot. Prepared snapshots retain that user.
    pub(super) fn ensure_retired(&self) -> Result<(), String> {
        if self
            .state
            .lock()
            .unwrap()
            .launches
            .iter()
            .any(|launch| launch.prepared)
        {
            Err("Stop the game first.".into())
        } else {
            Ok(())
        }
    }
    pub(super) fn playing(&self, target: &Target) -> bool {
        self.state
            .lock()
            .unwrap()
            .launches
            .iter()
            .any(|launch| launch.purpose == LaunchPurpose::Guest && launch.target.covers(target))
    }
    pub(super) fn working(&self, target: &Target) -> bool {
        self.state
            .lock()
            .unwrap()
            .tools
            .values()
            .flatten()
            .any(|held| held.covers(target))
    }
    pub(super) fn hold_tools(self: &Arc<Self>, targets: Vec<Target>) -> ToolHold {
        let mut state = self.state.lock().unwrap();
        state.next += 1;
        let id = state.next;
        state.tools.insert(id, targets);
        ToolHold {
            resources: self.clone(),
            id,
        }
    }
    /// Registers idle work under the lock that admits launches, so a launch
    /// can cancel every task before opening the game's files.
    pub(crate) fn start_background(self: &Arc<Self>) -> Option<Background> {
        let mut state = self.state.lock().unwrap();
        if !state.launches.is_empty() {
            return None;
        }
        state.next += 1;
        let id = state.next;
        let cancel = Cancellation::default();
        state.background.insert(id, cancel.clone());
        Some(Background {
            resources: self.clone(),
            id,
            cancel,
        })
    }

    /// The same admission lock excludes saves and pending launches.
    pub(super) fn holding_saves<T>(
        &self,
        title: u64,
        job: impl FnOnce() -> T,
    ) -> Result<T, SaveHoldError> {
        self.holding_save(base_title(title), SaveHold::Tool, job)
    }

    pub(crate) fn holding_background_save<T>(
        &self,
        title: u64,
        job: impl FnOnce() -> T,
    ) -> Result<T, SaveHoldError> {
        self.holding_save(base_title(title), SaveHold::Background, job)
    }

    fn holding_save<T>(
        &self,
        title: u64,
        hold: SaveHold,
        job: impl FnOnce() -> T,
    ) -> Result<T, SaveHoldError> {
        {
            let mut state = self.state.lock().unwrap();
            if state.saves.contains_key(&title)
                || state
                    .launches
                    .iter()
                    .any(|launch| hold == SaveHold::Background || launch.target.title == title)
            {
                return Err(SaveHoldError);
            }
            state.saves.insert(title, hold);
        }
        struct Hold<'a>(&'a Resources, u64);
        impl Drop for Hold<'_> {
            fn drop(&mut self) {
                self.0.state.lock().unwrap().saves.remove(&self.1);
                self.0.save_released.notify_all();
            }
        }
        let _hold = Hold(self, title);
        Ok(job())
    }
}

pub(crate) struct Background {
    resources: Arc<Resources>,
    id: u64,
    cancel: Cancellation,
}

impl Background {
    pub(crate) fn cancellation(&self) -> &Cancellation {
        &self.cancel
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.resources
            .state
            .lock()
            .unwrap()
            .background
            .remove(&self.id);
    }
}

pub(super) struct ToolHold {
    resources: Arc<Resources>,
    id: u64,
}
impl ToolHold {
    pub(super) fn release(&mut self, target: &Target) {
        if let Some(targets) = self.resources.state.lock().unwrap().tools.get_mut(&self.id) {
            targets.retain(|held| !held.same_file(target).unwrap_or(false));
        }
    }
}
impl Drop for ToolHold {
    fn drop(&mut self) {
        self.resources.state.lock().unwrap().tools.remove(&self.id);
    }
}

/// Held from admission through final guest retirement, including queue failures.
pub struct LaunchLease {
    resources: Arc<Resources>,
    id: u64,
    title: u64,
    purpose: LaunchPurpose,
    running_game: Option<RunningGameLease>,
}
impl LaunchLease {
    pub(super) fn is_guest(&self) -> bool {
        self.purpose == LaunchPurpose::Guest
    }
    pub(super) fn resources(&self) -> &Resources {
        &self.resources
    }
    pub(super) fn prepared(&mut self) {
        if let Some(launch) = self
            .resources
            .state
            .lock()
            .unwrap()
            .launches
            .iter_mut()
            .find(|launch| launch.id == self.id)
        {
            launch.prepared = true;
        }
    }
    /// Lets the pages that change a running game reach this one, whose
    /// settings are those of `scope` and which started with the stored
    /// values `launch`.
    pub(crate) fn bind_running_game(
        &mut self,
        scope: jinnxd_host::frontend::services::SettingsScope,
        control: jinnxd_runtime::SessionControl,
        launch: serde_json::Value,
    ) {
        self.running_game = Some(
            self.resources
                .running_game
                .bind(self.title, scope, control, launch),
        );
    }
}
impl Drop for LaunchLease {
    fn drop(&mut self) {
        self.resources
            .state
            .lock()
            .unwrap()
            .launches
            .retain(|launch| launch.id != self.id);
    }
}
pub struct LaunchSnapshot {
    pub config: Config,
    pub accounts: Arc<AccountStore>,
    pub lease: LaunchLease,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn launch_save_and_alias_tool_holds_share_admission() {
        let resources = Arc::new(Resources::default());
        let target = Target::new(0x2000, Path::new("cart.xci")).unwrap();
        let alias = Target::new(0x4000, Path::new("cart.xci")).unwrap();
        let next = Target::new(0x6000, Path::new("next.xci")).unwrap();
        let mut pending = resources
            .acquire(target.clone(), LaunchPurpose::Guest)
            .unwrap();
        assert!(resources.playing(&alias));
        assert!(resources.ensure_retired().is_ok());
        assert!(resources.holding_saves(target.title, || ()).is_err());
        pending.prepared();
        assert!(resources.ensure_retired().is_err());
        let mut tools = resources.hold_tools(vec![target.clone(), next.clone()]);
        assert!(
            resources
                .acquire(alias.clone(), LaunchPurpose::Guest)
                .is_err()
        );
        drop(pending);
        assert!(!resources.playing(&alias));
        assert!(
            resources
                .acquire(alias.clone(), LaunchPurpose::Guest)
                .is_err()
        );
        tools.release(&target);
        let launched = resources.acquire(alias, LaunchPurpose::Guest).unwrap();
        assert!(
            resources
                .acquire(next.clone(), LaunchPurpose::Guest)
                .is_err()
        );
        drop(tools);
        assert!(resources.acquire(next, LaunchPurpose::Guest).is_ok());
        drop(launched);
        assert!(
            resources
                .holding_saves(target.title, || resources
                    .acquire(target.clone(), LaunchPurpose::Guest))
                .unwrap()
                .is_err()
        );
        assert!(resources.acquire(target, LaunchPurpose::Guest).is_ok());
    }
}
