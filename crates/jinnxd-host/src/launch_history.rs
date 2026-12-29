use crate::ActiveGpuPath;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ffi::OsString, path::PathBuf};

/// The content identity the Library uses for a launch.
#[derive(Clone, Debug)]
pub enum LaunchedGame {
    Title(u64),
    File(PathBuf),
}

/// The active path of a game that presented a frame.
#[derive(Clone, Debug)]
pub struct ConfirmedLaunch {
    pub(crate) game: LaunchedGame,
    pub(crate) gpu_path: ActiveGpuPath,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct ConfirmedGpuPaths {
    pub(crate) host: bool,
    pub(crate) emulated: bool,
}

/// Observed graphics paths, shared by the launch recorder and Library.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct LaunchHistory {
    titles: BTreeMap<u64, ConfirmedGpuPaths>,
    files: Vec<(OsString, ConfirmedGpuPaths)>,
}

impl LaunchHistory {
    /// Retains both paths when a game has presented with each.
    pub fn record(&mut self, launch: &ConfirmedLaunch) -> bool {
        let paths = match &launch.game {
            LaunchedGame::Title(title) => self.titles.entry(*title).or_default(),
            LaunchedGame::File(path) => {
                let index = self
                    .files
                    .iter()
                    .position(|(file, _)| file == path.as_os_str())
                    .unwrap_or(self.files.len());
                if index == self.files.len() {
                    self.files
                        .push((path.as_os_str().to_owned(), ConfirmedGpuPaths::default()));
                }
                &mut self.files[index].1
            }
        };
        let observed = match launch.gpu_path {
            ActiveGpuPath::Host => &mut paths.host,
            ActiveGpuPath::Emulated => &mut paths.emulated,
        };
        !std::mem::replace(observed, true)
    }

    #[cfg(feature = "rmlui")]
    pub(crate) fn paths_for(&self, title: u64, path: &std::path::Path) -> ConfirmedGpuPaths {
        if title != 0 {
            self.titles
                .get(&title)
                .map_or_else(ConfirmedGpuPaths::default, |paths| *paths)
        } else {
            self.files
                .iter()
                .find(|(file, _)| file == path.as_os_str())
                .map_or_else(ConfirmedGpuPaths::default, |(_, paths)| *paths)
        }
    }
}
