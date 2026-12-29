use jinnxd_host::{ConfirmedLaunch, LaunchHistory};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

const FILE: &str = "launch-drivers.json";

/// The Library resolves the scanned directory and keeps its files' own names.
pub(crate) fn library_file(path: &Path) -> io::Result<PathBuf> {
    let path = std::path::absolute(path)?;
    match path.parent().zip(path.file_name()) {
        Some((directory, name)) => directory
            .canonicalize()
            .map(|directory| directory.join(name)),
        None => path.canonicalize(),
    }
}

/// Reads the local launch history independently of the library index.
pub fn load_launch_history(data: &Path) -> io::Result<LaunchHistory> {
    match fs::read(data.join(FILE)) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(LaunchHistory::default()),
        Err(error) => Err(error),
    }
}

/// The session retains the data directory's save lock through this update.
pub(crate) fn retain(data: &Path, launch: &ConfirmedLaunch) -> io::Result<()> {
    let mut history = load_launch_history(data)?;
    if history.record(launch) {
        let bytes = serde_json::to_vec(&history).map_err(io::Error::other)?;
        jinnxd_catalog::write_file_atomically(&data.join(FILE), &bytes)?;
    }
    Ok(())
}
