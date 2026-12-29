use std::{
    fmt,
    fs::{self, File, TryLockError},
    io,
    path::{Path, PathBuf},
};

/// Why a game or save tool could not claim the game's saves.
#[derive(Debug)]
pub enum SaveAccessError {
    StopTheGameFirst,
    Io(io::Error),
}

impl fmt::Display for SaveAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StopTheGameFirst => f.write_str("Stop the game first."),
            Self::Io(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for SaveAccessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::StopTheGameFirst => None,
            Self::Io(error) => Some(error),
        }
    }
}

/// Holds exclusive access to one game's account and device saves.
#[derive(Debug)]
pub struct SaveAccess {
    _file: File,
    data: PathBuf,
    title: u64,
}

impl SaveAccess {
    /// Tries to acquire access without waiting for another owner.
    ///
    /// # Errors
    ///
    /// Returns `StopTheGameFirst` when another owner holds the game's
    /// saves, or an I/O error when the lock file cannot be created or locked.
    pub fn acquire(data: &Path, title: u64) -> Result<Self, SaveAccessError> {
        let file = Self::lock_file(data, title).map_err(SaveAccessError::Io)?;
        file.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => SaveAccessError::StopTheGameFirst,
            TryLockError::Error(error) => SaveAccessError::Io(error),
        })?;
        Ok(Self {
            _file: file,
            data: data.to_owned(),
            title,
        })
    }

    /// Checks that the lock belongs to the same game and data directory.
    pub fn covers(&self, data: &Path, title: u64) -> bool {
        self.data == data && self.title == title
    }

    /// Returns the owning title to claim before handling a save, or the
    /// save ID for a system save without a title.
    pub fn save_key(attribute: crate::SaveAttribute, id: u64) -> u64 {
        let program = attribute.program_id();
        if program == 0 { id } else { program }
    }

    pub(crate) fn lock_file(data: &Path, title: u64) -> io::Result<File> {
        open_lock(&data.join(format!("games/.save-locks/{title:016x}.lock")))
    }
}

pub(crate) fn open_lock(path: &Path) -> io::Result<File> {
    fs::create_dir_all(path.parent().expect("lock directory"))?;
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}
