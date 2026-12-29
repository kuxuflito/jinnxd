use crate::*;
use std::path::{Path, PathBuf};
#[derive(Clone, Copy, Debug)]
pub enum BisPartition {
    Calibration,
    SafeMode,
    User,
    System,
}
impl BisPartition {
    fn name(self) -> &'static str {
        match self {
            Self::Calibration => "cal",
            Self::SafeMode => "safe",
            Self::User => "user",
            Self::System => "system",
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum CustomStorage {
    System,
    SdCard,
}
pub enum ContentStorage {
    System,
    User,
    SdCard,
}
/// The default storage roots, with identity encryption and an inserted SD card.
pub struct EmulatedStorage {
    root: PathBuf,
}
impl EmulatedStorage {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            root: HostFileSystem::open(root, true)?.root().to_owned(),
        })
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn bis(&self, id: BisPartition) -> Result<Arc<dyn FileSystem>> {
        Ok(Arc::new(HostFileSystem::open(
            self.root.join("bis").join(id.name()),
            true,
        )?))
    }
    pub fn sd_card(&self) -> Result<Arc<dyn FileSystem>> {
        Ok(Arc::new(HostFileSystem::open(
            self.root.join("sdcard"),
            true,
        )?))
    }
    pub fn custom(&self, id: CustomStorage) -> Result<Arc<dyn FileSystem>> {
        let path = match id {
            CustomStorage::System => self.root.join("bis/user/CustomStorage0"),
            CustomStorage::SdCard => self.root.join("sdcard/Nintendo/CustomStorage0"),
        };
        let fs: Arc<dyn FileSystem> = Arc::new(HostFileSystem::open(path, true)?);
        if matches!(id, CustomStorage::SdCard) {
            self.encrypted(fs, 2)
        } else {
            Ok(fs)
        }
    }
    pub fn content(&self, id: ContentStorage) -> Result<Arc<dyn FileSystem>> {
        let path = match id {
            ContentStorage::System => self.root.join("bis/system/Contents"),
            ContentStorage::User => self.root.join("bis/user/Contents"),
            ContentStorage::SdCard => self.root.join("sdcard/Nintendo/Contents"),
        };
        let fs: Arc<dyn FileSystem> = Arc::new(HostFileSystem::open(path, true)?);
        if matches!(id, ContentStorage::SdCard) {
            self.encrypted(fs, 1)
        } else {
            Ok(fs)
        }
    }
    pub fn sd_inserted(&self) -> bool {
        true
    }
    pub fn encrypted(&self, fs: Arc<dyn FileSystem>, key_id: u32) -> Result<Arc<dyn FileSystem>> {
        if key_id > 2 {
            Err(FsError::INVALID_ARGUMENT)
        } else {
            Ok(fs)
        }
    }
    pub fn save_root(&self, space: u8) -> Result<PathBuf> {
        let base = match space {
            0 => self.root.join("bis/system"),
            1 | 3 => self.root.join("bis/user"),
            2 | 4 => self.root.join("sdcard/Nintendo"),
            101 => self.root.join("bis/safe"),
            _ => return Err(FsError::INVALID_ARGUMENT),
        };
        let out = base.join(if space == 3 { "temp" } else { "save" });
        create_save_root(&out)?;
        Ok(out)
    }
}

/// Makes `root` a directory, with its parents. Something other than a directory
/// in its place, or in place of a folder above it, leaves the save space
/// unavailable: the result is "path not found".
pub(crate) fn create_save_root(root: &Path) -> Result<()> {
    match std::fs::create_dir_all(root) {
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(FsError::PATH_NOT_FOUND)
        }
        result => Ok(result?),
    }
}
