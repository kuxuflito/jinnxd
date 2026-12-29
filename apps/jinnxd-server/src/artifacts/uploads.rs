use super::{Artifacts, CacheFile, Error, ObjectId, StagedObject};
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const UPLOAD_LIFETIME: Duration = Duration::from_secs(24 * 60 * 60);
const MAX_PENDING_BYTES: u64 = 16 << 30;
const MAX_PENDING_FILES: usize = 16_384;

#[derive(Clone, Copy)]
pub(crate) enum Contribution {
    Profile,
    Shader,
    Capture,
}

impl Contribution {
    pub(crate) fn max_upload_bytes(self) -> u64 {
        match self {
            Self::Capture => 8 << 20,
            Self::Profile | Self::Shader => 64 << 20,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::Shader => "shader",
            Self::Capture => "capture",
        }
    }
}

pub(crate) struct Uploads {
    directory: PathBuf,
    scope: ObjectId,
    // The pending quota and expiration sweep cover every release. Commits hold the same
    // lock so a sweep cannot remove their uploads before publication finishes.
    _lock: File,
}

impl Artifacts {
    pub(crate) fn upload_directory(&self) -> PathBuf {
        self.root.join("pending-contributions")
    }

    pub(crate) fn uploads(
        &self,
        kind: Contribution,
        release: &ObjectId,
        grant: &ObjectId,
    ) -> Result<Uploads, Error> {
        let directory = self.upload_directory();
        fs::create_dir_all(&directory)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.root.join("pending-contributions.lock"))?;
        lock.lock()?;
        Ok(Uploads {
            directory,
            scope: ObjectId::digest(format!("{}/{release}/{grant}", kind.name()).as_bytes()),
            _lock: lock,
        })
    }
}

impl Uploads {
    pub(super) fn path(&self, id: &ObjectId) -> PathBuf {
        self.directory.join(format!("{}-{id}", self.scope))
    }

    pub(crate) fn retain(&self, staged: StagedObject) -> Result<(), Error> {
        let now = SystemTime::now();
        let length = staged.object().length;
        let destination = self.path(&staged.object().id);
        let (files, bytes) = self.sweep(staged.path(), now)?;
        if !destination.try_exists()?
            && (files >= MAX_PENDING_FILES || bytes.saturating_add(length) > MAX_PENDING_BYTES)
        {
            return Err(Error::UploadsFull);
        }
        staged.publish(&destination)?;
        File::options()
            .write(true)
            .open(destination)?
            .set_modified(now)?;
        Ok(())
    }

    fn sweep(&self, staged: &Path, now: SystemTime) -> io::Result<(usize, u64)> {
        let mut files = 0;
        let mut bytes = 0u64;
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let path = entry.path();
            if path.as_path() == staged {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error),
            };
            if !metadata.is_file() {
                continue;
            }
            if now
                .duration_since(metadata.modified()?)
                .is_ok_and(|age| age >= UPLOAD_LIFETIME)
            {
                remove(&path)?;
            } else {
                files += 1;
                bytes = bytes.saturating_add(metadata.len());
            }
        }
        Ok((files, bytes))
    }

    pub(super) fn remove(&self, files: &[CacheFile]) -> Result<(), Error> {
        for file in files {
            remove(&self.path(&file.object.id))?;
        }
        Ok(())
    }
}

fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}
