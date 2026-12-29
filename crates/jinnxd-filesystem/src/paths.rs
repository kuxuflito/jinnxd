use crate::*;
use std::path::{Component, Path, PathBuf};
/// VFS content aliases and lexical Switch/host path conversion. The prefix
/// check follows host symlinks and is not a confinement boundary.
pub struct ContentPaths {
    base: PathBuf,
}
impl ContentPaths {
    pub fn new(base: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            base: HostFileSystem::open(base, true)?.root().to_owned(),
        })
    }
    fn alias(&self, name: &str) -> PathBuf {
        self.base.join(match name {
            "@Sdcard" => "sdcard",
            "@User" => "bis/user",
            "@System" => "bis/system",
            "@SdCardContent" => "sdcard/Nintendo/Contents",
            "@UserContent" => "bis/user/Contents",
            "@SystemContent" => "bis/system/Contents",
            other => other,
        })
    }
    pub fn to_host(&self, switch_path: &str) -> Result<Option<PathBuf>> {
        let parts: Vec<_> = switch_path.split(':').collect();
        if parts.len() != 2 {
            return Ok(None);
        }
        let base = self.alias(parts[0]);
        std::fs::create_dir_all(&base)?;
        let file = if let Some(file) = parts[1].strip_prefix("//") {
            file
        } else if let Some(file) = parts[1].strip_prefix('/') {
            file
        } else {
            return Ok(None);
        };
        let full = lexical_full(&base.join(file));
        if full
            .as_os_str()
            .to_string_lossy()
            .starts_with(self.base.as_os_str().to_string_lossy().as_ref())
        {
            Ok(Some(full))
        } else {
            Ok(None)
        }
    }
}
pub(crate) fn lexical_full(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}
