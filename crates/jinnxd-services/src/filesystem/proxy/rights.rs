use super::super::windows_path::{is_windows_drive, windows_prefix_len};
use super::*;
use jinnxd_filesystem::{FileSystem, OpenMode};

pub(super) fn supports(id: u32) -> bool {
    matches!(id, 606 | 607 | 608 | 609 | 610 | 617 | 620)
}

impl FileSystemProxyService {
    pub(super) fn rights(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let id = context.command_id;
        let bytes = match id {
            606 => {
                u64_at(context, 0)?;
                u64_at(context, 8)?;
                Vec::new()
            }
            607 | 617 | 620 => {
                let size = if id == 607 { 32 } else { 16 };
                context
                    .data
                    .get(..size)
                    .ok_or_else(|| native("truncated rights request"))?;
                Vec::new()
            }
            609 | 610 => path(context, 0)?,
            _ => Vec::new(),
        };
        let authority = self.program.lock().unwrap();
        let program = authority
            .as_ref()
            .ok_or_else(|| native("disposed base filesystem proxy"))?;
        let permission = match id {
            607 | 608 | 617 => 1 << 28,
            620 => 1 << 11,
            _ => 1 << 27,
        };
        if !program.has(permission) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        match id {
            // Reject the unavailable resolver before storage validation or
            // content lookup.
            606 => Err(native("NCA location resolver is unavailable")),
            607 | 608 | 617 => Err(native("external key manager is not implemented")),
            // The configured encrypted filesystem creator is an identity wrapper;
            // no caller observes the seed through this implementation.
            620 => Ok(ServiceReply::default()),
            609 | 610 => {
                let normalized = match normalize_rights_path(&bytes) {
                    Ok(path) => path,
                    Err(error) => return Ok(fs_error(error)),
                };
                // The service checks the original Sf path, not its normalized form.
                if bytes.last().is_some_and(|byte| b"/\\".contains(byte)) {
                    return Ok(fs_error(FsError::fs(1002)));
                }
                Ok(match self.open_rights_reader(&normalized) {
                    Ok(reply) => reply,
                    Err(fault) => super::super::content_mounts::reply_fault(fault),
                })
            }
            _ => unreachable!(),
        }
    }

    fn open_rights_reader(&self, path: &str) -> Result<ServiceReply, ServiceFault> {
        let (filesystem, remaining, can_mount_nca) = self.rights_mount(path)?;
        if remaining.is_empty() {
            return Err(fs_fault(FsError::PATH_NOT_FOUND));
        }
        let remaining = remaining.strip_prefix(':').unwrap_or(remaining);
        if remaining.len() <= 4
            || ![b".nca", b".nsp"].iter().any(|extension| {
                remaining.as_bytes()[remaining.len() - 4..].eq_ignore_ascii_case(*extension)
            })
        {
            return Err(fs_fault(FsError::PATH_NOT_FOUND));
        }
        if let Some(end) =
            remaining
                .as_bytes()
                .windows(4)
                .enumerate()
                .find_map(|(offset, bytes)| {
                    (bytes.eq_ignore_ascii_case(b".nsp")
                        && (offset + 4 == remaining.len()
                            || remaining.as_bytes()[offset + 4] == b'/'))
                        .then_some(offset + 4)
                })
        {
            let package_path = fsa_path(&remaining[..end]).map_err(fs_fault)?;
            filesystem
                .open_file(&package_path, OpenMode::READ)
                .map_err(fs_fault)?;
            // No NSP root filesystem creator is configured.
            return Err(native("NSP root filesystem creator is unavailable"));
        }
        if !can_mount_nca {
            return Err(fs_fault(FsError::fs(5320)));
        }
        let file_path = fsa_path(remaining).map_err(fs_fault)?;
        filesystem
            .open_file(&file_path, OpenMode::READ)
            .map_err(fs_fault)?;
        Err(native("NCA reader initialization is not implemented"))
    }

    fn rights_mount<'a>(
        &self,
        path: &'a str,
    ) -> Result<(Arc<dyn FileSystem>, &'a str, bool), ServiceFault> {
        let mounts = [
            ("@SystemContent", Some(ContentStorage::System), None),
            ("@UserContent", Some(ContentStorage::User), None),
            ("@SdCardContent", Some(ContentStorage::SdCard), None),
            ("@CalibFile", None, Some(BisPartition::Calibration)),
            ("@Safe", None, Some(BisPartition::SafeMode)),
            ("@User", None, Some(BisPartition::User)),
            ("@System0", None, None),
            ("@System", None, Some(BisPartition::System)),
            ("@Sdcard", None, None),
        ];
        if let Some(gamecard) = path.strip_prefix("@Gc") {
            let bytes = gamecard.as_bytes();
            if !bytes.first().is_some_and(|byte| b"UNS".contains(byte))
                || bytes
                    .get(1..9)
                    .is_none_or(|bytes| !bytes.iter().all(u8::is_ascii_digit))
            {
                return Err(fs_fault(FsError::fs(6002)));
            }
            return Err(fs_fault(FsError::fs(2520)));
        }
        for (mount, content, bis) in mounts {
            if let Some(remaining) = path.strip_prefix(mount) {
                let can_mount_nca = content.is_some();
                let filesystem = if let Some(content) = content {
                    self.owner.storage.content(content)
                } else if let Some(bis) = bis {
                    self.owner.storage.bis(bis)
                } else if mount == "@System0" {
                    // The emulated BIS creator supports calibration through system partitions only.
                    return Err(fs_fault(FsError::INVALID_ARGUMENT));
                } else {
                    self.owner.storage.sd_card()
                }
                .map_err(fs_fault)?;
                return Ok((filesystem, remaining, can_mount_nca));
            }
        }
        if path.starts_with("@Host") {
            return Err(native("target manager filesystem is not implemented"));
        }
        if path.starts_with("@Local") {
            return Err(native("local filesystem creator is unavailable"));
        }
        // The registered update path starts empty, and Get does not populate its
        // output Path. Parsing that empty path fails before opening any storage.
        Err(fs_fault(FsError::PATH_NOT_FOUND))
    }
}

fn fs_fault(error: FsError) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn fsa_path(path: &str) -> jinnxd_filesystem::Result<String> {
    if path.starts_with('/') {
        if path.bytes().any(|byte| b":*?<>|".contains(&byte)) {
            return Err(FsError::fs(6004));
        }
        return Ok(path.to_owned());
    }
    if drive(path) || path.starts_with("\\\\") {
        return normalize_rights_path(path.as_bytes());
    }
    if path.bytes().any(|byte| b":*?<>|".contains(&byte)) {
        return Err(FsError::fs(6004));
    }
    // Fsa prefixes relative paths with './', retaining its distinct PFS lookup.
    Ok(format!(".{}", jinnxd_filesystem::normalize(path)?))
}

/// Rights paths allow a mount prefix and Windows paths before selecting a creator.
fn normalize_rights_path(bytes: &[u8]) -> jinnxd_filesystem::Result<String> {
    let path = std::str::from_utf8(bytes).map_err(|_| FsError::fs(6005))?;
    let mount_length = path
        .bytes()
        .take(16)
        .position(|byte| b":/\\".contains(&byte))
        .filter(|&offset| offset >= 2 && path.as_bytes()[offset] == b':')
        .map_or(0, |offset| offset + 1);
    let (mount, mut rest) = path.split_at(mount_length);
    if mount.bytes().any(|byte| b"*?<>|".contains(&byte)) {
        return Err(FsError::fs(6004));
    }
    if mount_length != 0
        && rest.starts_with('/')
        && (rest[1..].starts_with("\\\\") || drive(&rest[1..]))
    {
        rest = &rest[1..];
    }
    let prefix_length = windows_prefix_len(rest.as_bytes())?;
    let windows = prefix_length != 0;
    let prefix = if is_windows_drive(rest.as_bytes()) {
        rest[..prefix_length].to_owned()
    } else {
        rest[..prefix_length].replace('/', "\\")
    };
    let accepts_windows = windows || rest.starts_with("\\\\");
    rest = &rest[prefix_length..];
    if rest.is_empty() && windows {
        return Ok(format!("{mount}{prefix}/"));
    }
    // Allowing Windows paths also replaces backslashes in a basic rooted suffix.
    let suffix = rest.replace('\\', "/");
    if !suffix.starts_with('/') || (!accepts_windows && !rest.starts_with('/')) {
        return Err(FsError::fs(6005));
    }
    if suffix.bytes().any(|byte| b":*?<>|".contains(&byte)) {
        return Err(FsError::fs(6004));
    }
    let normalized = if windows {
        let mut parts = Vec::new();
        for part in suffix.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                _ => parts.push(part),
            }
        }
        format!("/{}", parts.join("/"))
    } else {
        jinnxd_filesystem::normalize(&suffix)?
    };
    Ok(format!("{mount}{prefix}{normalized}"))
}
fn drive(path: &str) -> bool {
    is_windows_drive(path.as_bytes())
}
