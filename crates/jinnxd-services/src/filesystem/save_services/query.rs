use super::*;
use jinnxd_filesystem::{EntryType, HostFileSystem};
use sha2::{Digest, Sha256};

impl SaveServices {
    pub(super) fn query(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        // Prepare all HLE scalars before accessing the captured base proxy.
        let first = if context.command_id == 1003 || context.command_id == 605 {
            0
        } else {
            u64_at(context, 0)?
        };
        let second = if matches!(context.command_id, 64 | 65 | 601 | 615 | 616 | 1001) {
            u64_at(context, 8)?
        } else {
            0
        };
        let _base = self.enter()?;
        match context.command_id {
            601 => {
                if (first as i64) < 0 || (second as i64) < 0 {
                    return Ok(fs_error(FsError::fs(6062)));
                }
                // The journal-integrity size query is a zero-size success stub.
                Ok(scalar(0))
            }
            1001 | 1003 => Ok(ServiceReply::default()),
            604 | 605 => {
                if context.command_id == 604 && (first as i64) < 0 {
                    return Ok(fs_error(FsError::fs(6062)));
                }
                if !self.program.has((1 << 23) | (1 << 62)) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                Err(native("padding file backend is not implemented"))
            }
            65 => Ok(fs_error(if second == 0x8000000000000000 {
                FsError::INVALID_ARGUMENT
            } else {
                FsError::NOT_IMPLEMENTED
            })),
            64 => {
                // Both internal-storage accessibility grants require Full,
                // which the actual application access parser removes.
                Ok(fs_error(FsError::fs(6400)))
            }
            615 => {
                if !self.program.has(1 << 30) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.internal_storage(first as u8, second)
            }
            616 => {
                if !self.program.has((1 << 33) | (1 << 5)) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                let space = first as u8;
                let (attribute, value) = match self.entry_by_id(space, second) {
                    Ok(entry) => entry,
                    Err(error) => return Ok(fs_error(error)),
                };
                match self.can_read_extra(
                    space,
                    &attribute,
                    value.save_id(),
                    &ExtraData([0xff; 512]),
                ) {
                    Ok(true) => {}
                    Ok(false) => return Ok(fs_error(FsError::fs(6400))),
                    Err(error) => return Ok(fs_error(error)),
                }
                let extra = match self.read_backend_extra(space, value.save_id(), attribute.kind())
                {
                    Ok(extra) => extra,
                    Err(error) => return Ok(fs_error(error)),
                };
                let commit = if extra.commit_id() == 0 {
                    let hash = Sha256::digest(extra.0);
                    i64::from_le_bytes(hash[..8].try_into().unwrap())
                } else {
                    extra.commit_id()
                };
                Ok(scalar(commit))
            }
            _ => unreachable!(),
        }
    }

    fn internal_storage(&self, space: u8, id: u64) -> Result<ServiceReply, ServiceFault> {
        let (_, value) = match self.entry_by_id(space, id) {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        let real_space = |space| if matches!(space, 100 | 101) { 0 } else { space };
        if real_space(value.space()) != real_space(space) {
            return Ok(fs_error(FsError::TARGET_NOT_FOUND));
        }
        if value.state() == 4 {
            return Ok(fs_error(FsError::fs(6906)));
        }
        if self.emulated_user_root(space) {
            return Ok(fs_error(FsError::HostFailure(
                jinnxd_filesystem::HostFailure::UnimplementedSaveRoot,
            )));
        }
        let root = match self
            .repository
            .save_root(space)
            .and_then(|root| HostFileSystem::open(root, true))
        {
            Ok(root) => root,
            Err(error) => return Ok(fs_error(error)),
        };
        let path = format!("/{:016x}", value.save_id());
        match root.entry_type(&path) {
            Ok(EntryType::Directory) => return Ok(fs_error(FsError::fs(4303))),
            Ok(EntryType::File) => {}
            Err(FsError::PATH_NOT_FOUND) => return Ok(fs_error(FsError::TARGET_NOT_FOUND)),
            Err(error) => return Ok(fs_error(error)),
        }
        let file = match root.open_file(&path, OpenMode::READ_WRITE) {
            Ok(file) => file,
            Err(error) => return Ok(fs_error(error)),
        };
        if let Err(error) = file.size() {
            return Ok(fs_error(error));
        }
        // Image initialization is unsupported; no internal-file sizes
        // can be summed.
        Err(native(
            "journal integrity save image initialization is not implemented",
        ))
    }
}
fn scalar(value: i64) -> ServiceReply {
    ServiceReply {
        data: value.to_le_bytes().to_vec(),
        ..ServiceReply::default()
    }
}
