use super::super::wire::{input, memory, output};
use super::*;
use jinnxd_filesystem::{DirectoryMode, EntryType, HostFailure, HostFileSystem};

impl SaveServices {
    pub(super) fn maintain(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        if context.command_id == 1100 {
            // HLE copies the signing key before dereferencing the base proxy.
            let _key = memory(context, input(context)?)?;
            let _base = self.enter()?;
            // This operation requires Full, removed by the application parser.
            return Ok(fs_error(FsError::fs(6400)));
        }
        if context.command_id == 612 {
            let space = *context
                .data
                .first()
                .ok_or_else(|| native("truncated save space ID"))?;
            let _base = self.enter()?;
            // This overload uses an empty root rather than the session's debug
            // root, and has no application save permission check.
            let result = self
                .storage
                .save_root(space)
                .and_then(|root| HostFileSystem::open(root, true))
                .and_then(|root| root.free_space("/"));
            return Ok(match result {
                Ok(size) => ServiceReply {
                    data: size.to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                },
                Err(error) => fs_error(error),
            });
        }
        let explicit_space = matches!(context.command_id, 613 | 614 | 1110);
        let space = if explicit_space {
            u64_at(context, 0)? as u8
        } else {
            0
        };
        let id = u64_at(context, if explicit_space { 8 } else { 0 })?;
        let offset = if context.command_id == 1110 {
            u64_at(context, 16)? as i64
        } else {
            0
        };
        let verify = matches!(context.command_id, 602 | 613);
        let mut work = if verify {
            // Verification reads a private array and never writes it
            // back to the HLE receive region, including on failure.
            memory(context, output(context)?)?
        } else {
            Vec::new()
        };
        let _base = self.enter()?;
        let permission = if verify {
            (1 << 6) | (1 << 5)
        } else {
            (1 << 24) | (1 << 62)
        };
        if !self.program.has(permission) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let result = if verify {
            let result = self.verify(space, id, &mut work);
            // Clear the work array after verification, including on failure.
            work.fill(0);
            result
        } else {
            self.corrupt(space, id, offset).and_then(|()| {
                if context.command_id == 1110 {
                    Ok(())
                } else {
                    // The non-offset overload invokes the service twice, so
                    // repeat its lookup and secondary permission check. The
                    // initial grant comes from the immutable captured program.
                    self.corrupt(space, id, 0x4000)
                }
            })
        };
        Ok(match result {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        })
    }

    fn verify(&self, space: u8, id: u64, work: &mut [u8]) -> jinnxd_filesystem::Result<()> {
        let (attribute, value) = self.entry_by_id(space, id)?;
        if self.emulated_user_root(value.space()) {
            return Err(FsError::HostFailure(HostFailure::UnimplementedSaveRoot));
        }
        let root = HostFileSystem::open(self.repository.save_root(value.space())?, true)?;
        let path = format!("/{id:016x}");
        match root.entry_type(&path) {
            Ok(EntryType::Directory) => {}
            Ok(EntryType::File) => {
                let file = root.open_file(&path, OpenMode::READ_WRITE)?;
                file.size()?;
                // Image header verification is unimplemented; a raw file
                // cannot be verified as a directory save.
                return Err(FsError::HostFailure(HostFailure::UnimplementedSaveImage));
            }
            Err(FsError::PATH_NOT_FOUND) => return Err(FsError::TARGET_NOT_FOUND),
            Err(error) => return Err(error),
        }
        // Verification bypasses the service's index state/open permission gate
        // and opens the actual filesystem recorded in the shared index value.
        let save = self
            .repository
            .open_id(value.space(), id, attribute.kind(), false)?;
        verify_directory(&save, "/", work)
    }

    fn corrupt(&self, space: u8, id: u64, offset: i64) -> jinnxd_filesystem::Result<()> {
        let (_, value) = self.entry_by_id(space, id)?;
        if !matches!(value.space(), 1 | 4) && !self.program.has((1 << 24) | (1 << 6) | (1 << 5)) {
            return Err(FsError::fs(6400));
        }
        // Corruption uses the physical root even for emulated saves.
        let root = HostFileSystem::open(self.repository.save_root(value.space())?, true)?;
        let path = format!("/{id:016x}");
        if root.entry_type(&path)? != EntryType::File {
            return Err(FsError::fs(6000));
        }
        let file = match root.open_file(&path, OpenMode::WRITE) {
            Ok(file) => file,
            Err(FsError::Horizon(_)) => {
                // A filesystem result leaves no file owner, reported as a closed
                // stream. Host failures propagate from opening the file.
                return Err(FsError::CLOSED_STREAM);
            }
            Err(error) => return Err(error),
        };
        for position in (0..0x4000).step_by(0x200) {
            file.write(offset.wrapping_add(position), &[0xaa; 0x200], false)?;
        }
        file.flush()
    }
}

fn verify_directory(
    filesystem: &dyn FileSystem,
    path: &str,
    work: &mut [u8],
) -> jinnxd_filesystem::Result<()> {
    let mut directory = filesystem.open_directory(path, DirectoryMode::ALL)?;
    while let Some(entry) = directory.read(1)?.pop() {
        let name = std::str::from_utf8(&entry.name).map_err(|_| FsError::INVALID_PATH)?;
        let child = format!("{}/{name}", path.trim_end_matches('/'));
        match entry.kind {
            EntryType::Directory => verify_directory(filesystem, &child, work)?,
            EntryType::File => {
                let file = filesystem.open_file(&child, OpenMode::READ)?;
                let mut offset = 0i64;
                loop {
                    let count = file.read(offset, work)?;
                    if work.is_empty() {
                        // An empty work buffer cannot advance the read loop. Perform
                        // the first read to propagate its errors, then fault
                        // rather than occupy the host worker indefinitely.
                        return Err(FsError::HostFailure(
                            HostFailure::NonterminatingSaveVerification,
                        ));
                    }
                    if count < work.len() {
                        break;
                    }
                    offset = offset.wrapping_add(count as i64);
                }
            }
        }
    }
    Ok(())
}
