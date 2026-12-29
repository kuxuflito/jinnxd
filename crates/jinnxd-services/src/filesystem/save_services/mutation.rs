use super::super::wire::{input, memory};
use super::*;
impl SaveServices {
    pub(super) fn mutate(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let command = context.command_id;
        let first = if command == 24 {
            0
        } else {
            u64_at(context, 0)?
        };
        let id = if matches!(command, 25 | 32) {
            u64_at(context, 8)?
        } else {
            first
        };
        let attribute = if command == 28 {
            Some(attribute_at(context, 8)?)
        } else {
            None
        };
        let sizes = if command == 32 {
            Some((u64_at(context, 16)? as i64, u64_at(context, 24)? as i64))
        } else {
            None
        };
        let ids = if command == 24 {
            Some(memory(context, input(context)?)?)
        } else {
            None
        };
        let _base = self.enter()?;
        if let Some(bytes) = ids {
            if !self.program.has((1 << 6) | (1 << 5))
                || !self.program.has((1 << 14) | (1 << 5) | (1 << 3))
            {
                return Ok(fs_error(FsError::fs(6400)));
            }
            if let Err(error) = self.repository.initialize_service_index(0) {
                return Ok(fs_error(error));
            }
            let ids = bytes
                .chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            return Ok(match self.repository.mark_for_deletion(&ids) {
                Ok(()) => ServiceReply::default(),
                Err(error) => fs_error(error),
            });
        }
        let space = if command == 21 { 0 } else { first as u8 };
        // The indexer's own save is not indexed and only the FS process may delete it.
        if matches!(command, 21 | 25) && id == 0x8000000000000000 {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let (attribute, value) = match if let Some(attribute) = attribute {
            self.entry_by_attribute(space, &attribute)
        } else {
            self.entry_by_id(space, id)
        } {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        let real_space = |space| if matches!(space, 100 | 101) { 0 } else { space };
        if matches!(command, 25 | 28) && real_space(value.space()) != real_space(space) {
            return Ok(fs_error(FsError::TARGET_NOT_FOUND));
        }
        let target_space = if matches!(space, 100 | 101) {
            space
        } else {
            value.space()
        };
        if let Some((data_size, journal_size)) = sizes {
            let access = match self.read_backend_extra(space, value.save_id(), attribute.kind()) {
                Ok(extra) => self.owner_access(extra.owner_id()),
                Err(FsError::TARGET_NOT_FOUND) => 0,
                Err(error) => return Ok(fs_error(error)),
            };
            let permitted = match space {
                0 | 2 | 100 | 101 => {
                    self.program.has((1 << 3) | (1 << 5))
                        && (access & 3 == 3 || self.program.has(1 << 5))
                }
                1 | 4 => {
                    attribute.program_id() != self.program.program_id && access & 1 == 0
                        || self.program.has((1 << 13) | (1 << 5) | (1 << 35))
                        || is_debug(&attribute) && self.program.has((1 << 25) | (1 << 62))
                }
                _ => return Ok(fs_error(FsError::fs(6082))),
            };
            if !permitted {
                return Ok(fs_error(FsError::fs(6400)));
            }
            return Ok(
                match self.repository.extend_directory(
                    space,
                    value.save_id(),
                    attribute.kind(),
                    data_size,
                    journal_size,
                    self.emulated_user_root(space),
                ) {
                    Ok(()) => ServiceReply::default(),
                    Err(error) => fs_error(error),
                },
            );
        }
        if attribute.kind() == 0 && !self.program.has((1 << 14) | (1 << 5) | (1 << 3)) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        if !self.program.has((1 << 6) | (1 << 5)) {
            let access =
                match self.read_backend_extra(target_space, value.save_id(), attribute.kind()) {
                    Ok(extra) => self.owner_access(extra.owner_id()),
                    Err(FsError::TARGET_NOT_FOUND) => 0,
                    Err(error) => return Ok(fs_error(error)),
                };
            if !self.program.has(1 << 35) || access & 2 == 0 {
                return Ok(fs_error(FsError::fs(6400)));
            }
        }
        Ok(
            match self.repository.delete(target_space, value.save_id()) {
                Ok(()) => ServiceReply::default(),
                Err(error) => fs_error(error),
            },
        )
    }
}
