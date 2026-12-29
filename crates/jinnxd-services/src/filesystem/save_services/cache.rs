use super::*;
use jinnxd_filesystem::SaveValue;
use std::sync::atomic::Ordering;

impl SaveServices {
    pub(super) fn cache_space(&self, program: u64) -> jinnxd_filesystem::Result<u8> {
        let spaces: &[u8] = if self.sd_accessible.load(Ordering::Acquire) {
            &[4, 1]
        } else {
            &[1]
        };
        for &space in spaces {
            self.repository.initialize_service_index(space)?;
            if self.repository.list(space)?.iter().any(|(key, value)| {
                value.space() == space
                    && key.program_id() == program
                    && key.kind() == 5
                    && key.0[33] != 1
            }) {
                return Ok(space);
            }
        }
        Err(FsError::TARGET_NOT_FOUND)
    }

    fn find_cache(&self, index: u16) -> jinnxd_filesystem::Result<(u8, SaveAttribute, SaveValue)> {
        let program = self.index_map.save_data_owner(self.program.program_id);
        let space = self.cache_space(program)?;
        self.repository
            .list(space)?
            .into_iter()
            .find(|(key, value)| {
                value.space() == space
                    && key.program_id() == program
                    && key.kind() == 5
                    && key.0[33] != 1
                    && key.0[34..36] == index.to_le_bytes()
            })
            .map(|(key, value)| (space, key, value))
            .ok_or(FsError::TARGET_NOT_FOUND)
    }

    pub(super) fn cache_command(
        &self,
        context: &RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let index = u16::from_le_bytes(
            context
                .data
                .get(..2)
                .ok_or_else(|| native("truncated cache index"))?
                .try_into()
                .unwrap(),
        );
        let _base = self.enter()?;
        let (space, attribute, value) = match self.find_cache(index) {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        if context.command_id == 33 {
            // Deletion uses server privileges rather than calling-program permissions.
            return Ok(match self.repository.delete(space, value.save_id()) {
                Ok(()) => ServiceReply::default(),
                Err(error) => fs_error(error),
            });
        }
        // Read the backend directly, without the public extra-data read policy.
        let extra = match self.read_backend_extra(space, value.save_id(), attribute.kind()) {
            Ok(extra) => extra,
            Err(error) => return Ok(fs_error(error)),
        };
        let mut data = extra.data_size().to_le_bytes().to_vec();
        data.extend(extra.journal_size().to_le_bytes());
        Ok(ServiceReply {
            data,
            ..ServiceReply::default()
        })
    }
}
