use super::super::wire::{input, memory, output};
use super::*;
use jinnxd_filesystem::SaveValue;
use jinnxd_ipc::{BufferKind, BufferRange};

impl SaveServices {
    pub(super) fn entry_by_id(
        &self,
        space: u8,
        id: u64,
    ) -> jinnxd_filesystem::Result<(SaveAttribute, SaveValue)> {
        self.repository.initialize_service_index(space)?;
        self.repository.entry_by_id(space, id)
    }
    pub(super) fn entry_by_attribute(
        &self,
        space: u8,
        attribute: &SaveAttribute,
    ) -> jinnxd_filesystem::Result<(SaveAttribute, SaveValue)> {
        self.repository.initialize_service_index(space)?;
        self.repository.entry_by_attribute(space, attribute)
    }
    fn resolve_attribute(&self, mut attribute: SaveAttribute) -> SaveAttribute {
        if attribute.program_id() == 0 {
            attribute.0[..8].copy_from_slice(
                &self
                    .index_map
                    .save_data_owner(self.program.program_id)
                    .to_le_bytes(),
            );
        }
        attribute
    }
    pub(super) fn can_read_extra(
        &self,
        space: u8,
        attribute: &SaveAttribute,
        id: u64,
        mask: &ExtraData,
    ) -> jinnxd_filesystem::Result<bool> {
        let owner = self
            .read_backend_extra(space, id, attribute.kind())?
            .owner_id();
        let readable = self.owner_access(owner) & 1 != 0;
        let mut without_restore = mask.clone();
        without_restore.0[0x50] &= !16;
        let mut allowed = self.program.has((1 << 14) | (1 << 6) | (1 << 5));
        if without_restore.0 == [0; 512] {
            allowed |= readable;
        }
        if attribute.kind() == 0 {
            allowed |= readable;
        } else if attribute.program_id() == self.program.program_id || readable {
            allowed |= self.program.has(1 << 35)
                || is_debug(attribute) && self.program.has((1 << 25) | (1 << 62));
        }
        Ok(allowed)
    }
    fn can_write_extra(
        &self,
        space: u8,
        attribute: &SaveAttribute,
        id: u64,
        mask: &ExtraData,
    ) -> jinnxd_filesystem::Result<bool> {
        let flags = u32::from_le_bytes(mask.0[0x50..0x54].try_into().unwrap());
        if flags != 0 {
            let mut allowed = self.program.has((1 << 14) | (1 << 33) | (1 << 5));
            if attribute.kind() == 0 || flags & !16 == 0 {
                let owner = self
                    .read_backend_extra(space, id, attribute.kind())?
                    .owner_id();
                allowed |= self.owner_access(owner) & 2 != 0;
            }
            if !allowed {
                return Ok(false);
            }
        }
        if (mask.timestamp() != 0 || mask.commit_id() != 0) && !self.program.has(1 << 5) {
            return Ok(false);
        }
        let mut rest = mask.clone();
        rest.0[0x48..0x54].fill(0);
        rest.0[0x68..0x70].fill(0);
        // Require Full permission when no fields outside flags/timestamp/commit are masked.
        if rest.0 == [0; 512] && !self.program.has(0) {
            return Ok(false);
        }
        Ok(true)
    }
    pub(super) fn read_extra(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let command = context.command_id;
        let requested = if command == 58 {
            None
        } else {
            Some(u64_at(context, 0)? as u8)
        };
        let attribute = if matches!(command, 69 | 71) {
            Some(attribute_at(context, 8)?)
        } else {
            None
        };
        let id = if attribute.is_none() {
            Some(u64_at(context, if command == 58 { 0 } else { 8 })?)
        } else {
            None
        };
        let mask_bytes = if command == 71 {
            Some(memory(context, input(context)?)?)
        } else {
            None
        };
        let range = output(context)?;
        let bytes = memory(context, range)?;
        let _base = self.enter()?;
        let attribute = attribute.map(|attribute| self.resolve_attribute(attribute));
        if mask_bytes.as_ref().is_some_and(|mask| mask.len() != 512) || bytes.len() != 512 {
            return Ok(fs_error(FsError::INVALID_ARGUMENT));
        }
        let mask = mask_bytes.map_or_else(
            || ExtraData([0xff; 512]),
            |bytes| ExtraData(bytes.try_into().unwrap()),
        );
        let lookup_space =
            requested.unwrap_or_else(|| if id.unwrap() & (1 << 63) != 0 { 0 } else { 1 });
        let (attribute, value) = match if let Some(attribute) = attribute {
            self.entry_by_attribute(lookup_space, &attribute)
        } else {
            self.entry_by_id(lookup_space, id.unwrap())
        } {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        let space = requested.unwrap_or(value.space());
        match self.can_read_extra(space, &attribute, value.save_id(), &mask) {
            Ok(true) => {}
            Ok(false) => return Ok(fs_error(FsError::fs(6400))),
            Err(error) => return Ok(fs_error(error)),
        }
        let extra = match self.read_backend_extra(space, value.save_id(), attribute.kind()) {
            Ok(extra) => extra.masked(&mask),
            Err(error) => return Ok(fs_error(error)),
        };
        context
            .host
            .write(range.address, &extra.0)
            .map_err(ServiceFault::Host)?;
        Ok(ServiceReply::default())
    }
    pub(super) fn write_extra(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let space = u64_at(context, 0)? as u8;
        let attribute = if context.command_id == 70 {
            Some(attribute_at(context, 8)?)
        } else {
            None
        };
        let id = if attribute.is_none() {
            Some(u64_at(context, 8)?)
        } else {
            None
        };
        let bytes = memory(context, input(context)?)?;
        let mask_bytes = if context.command_id == 59 {
            None
        } else {
            Some(memory(context, send(context, 1)?)?)
        };
        let _base = self.enter()?;
        let attribute = attribute.map(|attribute| self.resolve_attribute(attribute));
        let early_entry = if let Some(attribute) = attribute {
            match self.entry_by_attribute(space, &attribute) {
                Ok(entry) => Some(entry),
                Err(error) => return Ok(fs_error(error)),
            }
        } else {
            None
        };
        if bytes.len() != 512 || mask_bytes.as_ref().is_some_and(|mask| mask.len() != 512) {
            return Ok(fs_error(FsError::INVALID_ARGUMENT));
        }
        let value = ExtraData(bytes.try_into().unwrap());
        let mask = if let Some(bytes) = mask_bytes {
            ExtraData(bytes.try_into().unwrap())
        } else {
            let mut mask = ExtraData::default();
            mask.0[0x50..0x54].fill(0xff);
            mask
        };
        let (attribute, entry) = match early_entry
            .map(Ok)
            .unwrap_or_else(|| self.entry_by_id(space, id.unwrap()))
        {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        match self.can_write_extra(space, &attribute, entry.save_id(), &mask) {
            Ok(true) => {}
            Ok(false) => return Ok(fs_error(FsError::fs(6400))),
            Err(error) => return Ok(fs_error(error)),
        }
        if self.emulated_user_root(space) {
            return Ok(ServiceReply::default());
        }
        Ok(
            match self.repository.write_extra_data(
                space,
                entry.save_id(),
                attribute.kind(),
                &value,
                &mask,
            ) {
                Ok(()) => ServiceReply::default(),
                Err(error) => fs_error(error),
            },
        )
    }
    pub(super) fn list_owners(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let start = u32_at(context, 0)? as i32;
        let count = u32_at(context, 4)? as i32;
        let program = u64_at(context, 8)?;
        let range = output(context)?;
        let bytes = memory(context, range)?;
        let _base = self.enter()?;
        if start < 0 {
            return Ok(fs_error(FsError::fs(6061)));
        }
        if count > 0 {
            if bytes.is_empty() {
                return Ok(fs_error(FsError::fs(6063)));
            }
            if bytes.len() / 8 < count as usize {
                return Ok(fs_error(FsError::fs(6062)));
            }
        }
        if !self.program.has((1 << 33) | (1 << 30) | (1 << 13)) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let Some(target) = self.registry.get_by_program_id(program) else {
            return Ok(fs_error(FsError::fs(6605)));
        };
        let count =
            usize::try_from(count).map_err(|_| native("negative save owner output slice"))?;
        let available = if count == 0 {
            target.save_owners().len()
        } else {
            target
                .save_owners()
                .len()
                .saturating_sub(start as usize)
                .min(count)
        };
        // HLE returns only this count; its local owner array is never copied back.
        Ok(ServiceReply {
            data: (available as i32).to_le_bytes().to_vec(),
            ..ServiceReply::default()
        })
    }
}
fn send(context: &RequestContext<'_>, index: usize) -> Result<BufferRange, ServiceFault> {
    let buffer = context
        .message
        .buffers(BufferKind::Send)
        .nth(index)
        .ok_or_else(|| native("missing save send buffer"))?;
    Ok(BufferRange {
        address: buffer.address,
        size: buffer.size,
    })
}
