use super::super::wire::{input, memory};
use super::*;

pub(super) struct Creation {
    pub(super) attribute: SaveAttribute,
    pub(super) size: i64,
    pub(super) journal: i64,
    pub(super) block: i64,
    pub(super) owner: u64,
    pub(super) flags: u32,
    pub(super) space: u8,
    pub(super) format: u8,
    pub(super) salted: bool,
    pub(super) meta: (u8, i32),
}
impl SaveServices {
    pub(super) fn create(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let command = context.command_id;
        let info = if command == 37 {
            let bytes = memory(context, input(context)?)?;
            let bytes = bytes
                .get(..512)
                .ok_or_else(|| native("truncated save creation info2"))?;
            Creation {
                attribute: SaveAttribute(bytes[8..72].try_into().unwrap()),
                size: i64_at(bytes, 72),
                journal: i64_at(bytes, 80),
                block: i64_at(bytes, 88),
                owner: i64_at(bytes, 96) as u64,
                flags: u32::from_le_bytes(bytes[104..108].try_into().unwrap()),
                space: bytes[108],
                format: bytes[109],
                salted: bytes[112] != 0,
                meta: (
                    bytes[148],
                    i32::from_le_bytes(bytes[152..156].try_into().unwrap()),
                ),
            }
        } else {
            let length = match command {
                23 => 128,
                35 => 176,
                _ => 144,
            };
            let bytes = context
                .data
                .get(..length)
                .ok_or_else(|| native("truncated save creation structs"))?;
            Creation {
                attribute: SaveAttribute(bytes[..64].try_into().unwrap()),
                size: i64_at(bytes, 64),
                journal: i64_at(bytes, 72),
                block: i64_at(bytes, 80),
                owner: i64_at(bytes, 88) as u64,
                flags: u32::from_le_bytes(bytes[96..100].try_into().unwrap()),
                space: bytes[100],
                format: 0,
                salted: command == 35,
                meta: if command == 23 {
                    (0, 0)
                } else {
                    (
                        bytes[132],
                        i32::from_le_bytes(bytes[128..132].try_into().unwrap()),
                    )
                },
            }
        };
        let _base = self.enter()?;
        Ok(match self.create_from(command, info)? {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        })
    }
    /// Applies the creation policy for one parsed request. FS results are the
    /// inner error; native errors are faults.
    pub(super) fn create_from(
        &self,
        command: u32,
        mut info: Creation,
    ) -> Result<jinnxd_filesystem::Result<()>, ServiceFault> {
        if command == 23 {
            if info.attribute.static_id() & (1 << 63) == 0 {
                return Ok(Err(FsError::INVALID_ARGUMENT));
            }
            if info.owner == 0 {
                info.owner = self.program.program_id;
            }
            if !self.can_create(&info.attribute, info.owner) {
                return Ok(Err(FsError::fs(6400)));
            }
        }
        if command != 37 {
            if info.attribute.kind() > 5 {
                return Err(native("unsupported save journaling type"));
            }
            info.format = u8::from(info.attribute.kind() == 4);
            // Make validates the copied Attribute.Reserved field, not its tail padding.
            if info.size < 0
                || info.journal < 0
                || info.block < 0
                || !valid_space(info.space)
                || info.attribute.0[33] > 1
                || info.attribute.0[36..60].iter().any(|&byte| byte != 0)
            {
                return Ok(Err(FsError::INVALID_ARGUMENT));
            }
        }
        // Actual application parsing masks Full, the sole hash-salt grant.
        if info.salted {
            return Ok(Err(FsError::fs(6400)));
        }
        if command == 37 && info.attribute.kind() > 5 {
            // Reject an unsupported save kind before applying system-save policy.
            return Err(native("unsupported save type in creation policy"));
        }
        if command != 23 && !self.can_create(&info.attribute, info.owner) {
            return Ok(Err(FsError::fs(6400)));
        }
        if info.attribute.static_id() != 0x8000000000000000
            && let Err(error) = self.repository.initialize_service_index(info.space)
        {
            return Ok(Err(error));
        }
        if is_debug(&info.attribute) && command != 23 {
            let reference = self.index_map.save_data_owner(self.program.program_id);
            if info.attribute.program_id() == 0 {
                info.attribute.0[..8].copy_from_slice(&reference.to_le_bytes());
            }
            if info.owner == 0 {
                info.owner = reference;
            }
        }
        Ok(self.store(&info))
    }
    /// Creates the save `open` found missing when the opener could mount it:
    /// sized as control data that sizes nothing, owned by the save's program,
    /// with a thumbnail for account and device saves as `EnsureSaveData` creates.
    pub(super) fn create_missing(
        &self,
        space: u8,
        attribute: SaveAttribute,
    ) -> jinnxd_filesystem::Result<()> {
        let owner = attribute.program_id();
        if !self.can_mount(owner) {
            return Err(FsError::TARGET_NOT_FOUND);
        }
        let kind = attribute.kind();
        let temporary = kind == TEMPORARY;
        self.store(&Creation {
            attribute,
            size: SUFFICIENT_SAVE_SIZE,
            journal: if temporary { 0 } else { SUFFICIENT_SAVE_SIZE },
            block: BLOCK_SIZE,
            owner,
            flags: 0,
            space,
            format: u8::from(temporary),
            salted: false,
            meta: if matches!(kind, ACCOUNT | DEVICE) {
                (1, THUMBNAIL_META_SIZE)
            } else {
                (0, 0)
            },
        })
    }
    fn store(&self, info: &Creation) -> jinnxd_filesystem::Result<()> {
        let mut extra = ExtraData::default();
        extra.0[..64].copy_from_slice(&info.attribute.0);
        extra.0[0x40..0x48].copy_from_slice(&info.owner.to_le_bytes());
        extra.0[0x50..0x54].copy_from_slice(&info.flags.to_le_bytes());
        extra.0[0x54] = info.format;
        extra.set_data_size(info.size);
        extra.set_journal_size(info.journal);
        let meta = (info.meta.0 != 0).then_some((u32::from(info.meta.0), i64::from(info.meta.1)));
        self.repository
            .create_with_meta(
                info.space,
                info.attribute,
                extra,
                meta,
                self.emulated_user_root(info.space),
            )
            .map(|_| ())
    }
}
fn i64_at(bytes: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
