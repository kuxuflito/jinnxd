use super::super::wire::{finish, output};
use super::*;
use jinnxd_filesystem::{SaveIndexReader, SaveValue};
use jinnxd_ipc::{CommandSpec, Protocol, Service};
use jinnxd_kernel::service_host::ReceivingWritableRegion;
use std::sync::Mutex;

struct SaveReader {
    owner: Mutex<Option<ReaderOwner>>,
    filter: Option<Filter>,
}
enum ReaderOwner {
    Persistent(SaveIndexReader),
    Temporary(Option<(SaveAttribute, SaveValue)>),
}
impl ReaderOwner {
    fn read_with(
        &mut self,
        max: usize,
        mut publish: impl FnMut(SaveAttribute, SaveValue) -> bool,
    ) -> jinnxd_filesystem::Result<usize> {
        match self {
            Self::Persistent(reader) => reader.read_with(max, publish),
            Self::Temporary(row) => {
                if max == 0 {
                    return Ok(0);
                }
                if let Some((attribute, value)) = *row
                    && publish(attribute, value)
                {
                    *row = None;
                    return Ok(1);
                }
                Ok(0)
            }
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Filter {
    space: u8,
    flags: [u8; 5],
    rank: u8,
    attribute: SaveAttribute,
}
impl Filter {
    /// Builds a filter with a required program and save type, and optional user and index.
    pub(super) fn application(
        space: u8,
        program: u64,
        kind: u8,
        user: Option<[u64; 2]>,
        index: Option<u16>,
    ) -> Self {
        Self {
            space: real_space(space),
            flags: [1, 1, u8::from(user.is_some()), 0, u8::from(index.is_some())],
            rank: 0,
            attribute: SaveAttribute::new(
                program,
                user.unwrap_or_default(),
                0,
                kind,
                0,
                index.unwrap_or_default(),
            ),
        }
    }
    fn matches(&self, attribute: SaveAttribute, value: SaveValue) -> bool {
        real_space(value.space()) == self.space
            && (self.flags[0] == 0 || attribute.program_id() == self.attribute.program_id())
            && (self.flags[1] == 0 || attribute.kind() == self.attribute.kind())
            && (self.flags[2] == 0 || attribute.0[8..24] == self.attribute.0[8..24])
            && (self.flags[3] == 0 || value.save_id() == self.attribute.static_id())
            && (self.flags[4] == 0 || attribute.0[34..36] == self.attribute.0[34..36])
            && (self.rank & 1 != 0 || attribute.0[33] != 1)
    }
}
fn real_space(space: u8) -> u8 {
    if matches!(space, 100 | 101) { 0 } else { space }
}
fn filter_at(context: &RequestContext<'_>, space: u8) -> Result<Filter, ServiceFault> {
    let bytes = context
        .data
        .get(8..80)
        .ok_or_else(|| native("truncated save filter"))?;
    Ok(Filter {
        space: real_space(space),
        flags: bytes[..5].try_into().unwrap(),
        rank: bytes[5],
        attribute: SaveAttribute(bytes[8..72].try_into().unwrap()),
    })
}
fn acquire_output(context: &RequestContext<'_>) -> Result<ReceivingWritableRegion, ServiceFault> {
    let range = output(context)?;
    // The HLE handler casts the size to a signed integer before acquiring the region.
    let size = range.size as i32;
    if size < 0 {
        return Err(native("negative save reader receive span"));
    }
    crate::receiving_host(context.host)?.acquire_writable_region(range.address, size as usize)
}
impl SaveServices {
    fn reader_access(&self, space: u8) -> jinnxd_filesystem::Result<()> {
        let mask = match space {
            0 | 2 | 100 | 101 => (1 << 14) | (1 << 5),
            1 | 3 | 4 => (1 << 6) | (1 << 5),
            _ => return Err(FsError::fs(6082)),
        };
        if self.program.has(mask) {
            Ok(())
        } else {
            Err(FsError::fs(6400))
        }
    }
    fn reader_owner(&self, space: u8) -> jinnxd_filesystem::Result<ReaderOwner> {
        self.repository.initialize_service_index(space)?;
        if space == 3 {
            let row = self.repository.list(space)?.into_iter().next().map(
                |(mut attribute, mut value)| {
                    // The Lite reader snapshots one row and omits Rank, Index and State.
                    attribute.0[33..36].fill(0);
                    value.0[25] = 0;
                    (attribute, value)
                },
            );
            Ok(ReaderOwner::Temporary(row))
        } else {
            self.repository
                .open_index_reader(space)
                .map(ReaderOwner::Persistent)
        }
    }
    pub(super) fn cache_reader(&self) -> Result<ServiceReply, ServiceFault> {
        let _base = self.enter()?;
        let program = self.index_map.save_data_owner(self.program.program_id);
        let space = match self.cache_space(program) {
            Ok(space) => space,
            Err(FsError::TARGET_NOT_FOUND) => 1,
            Err(error) => return Ok(fs_error(error)),
        };
        let owner = match self.reader_owner(space) {
            Ok(owner) => owner,
            Err(error) => return Ok(fs_error(error)),
        };
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(SaveReader {
                owner: Mutex::new(Some(owner)),
                filter: Some(Filter {
                    space,
                    flags: [1, 1, 0, 0, 0],
                    rank: 0,
                    attribute: SaveAttribute::new(program, [0, 0], 0, 5, 0, 0),
                }),
            }))],
            ..ServiceReply::default()
        })
    }

    pub(super) fn open_reader(
        &self,
        context: &RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let space = if context.command_id == 60 {
            0
        } else {
            *context
                .data
                .first()
                .ok_or_else(|| native("truncated save reader space"))?
        };
        let filter = if context.command_id == 68 {
            Some(filter_at(context, space)?)
        } else if context.command_id != 60 {
            Some(Filter {
                space: real_space(space),
                flags: [0; 5],
                rank: 0,
                attribute: SaveAttribute([0; 64]),
            })
        } else {
            None
        };
        let _base = self.enter()?;
        if context.command_id == 60 && !self.program.has((1 << 6) | (1 << 5))
            || context.command_id == 68 && !self.program.has(1 << 6)
        {
            return Ok(fs_error(FsError::fs(6400)));
        }
        if let Err(error) = self.reader_access(space) {
            return Ok(fs_error(error));
        }
        let owner = match self.reader_owner(space) {
            Ok(owner) => owner,
            Err(error) => return Ok(fs_error(error)),
        };
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(SaveReader {
                owner: Mutex::new(Some(owner)),
                filter,
            }))],
            ..ServiceReply::default()
        })
    }
    pub(super) fn find_filter(
        &self,
        context: &RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let space = u64_at(context, 0)? as u8;
        let mut filter = filter_at(context, space)?;
        let mut region = acquire_output(context)?;
        let result = (|| {
            let _base = self.enter()?;
            if region.size() != 96 {
                return Ok(fs_error(FsError::INVALID_ARGUMENT));
            }
            let mut owner = match self.filter_owner(space, &mut filter) {
                Ok(owner) => owner,
                Err(error) => return Ok(fs_error(error)),
            };
            let mut reply = publish_rows(&mut owner, Some(filter), &mut region, 1);
            if reply.result != 0 {
                reply.data.clear();
            }
            Ok(reply)
        })();
        // Commit the region on both filesystem results and native faults.
        region.commit()?;
        result
    }
}
impl SaveServices {
    /// Applies filter access policy and substitutes the save owner.
    fn filter_owner(
        &self,
        space: u8,
        filter: &mut Filter,
    ) -> jinnxd_filesystem::Result<ReaderOwner> {
        match self.reader_access(space) {
            Ok(()) => {}
            Err(FsError::Horizon(result)) if result == 2 | (6400 << 9) => {
                if filter.attribute.program_id() == self.program.program_id
                    && !self.program.has(1 << 35)
                    && !(is_debug(&filter.attribute) && self.program.has((1 << 25) | (1 << 62)))
                {
                    return Err(FsError::fs(6400));
                }
            }
            Err(error) => return Err(error),
        }
        if filter.attribute.program_id() == 0 {
            filter.attribute.0[..8].copy_from_slice(
                &self
                    .index_map
                    .save_data_owner(self.program.program_id)
                    .to_le_bytes(),
            );
        }
        self.reader_owner(space)
    }
    /// Finds the first matching row for an in-process client, if any.
    pub(super) fn find_first(
        &self,
        space: u8,
        mut filter: Filter,
    ) -> Result<jinnxd_filesystem::Result<Option<(SaveAttribute, SaveValue)>>, ServiceFault> {
        let _base = self.enter()?;
        let mut owner = match self.filter_owner(space, &mut filter) {
            Ok(owner) => owner,
            Err(error) => return Ok(Err(error)),
        };
        let mut found = None;
        loop {
            match owner.read_with(1, |attribute, value| {
                if filter.matches(attribute, value) {
                    found = Some((attribute, value));
                }
                true
            }) {
                Ok(0) => return Ok(Ok(None)),
                Ok(_) if found.is_some() => return Ok(Ok(found)),
                Ok(_) => {}
                Err(error) => return Ok(Err(error)),
            }
        }
    }
}
fn publish_rows(
    owner: &mut ReaderOwner,
    filter: Option<Filter>,
    region: &mut ReceivingWritableRegion,
    capacity: usize,
) -> ServiceReply {
    let mut count = 0;
    let mut write_fault = None;
    let mut publish = |attribute, value, count: &mut usize| {
        if filter.is_none_or(|filter| filter.matches(attribute, value)) {
            let mut bytes = [0; 96];
            write_info(&mut bytes, attribute, value);
            if let Err(error) = region.write(*count * 96, &bytes) {
                write_fault = Some(error);
                return false;
            }
            *count += 1;
        }
        true
    };
    let result = if filter.is_some() {
        // The filter locks the underlying reader separately for each consumed row.
        let mut result = Ok(());
        while count < capacity {
            match owner.read_with(1, |attribute, value| publish(attribute, value, &mut count)) {
                Ok(0) => break,
                Ok(_) => {}
                Err(error) => {
                    result = Err(error);
                    break;
                }
            }
        }
        result
    } else {
        owner
            .read_with(capacity, |attribute, value| {
                publish(attribute, value, &mut count)
            })
            .map(|_| ())
    };
    let mut reply = if let Some(fault) = write_fault {
        ServiceReply {
            fault: Some(fault),
            ..ServiceReply::default()
        }
    } else {
        match result {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        }
    };
    reply.data = (count as i64).to_le_bytes().to_vec();
    reply
}
impl SaveReader {
    fn read(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut region = acquire_output(context)?;
        let result = (|| {
            let mut owner = self.owner.lock().unwrap();
            let owner = owner
                .as_mut()
                .ok_or_else(|| native("closed save info reader"))?;
            let capacity = region.size() / 96;
            Ok(publish_rows(owner, self.filter, &mut region, capacity))
        })();
        region.commit()?;
        result
    }
}
impl Service for SaveReader {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.read(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.owner.lock().unwrap().take();
        Ok(())
    }
}
fn write_info(bytes: &mut [u8], attribute: SaveAttribute, value: SaveValue) {
    bytes.fill(0);
    bytes[..8].copy_from_slice(&value.save_id().to_le_bytes());
    bytes[8] = real_space(value.space());
    bytes[9] = attribute.kind();
    bytes[16..32].copy_from_slice(&attribute.0[8..24]);
    bytes[32..40].copy_from_slice(&attribute.0[24..32]);
    bytes[40..48].copy_from_slice(&attribute.0[..8]);
    bytes[48..56].copy_from_slice(&value.0[8..16]);
    bytes[56..58].copy_from_slice(&attribute.0[34..36]);
    bytes[58] = attribute.0[33];
    bytes[59] = value.state();
}
