use super::FileSystemService;
use super::wire::{fs_error, native, u32_at, u64_at};
use super::{FsProgramIndexMap, FsProgramInfo, FsProgramRegistry};
use jinnxd_content::nacp::SUFFICIENT_SAVE_SIZE;
use jinnxd_filesystem::{ExtraData, FileSystem, FsError, OpenMode, SaveAttribute, SaveRepository};
use jinnxd_ipc::{RequestContext, ServiceFault, ServiceReply};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
mod application;
mod cache;
mod creation;
mod extra;
mod maintenance;
mod mounts;
mod multi_commit;
mod mutation;
mod query;
mod readers;
mod root;
pub use application::{ApplicationSaveData, CacheStorageTarget};
use mounts::{MountLease, MountedFileSystem};

const USER: u8 = 1;
const SD_USER: u8 = 4;
const ACCOUNT: u8 = 1;
const DEVICE: u8 = 3;
const TEMPORARY: u8 = 4;
const CACHE: u8 = 5;
const BLOCK_SIZE: i64 = 0x4000;
const THUMBNAIL_META_SIZE: i32 = 0x40060;

pub(super) struct SaveServices {
    repository: Arc<SaveRepository>,
    program: Arc<FsProgramInfo>,
    base: Arc<Mutex<Option<Arc<FsProgramInfo>>>>,
    index_map: Arc<FsProgramIndexMap>,
    registry: Arc<FsProgramRegistry>,
    mounts: Arc<AtomicUsize>,
    storage: Arc<jinnxd_filesystem::EmulatedStorage>,
    sd_accessible: Arc<AtomicBool>,
    debug_root: Mutex<bool>,
}
impl SaveServices {
    pub(super) fn new(
        repository: Arc<SaveRepository>,
        base: Arc<Mutex<Option<Arc<FsProgramInfo>>>>,
        index_map: Arc<FsProgramIndexMap>,
        registry: Arc<FsProgramRegistry>,
        storage: Arc<jinnxd_filesystem::EmulatedStorage>,
        sd_accessible: Arc<AtomicBool>,
    ) -> Self {
        let program = base.lock().unwrap().as_ref().unwrap().clone();
        Self {
            repository,
            program,
            base,
            index_map,
            registry,
            mounts: Arc::new(AtomicUsize::new(0)),
            storage,
            sd_accessible,
            debug_root: Mutex::new(false),
        }
    }
    pub(super) fn supports(command_id: u32) -> bool {
        matches!(
            command_id,
            21 | 22
                | 23
                | 24
                | 25
                | 28
                | 32
                | 33
                | 34
                | 35
                | 37
                | 51
                | 52
                | 53
                | 57
                | 58
                | 59
                | 60
                | 61
                | 62
                | 64
                | 65
                | 66
                | 67
                | 68
                | 69
                | 70
                | 71
                | 80
                | 84
                | 601
                | 602
                | 603
                | 604
                | 605
                | 612
                | 613
                | 614
                | 615
                | 616
                | 1001
                | 1002
                | 1003
                | 1013
                | 1100
                | 1110
                | 1200
        )
    }
    pub(super) fn dispatch(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        match context.command_id {
            22 | 23 | 35 | 37 => self.create(context),
            21 | 24 | 25 | 28 | 32 => self.mutate(context),
            33 | 34 => self.cache_command(context),
            51..=53 => self.open(context),
            57 | 58 | 69 | 71 => self.read_extra(context),
            59 | 66 | 70 => self.write_extra(context),
            60 | 61 | 68 => self.open_reader(context),
            62 => self.cache_reader(),
            67 => self.find_filter(context),
            80 => self.open_meta(context),
            84 => self.list_owners(context),
            64 | 65 | 601 | 604 | 605 | 615 | 616 | 1001 | 1003 => self.query(context),
            602 | 603 | 612 | 613 | 614 | 1100 | 1110 => self.maintain(context),
            1200 => self.open_multi_commit(),
            1002 | 1013 => self.root_command(context),
            _ => Err(native("save command is not implemented")),
        }
    }
    fn enter(&self) -> Result<Arc<FsProgramInfo>, ServiceFault> {
        self.base
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("disposed base filesystem proxy"))
    }

    fn open_meta(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let space = u32_at(context, 0)? as u8;
        let kind = u32_at(context, 4)? as u8;
        let attribute = attribute_at(context, 8)?;
        let _base = self.enter()?;
        if !self.program.has(1 << 17) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let (_, value) = match self.entry_by_attribute(space, &attribute) {
            Ok(entry) => entry,
            Err(error) => return Ok(fs_error(error)),
        };
        let directory = match self.repository.open_meta_directory(space, value.save_id()) {
            Ok(directory) => directory,
            Err(error) => return Ok(fs_error(error)),
        };
        let path = format!("/{kind:08x}.meta");
        if kind == 1 {
            // The native local provider reports path not found for a missing entry,
            // so the thumbnail is not created.
            if let Err(error) = directory.entry_type(&path) {
                return Ok(fs_error(error));
            }
            return Err(native("save transfer prohibiter is not implemented"));
        }
        // A filesystem result exports a file adapter without an open file.
        let object = match directory.open_file(&path, OpenMode::READ_WRITE) {
            Ok(file) => super::FileService::standalone(file),
            Err(FsError::Horizon(_)) => super::FileService::empty(),
            Err(error) => return Ok(fs_error(error)),
        };
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(object))],
            ..ServiceReply::default()
        })
    }

    fn owner_access(&self, owner: u64) -> u8 {
        if owner == self.program.program_id {
            3
        } else {
            self.program.save_access(owner)
        }
    }

    /// Whether the program mounts a save `owner` owns: either owner grant,
    /// even for a read-write mount, or full save access.
    fn can_mount(&self, owner: u64) -> bool {
        self.owner_access(owner) & 3 != 0 || self.program.has(1 << 5)
    }

    fn can_create(&self, attribute: &SaveAttribute, owner: u64) -> bool {
        if attribute.kind() == 0 {
            self.program.has((1 << 3) | (1 << 5))
                && (owner == self.program.program_id
                    || self.program.has(1 << 5)
                    || self.owner_access(owner) & 2 != 0)
        } else if is_debug(attribute) {
            self.program
                .has((1 << 13) | (1 << 5) | (1 << 25) | (1 << 62))
        } else {
            let own = (self.owner_access(owner) & 2 != 0
                && attribute.program_id()
                    == self.index_map.save_data_owner(self.program.program_id))
                || attribute.program_id() == owner;
            self.program.has((1 << 13) | (1 << 5)) || own && self.program.has(1 << 35)
        }
    }

    fn open(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut space = u64_at(context, 0)? as u8;
        let mut attribute = attribute_at(context, 8)?;
        let _base = self.enter()?;
        let system = context.command_id == 52;
        if system {
            if attribute.static_id() & (1 << 63) == 0 {
                return Ok(fs_error(FsError::INVALID_ARGUMENT));
            }
            if !self.program.has((1 << 3) | (1 << 5)) {
                return Ok(fs_error(FsError::fs(6400)));
            }
        } else if attribute.kind() == 3 && !self.program.has((1 << 18) | (1 << 5))
            || !system && is_debug(&attribute) && !self.program.has((1 << 25) | (1 << 62))
        {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let creates_missing = !system && creates_when_missing(space, &attribute);
        if !system && attribute.program_id() == 0 {
            if attribute.kind() > 5 {
                return Ok(fs_error(FsError::INVALID_ARGUMENT));
            }
            let reference = self.index_map.save_data_owner(self.program.program_id);
            attribute = SaveAttribute::new(
                reference,
                [
                    u64::from_le_bytes(attribute.0[8..16].try_into().unwrap()),
                    u64::from_le_bytes(attribute.0[16..24].try_into().unwrap()),
                ],
                attribute.static_id(),
                attribute.kind(),
                0,
                u16::from_le_bytes(attribute.0[34..36].try_into().unwrap()),
            );
        }
        if !system && attribute.kind() == CACHE {
            space = match self.cache_space(attribute.program_id()) {
                Ok(space) => space,
                // The new storage goes where `cache_space` looks first.
                Err(FsError::TARGET_NOT_FOUND) if self.sd_accessible.load(Ordering::Acquire) => {
                    SD_USER
                }
                Err(FsError::TARGET_NOT_FOUND) => USER,
                Err(error) => return Ok(fs_error(error)),
            };
        }
        let lease = if system {
            None
        } else {
            match MountLease::acquire(self.mounts.clone()) {
                Ok(lease) => Some(lease),
                Err(error) => return Ok(fs_error(error)),
            }
        };
        let reserved_indexer = attribute.static_id() == 0x8000000000000000;
        if !reserved_indexer && let Err(error) = self.repository.initialize_service_index(space) {
            return Ok(fs_error(error));
        }
        if creates_missing
            && let Err(FsError::TARGET_NOT_FOUND) =
                self.repository.entry_by_attribute(space, &attribute)
            && let Err(error) = self.create_missing(space, attribute)
        {
            return Ok(fs_error(error));
        }
        if self.emulated_user_root(space) {
            if !reserved_indexer {
                let (_, value) = match self.entry_by_attribute(space, &attribute) {
                    Ok(entry) => entry,
                    Err(error) => return Ok(fs_error(error)),
                };
                if value.space() != space {
                    return Ok(fs_error(FsError::TARGET_NOT_FOUND));
                }
                if value.state() == 4 {
                    return Ok(fs_error(FsError::fs(6906)));
                }
            }
            return Ok(fs_error(FsError::HostFailure(
                jinnxd_filesystem::HostFailure::UnimplementedSaveRoot,
            )));
        }
        let filesystem =
            match self
                .repository
                .open_filesystem(space, &attribute, context.command_id == 53)
            {
                Ok(filesystem) => filesystem,
                Err(error) => return Ok(fs_error(error)),
            };
        let save_id = if reserved_indexer {
            attribute.static_id()
        } else {
            let rows = match self.repository.list(space) {
                Ok(rows) => rows,
                Err(error) => return Ok(fs_error(error)),
            };
            rows.into_iter()
                .find(|(key, _)| *key == attribute)
                .ok_or_else(|| native("opened save lost its index entry"))?
                .1
                .save_id()
        };
        let extra = match self.read_backend_extra(space, save_id, attribute.kind()) {
            Ok(extra) => extra,
            Err(error) => return Ok(fs_error(error)),
        };
        // FS17 accepts either owner grant even when an RW mount was requested.
        if !self.can_mount(extra.owner_id()) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        let filesystem = if let Some(lease) = lease {
            Arc::new(MountedFileSystem::new(filesystem, lease))
                as Arc<dyn jinnxd_filesystem::FileSystem>
        } else {
            filesystem
        };
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(FileSystemService::new_save(filesystem)))],
            ..ServiceReply::default()
        })
    }
}

fn attribute_at(
    context: &RequestContext<'_>,
    offset: usize,
) -> Result<SaveAttribute, ServiceFault> {
    let bytes = context
        .data
        .get(offset..offset + 64)
        .ok_or_else(|| native("truncated save attribute"))?;
    Ok(SaveAttribute(bytes.try_into().unwrap()))
}
/// Whether opening a missing save creates it, as in the reference
/// implementations: temporary and cache storage in any space, and the
/// opening program's own account and device saves in the user space. The
/// attribute is the one the program sent, before its program is filled in.
fn creates_when_missing(space: u8, attribute: &SaveAttribute) -> bool {
    match attribute.kind() {
        TEMPORARY | CACHE => true,
        ACCOUNT | DEVICE => {
            space == USER && attribute.program_id() == 0 && attribute.static_id() == 0
        }
        _ => false,
    }
}
fn is_debug(attribute: &SaveAttribute) -> bool {
    attribute.kind() == 1 && attribute.0[8..24] == [0; 16]
}
fn valid_space(space: u8) -> bool {
    matches!(space, 0..=4 | 100 | 101)
}
