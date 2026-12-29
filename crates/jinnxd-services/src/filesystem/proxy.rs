use super::save_services::SaveServices;
use super::wire::*;
use super::{ContentAccess, FileSystemService, FsProgramInfo, LoadedPrograms, StorageService};
use super::{FsProgramIndexMap, FsProgramRegistry, FsTime};
use jinnxd_content::GuestTarget;
use jinnxd_filesystem::{
    BisPartition, ContentStorage, CustomStorage, EmulatedStorage, FsError, ProcessRomFs,
    SaveRepository, Storage, SubdirectoryFileSystem,
};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering},
};

mod base_control;
mod control;
mod rights;

/// The optional host access logger receives FS text independently of guest LM packets.
pub type FsAccessLogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// The runtime mod owner supplies the replacement for a successfully opened AOC storage.
pub type RomFsMods =
    Arc<dyn Fn(u64, Arc<dyn Storage>) -> Result<Arc<dyn Storage>, ServiceFault> + Send + Sync>;

pub struct FsServices {
    time: Arc<FsTime>,
    storage: Arc<EmulatedStorage>,
    saves: Arc<SaveRepository>,
    content: Arc<ContentAccess>,
    romfs: Arc<ProcessRomFs>,
    programs: Arc<LoadedPrograms>,
    addons: Arc<Mutex<jinnxd_catalog::AddOnContentCatalog>>,
    romfs_mods: RomFsMods,
    application: Mutex<Option<Arc<FsProgramInfo>>>,
    registry: Arc<FsProgramRegistry>,
    index_map: Arc<FsProgramIndexMap>,
    next_client: AtomicU64,
    sd_accessible: Arc<AtomicBool>,
    access_log_mode: AtomicI32,
    access_log_sink: Option<FsAccessLogSink>,
    xc2_menu_fix: AtomicBool,
}
impl FsServices {
    pub fn new(
        time: Arc<FsTime>,
        saves: Arc<SaveRepository>,
        content: Arc<ContentAccess>,
        romfs: Arc<ProcessRomFs>,
        programs: Arc<LoadedPrograms>,
        addons: Arc<Mutex<jinnxd_catalog::AddOnContentCatalog>>,
        romfs_mods: RomFsMods,
    ) -> Self {
        let storage = saves.storage();
        Self {
            time,
            storage,
            saves,
            content,
            romfs,
            programs,
            addons,
            romfs_mods,
            application: Mutex::new(None),
            registry: Arc::new(FsProgramRegistry::default()),
            index_map: Arc::new(FsProgramIndexMap::default()),
            next_client: AtomicU64::new(1),
            sd_accessible: Arc::new(AtomicBool::new(true)),
            access_log_mode: AtomicI32::new(0),
            access_log_sink: None,
            xc2_menu_fix: AtomicBool::new(false),
        }
    }
    pub fn with_xc2_menu_fix(mut self, enabled: bool) -> Self {
        *self.xc2_menu_fix.get_mut() = enabled;
        self
    }
    pub fn set_xc2_menu_fix(&self, enabled: bool) {
        self.xc2_menu_fix.store(enabled, Ordering::Relaxed);
    }
    pub fn xc2_menu_fix(&self) -> bool {
        self.xc2_menu_fix.load(Ordering::Relaxed)
    }
    pub fn with_access_log_sink(mut self, sink: FsAccessLogSink) -> Self {
        self.access_log_sink = Some(sink);
        self
    }
    pub fn set_access_log_mode(&self, mode: u32) {
        self.access_log_mode.store(mode as i32, Ordering::Release);
    }
    pub fn initialize_application(
        &self,
        loaded: &jinnxd_catalog::LaunchContent,
    ) -> Result<(), ServiceFault> {
        let program = Arc::new(FsProgramInfo::from_loaded(loaded)?);
        self.registry
            .register(
                self.next_client.fetch_add(1, Ordering::Relaxed),
                program.clone(),
            )
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        *self.application.lock().unwrap() = Some(program);
        Ok(())
    }
    pub fn program_registry(&self) -> Arc<FsProgramRegistry> {
        self.registry.clone()
    }
    pub fn program_index_map(&self) -> Arc<FsProgramIndexMap> {
        self.index_map.clone()
    }
    pub fn save_repository(&self) -> Arc<SaveRepository> {
        self.saves.clone()
    }
    /// AM's FS client for application save management, for a launch of
    /// `target`.
    pub fn application_save_data(&self, target: GuestTarget) -> super::ApplicationSaveData {
        super::ApplicationSaveData::new(
            self.saves.clone(),
            self.index_map.clone(),
            self.registry.clone(),
            self.storage.clone(),
            self.sd_accessible.clone(),
            target,
        )
    }
    pub fn content_access(&self) -> Arc<ContentAccess> {
        self.content.clone()
    }
    pub fn proxy(self: &Arc<Self>) -> Result<ServiceObject, ServiceFault> {
        let program = self
            .application
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("application filesystem client is not initialized"))?;
        let program = Arc::new(Mutex::new(Some(program)));
        Ok(Arc::new(FileSystemProxyService {
            owner: self.clone(),
            saves: SaveServices::new(
                self.saves.clone(),
                program.clone(),
                self.index_map.clone(),
                self.registry.clone(),
                self.storage.clone(),
                self.sd_accessible.clone(),
            ),
            program,
            pid: Mutex::new(0),
        }))
    }
}
pub struct FileSystemProxyService {
    owner: Arc<FsServices>,
    program: Arc<Mutex<Option<Arc<FsProgramInfo>>>>,
    pid: Mutex<u64>,
    saves: SaveServices,
}
impl Service for FileSystemProxyService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && (matches!(
                id,
                1 | 8 | 11 | 18 | 110 | 130 | 200 | 202 | 203 | 205 | 611 | 630 | 631 | 800
            ) || SaveServices::supports(id)
                || base_control::supports(id)
                || control::supports(id)
                || rights::supports(id)))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.program.lock().unwrap().take();
        Ok(())
    }
}

impl FileSystemProxyService {
    /// The client program, until the session closes.
    fn program(&self) -> Result<Arc<FsProgramInfo>, ServiceFault> {
        self.program
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("disposed base filesystem proxy"))
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if SaveServices::supports(context.command_id) {
            return self.saves.dispatch(context);
        }
        if base_control::supports(context.command_id) {
            return self.base_control(context);
        }
        if control::supports(context.command_id) {
            return self.control(context);
        }
        if rights::supports(context.command_id) {
            return self.rights(context);
        }
        let filesystem = match context.command_id {
            611 => {
                u32_at(context, 0)?;
                let current_time = u64_at(context, 8)? as i64;
                let authority = self.program.lock().unwrap();
                let program = authority
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                if !program.has(1 << 10) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.owner.time.set_current_posix_time(current_time);
                return Ok(ServiceReply::default());
            }
            1 => {
                context
                    .message
                    .special_header_word()
                    .ok_or_else(|| native("missing current process descriptor"))?;
                *self.pid.lock().unwrap() = context.message.pid().unwrap_or(0);
                return Ok(ServiceReply::default());
            }
            8 => {
                u32_at(context, 0)?;
                u64_at(context, 4)?;
                let path = super::content_mounts::read_path(context)?;
                return Ok(match self.owner.content.open_path(&path) {
                    Ok(filesystem) => ServiceReply {
                        objects: vec![Some(Arc::new(FileSystemService::new(filesystem)))],
                        ..ServiceReply::default()
                    },
                    Err(fault) => super::content_mounts::reply_fault(fault),
                });
            }
            18 => {
                let program = self.program.lock().unwrap();
                let program = program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                if !program.access.has((1 << 62) | (1 << 21)) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.owner.storage.sd_card()
            }
            11 => {
                let partition = u32_at(context, 0)?;
                let root = path(context, 0)?;
                let program = self.program.lock().unwrap();
                let program = program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                let required = match partition {
                    28 => (1 << 2) | (1 << 7),
                    29 => 1 << 7,
                    30 | 31 | 33 => (1 << 15) | (1 << 7),
                    _ => return Ok(fs_error(FsError::INVALID_ARGUMENT)),
                };
                if !program.has(required) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                let root = if root.is_empty() {
                    String::new()
                } else {
                    match super::objects::normalize_sf_path(&root) {
                        Ok(root) => root,
                        Err(error) => return Ok(fs_error(error)),
                    }
                };
                let partition = match partition {
                    28 => BisPartition::Calibration,
                    29 => BisPartition::SafeMode,
                    30 => BisPartition::User,
                    31 => BisPartition::System,
                    _ => return Ok(fs_error(FsError::INVALID_ARGUMENT)),
                };
                self.owner
                    .storage
                    .bis(partition)
                    .and_then(|base| SubdirectoryFileSystem::open(base, &root))
            }
            110 => {
                let storage = u32_at(context, 0)?;
                let program = self.program.lock().unwrap();
                let program = program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                if !program.has(1 << 11) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.owner.storage.content(match storage {
                    0 => ContentStorage::System,
                    1 => ContentStorage::User,
                    2 => ContentStorage::SdCard,
                    _ => return Ok(fs_error(FsError::INVALID_ARGUMENT)),
                })
            }
            130 => {
                let id = u32_at(context, 0)? as i32;
                // Custom storage requires Full permission, which normal NPDM parsing masks out.
                let program = self.program.lock().unwrap();
                let program = program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                if !program.access.has(0) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.owner.storage.custom(match id {
                    0 => CustomStorage::System,
                    1 => CustomStorage::SdCard,
                    _ => return Ok(fs_error(FsError::INVALID_ARGUMENT)),
                })
            }
            202 => {
                let storage_id = *context
                    .data
                    .first()
                    .ok_or_else(|| native("truncated installed storage ID"))?;
                let title_id = u64_at(context, 8)?;
                let addon = self
                    .owner
                    .addons
                    .lock()
                    .unwrap()
                    .open_data(
                        title_id,
                        &self.owner.content.keys.read().unwrap(),
                        self.owner.content.options,
                    )
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                let storage = if let Some(storage) = addon {
                    log::info!(
                        target: "Loader",
                        "OpenDataStorageByDataId: Opened AddOnContent Data TitleID={title_id:016X}"
                    );
                    (self.owner.romfs_mods)(title_id, storage)?
                } else {
                    let storage_id = super::auxiliary::storage_id(storage_id)?;
                    let target = self.program()?.target;
                    match self
                        .owner
                        .content
                        .installed_data_storage(title_id, storage_id, target)
                    {
                        Ok(storage) => storage,
                        Err(ServiceFault::Native(error)) => {
                            if let Some(FsError::Horizon(result)) = error.downcast_ref::<FsError>()
                            {
                                return Ok(ServiceReply::error(*result));
                            }
                            return Err(ServiceFault::Native(error));
                        }
                        Err(fault) => return Err(fault),
                    }
                };
                return Ok(ServiceReply {
                    objects: vec![Some(Arc::new(StorageService::new(
                        storage,
                        self.owner.xc2_menu_fix(),
                    )))],
                    ..ServiceReply::default()
                });
            }
            200 | 203 | 205 => {
                let pid = *self.pid.lock().unwrap();
                if context.command_id == 205 {
                    let index = *context
                        .data
                        .first()
                        .ok_or_else(|| native("truncated program index"))?;
                    let program = self
                        .owner
                        .programs
                        .get(pid)
                        .ok_or_else(|| native("current process metadata was not found"))?;
                    if program.program_index != index {
                        return Err(native(
                            "accessing another program's storage is not implemented",
                        ));
                    }
                }
                let storage = self
                    .owner
                    .romfs
                    .get(pid)
                    .ok_or_else(|| native("current process has no RomFS stream"))?;
                return Ok(ServiceReply {
                    objects: vec![Some(Arc::new(StorageService::new(
                        storage,
                        self.owner.xc2_menu_fix(),
                    )))],
                    ..ServiceReply::default()
                });
            }
            630 => {
                let accessible = *context
                    .data
                    .first()
                    .ok_or_else(|| native("truncated SD accessibility flag"))?
                    != 0;
                let program = self.program.lock().unwrap();
                let program = program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                if !program.has(1 << 21) {
                    return Ok(fs_error(FsError::fs(6400)));
                }
                self.owner.sd_accessible.store(accessible, Ordering::SeqCst);
                return Ok(ServiceReply::default());
            }
            631 => {
                let program = self.program.lock().unwrap();
                program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                return Ok(ServiceReply {
                    data: vec![self.owner.sd_accessible.load(Ordering::SeqCst) as u8],
                    ..ServiceReply::default()
                });
            }
            800 => {
                let program = self.program.lock().unwrap();
                program
                    .as_ref()
                    .ok_or_else(|| native("disposed base filesystem proxy"))?;
                let count = match self.owner.saves.save_data_index_count() {
                    Ok(count) => count,
                    Err(error) => return Ok(fs_error(error)),
                };
                let mut data = vec![0; 128];
                data[44..48].copy_from_slice(&count.to_le_bytes());
                return Ok(ServiceReply {
                    data,
                    ..ServiceReply::default()
                });
            }
            _ => unreachable!(),
        };
        Ok(match filesystem {
            Ok(filesystem) => ServiceReply {
                objects: vec![Some(Arc::new(FileSystemService::new(filesystem)))],
                ..ServiceReply::default()
            },
            Err(error) => fs_error(error),
        })
    }
}
