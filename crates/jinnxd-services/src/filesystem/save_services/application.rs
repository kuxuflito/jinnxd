//! Application save management through AM's FS client. The client uses fixed
//! AM permissions and propagates filesystem result codes without aborting.
use super::creation::Creation;
use super::readers::Filter;
use super::*;
use jinnxd_content::{GuestTarget, nacp::Nacp};
use std::sync::atomic::Ordering;

const AM_PROGRAM_ID: u64 = 0x0100000000000023;
/// Save management, save creation and system data permissions.
const AM_PERMISSIONS: u64 = (1 << 6) | (1 << 13) | (1 << 20);
const BCAT_PROGRAM_ID: u64 = 0x010000000000000C;
const BCAT_JOURNAL_SIZE: i64 = 0x200000;
const SAVE_DATA_OVERHEAD: i64 = 0x4000;
const USER_AND_DEVICE_OVERHEAD: i64 = SAVE_DATA_OVERHEAD + 0x4000;

const TEMPORARY_SPACE: u8 = 3;
const BCAT: u8 = 2;

const PATH_ALREADY_EXISTS: u32 = 2;
const TARGET_NOT_FOUND: u32 = 1002;
const ALREADY_EXISTS: u32 = 3003;
const USABLE_SPACE_NOT_ENOUGH: (u32, u32) = (30, 45);
const INVALID_SIZE: u32 = 6062;
const CACHE_STORAGE_SIZE_TOO_LARGE: u32 = 6069;
const CACHE_STORAGE_INDEX_TOO_LARGE: u32 = 6070;

/// Where cache storage lives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheStorageTarget {
    None = 0,
    Nand = 1,
    SdCard = 2,
}

/// A Horizon result from the FS client, or a native fault.
type Outcome<T> = Result<Result<T, u32>, ServiceFault>;

fn is_fs(code: u32, (first, last): (u32, u32)) -> bool {
    code & 0x1ff == 2 && (first..=last).contains(&(code >> 9))
}
fn fs_code(description: u32) -> u32 {
    (description << 9) | 2
}
fn split<T>(result: Result<jinnxd_filesystem::Result<T>, ServiceFault>) -> Outcome<T> {
    match result? {
        Ok(value) => Ok(Ok(value)),
        Err(FsError::Horizon(code)) => Ok(Err(code)),
        Err(error) => Err(ServiceFault::Native(Box::new(error))),
    }
}
fn round_up(size: i64) -> i64 {
    (size + BLOCK_SIZE - 1) & !(BLOCK_SIZE - 1)
}

/// AM's view of the save repository for `IApplicationFunctions`.
pub struct ApplicationSaveData {
    saves: SaveServices,
}
impl ApplicationSaveData {
    /// AM's save client before any guest program is registered, for a
    /// launch of `target`. Unpacked launches use it before executable
    /// loading and service composition.
    pub fn for_launch(repository: Arc<SaveRepository>, target: GuestTarget) -> Self {
        let storage = repository.storage();
        Self::new(
            repository,
            Arc::new(FsProgramIndexMap::default()),
            Arc::new(FsProgramRegistry::default()),
            storage,
            Arc::new(AtomicBool::new(true)),
            target,
        )
    }
    /// AM runs on the console of the launch's `target`.
    pub(crate) fn new(
        repository: Arc<SaveRepository>,
        index_map: Arc<FsProgramIndexMap>,
        registry: Arc<FsProgramRegistry>,
        storage: Arc<jinnxd_filesystem::EmulatedStorage>,
        sd_accessible: Arc<AtomicBool>,
        target: GuestTarget,
    ) -> Self {
        let am = Arc::new(FsProgramInfo {
            program_id: AM_PROGRAM_ID,
            access: super::super::access::FsAccessControl::from_bits(AM_PERMISSIONS),
            target,
        });
        Self {
            saves: SaveServices::new(
                repository,
                Arc::new(Mutex::new(Some(am))),
                index_map,
                registry,
                storage,
                sd_accessible,
            ),
        }
    }

    /// Creates the account, device, BCAT and
    /// temporary saves the NACP asks for. Returns the result and the space
    /// required when the result reports insufficient usable space.
    pub fn ensure(
        &self,
        application_id: u64,
        nacp: &Nacp,
        user: [u8; 16],
    ) -> Result<(u32, i64), ServiceFault> {
        // The cloud-backup prohibiter shim opens nothing on the server.
        let mut required = 0;
        let owner = nacp.save_data_owner_id();
        let user_id = jinnxd_filesystem_user(user);
        if user != [0; 16] && nacp.user_save_size() > 0 {
            let (size, journal) = (nacp.user_save_size(), nacp.user_save_journal_size());
            let filter = Filter::application(USER, application_id, ACCOUNT, Some(user_id), None);
            let base = round_up(THUMBNAIL_META_SIZE.into()) + USER_AND_DEVICE_OVERHEAD;
            let create = || {
                self.create(
                    SaveAttribute::new(application_id, user_id, 0, ACCOUNT, 0, 0),
                    size,
                    journal,
                    owner,
                    USER,
                    (1, THUMBNAIL_META_SIZE),
                )
            };
            if let Err(code) =
                self.ensure_and_extend(&mut required, filter, create, size, journal, base)?
            {
                return Ok((code, 0));
            }
        }
        if nacp.device_save_size() > 0 {
            let (size, journal) = (nacp.device_save_size(), nacp.device_save_journal_size());
            let create = || {
                self.create(
                    SaveAttribute::new(application_id, [0; 2], 0, DEVICE, 0, 0),
                    size,
                    journal,
                    owner,
                    USER,
                    (1, THUMBNAIL_META_SIZE),
                )
            };
            let filter = Filter::application(USER, application_id, DEVICE, None, None);
            let base = round_up(THUMBNAIL_META_SIZE.into()) + USER_AND_DEVICE_OVERHEAD;
            let mut device_required = 0;
            if let Err(code) =
                self.ensure_and_extend(&mut device_required, filter, create, size, journal, base)?
            {
                return Ok((code, 0));
            }
            if device_required == 0 {
                // Create the device save a second time, accepting an already-existing path.
                if let Err(code) = create()? {
                    if is_fs(code, (PATH_ALREADY_EXISTS, PATH_ALREADY_EXISTS)) {
                    } else if is_fs(code, USABLE_SPACE_NOT_ENOUGH) {
                        device_required +=
                            round_up(THUMBNAIL_META_SIZE.into()) + SAVE_DATA_OVERHEAD;
                    } else {
                        return Ok((code, 0));
                    }
                }
            }
            required += device_required;
        }
        let mut bcat_required = 0;
        if let Err(code) = self.ensure_bcat(&mut bcat_required, application_id, nacp)? {
            if is_fs(code, USABLE_SPACE_NOT_ENOUGH) {
                required += bcat_required;
            } else {
                return Ok((code, 0));
            }
        }
        let temporary_size = nacp.temporary_storage_size();
        if temporary_size > 0 {
            let temporary_required = || -> Outcome<i64> {
                Ok(query_total_size(temporary_size, 0)
                    .map(|total| round_up(total) + SAVE_DATA_OVERHEAD))
            };
            if required == 0 {
                let created = self.create(
                    SaveAttribute::new(application_id, [0; 2], 0, TEMPORARY, 0, 0),
                    temporary_size,
                    0,
                    owner,
                    TEMPORARY_SPACE,
                    (0, 0),
                )?;
                if let Err(code) = created {
                    if is_fs(code, USABLE_SPACE_NOT_ENOUGH) {
                        match temporary_required()? {
                            Ok(size) => required += size,
                            Err(code) => return Ok((code, 0)),
                        }
                    } else if !is_fs(code, (PATH_ALREADY_EXISTS, PATH_ALREADY_EXISTS)) {
                        return Ok((code, 0));
                    }
                }
            } else {
                let filter =
                    Filter::application(TEMPORARY_SPACE, application_id, TEMPORARY, None, None);
                match self.find(TEMPORARY_SPACE, filter)? {
                    Ok(_) => {}
                    Err(code) if is_fs(code, (TARGET_NOT_FOUND, TARGET_NOT_FOUND)) => {
                        match temporary_required()? {
                            Ok(size) => required += size,
                            Err(code) => return Ok((code, 0)),
                        }
                    }
                    Err(code) => return Ok((code, 0)),
                }
            }
        }
        if required == 0 {
            return Ok((0, 0));
        }
        Ok((fs_code(USABLE_SPACE_NOT_ENOUGH.0), required))
    }

    /// Ensures the cache storage the NACP declares exists:
    /// index 0, and an existing storage is accepted. Target media and required
    /// size on success; nothing is created when the NACP declares no cache storage.
    pub fn ensure_cache_storage(
        &self,
        application_id: u64,
        nacp: &Nacp,
    ) -> Outcome<(CacheStorageTarget, i64)> {
        if nacp.cache_storage_size() <= 0 {
            return Ok(Ok((CacheStorageTarget::None, 0)));
        }
        self.ensure_cache(&CacheRequest {
            application_id,
            owner: nacp.save_data_owner_id(),
            index: 0,
            size: nacp.cache_storage_size(),
            journal: nacp.cache_storage_journal_size(),
            allow_existing: true,
        })
    }

    /// Creates application cache storage, returning target media and required size.
    pub fn create_cache_storage(
        &self,
        application_id: u64,
        nacp: &Nacp,
        index: u16,
        size: i64,
        journal: i64,
    ) -> Outcome<(CacheStorageTarget, i64)> {
        let index_max = nacp.cache_storage_index_max();
        let size_max = nacp.cache_storage_data_and_journal_size_max();
        let code = if index > index_max {
            fs_code(CACHE_STORAGE_INDEX_TOO_LARGE)
        } else if size.wrapping_add(journal) > size_max {
            fs_code(CACHE_STORAGE_SIZE_TOO_LARGE)
        } else {
            match self.ensure_cache(&CacheRequest {
                application_id,
                owner: nacp.save_data_owner_id(),
                index,
                size,
                journal,
                allow_existing: false,
            })? {
                Ok(outcome) => return Ok(Ok(outcome)),
                Err(code) => code,
            }
        };
        Ok(Err(code))
    }

    fn create(
        &self,
        attribute: SaveAttribute,
        size: i64,
        journal: i64,
        owner: u64,
        space: u8,
        meta: (u8, i32),
    ) -> Outcome<()> {
        split(self.saves.create_from(
            22,
            Creation {
                attribute,
                size,
                journal,
                block: BLOCK_SIZE,
                owner,
                flags: 0,
                space,
                format: 0,
                salted: false,
                meta,
            },
        ))
    }
    /// Finds a save by its filter; an empty result reports target not found.
    fn find(&self, space: u8, filter: Filter) -> Outcome<()> {
        Ok(match split(self.saves.find_first(space, filter))? {
            Ok(Some(_)) => Ok(()),
            Ok(None) => Err(fs_code(TARGET_NOT_FOUND)),
            Err(code) => Err(code),
        })
    }
    /// Creates a save; existing saves succeed and missing space adds its size.
    fn create_or_count(
        &self,
        required: &mut i64,
        create: impl FnOnce() -> Outcome<()>,
        size: i64,
        journal: i64,
        base: i64,
    ) -> Outcome<()> {
        let Err(code) = create()? else {
            return Ok(Ok(()));
        };
        if is_fs(code, USABLE_SPACE_NOT_ENOUGH) {
            // Return the size query's result, so counting succeeds.
            return Ok(match query_total_size(size, journal) {
                Ok(total) => {
                    *required += round_up(total) + base;
                    Ok(())
                }
                Err(code) => Err(code),
            });
        }
        if is_fs(code, (PATH_ALREADY_EXISTS, PATH_ALREADY_EXISTS)) {
            return Ok(Ok(()));
        }
        Ok(Err(code))
    }
    /// Ensures save data exists. Extension is a success stub.
    fn ensure_and_extend(
        &self,
        required: &mut i64,
        filter: Filter,
        create: impl FnOnce() -> Outcome<()>,
        size: i64,
        journal: i64,
        base: i64,
    ) -> Outcome<()> {
        match self.find(USER, filter)? {
            Ok(()) => Ok(Ok(())),
            Err(code) if is_fs(code, (TARGET_NOT_FOUND, TARGET_NOT_FOUND)) => {
                self.create_or_count(required, create, size, journal, base)
            }
            Err(code) => Ok(Err(code)),
        }
    }
    fn ensure_bcat(&self, out_required: &mut i64, application_id: u64, nacp: &Nacp) -> Outcome<()> {
        let size = nacp.bcat_size();
        let mut required = 0;
        if size > 0 {
            let filter = Filter::application(USER, application_id, BCAT, None, None);
            let create = || {
                self.create(
                    SaveAttribute::new(application_id, [0; 2], 0, BCAT, 0, 0),
                    size,
                    BCAT_JOURNAL_SIZE,
                    BCAT_PROGRAM_ID,
                    USER,
                    (0, 0),
                )
            };
            if let Err(code) = self.ensure_and_extend(
                &mut required,
                filter,
                create,
                size,
                BCAT_JOURNAL_SIZE,
                SAVE_DATA_OVERHEAD,
            )? {
                return Ok(Err(code));
            }
        }
        *out_required = required;
        Ok(if required == 0 {
            Ok(())
        } else {
            Err(fs_code(USABLE_SPACE_NOT_ENOUGH.0))
        })
    }
    fn cache_exists(&self, space: u8, application_id: u64) -> Outcome<bool> {
        let filter = Filter::application(space, application_id, CACHE, None, None);
        Ok(match self.find(space, filter)? {
            Ok(()) => Ok(true),
            Err(code) if is_fs(code, (TARGET_NOT_FOUND, TARGET_NOT_FOUND)) => Ok(false),
            Err(code) => Err(code),
        })
    }
    fn sd_card_accessible(&self) -> bool {
        self.saves.sd_accessible.load(Ordering::Acquire)
    }
    /// Creates cache storage. Extending existing storage is a success stub,
    /// so accepted existing storage needs no further work.
    fn try_create_cache(
        &self,
        required: &mut i64,
        space: u8,
        request: &CacheRequest,
    ) -> Outcome<()> {
        let filter = Filter::application(
            space,
            request.application_id,
            CACHE,
            None,
            Some(request.index),
        );
        match self.find(space, filter)? {
            Ok(()) if request.allow_existing => Ok(Ok(())),
            Ok(()) => Ok(Err(fs_code(ALREADY_EXISTS))),
            Err(code) if is_fs(code, (TARGET_NOT_FOUND, TARGET_NOT_FOUND)) => {
                self.create_cache_or_count(required, space, request, request.journal)
            }
            Err(code) => Ok(Err(code)),
        }
    }
    /// Creates cache save data. The journal size can
    /// differ from the size query's: the NAND fallback uses the data size as journal size.
    fn create_cache_or_count(
        &self,
        required: &mut i64,
        space: u8,
        request: &CacheRequest,
        created_journal: i64,
    ) -> Outcome<()> {
        let create = || {
            self.create(
                SaveAttribute::new(request.application_id, [0; 2], 0, CACHE, 0, request.index),
                request.size,
                created_journal,
                request.owner,
                space,
                (0, 0),
            )
        };
        self.create_or_count(
            required,
            create,
            request.size,
            request.journal,
            SAVE_DATA_OVERHEAD,
        )
    }
    fn ensure_cache(&self, request: &CacheRequest) -> Outcome<(CacheStorageTarget, i64)> {
        let mut required = 0;
        let mut existing = CacheStorageTarget::None;
        if self.sd_card_accessible() {
            match self.cache_exists(SD_USER, request.application_id)? {
                Ok(true) => existing = CacheStorageTarget::SdCard,
                Ok(false) => {}
                Err(code) => return Ok(Err(code)),
            }
        }
        if existing == CacheStorageTarget::None {
            match self.cache_exists(USER, request.application_id)? {
                Ok(true) => existing = CacheStorageTarget::Nand,
                Ok(false) => {}
                Err(code) => return Ok(Err(code)),
            }
        }
        let target = match existing {
            CacheStorageTarget::SdCard | CacheStorageTarget::Nand => {
                let space = if existing == CacheStorageTarget::SdCard {
                    SD_USER
                } else {
                    USER
                };
                if let Err(code) = self.try_create_cache(&mut required, space, request)? {
                    return Ok(Err(code));
                }
                existing
            }
            CacheStorageTarget::None => {
                let mut target = CacheStorageTarget::SdCard;
                let mut sd_card = self.sd_card_accessible();
                if sd_card {
                    if let Err(code) = self.create_cache_or_count(
                        &mut required,
                        SD_USER,
                        request,
                        request.journal,
                    )? {
                        return Ok(Err(code));
                    }
                    sd_card = required == 0;
                }
                if !sd_card {
                    required = 0;
                    target = CacheStorageTarget::Nand;
                    // NAND fallback uses the data size as the journal size.
                    if let Err(code) =
                        self.create_cache_or_count(&mut required, USER, request, request.size)?
                    {
                        return Ok(Err(code));
                    }
                    if required != 0 {
                        target = CacheStorageTarget::None;
                    }
                }
                target
            }
        };
        if required != 0 {
            return Ok(Err(fs_code(USABLE_SPACE_NOT_ENOUGH.0)));
        }
        Ok(Ok((target, required)))
    }
}
/// One application cache storage creation or ensure request.
struct CacheRequest {
    application_id: u64,
    owner: u64,
    index: u16,
    size: i64,
    journal: i64,
    allow_existing: bool,
}
/// The journal-integrity size query returns zero after validating the sizes.
fn query_total_size(size: i64, journal: i64) -> Result<i64, u32> {
    if size < 0 || journal < 0 {
        Err(fs_code(INVALID_SIZE))
    } else {
        Ok(0)
    }
}
/// Account `Uid` bytes in the save attribute's user field order.
fn jinnxd_filesystem_user(user: [u8; 16]) -> [u64; 2] {
    [
        u64::from_le_bytes(user[..8].try_into().unwrap()),
        u64::from_le_bytes(user[8..].try_into().unwrap()),
    ]
}
