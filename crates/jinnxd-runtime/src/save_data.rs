//! Save storage startup and launch-time save data creation: the FS server's
//! initialization, the saves a launch ensures and the loader conditions that
//! decide when it runs.
use crate::{Error, LaunchMode, Result, RuntimeOptions, RuntimeProviders};
use jinnxd_catalog::LaunchContent;
use jinnxd_content::nacp::{Nacp, SUFFICIENT_SAVE_SIZE};
use jinnxd_filesystem::{EmulatedStorage, SaveAccess, SaveRepository};
use jinnxd_ipc::result::error_code;
use jinnxd_services::{
    application::AccountStore,
    filesystem::{self, ApplicationSaveData, FsTime},
};
use std::{ops::RangeInclusive, sync::Arc};

const LOG: &str = "Application";
/// From the first system program ID to the last system applet ID.
const SYSTEM_PROGRAMS: RangeInclusive<u64> = 0x0100000000000000..=0x0100000000001fff;

/// Claims the game's saves before preparing save data for the session.
pub(crate) fn prepare_save_access(
    options: &RuntimeOptions,
    providers: &RuntimeProviders,
    mode: LaunchMode,
    title: u64,
) -> Result<Option<SaveAccess>> {
    if title == 0 {
        return Ok(None);
    }
    // Startup recovery must be able to claim the title before launch does.
    open_save_repository(options)?;
    let access = SaveAccess::acquire(&options.data_directory, title).map_err(Error::save_access)?;
    if mode == LaunchMode::Run
        && let Some(recover) = &providers.save_recovery
    {
        recover(&options.data_directory, title, &access)?;
    }
    Ok(Some(access))
}

/// Opens the save repository of the session's data directory: the process's
/// FS server save state, created with its startup recovery by the first
/// session or host operation on the directory.
pub(crate) fn open_save_repository(
    options: &RuntimeOptions,
) -> Result<(Arc<FsTime>, Arc<SaveRepository>)> {
    let storage =
        EmulatedStorage::new(&options.data_directory).map_err(|e| Error::new("storage", e))?;
    filesystem::open_save_repository(storage).map_err(|e| Error::new("save startup", e))
}

pub(crate) fn ensure_unpacked_save_data(
    options: &RuntimeOptions,
    providers: &mut RuntimeProviders,
    program_id: u64,
    target: jinnxd_content::GuestTarget,
) -> Result<Option<crate::services::PreparedSaveData>> {
    if program_id == 0 {
        return Ok(None);
    }
    let (time, repository) = open_save_repository(options)?;
    let accounts = crate::services::prepare_accounts(options, providers)?;
    ensure_save_data(
        &ApplicationSaveData::for_launch(repository.clone(), target),
        &accounts,
        program_id,
        &Nacp::empty(),
    )?;
    Ok(Some(crate::services::PreparedSaveData {
        time,
        saves: repository,
        accounts,
    }))
}

/// The application whose saves a launch ensures, or `None` when the loader
/// skips it. Homebrew (NRO, NSO and the NSP-as-ExeFS fallback) never ensures
/// saves. Unpacked ExeFS uses the original NPDM program ID, from before ExeFS
/// mods, unchanged. NCA-backed launches use the final NPDM's program ID with
/// the program index cleared, and skip system programs and applets.
pub(crate) fn launch_application_id(launch: &LaunchContent) -> Option<u64> {
    if launch.homebrew {
        return None;
    }
    if launch.source.is_dir() {
        return (launch.program_id != 0).then_some(launch.program_id);
    }
    let program_id = launch.metadata.view().program_id();
    (program_id != 0 && !SYSTEM_PROGRAMS.contains(&program_id)).then_some(program_id & !0xf)
}

/// Creates the cache storage and saves the NACP declares, with the account
/// save for the last opened user. Failed results are logged and the launch
/// continues; FS faults fail the launch.
pub(crate) fn ensure_save_data(
    saves: &ApplicationSaveData,
    accounts: &AccountStore,
    application_id: u64,
    nacp: &Nacp,
) -> Result<()> {
    log::info!(target: LOG, "EnsureSaveData: Ensuring required savedata exists.");
    // Missing control data sizes the account save as `GetSaveDataSize` reports it.
    let dummy;
    let nacp = if nacp.is_empty() {
        dummy = Nacp::with_user_save(application_id, SUFFICIENT_SAVE_SIZE, SUFFICIENT_SAVE_SIZE);
        log::warn!(
            target: LOG,
            "EnsureSaveData: No control file was found for this game. Using a dummy one instead. This may cause inaccuracies in some games."
        );
        &dummy
    } else {
        nacp
    };
    let cache = saves
        .ensure_cache_storage(application_id, nacp)
        .map_err(|error| Error::service("save data", error))?;
    if let Err(code) = cache {
        log::error!(
            target: LOG,
            "EnsureSaveData: Error calling EnsureApplicationCacheStorage. Result code {}",
            error_code(code)
        );
        return Ok(());
    }
    // Without a last opened user the launch ends here.
    let user = accounts
        .last_opened_user()
        .ok_or_else(|| Error::new("save data", "no user profile is open"))?;
    let (code, _) = saves
        .ensure(application_id, nacp, user.to_bytes())
        .map_err(|error| Error::service("save data", error))?;
    if code != 0 {
        log::error!(
            target: LOG,
            "EnsureSaveData: Error calling EnsureApplicationSaveData. Result code {}",
            error_code(code)
        );
    }
    Ok(())
}
