//! The save state of the emulated FS server: one per data directory for the
//! whole process, shared by guest sessions and host save operations.
use super::FsTime;
use jinnxd_filesystem::{EmulatedStorage, FsError, SaveRepository};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

/// Canonical data-directory paths share a repository, its index caches and
/// first-open state, and the FS time base across launches and save management.
static SERVERS: Mutex<BTreeMap<PathBuf, ServerSaves>> = Mutex::new(BTreeMap::new());

struct ServerSaves {
    time: Arc<FsTime>,
    repository: Arc<SaveRepository>,
}

/// The FS time and save repository of `storage`'s data directory for this
/// process. The first call for a directory creates them and runs the startup
/// recovery that removes temporary/deleted saves and completes extensions;
/// later calls return the same objects and drop `storage`.
///
/// Sessions and hosts reach saves only through this function. A host must not
/// construct a second `SaveRepository` on a directory in the same process:
/// it would skip the startup recovery, so it would list temporary saves and
/// saves marked for deletion that the server removed, and it would keep its own
/// index cache and temporary save indexer, diverging from running sessions.
///
/// # Errors
///
/// Returns the error from storage initialization or startup recovery.
pub fn open_save_repository(
    storage: EmulatedStorage,
) -> jinnxd_filesystem::Result<(Arc<FsTime>, Arc<SaveRepository>)> {
    // A symlinked alias of the directory must reach the same server; recovery
    // through the alias would clean the live temporary storage.
    let key = fs::canonicalize(storage.root()).unwrap_or_else(|_| storage.root().to_owned());
    let mut servers = SERVERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(server) = servers.get(&key) {
        return Ok((server.time.clone(), server.repository.clone()));
    }
    let time = Arc::new(FsTime::new());
    let saves = Arc::new(SaveRepository::with_clock(
        Arc::new(storage),
        time.save_clock(),
    ));
    recover_saves(&saves)?;
    servers.insert(
        key,
        ServerSaves {
            time: time.clone(),
            repository: saves.clone(),
        },
    );
    Ok((time, saves))
}

/// Runs startup recovery, ignoring filesystem result codes while propagating
/// host failures.
fn recover_saves(saves: &SaveRepository) -> jinnxd_filesystem::Result<()> {
    fn ignore_result<T>(result: jinnxd_filesystem::Result<T>) -> jinnxd_filesystem::Result<()> {
        match result {
            Err(error @ FsError::HostFailure(_)) => Err(error),
            _ => Ok(()),
        }
    }
    ignore_result(saves.clean_up_temporary_storage())?;
    // Open the system/user index first; its first open also cleans the index
    // and completes extensions. A filesystem error skips explicit cleanup
    // but permits later recovery steps; a host failure stops recovery.
    let opened = saves.initialize_service_index(0);
    if opened.is_ok() {
        ignore_result(saves.clean_up_save_data())?;
    }
    ignore_result(opened)?;
    ignore_result(saves.complete_save_data_extension())?;
    ignore_result(saves.fix_save_data())?;
    ignore_result(saves.recover_multi_commit())
}
