//! User-facing frontend startup, outside individual guest sessions.
use jinnxd_diagnostics::logging::{Level, LogHandle};
use jinnxd_filesystem::{EmulatedStorage, ExtraDataRepairEvent, FsError};
use std::path::Path;

/// Repairs the extra data of every save before a game run opens the account
/// store, logging each save it fixes or fails to fix.
pub(crate) fn initialize_gui_save_data(
    data_directory: &Path,
    log: &LogHandle,
) -> Result<(), String> {
    let storage =
        EmulatedStorage::new(data_directory).map_err(|error| format!("save startup: {error}"))?;
    let (_, saves) = jinnxd_services::filesystem::open_save_repository(storage)
        .map_err(|error| format!("save startup: {error}"))?;
    let result = saves.repair_extra_data_with_report(|event| match event {
        ExtraDataRepairEvent::SystemResult { id, changed, result } => match result {
            Err(error) => log.log(Level::Warning, "Application", "RepairSystemSaves",
                &format!("Error {error} when fixing extra data for system save data 0x{id:x}")),
            Ok(()) if changed => log.log(Level::Info, "Application", "RepairSystemSaves",
                &format!("Tried to rebuild extra data for system save data 0x{id:x}")),
            Ok(()) => {}
        },
        ExtraDataRepairEvent::DirectoryResult { space, id, result } => {
            let space = if space == 0 { "System" } else { "User" };
            match result {
                Err(error) => log.log(Level::Warning, "Application", "RepairSaveSpace",
                    &format!("Error {error} when creating save data 0x{id:x} in the {space} save data space")),
                Ok(()) => log.log(Level::Info, "Application", "RepairSaveSpace",
                    &format!("Recreated directory for save data 0x{id:x} in the {space} save data space")),
            }
        }
        ExtraDataRepairEvent::EntryResult { space, id, changed, result } => {
            let space = if space == 0 { "System" } else { "User" };
            match result {
                Err(error) => log.log(Level::Warning, "Application", "RepairSaveSpace",
                    &format!("Error {error} when fixing extra data for save data 0x{id:x} in the {space} save data space")),
                Ok(()) if changed => log.log(Level::Info, "Application", "RepairSaveSpace",
                    &format!("Fixed extra data for save data 0x{id:x} in the {space} save data space")),
                Ok(()) => {}
            }
        }
    });
    // A failed save is logged and startup goes on; only a host failure, which
    // ends the repair before later saves, stops startup.
    match result {
        Err(error @ FsError::HostFailure(_)) => Err(format!("save extra-data repair: {error}")),
        _ => Ok(()),
    }
}
