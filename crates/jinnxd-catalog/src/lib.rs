//! Host content discovery, firmware installation and owned launch selection.
mod application;
mod atomic_file;
mod compressed_package;
pub use atomic_file::write_file_atomically;
mod artwork;
mod error;
mod keys;
mod selection;
pub use application::{
    ApplicationMetadata, ApplicationStore, LocaleCategory, ModSelection, user_locale,
};
pub use error::{CatalogError, PackageFailureStage, PackageLoadFailure, Result};
pub use keys::{
    KeyDiscovery, KeyInstallPolicy, KeyLoadReport, install_keys, load_keys_file, verify_keys_file,
};
pub use selection::{DlcContainer, DlcNca, SelectionStore, TitleUpdates, UpdateKind};

mod aoc;
mod archive;
pub use archive::{ContentFormat, PackageFormat, import_tickets, open_package};
pub use compressed_package::{DecompressionMonitor, NCA_CACHE_PART};
mod launch;
mod launch_info;
mod metadata;
mod nup;
pub use aoc::{AddOnContent, AddOnContentCatalog};
pub use launch::{
    ContentLoader, ExecutableModule, LaunchContent, LaunchOptions, LaunchSelectionOverrides,
    OpenedExeFs, ProgramMetadata,
};
pub use metadata::ContentMetadata;
pub use nup::{NupFileFailure, NupProgress, NupVerification, verify_nup};
mod program_index_map;
pub use program_index_map::{ProgramIndexMapEntry, program_index_map};
mod installed;
pub use installed::{InstalledCatalog, LocationEntry, StorageId, font_title};
mod firmware;
mod firmware_package;
pub use firmware::{FirmwareManager, RuntimeVersion, SystemVersion};

mod discovery;
mod extraction;
mod library;
pub use discovery::{AddOnContentChoice, UpdateChoice};
pub use library::ApplicationInfo;

/// The application a program ID belongs to. Program IDs of an application,
/// its update, its other programs and its add-on content differ only in the
/// low 13 bits.
pub fn application_base(program_id: u64) -> u64 {
    program_id & !0x1fff
}

/// Preparation and gameplay caches attached to a verified release.
pub const RELEASE_CACHE_PART: &str = "releases";
