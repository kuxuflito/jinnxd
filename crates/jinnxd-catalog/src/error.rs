use std::{fmt, io};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageFailureStage {
    /// Base/control selection, registration, or absent/non-Program main result.
    BaseSelection,
    MissingExeFs,
}
/// A failed package-load result, rather than a propagated loader exception.
/// The NSP process caller may retry ExeFS; the XCI caller does not retry.
#[derive(Debug)]
pub struct PackageLoadFailure {
    pub stage: PackageFailureStage,
    pub cause: Box<CatalogError>,
}

#[derive(Debug)]
pub enum CatalogError {
    Io(io::Error),
    Fs(jinnxd_filesystem::FsError),
    Nca(jinnxd_content::nca::NcaError),
    Ncz(jinnxd_content::ncz::NczError),
    Nup(jinnxd_content::nup::NupError),
    Partition(jinnxd_content::partition::PartitionError),
    RomFs(jinnxd_content::romfs::RomFsError),
    Xci(jinnxd_content::xci::XciError),
    Metadata(jinnxd_content::metadata::MetadataError),
    Npdm(jinnxd_content::npdm::NpdmError),
    Executable(jinnxd_content::ContentError),
    Key(jinnxd_content::keys::KeyError),
    Json(serde_json::Error),
    Zip(zip::result::ZipError),
    InvalidKeyFile,
    MissingProdKeys,
    /// A key file could not be read or validated before publication.
    KeyRead(Box<CatalogError>),
    KeyInstallFailures(Vec<String>),
    KeyInstallRollback {
        publication: io::Error,
        rollback: io::Error,
        recovery: std::path::PathBuf,
    },
    InvalidFirmware(&'static str),
    UnrelatedFirmware(Vec<String>),
    MissingSystemUpdate,
    MissingHeaderKey,
    MissingProgram(u64),
    MissingUpdate {
        application: u64,
        version: u32,
    },
    MissingExeFs,
    DuplicateInstalledContent {
        title_id: u64,
        content_type: u8,
    },
    UnsupportedInput,
    GuestTargetMismatch {
        expected: jinnxd_content::GuestTarget,
        actual: jinnxd_content::GuestTarget,
    },
    /// An NCA decompressed from an NCZ whose SHA-256 does not start with
    /// the content ID it is named by.
    NczContentMismatch(String),
    /// The launch was cancelled while its content was being prepared.
    LaunchCancelled,
    ResourceLimit,
    VerificationHomebrew,
    NullDlcList,
    NullDlcPath,
    PackageLoadFailed(PackageLoadFailure),
}
impl CatalogError {
    pub fn package_load_failed(stage: PackageFailureStage, cause: CatalogError) -> Self {
        Self::PackageLoadFailed(PackageLoadFailure {
            stage,
            cause: Box::new(cause),
        })
    }
    /// The content needs a key the key set lacks.
    pub fn is_missing_key(&self) -> bool {
        match self {
            Self::MissingHeaderKey | Self::Nca(jinnxd_content::nca::NcaError::MissingKey(_)) => {
                true
            }
            Self::PackageLoadFailed(failure) => failure.cause.is_missing_key(),
            _ => false,
        }
    }
    pub fn package_failure(&self) -> Option<&PackageLoadFailure> {
        if let Self::PackageLoadFailed(failure) = self {
            Some(failure)
        } else {
            None
        }
    }
}
impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => e.fmt(f),
            Self::Fs(e) => e.fmt(f),
            Self::Nca(e) => e.fmt(f),
            Self::Ncz(e) => e.fmt(f),
            Self::Nup(e) => e.fmt(f),
            Self::Partition(e) => e.fmt(f),
            Self::RomFs(e) => e.fmt(f),
            Self::Xci(e) => e.fmt(f),
            Self::Metadata(e) => e.fmt(f),
            Self::Npdm(e) => e.fmt(f),
            Self::Executable(e) => e.fmt(f),
            Self::Key(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Zip(e) => e.fmt(f),
            Self::InvalidKeyFile => f.write_str("invalid key filename or file format"),
            Self::MissingProdKeys => f.write_str("key folder contains no prod.keys"),
            Self::KeyRead(cause) => cause.fmt(f),
            Self::KeyInstallFailures(files) => {
                write!(f, "failed to install key files: {}", files.join(", "))
            }
            Self::KeyInstallRollback {
                publication,
                rollback,
                recovery,
            } => {
                write!(
                    f,
                    "key publication failed: {publication}; restoring installed keys failed: {rollback}; originals retained in {}",
                    recovery.display()
                )
            }
            Self::InvalidFirmware(reason) => write!(f, "invalid firmware package: {reason}"),
            Self::UnrelatedFirmware(paths) => write!(
                f,
                "firmware package contains unrelated archives: {}",
                paths.join(", ")
            ),
            Self::MissingSystemUpdate => {
                f.write_str("system update title was not found in the firmware package")
            }
            Self::MissingHeaderKey => {
                f.write_str("header key is empty; cannot decrypt NCA headers")
            }
            Self::MissingProgram(id) => {
                write!(f, "could not find main program for title {id:016X}")
            }
            Self::MissingUpdate {
                application,
                version,
            } => {
                write!(
                    f,
                    "update {version} for application {application:016x} is missing"
                )
            }
            Self::MissingExeFs => f.write_str("no ExeFS found in content"),
            Self::DuplicateInstalledContent {
                title_id,
                content_type,
            } => write!(
                f,
                "duplicate installed title {title_id:016X} content type {content_type}"
            ),
            Self::UnsupportedInput => f.write_str("unsupported content input"),
            Self::GuestTargetMismatch { expected, actual } => {
                write!(
                    f,
                    "a {actual} executable cannot replace a {expected} executable"
                )
            }
            Self::LaunchCancelled => f.write_str("launch cancelled"),
            Self::NczContentMismatch(id) => {
                write!(
                    f,
                    "{id}.ncz does not decompress to the NCA its content ID names"
                )
            }
            Self::ResourceLimit => {
                f.write_str("content exceeds the configured host allocation limit")
            }
            Self::VerificationHomebrew => f.write_str("Switch Verification homebrew is not loaded"),
            Self::NullDlcList => f.write_str("DLC list is null"),
            Self::NullDlcPath => f.write_str("DLC content path is null"),
            Self::PackageLoadFailed(failure) => failure.cause.fmt(f),
        }
    }
}
impl std::error::Error for CatalogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::KeyInstallRollback { publication, .. } => Some(publication),
            Self::KeyRead(cause) => Some(cause.as_ref()),
            Self::Nup(cause) => Some(cause),
            _ => None,
        }
    }
}
macro_rules! convert {
    ($variant:ident, $ty:ty) => {
        impl From<$ty> for CatalogError {
            fn from(e: $ty) -> Self {
                Self::$variant(e)
            }
        }
    };
}
convert!(Io, io::Error);
convert!(Fs, jinnxd_filesystem::FsError);
convert!(Nca, jinnxd_content::nca::NcaError);
convert!(Ncz, jinnxd_content::ncz::NczError);
convert!(Nup, jinnxd_content::nup::NupError);
convert!(Partition, jinnxd_content::partition::PartitionError);
convert!(RomFs, jinnxd_content::romfs::RomFsError);
convert!(Xci, jinnxd_content::xci::XciError);
convert!(Metadata, jinnxd_content::metadata::MetadataError);
convert!(Npdm, jinnxd_content::npdm::NpdmError);
convert!(Executable, jinnxd_content::ContentError);
convert!(Key, jinnxd_content::keys::KeyError);
convert!(Json, serde_json::Error);
convert!(Zip, zip::result::ZipError);
pub type Result<T> = std::result::Result<T, CatalogError>;

impl From<jinnxd_content::NroReadError> for CatalogError {
    fn from(error: jinnxd_content::NroReadError) -> Self {
        match error {
            jinnxd_content::NroReadError::Io(error) => Self::Io(error),
            jinnxd_content::NroReadError::Content(error) => Self::Executable(error),
        }
    }
}
