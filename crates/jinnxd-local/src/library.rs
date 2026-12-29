use crate::{Object, ObjectId};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A package format that keeps its extension when installed for the loader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PackageFormat {
    Nsp,
    Xci,
    Nsz,
    Xcz,
    Nup,
    Pfs0,
    Nro,
}

impl PackageFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        PACKAGES
            .into_iter()
            .find(|format| format.extension().eq_ignore_ascii_case(extension))
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Nsp => "nsp",
            Self::Xci => "xci",
            Self::Nsz => "nsz",
            Self::Xcz => "xcz",
            Self::Nup => "nup",
            Self::Pfs0 => "pfs0",
            Self::Nro => "nro",
        }
    }
}

const PACKAGES: [PackageFormat; 7] = [
    PackageFormat::Nsp,
    PackageFormat::Xci,
    PackageFormat::Nsz,
    PackageFormat::Xcz,
    PackageFormat::Nup,
    PackageFormat::Pfs0,
    PackageFormat::Nro,
];

/// The original bytes and loader format of a base game, update or add-on.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Package {
    pub object: Object,
    pub format: PackageFormat,
}

impl Package {
    pub fn filename(&self) -> String {
        format!("{}.{}", self.object.id, self.format.extension())
    }
}

/// How an update is selected when opening a release.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Update {
    Bundled,
    BaseOnly,
    Package(Package),
    Versioned { package: Package, version: u32 },
}

impl Update {
    pub fn package<'a>(&'a self, base: &'a Package) -> Option<&'a Package> {
        match self {
            Self::BaseOnly => None,
            Self::Bundled => Some(base),
            Self::Package(package) | Self::Versioned { package, .. } => Some(package),
        }
    }

    pub fn version(&self) -> Option<u32> {
        match self {
            Self::Versioned { version, .. } => Some(*version),
            _ => None,
        }
    }
}

/// The selected add-on contents inside an original package.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct AddOns {
    pub package: Package,
    pub contents: Vec<AddOn>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct AddOn {
    pub title_id: u64,
    pub path: String,
}

/// The ordered package choices that identify a release.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ReleaseContent {
    pub base: Package,
    pub update: Update,
    pub add_ons: Vec<AddOns>,
}

impl ReleaseContent {
    pub fn packages(&self) -> impl Iterator<Item = &Package> {
        let update = self.update.package(&self.base);
        std::iter::once(&self.base)
            .chain(update.filter(|package| *package != &self.base))
            .chain(
                self.add_ons
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, group)| {
                        let package = &group.package;
                        (package != &self.base
                            && Some(package) != update
                            && !self.add_ons[..index]
                                .iter()
                                .any(|prior| &prior.package == package))
                        .then_some(package)
                    }),
            )
    }
}

/// A published game release with its independently cached display metadata.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Release {
    pub id: ObjectId,
    pub application_id: u64,
    pub program_index: u8,
    pub name: String,
    pub publisher: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumbnail: Option<Object>,
    pub content: ReleaseContent,
    /// The console the game is made for, as the server read it from the
    /// game's program metadata. Servers that do not record it leave it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<jinnxd_content::GuestTarget>,
}

impl Release {
    /// Hashes the content choices and the selected program. Display metadata
    /// can change independently of the release identity.
    pub fn content_id(
        application_id: u64,
        program_index: u8,
        content: &ReleaseContent,
    ) -> Result<ObjectId, serde_json::Error> {
        let identity = serde_json::to_vec(&(1u8, application_id, program_index, content))?;
        Ok(ObjectId::digest(&identity))
    }
}

/// The releases visible to an authenticated client.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Library {
    pub releases: Vec<Release>,
}
