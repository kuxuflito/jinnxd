mod choices;
mod package_choices;

pub(super) use choices::{DlcChoice, ReleaseChoices};

use jinnxd_catalog::{
    ApplicationInfo, ContentLoader, KeyDiscovery, LaunchOptions, SelectionStore, application_base,
};
use jinnxd_local::{
    AddOn, AddOns, Library, Object, ObjectError, ObjectId, Package, PackageFormat, Release,
    ReleaseContent, StagedObject, Update,
};
use package_choices::{PackageChoices, PackageRole, base_only};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Storage(#[from] ObjectError),
    #[error(transparent)]
    Catalog(#[from] jinnxd_catalog::CatalogError),
    #[error("library catalog: {0}")]
    Json(#[from] serde_json::Error),
    #[error("game artwork: {0}")]
    Artwork(#[from] image::ImageError),
    #[error("unsupported game package {0}")]
    Format(PathBuf),
    #[error("no applications found in {0}")]
    Empty(PathBuf),
    #[error("{0} has no selected content for any game in the base package")]
    Unmatched(PathBuf),
    #[error("the stored package has no base metadata for application {0:016x}")]
    MissingBase(u64),
    #[error("invalid release content selection")]
    InvalidSelection,
}

#[derive(Default)]
pub(crate) enum ImportUpdate {
    #[default]
    Bundled,
    BaseOnly,
    External(PathBuf),
}

#[derive(Default)]
pub(crate) struct ImportOptions {
    pub(crate) update: ImportUpdate,
    pub(crate) add_ons: Vec<PathBuf>,
}

struct StagedPackage {
    bytes: StagedObject,
    package: Package,
}

pub(crate) struct Catalog {
    root: PathBuf,
}

enum Publication {
    Import(BTreeMap<String, PackageChoices>),
    Insert,
}

fn package_application_id(
    loader: &ContentLoader,
    path: &Path,
    format: PackageFormat,
    application_id: u64,
) -> Result<u64, Error> {
    if application_id == 0 && matches!(format, PackageFormat::Nsp | PackageFormat::Pfs0) {
        return Ok(loader.open_package_exefs(path)?.program_id());
    }
    Ok(application_id)
}

fn selected_add_ons(
    add_ons: &[(StagedPackage, Vec<jinnxd_catalog::AddOnContentChoice>)],
    title: u64,
) -> Vec<AddOns> {
    add_ons
        .iter()
        .filter_map(|(package, choices)| {
            let contents = choices
                .iter()
                .filter(|choice| application_base(choice.title_id) == title)
                .map(|choice| AddOn {
                    title_id: choice.title_id,
                    path: choice.nca_path.clone(),
                })
                .collect::<Vec<_>>();
            (!contents.is_empty()).then(|| AddOns {
                package: package.package.clone(),
                contents,
            })
        })
        .collect()
}

fn selected_update(
    update: Option<&(StagedPackage, Vec<jinnxd_catalog::UpdateChoice>)>,
    format: PackageFormat,
    title: u64,
) -> Option<(&Package, &String)> {
    update.and_then(|(package, choices)| {
        let mut matching = choices
            .iter()
            .filter(|choice| application_base(choice.metadata.application_id) == title);
        let choice = if format == PackageFormat::Nup {
            matching.max_by_key(|choice| choice.metadata.version)
        } else {
            matching.next()
        };
        choice.map(|choice| (&package.package, &choice.display_version))
    })
}

impl Catalog {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root }
    }

    fn stage(&self, source: &Path) -> Result<StagedPackage, Error> {
        let format =
            PackageFormat::from_path(source).ok_or_else(|| Error::Format(source.into()))?;
        let file = File::open(source)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(Error::Format(source.into()));
        }
        let bytes = StagedObject::copy(
            &self.root.join("objects"),
            &format!(".{}", format.extension()),
            file,
            metadata.len(),
        )?;
        let package = Package {
            object: bytes.object().clone(),
            format,
        };
        Ok(StagedPackage { bytes, package })
    }

    pub(crate) fn import(
        &self,
        source: &Path,
        selection: &ImportOptions,
    ) -> Result<Vec<Release>, Error> {
        let base = self.stage(source)?;
        let mut loader = self.loader()?;
        if matches!(selection.update, ImportUpdate::BaseOnly) {
            base_only(&mut loader);
        }
        let options = LaunchOptions::default();
        let applications = loader.inspect_library(base.bytes.path(), options)?;
        if applications.is_empty() {
            return Err(Error::Empty(source.into()));
        }
        let matches_base = |title: u64| {
            applications
                .iter()
                .any(|entry| application_base(entry.application_id) == application_base(title))
        };
        let update = if let ImportUpdate::External(path) = &selection.update {
            let package = self.stage(path)?;
            if (base.package.format == PackageFormat::Nup)
                != (package.package.format == PackageFormat::Nup)
            {
                return Err(Error::Format(path.clone()));
            }
            let choices = loader.inspect_updates(package.bytes.path(), options)?;
            if !choices
                .iter()
                .any(|choice| matches_base(choice.metadata.application_id))
            {
                return Err(Error::Unmatched(path.clone()));
            }
            Some((package, choices))
        } else {
            None
        };
        let mut add_ons = Vec::new();
        for path in &selection.add_ons {
            let package = self.stage(path)?;
            let choices = loader.inspect_add_on_content(package.bytes.path(), options)?;
            if !choices.iter().any(|choice| matches_base(choice.title_id)) {
                return Err(Error::Unmatched(path.clone()));
            }
            add_ons.push((package, choices));
        }
        let mut releases = Vec::with_capacity(applications.len());
        for entry in applications {
            let application_id = package_application_id(
                &loader,
                base.bytes.path(),
                base.package.format,
                entry.application_id,
            )?;
            let title = application_base(application_id);
            let selected_update = selected_update(update.as_ref(), base.package.format, title);
            let release_add_ons = selected_add_ons(&add_ons, title);
            let content = ReleaseContent {
                base: base.package.clone(),
                update: match selected_update {
                    Some((package, _)) => Update::Package(package.clone()),
                    None if entry.own_update
                        && !matches!(selection.update, ImportUpdate::BaseOnly) =>
                    {
                        Update::Bundled
                    }
                    None => Update::BaseOnly,
                },
                add_ons: release_add_ons,
            };
            // Standalone programs without a control name use the imported file name.
            let name = if entry.application_id == 0 && !entry.control_present {
                source
                    .file_stem()
                    .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
            } else {
                entry.name
            };
            let program_index = 0;
            let thumbnail = self.thumbnail_or_warn(
                &mut loader,
                base.bytes.path(),
                source,
                entry.application_id,
                options,
            );
            releases.push(Release {
                id: Release::content_id(application_id, program_index, &content)?,
                application_id,
                program_index,
                name,
                publisher: entry.publisher,
                version: selected_update
                    .map_or(entry.display_version, |(_, version)| version.clone()),
                thumbnail,
                content,
                target: Some(entry.target),
            });
        }
        let components = update
            .into_iter()
            .map(|(package, _)| package)
            .chain(add_ons.into_iter().map(|(package, _)| package));
        let index = self.publish_packages(&mut loader, base, components)?;
        self.publish(&releases, Publication::Import(index))?;
        Ok(releases)
    }

    pub(super) fn publish_base(&self, release: &Release) -> Result<ObjectId, Error> {
        let content = ReleaseContent {
            base: release.content.base.clone(),
            update: Update::BaseOnly,
            add_ons: Vec::new(),
        };
        let id = Release::content_id(release.application_id, release.program_index, &content)?;
        if id == release.id || self.release(&id)?.is_some() {
            return Ok(id);
        }
        let (metadata, thumbnail) = self.inspect_base(release)?;
        let base = Release {
            id: id.clone(),
            application_id: release.application_id,
            program_index: release.program_index,
            name: if metadata.control_present {
                metadata.name
            } else {
                release.name.clone()
            },
            publisher: metadata.publisher,
            version: metadata.display_version,
            thumbnail,
            content,
            target: Some(metadata.target),
        };
        self.publish(&[base], Publication::Insert)?;
        Ok(id)
    }

    fn inspect_base(&self, release: &Release) -> Result<(ApplicationInfo, Option<Object>), Error> {
        let base = &release.content.base;
        let source = self.object_path(&base.object.id);
        let directory = tempfile::tempdir_in(self.root.join("objects"))?;
        let package = directory.path().join(base.filename());
        name_package(&source, &package)?;
        let mut loader = self.loader()?;
        base_only(&mut loader);
        let options = LaunchOptions {
            application_id: release.application_id,
            program_index: release.program_index,
            ..LaunchOptions::default()
        };
        let entry = inspect_base_metadata(&mut loader, &package, base.format, options)?;
        let thumbnail = self.thumbnail_or_warn(
            &mut loader,
            &package,
            &source,
            entry.application_id,
            options,
        );
        Ok((entry, thumbnail))
    }

    fn loader(&self) -> Result<ContentLoader, Error> {
        let mut keys = Default::default();
        KeyDiscovery::new(None, self.root.join("system")).reload(&mut keys)?;
        Ok(ContentLoader::new(
            keys,
            SelectionStore::new(self.root.join("selections")),
        ))
    }

    fn publish_packages(
        &self,
        loader: &mut ContentLoader,
        base: StagedPackage,
        components: impl Iterator<Item = StagedPackage>,
    ) -> Result<BTreeMap<String, PackageChoices>, Error> {
        base_only(loader);
        let mut index = BTreeMap::new();
        let packages = std::iter::once((base, PackageRole::Base))
            .chain(components.map(|package| (package, PackageRole::Component)));
        for (package, role) in packages {
            index.entry(package.package.filename()).or_insert_with(|| {
                PackageChoices::inspect(loader, &package.package, package.bytes.path(), role)
            });
            package
                .bytes
                .publish(&self.object_path(&package.package.object.id))?;
        }
        Ok(index)
    }

    fn thumbnail_or_warn(
        &self,
        loader: &mut ContentLoader,
        package: &Path,
        source: &Path,
        title: u64,
        options: LaunchOptions,
    ) -> Option<Object> {
        match self.thumbnail(loader, package, title, options) {
            Ok(thumbnail) => thumbnail,
            Err(error) => {
                log::warn!(target: "Library", "Couldn't build artwork for {}: {error}", source.display());
                None
            }
        }
    }

    fn thumbnail(
        &self,
        loader: &mut ContentLoader,
        path: &Path,
        title: u64,
        options: LaunchOptions,
    ) -> Result<Option<Object>, Error> {
        const MAX_IMAGE_DIMENSION: u32 = 1024;
        const THUMBNAIL_DIMENSION: u32 = 256;

        let Some(encoded) = loader.inspect_artwork(path, title, options)? else {
            return Ok(None);
        };
        let mut reader = image::ImageReader::new(io::Cursor::new(encoded)).with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
        limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
        limits.max_alloc = Some(16 << 20);
        reader.limits(limits);
        let decoded = reader
            .decode()?
            .thumbnail(THUMBNAIL_DIMENSION, THUMBNAIL_DIMENSION);
        let mut output = io::Cursor::new(Vec::new());
        decoded.write_to(&mut output, image::ImageFormat::Png)?;
        let bytes = output.into_inner();
        let staged = StagedObject::copy(
            &self.root.join("objects"),
            "",
            bytes.as_slice(),
            bytes.len() as u64,
        )?;
        let object = staged.object().clone();
        staged.publish(&self.object_path(&object.id))?;
        Ok(Some(object))
    }

    fn publish(&self, releases: &[Release], publication: Publication) -> Result<(), Error> {
        let _lock = self.lock()?;
        let insert_only = match publication {
            Publication::Import(index) => {
                // A reader can find the choice metadata as soon as the release is visible.
                self.update_package_choices(index)?;
                false
            }
            Publication::Insert => true,
        };
        let mut library = self.library()?;
        let mut changed = false;
        for release in releases {
            if let Some(existing) = library
                .releases
                .iter_mut()
                .find(|entry| entry.id == release.id)
            {
                if insert_only {
                    continue;
                }
                *existing = release.clone();
            } else {
                library.releases.push(release.clone());
            }
            changed = true;
        }
        if !changed {
            return Ok(());
        }
        library.releases.sort_by(|a, b| a.id.cmp(&b.id));
        let bytes = serde_json::to_vec(&library)?;
        jinnxd_catalog::write_file_atomically(&self.root.join("catalog.json"), &bytes)?;
        Ok(())
    }

    fn lock(&self) -> io::Result<File> {
        fs::create_dir_all(&self.root)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join("catalog.lock"))?;
        lock.lock()?;
        Ok(lock)
    }

    pub(super) fn library(&self) -> Result<Library, Error> {
        Ok(serde_json::from_slice(&self.library_bytes()?)?)
    }

    pub(crate) fn library_bytes(&self) -> Result<Vec<u8>, Error> {
        match fs::read(self.root.join("catalog.json")) {
            Ok(bytes) => Ok(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                Ok(serde_json::to_vec(&Library::default())?)
            }
            Err(error) => Err(error.into()),
        }
    }

    pub(crate) fn find_object(&self, id: &ObjectId) -> Result<Option<Object>, Error> {
        Ok(self
            .library()?
            .releases
            .iter()
            .flat_map(|release| {
                release
                    .content
                    .packages()
                    .map(|package| &package.object)
                    .chain(&release.thumbnail)
            })
            .find(|object| &object.id == id)
            .cloned())
    }

    pub(crate) fn release(&self, id: &ObjectId) -> Result<Option<Release>, Error> {
        Ok(self
            .library()?
            .releases
            .into_iter()
            .find(|release| &release.id == id))
    }

    pub(crate) fn object_path(&self, id: &ObjectId) -> PathBuf {
        self.root.join("objects").join(id.to_string())
    }
}

fn inspect_base_metadata(
    loader: &mut ContentLoader,
    package: &Path,
    format: PackageFormat,
    options: LaunchOptions,
) -> Result<ApplicationInfo, Error> {
    for entry in loader.inspect_library(package, options)? {
        let id = package_application_id(loader, package, format, entry.application_id)?;
        if id == options.application_id {
            return Ok(entry);
        }
    }
    Err(Error::MissingBase(options.application_id))
}

// The loader chooses a parser by extension. Inspect the stored object under
// a descriptive name without restaging it on filesystems that support links.
fn name_package(source: &Path, package: &Path) -> io::Result<()> {
    match fs::hard_link(source, package) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::Unsupported
                    | io::ErrorKind::CrossesDevices
                    | io::ErrorKind::PermissionDenied
            ) =>
        {
            fs::copy(source, package)?;
            Ok(())
        }
        result => result,
    }
}
