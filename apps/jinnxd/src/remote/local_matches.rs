use super::{Cancellation, Cancelled, cache};
use crate::{config::Config, frontend_services::store::ConfigStore};
use jinnxd_catalog::SelectionStore;
use jinnxd_host::ui::Entry;
use jinnxd_local::{
    AddOn, AddOns, Object, ObjectError, ObjectId, Package, PackageFormat, Release, ReleaseContent,
    Update,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    time::SystemTime,
};

const INDEX_LIMIT: u64 = 64 << 20;

#[derive(Debug, thiserror::Error)]
pub(super) enum Error {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Index(#[from] serde_json::Error),
    #[error(transparent)]
    Selection(#[from] jinnxd_catalog::CatalogError),
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error(transparent)]
    Cache(#[from] cache::Error),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("release match index is too large")]
    IndexLimit,
    #[error("unsupported game package")]
    PackageFormat,
    #[error("game package changed")]
    PackageChanged,
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct Matches {
    pub(super) paths: BTreeMap<ObjectId, PathBuf>,
    digests: BTreeMap<PathBuf, Digest>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Digest {
    modified: SystemTime,
    object: Object,
}

impl Matches {
    pub(super) fn read(directory: &Path) -> Self {
        match Self::load(directory) {
            Ok(index) => index,
            Err(error) => {
                log::warn!(target: "Library", "Couldn't read local release matches: {error}");
                Self::default()
            }
        }
    }

    fn load(directory: &Path) -> Result<Self, Error> {
        let input = match File::open(Self::path(directory)) {
            Ok(input) => input,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(error) => return Err(error.into()),
        };
        if input.metadata()?.len() > INDEX_LIMIT {
            return Err(Error::IndexLimit);
        }
        Ok(serde_json::from_reader(io::BufReader::new(input))?)
    }

    fn path(directory: &Path) -> PathBuf {
        directory.join("local-releases.json")
    }

    pub(super) fn update(
        mut self,
        directory: &Path,
        store: &ConfigStore,
        entries: &[Entry],
        releases: &[Release],
        cancel: &Cancellation,
    ) -> Result<Self, Error> {
        let selections = SelectionStore::new(store.data.join("games"));
        let mut current = Self::default();
        let mut by_title = BTreeMap::<u64, Vec<&Release>>::new();
        for release in releases {
            by_title
                .entry(release.application_id)
                .or_default()
                .push(release);
        }
        let mut used_paths = BTreeSet::new();
        for entry in entries {
            cancel.check()?;
            let Some(releases) = by_title.get(&entry.application_id) else {
                continue;
            };
            if entry.application_id == 0
                || !releases.iter().any(|release| {
                    release.content.base.object.length == entry.file_size
                        && Some(release.content.base.format)
                            == PackageFormat::from_path(&entry.path)
                })
            {
                continue;
            }
            let result = store
                .effective_scope(jinnxd_host::frontend::services::SettingsScope::of_game(
                    entry,
                ))
                .map_err(Error::Config)
                .and_then(|config| {
                    let id = release_id(entry, &selections, &config, |path| {
                        self.package(path, cancel)
                    })?;
                    Ok((id, config))
                });
            let (id, config) = match result {
                Ok(result) => result,
                Err(Error::Cancelled(error)) => return Err(error.into()),
                Err(error) => {
                    log::debug!(target: "Library", "Couldn't verify local release {}: {error}", entry.path.display());
                    continue;
                }
            };
            if let Some(release) = releases.iter().find(|release| release.id == id)
                && used_paths.insert((entry.path.clone(), entry.application_id))
            {
                let program = cache::release_program_id(release);
                if cache::uses_release_cache(&config, &store.data, program) {
                    let seeded = cache::seed_local(&store.data, release, cancel);
                    cancel.check()?;
                    seeded?;
                }
                current
                    .paths
                    .entry(release.id.clone())
                    .or_insert_with(|| entry.path.clone());
            }
        }
        cancel.check()?;
        current.digests = self.digests;
        let bytes = serde_json::to_vec(&current)?;
        jinnxd_catalog::write_file_atomically(&Self::path(directory), &bytes)?;
        Ok(current)
    }

    pub(super) fn is_current(
        &self,
        entry: &Entry,
        release: &Release,
        config: &Config,
        data: &Path,
    ) -> bool {
        let selections = SelectionStore::new(data.join("games"));
        release_id(entry, &selections, config, |path| self.cached_package(path))
            .is_ok_and(|id| id == release.id)
    }

    fn cached_package(&self, path: &Path) -> Result<Package, Error> {
        let format = PackageFormat::from_path(path).ok_or(Error::PackageFormat)?;
        let metadata = fs::metadata(path)?;
        let modified = metadata.modified()?;
        let known = self
            .digests
            .get(path)
            .filter(|known| known.modified == modified && known.object.length == metadata.len())
            .ok_or(Error::PackageChanged)?;
        Ok(Package {
            object: known.object.clone(),
            format,
        })
    }

    fn package(&mut self, path: &Path, cancel: &Cancellation) -> Result<Package, Error> {
        cancel.check()?;
        if let Ok(package) = self.cached_package(path) {
            return Ok(package);
        }
        let format = PackageFormat::from_path(path).ok_or(Error::PackageFormat)?;
        let modified = fs::metadata(path)?.modified()?;
        let inspected = Object::inspect_while(path, || cancel.check().map_err(io::Error::other));
        cancel.check()?;
        let object = inspected?;
        let current = fs::metadata(path)?;
        if current.modified()? != modified || object.length != current.len() {
            return Err(Error::PackageChanged);
        }
        self.digests.insert(
            path.to_owned(),
            Digest {
                modified,
                object: object.clone(),
            },
        );
        Ok(Package { object, format })
    }
}

fn release_id(
    entry: &Entry,
    selections: &SelectionStore,
    config: &Config,
    mut package: impl FnMut(&Path) -> Result<Package, Error>,
) -> Result<ObjectId, Error> {
    let family = jinnxd_catalog::application_base(entry.application_id);
    let base = package(&entry.path)?;
    let override_selection = config.selection_overrides();
    let selected = match override_selection.selected_update {
        Some(path) => Some(path),
        None => selections.saved_update(family, &entry.path)?,
    };
    let update = match selected {
        None if entry.own_update => Update::Bundled,
        Some(path) if path.is_file() => {
            let package = package(&path)?;
            if let Some(version) = override_selection.update_version {
                Update::Versioned { package, version }
            } else if package == base && base.format == PackageFormat::Nup {
                Update::Bundled
            } else {
                Update::Package(package)
            }
        }
        _ => Update::BaseOnly,
    };
    let registered = match override_selection.dlc {
        Some(containers) => containers,
        None => selections.dlc(family)?,
    };
    let mut add_ons = Vec::new();
    for container in registered {
        let contents = container
            .dlc_nca_list
            .into_iter()
            .flatten()
            .filter_map(|entry| {
                let path = entry.path?;
                (entry.is_enabled && jinnxd_catalog::application_base(entry.title_id) == family)
                    .then_some(AddOn {
                        title_id: entry.title_id,
                        path,
                    })
            })
            .collect::<Vec<_>>();
        if !contents.is_empty()
            && let Some(path) = container.path
        {
            let package = package(Path::new(&path))?;
            add_ons.push(AddOns { package, contents });
        }
    }
    Ok(Release::content_id(
        entry.application_id,
        config.launch.program_index,
        &ReleaseContent {
            base,
            update,
            add_ons,
        },
    )?)
}
