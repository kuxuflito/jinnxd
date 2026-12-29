use super::{Catalog, Error, name_package, package_application_id};
use jinnxd_catalog::{ContentLoader, LaunchOptions, LaunchSelectionOverrides, application_base};
use jinnxd_local::{AddOn, Package, PackageFormat};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs, io,
    path::{Path, PathBuf},
};

pub(super) fn base_only(loader: &mut ContentLoader) {
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(PathBuf::new()),
        ..Default::default()
    });
}

pub(super) enum PackageRole {
    Base,
    Component,
}

#[derive(Deserialize, Serialize)]
pub(super) struct PackageChoices {
    pub(super) bases: Option<BTreeMap<u64, BaseChoice>>,
    pub(super) families: BTreeMap<u64, FamilyChoices>,
    pub(super) incomplete: bool,
}

#[derive(Deserialize, Serialize)]
pub(super) struct BaseChoice {
    pub(super) version: String,
    pub(super) selectable_content: bool,
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct FamilyChoices {
    pub(super) updates: Vec<PackageUpdate>,
    pub(super) dlc: Vec<AddOn>,
}

#[derive(Deserialize, Serialize)]
pub(super) struct PackageUpdate {
    pub(super) title_id: u64,
    pub(super) version: u32,
    pub(super) label: String,
}

impl PackageChoices {
    pub(super) fn inspect(
        loader: &mut ContentLoader,
        package: &Package,
        path: &Path,
        role: PackageRole,
    ) -> Self {
        let options = LaunchOptions::default();
        let supports_content = !matches!(package.format, PackageFormat::Nro | PackageFormat::Pfs0);
        let mut incomplete = false;
        let mut record_error = |error: Error| {
            incomplete = true;
            log::warn!(target: "Library", "Couldn't inspect {}: {error}", package.filename());
        };
        let bases = match role {
            PackageRole::Base => {
                let inspected = (|| {
                    let mut bases = BTreeMap::new();
                    for entry in loader.inspect_library(path, options)? {
                        let id = package_application_id(
                            loader,
                            path,
                            package.format,
                            entry.application_id,
                        )?;
                        bases.insert(
                            id,
                            BaseChoice {
                                version: entry.display_version,
                                selectable_content: entry.application_id != 0 && supports_content,
                            },
                        );
                    }
                    Ok(bases)
                })();
                match inspected {
                    Ok(bases) => Some(bases),
                    Err(error) => {
                        record_error(error);
                        None
                    }
                }
            }
            PackageRole::Component => None,
        };
        let mut families = BTreeMap::<u64, FamilyChoices>::new();
        match loader.inspect_update_versions(path, options) {
            Ok(updates) => {
                for choice in updates {
                    families
                        .entry(application_base(choice.metadata.application_id))
                        .or_default()
                        .updates
                        .push(PackageUpdate {
                            title_id: choice.metadata.title_id,
                            version: choice.metadata.version,
                            label: choice.display_version,
                        });
                }
            }
            Err(error) => record_error(error.into()),
        }
        match loader.inspect_add_on_content(path, options) {
            Ok(choices) => {
                for choice in choices {
                    families
                        .entry(application_base(choice.title_id))
                        .or_default()
                        .dlc
                        .push(AddOn {
                            title_id: choice.title_id,
                            path: choice.nca_path,
                        });
                }
            }
            Err(error) => record_error(error.into()),
        }
        Self {
            bases,
            families,
            incomplete,
        }
    }

    fn missing_bases(&self) -> bool {
        self.bases.as_ref().is_none_or(BTreeMap::is_empty)
    }
}

impl Catalog {
    pub(super) fn package_choices(&self) -> Result<BTreeMap<String, PackageChoices>, Error> {
        match fs::read(self.root.join("package-choices.json")) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn update_package_choices(
        &self,
        packages: BTreeMap<String, PackageChoices>,
    ) -> Result<(), Error> {
        let mut index = self.package_choices()?;
        for (filename, mut package) in packages {
            if let Some(existing) = index.get_mut(&filename) {
                if package.missing_bases() {
                    package.bases = existing.bases.take().or(package.bases);
                }
                if package.incomplete && !existing.incomplete {
                    package.families = std::mem::take(&mut existing.families);
                    package.incomplete = false;
                }
            }
            index.insert(filename, package);
        }
        self.write_package_choices(&index)
    }

    fn write_package_choices(&self, index: &BTreeMap<String, PackageChoices>) -> Result<(), Error> {
        let bytes = serde_json::to_vec(index)?;
        Ok(jinnxd_catalog::write_file_atomically(
            &self.root.join("package-choices.json"),
            &bytes,
        )?)
    }

    // Catalogs written without package choices need them for the Library page.
    pub(crate) fn refresh_package_choices(&self) -> Result<(), Error> {
        let (library, index) = {
            let _lock = self.lock()?;
            (self.library()?, self.package_choices()?)
        };
        let mut bases = BTreeMap::new();
        let mut components = BTreeMap::new();
        for release in &library.releases {
            let base = &release.content.base;
            bases.insert(base.filename(), base);
            for package in release
                .content
                .packages()
                .filter(|package| *package != base)
            {
                components.insert(package.filename(), package);
            }
        }
        bases.retain(|filename, _| {
            index
                .get(filename)
                .is_none_or(PackageChoices::missing_bases)
        });
        components
            .retain(|filename, _| !index.contains_key(filename) && !bases.contains_key(filename));
        drop(index);
        if bases.is_empty() && components.is_empty() {
            return Ok(());
        }
        let objects = self.root.join("objects");
        fs::create_dir_all(&objects)?;
        let directory = tempfile::tempdir_in(objects)?;
        let mut loader = self.loader()?;
        base_only(&mut loader);
        let missing = bases
            .into_iter()
            .map(|(filename, package)| (filename, package, PackageRole::Base))
            .chain(
                components
                    .into_iter()
                    .map(|(filename, package)| (filename, package, PackageRole::Component)),
            );
        let mut inspected = BTreeMap::new();
        for (filename, package, role) in missing {
            let path = directory.path().join(&filename);
            if let Err(error) = name_package(&self.object_path(&package.object.id), &path) {
                log::warn!(target: "Library", "Couldn't inspect {filename}: {error}");
                continue;
            }
            inspected.insert(
                filename,
                PackageChoices::inspect(&mut loader, package, &path, role),
            );
            fs::remove_file(path)?;
        }
        self.fill_package_choices(inspected)
    }

    fn fill_package_choices(
        &self,
        inspected: BTreeMap<String, PackageChoices>,
    ) -> Result<(), Error> {
        if inspected.is_empty() {
            return Ok(());
        }
        let _lock = self.lock()?;
        let mut index = self.package_choices()?;
        let mut changed = false;
        for (filename, package) in inspected {
            match index.entry(filename) {
                Entry::Vacant(entry) => {
                    entry.insert(package);
                }
                Entry::Occupied(mut entry)
                    if entry.get().missing_bases() && !package.missing_bases() =>
                {
                    let existing = entry.get_mut();
                    existing.bases = package.bases;
                    if existing.incomplete && !package.incomplete {
                        existing.families = package.families;
                        existing.incomplete = false;
                    }
                }
                Entry::Occupied(_) => continue,
            }
            changed = true;
        }
        if changed {
            self.write_package_choices(&index)?;
        }
        Ok(())
    }
}
