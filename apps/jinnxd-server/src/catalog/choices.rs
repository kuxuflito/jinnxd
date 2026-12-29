use super::{Catalog, Error, Publication, package_choices::FamilyChoices};
use jinnxd_catalog::application_base;
use jinnxd_local::{
    AddOn, AddOns, ObjectId, Package, PackageFormat, Release, ReleaseContent, Update,
};
use std::collections::BTreeMap;

pub(crate) struct UpdateChoice {
    pub(crate) package: Package,
    pub(crate) version: u32,
    pub(crate) label: String,
}

impl UpdateChoice {
    pub(crate) fn value(&self) -> String {
        format!("{}.{}", self.package.filename(), self.version)
    }
}

pub(crate) struct DlcChoice {
    pub(crate) package: Package,
    pub(crate) content: AddOn,
}

impl DlcChoice {
    pub(crate) fn value(&self) -> ObjectId {
        let filename = self.package.filename();
        let title = self.content.title_id;
        let path = &self.content.path;
        ObjectId::digest(format!("{filename}:{title:016x}:{path}").as_bytes())
    }
}

pub(crate) struct ReleaseChoices {
    pub(crate) base_version: String,
    pub(crate) updates: Vec<UpdateChoice>,
    pub(crate) dlc: BTreeMap<u64, Vec<DlcChoice>>,
    pub(crate) unavailable_packages: usize,
}

impl ReleaseChoices {
    pub(crate) fn current_update(&self, content: &ReleaseContent) -> Option<&UpdateChoice> {
        let package = content.update.package(&content.base)?;
        let mut choices = self
            .updates
            .iter()
            .filter(|choice| &choice.package == package);
        match content.update.version() {
            Some(version) => choices.find(|choice| choice.version == version),
            None if package.format == PackageFormat::Nup => {
                choices.max_by_key(|choice| choice.version)
            }
            None => choices.next(),
        }
    }

    fn select(&self, release: &Release, form: &[u8]) -> Result<(ReleaseContent, String), Error> {
        let mut update = None;
        let mut selected_dlc = BTreeMap::new();
        for (field, value) in form_urlencoded::parse(form) {
            match field.as_ref() {
                "update" if update.is_none() => update = Some(value),
                "dlc" if value.is_empty() => {}
                "dlc" => {
                    let id: ObjectId = value.parse().map_err(|_| Error::InvalidSelection)?;
                    let choice = self
                        .dlc
                        .values()
                        .flatten()
                        .find(|choice| choice.value() == id)
                        .ok_or(Error::InvalidSelection)?;
                    if selected_dlc
                        .insert(choice.content.title_id, choice)
                        .is_some()
                    {
                        return Err(Error::InvalidSelection);
                    }
                }
                _ => return Err(Error::InvalidSelection),
            }
        }

        let base = &release.content.base;
        let (update, version) = match update.as_deref() {
            Some("base") => (Update::BaseOnly, self.base_version.clone()),
            Some(value) => {
                let choice = self
                    .updates
                    .iter()
                    .find(|choice| choice.value() == value)
                    .ok_or(Error::InvalidSelection)?;
                let update = Update::Versioned {
                    package: choice.package.clone(),
                    version: choice.version,
                };
                (update, choice.label.clone())
            }
            None => return Err(Error::InvalidSelection),
        };

        let mut add_ons = BTreeMap::new();
        for choice in selected_dlc.into_values() {
            add_ons
                .entry(choice.package.filename())
                .or_insert_with(|| AddOns {
                    package: choice.package.clone(),
                    contents: Vec::new(),
                })
                .contents
                .push(choice.content.clone());
        }
        Ok((
            ReleaseContent {
                base: base.clone(),
                update,
                add_ons: add_ons.into_values().collect(),
            },
            version,
        ))
    }
}

impl Catalog {
    pub(crate) fn choices(
        &self,
        release: &Release,
        releases: &[Release],
    ) -> Result<ReleaseChoices, Error> {
        let base = &release.content.base;
        let index = self.package_choices()?;
        let metadata = index
            .get(&base.filename())
            .and_then(|package| package.bases.as_ref())
            .and_then(|bases| bases.get(&release.application_id))
            .ok_or(Error::MissingBase(release.application_id))?;
        let mut choices = ReleaseChoices {
            base_version: metadata.version.clone(),
            updates: Vec::new(),
            dlc: BTreeMap::new(),
            unavailable_packages: 0,
        };
        if !metadata.selectable_content {
            return Ok(choices);
        }
        let family = application_base(release.application_id);
        let mut packages = BTreeMap::from([(base.filename(), (base, true))]);
        for other in releases {
            let related = application_base(other.application_id) == family;
            for package in other.content.packages() {
                let potentially_related = related || package != &other.content.base;
                let (_, may_hold_choices) = packages
                    .entry(package.filename())
                    .or_insert((package, false));
                *may_hold_choices |= potentially_related;
            }
        }
        for (filename, (package, potentially_related)) in packages {
            match index.get(&filename) {
                Some(metadata) => {
                    if let Some(family_choices) = metadata.families.get(&family) {
                        choices.add_package(family_choices, package, release);
                    }
                    choices.unavailable_packages +=
                        usize::from(potentially_related && metadata.incomplete);
                }
                None if potentially_related => choices.unavailable_packages += 1,
                None => {}
            }
        }
        Ok(choices)
    }

    pub(crate) fn publish_selection(
        &self,
        id: &ObjectId,
        form: &[u8],
    ) -> Result<Option<ObjectId>, Error> {
        let library = self.library()?;
        let Some(release) = library.releases.iter().find(|release| &release.id == id) else {
            return Ok(None);
        };
        let choices = self.choices(release, &library.releases)?;
        let (content, version) = choices.select(release, form)?;
        if let Some(existing) = library.releases.iter().find(|other| {
            other.application_id == release.application_id
                && other.program_index == release.program_index
                && other.content.base == content.base
                && other.content.add_ons == content.add_ons
                && (other.content.update == content.update
                    || choices
                        .current_update(&other.content)
                        .is_some_and(|current| {
                            content.update.version() == Some(current.version)
                                && content.update.package(&content.base) == Some(&current.package)
                        }))
        }) {
            return Ok(Some(existing.id.clone()));
        }
        let selected = Release {
            id: Release::content_id(release.application_id, release.program_index, &content)?,
            content,
            version,
            ..release.clone()
        };
        self.publish(std::slice::from_ref(&selected), Publication::Insert)?;
        Ok(Some(selected.id))
    }
}

impl ReleaseChoices {
    fn add_package(&mut self, metadata: &FamilyChoices, package: &Package, release: &Release) {
        let nup = package.format == PackageFormat::Nup;
        if nup == (release.content.base.format == PackageFormat::Nup) {
            self.updates.extend(
                metadata
                    .updates
                    .iter()
                    .filter(|choice| {
                        !nup || choice.title_id & 0xf == u64::from(release.program_index)
                    })
                    .map(|choice| UpdateChoice {
                        package: package.clone(),
                        version: choice.version,
                        label: choice.label.clone(),
                    }),
            );
        }
        for choice in &metadata.dlc {
            self.dlc
                .entry(choice.title_id)
                .or_default()
                .push(DlcChoice {
                    package: package.clone(),
                    content: choice.clone(),
                });
        }
    }
}
