use crate::{
    ContentLoader, ContentMetadata, LaunchOptions, PackageFormat, Result, archive,
    metadata::{Versions, content_metadata_versions},
};
use jinnxd_content::{
    cnmt::{ContentMetaType, ContentType},
    nacp::Nacp,
    nca::{IntegrityPolicy, NcaContentType},
};
use jinnxd_filesystem::{FileSystem, OpenMode};
use std::path::{Path, PathBuf};
/// Update metadata from an explicitly supplied application container.
pub struct UpdateChoice {
    pub metadata: ContentMetadata,
    pub display_version: String,
    pub path: PathBuf,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct AddOnContentChoice {
    pub title_id: u64,
    pub container: PathBuf,
    pub nca_path: String,
}
impl ContentLoader {
    pub fn inspect_updates(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<UpdateChoice>> {
        if crate::ContentFormat::of(path) == Some(crate::ContentFormat::Nup) {
            return self.nup_updates(path);
        }
        self.inspect_nca_updates(path, options, Versions::First)
    }

    /// Lists every update version in a container for release selection.
    pub fn inspect_update_versions(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<UpdateChoice>> {
        if crate::ContentFormat::of(path) == Some(crate::ContentFormat::Nup) {
            return self.nup_update_versions(path);
        }
        self.inspect_nca_updates(path, options, Versions::All)
    }

    fn inspect_nca_updates(
        &mut self,
        path: &Path,
        options: LaunchOptions,
        versions: Versions,
    ) -> Result<Vec<UpdateChoice>> {
        if !holds_content_metadata(path) {
            return Ok(Vec::new());
        }
        let fs = self.open_package(path)?;
        archive::import_tickets(fs.as_ref(), self.keys_mut())?;
        let mut results = Vec::new();
        for meta in content_metadata_versions(
            &fs,
            self.keys(),
            ContentMetaType::PATCH,
            options.encoding,
            options.nca_limits,
            options.integrity,
            versions,
        )? {
            let program = meta.nca_by_type(
                fs.as_ref(),
                self.keys(),
                ContentType::PROGRAM,
                options.program_index,
                options.encoding,
                options.nca_limits,
            )?;
            let control = meta.nca_by_type(
                fs.as_ref(),
                self.keys(),
                ContentType::CONTROL,
                options.program_index,
                options.encoding,
                options.nca_limits,
            )?;
            if program.is_none() {
                continue;
            }
            let mut display_version = match control {
                Some(control) => {
                    let fs = archive::data_fs(
                        &control,
                        self.keys(),
                        options.encoding,
                        IntegrityPolicy::Unchecked,
                    )?;
                    strict_control(fs.as_ref())?.display_version()
                }
                None if matches!(versions, Versions::All) => String::new(),
                None => continue,
            };
            if matches!(versions, Versions::All) && display_version.trim().is_empty() {
                display_version = meta.version.to_string();
            }
            results.push(UpdateChoice {
                metadata: meta,
                display_version,
                path: path.to_owned(),
            });
        }
        Ok(results)
    }
    pub fn inspect_add_on_content(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<AddOnContentChoice>> {
        if crate::ContentFormat::of(path) == Some(crate::ContentFormat::Nup) {
            return self.nup_add_ons(path);
        }
        if !holds_content_metadata(path) {
            return Ok(Vec::new());
        }
        let fs = self.open_package(path)?;
        archive::import_tickets(fs.as_ref(), self.keys_mut())?;
        let mut results = Vec::new();
        for name in archive::entries(fs.as_ref())?
            .into_iter()
            .filter(|n| n.ends_with(".nca"))
        {
            let path_in_archive = format!("/{name}");
            let file = fs.open_file(&path_in_archive, OpenMode::READ)?;
            if let Ok(nca) = archive::open_nca_reader(
                Box::new(archive::FileReader::new(file)),
                self.keys(),
                options.encoding,
                options.nca_limits,
            ) && nca.info().content_type == NcaContentType::PublicData
            {
                results.push(AddOnContentChoice {
                    title_id: nca.info().program_id,
                    container: path.to_owned(),
                    nca_path: path_in_archive,
                });
            }
        }
        Ok(results)
    }
}
fn strict_control(fs: &dyn FileSystem) -> Result<Nacp> {
    let file = fs.open_file("/control.nacp", OpenMode::READ)?;
    let mut b = [0; 0x4000];
    file.read(0, &mut b)?;
    Ok(Nacp::parse(&b)?)
}
/// Packages that carry content metadata; a bare PFS0 does not.
fn holds_content_metadata(path: &Path) -> bool {
    PackageFormat::of(path).is_some_and(|format| format != PackageFormat::Pfs0)
}
