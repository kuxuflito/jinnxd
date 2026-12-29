//! Content-only section opening for filesystem export.
use crate::{CatalogError, ContentLoader, LaunchOptions, PackageFormat, Result, archive};
use jinnxd_content::{
    nca::{IntegrityPolicy, NcaContentType, NcaSectionFormat, NcaSectionRole},
    partition::PartitionArchive,
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{FileSystem, PartitionFileSystem, RomFileSystem};
use std::{fs::File, path::Path, sync::Arc};
impl ContentLoader {
    /// Does not parse executable images or create a guest process. Export remains
    /// usable when a supported archive has no executable accepted by launch.
    pub fn open_section_file_system(
        &mut self,
        path: &Path,
        role: NcaSectionRole,
        options: LaunchOptions,
    ) -> Result<Arc<dyn FileSystem>> {
        if crate::ContentFormat::of(path) == Some(crate::ContentFormat::Nup) {
            return self.nup_section(path, role, options);
        }
        let extension = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        let mut base = None;
        let mut patch = None;
        if extension == "nca" {
            base = Some(archive::open_nca_reader(
                Box::new(File::open(path)?),
                self.keys(),
                options.encoding,
                options.nca_limits,
            )?);
        } else if PackageFormat::of(path).is_some() {
            let fs = self.open_package(path)?;
            for name in archive::entries(fs.as_ref())?
                .into_iter()
                .filter(|name| name.ends_with(".nca"))
            {
                let nca = archive::open_nca(
                    fs.as_ref(),
                    &format!("/{name}"),
                    self.keys(),
                    options.encoding,
                    options.nca_limits,
                )?;
                if nca.info().content_type != NcaContentType::Program {
                    continue;
                }
                let is_patch = nca
                    .section_index(NcaSectionRole::Data)
                    .and_then(|index| nca.sections().find(|section| section.index == index))
                    .is_some_and(|section| section.has_patch);
                if is_patch {
                    patch = Some(nca);
                } else {
                    base = Some(nca);
                }
            }
        } else {
            return Err(CatalogError::UnsupportedInput);
        }
        let base = base.ok_or(CatalogError::MissingProgram(options.application_id))?;
        let (saved_patch, _, _) = self.selected_update(
            path,
            crate::application_base(base.info().program_id),
            options,
        )?;
        if saved_patch.is_some() {
            patch = saved_patch.map(|(nca, _)| nca);
        }
        let index = base
            .section_index(role)
            .ok_or(CatalogError::UnsupportedInput)?;
        let section = if let Some(patch) = patch.as_ref().filter(|patch| {
            patch
                .sections()
                .any(|section| section.index == index && section.extent.is_some())
        }) {
            base.open_section_with_patch(
                patch,
                index,
                archive::section_keys(&base, index, self.keys(), options.encoding)?,
                archive::section_keys(patch, index, self.keys(), options.encoding)?,
                IntegrityPolicy::Verify,
            )?
        } else {
            base.open_section(
                index,
                archive::section_keys(&base, index, self.keys(), options.encoding)?,
                IntegrityPolicy::Verify,
            )?
        };
        match section.format() {
            NcaSectionFormat::Pfs0 => Ok(Arc::new(PartitionFileSystem::new(
                PartitionArchive::open(section, archive::PARTITION_LIMITS)?,
            ))),
            NcaSectionFormat::RomFs => Ok(Arc::new(RomFileSystem::new(RomFsArchive::open(
                section,
                RomFsLimits {
                    max_metadata_bytes: 64 << 20,
                    max_entries: 1 << 20,
                },
            )?))),
        }
    }
}
