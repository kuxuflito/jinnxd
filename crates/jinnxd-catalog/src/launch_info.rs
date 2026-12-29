//! Metadata for the application a launch selects, without loading executable modules.
use crate::{
    ApplicationInfo, CatalogError, ContentFormat, ContentLoader, ContentMetadata, LaunchOptions,
    PackageFailureStage, PackageFormat, Result, archive,
    launch::{homebrew_program_id, read_nacp, read_nro_assets},
    library::apply_control,
    metadata::content_metadata,
};
use jinnxd_content::{GuestTarget, NroReader, cnmt::ContentMetaType, nacp::Nacp};
use jinnxd_filesystem::FileSystem;
use std::{fs, path::Path, sync::Arc};

impl ContentLoader {
    /// Inspects the selected application's identity for frontend launch preparation.
    ///
    /// Package applications honor `application_id` and `program_index` exactly.
    /// Root ExeFS packages and standalone inputs use their content identity.
    /// Absent control data keeps a filename as the fallback name. Executable
    /// modules and DLC are left for runtime preparation. Temporary selection
    /// overrides apply to the control data read here.
    ///
    /// # Errors
    /// Returns an error when the selected application or program is absent, or
    /// its headers, metadata, keys or control data cannot be read.
    pub fn inspect_launch(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<ApplicationInfo> {
        let mut info = ApplicationInfo {
            path: path.to_owned(),
            application_id: 0,
            name: path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: fs::metadata(path)?.len(),
            control_present: false,
            own_update: false,
            target: GuestTarget::Nx1,
        };
        let control = if path.is_dir() {
            let unpacked = self.open_unpacked(path)?;
            info.application_id = unpacked.program_id();
            info.target = unpacked.target();
            None
        } else {
            match ContentFormat::of(path) {
                Some(ContentFormat::Package(_)) => {
                    let (application_id, target, control) =
                        self.inspect_launch_package(path, options)?;
                    info.application_id = application_id;
                    info.target = target;
                    control
                }
                Some(ContentFormat::Nca) => {
                    let program = archive::open_nca_reader(
                        Box::new(fs::File::open(path)?),
                        self.keys(),
                        options.encoding,
                        options.nca_limits,
                    )?;
                    info.application_id = program.info().program_id & !0xf;
                    info.target = self.program_target(&program, options)?;
                    None
                }
                Some(ContentFormat::Nro) => {
                    let assets = read_nro_assets(NroReader::open(fs::File::open(path)?)?)?;
                    info.application_id = homebrew_program_id(&assets.control);
                    Some(assets.control)
                }
                Some(ContentFormat::Nso) => None,
                Some(ContentFormat::Nup) => {
                    return self
                        .inspect_nup(path, options)?
                        .into_iter()
                        .next()
                        .map(|(info, _)| info)
                        .ok_or(CatalogError::MissingProgram(options.application_id));
                }
                None => return Err(CatalogError::UnsupportedInput),
            }
        };
        if let Some(control) = control {
            let fallback = info.name.clone();
            apply_control(&mut info, &control, options.language)?;
            if info.name.trim().is_empty() {
                info.name = fallback;
            }
        }
        Ok(info)
    }

    fn inspect_launch_package(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<(u64, GuestTarget, Option<Nacp>)> {
        let package = self.open_package(path)?;
        let selected = match self.select_package_application(&package, options, |_, _| Ok(())) {
            Ok(selected) => selected,
            Err(error) => return self.inspect_exefs_fallback(path, package.as_ref(), error),
        };
        let (patch, updated, _) = self.selected_update(
            path,
            crate::application_base(selected.program.info().program_id),
            options,
        )?;
        let patch = patch.map(|(nca, _)| nca);
        let target = match self.read_nca_metadata(&selected.program, patch.as_ref(), options) {
            Ok(meta) => meta.metadata.view().target(),
            Err(CatalogError::MissingExeFs) => {
                return self.inspect_exefs_fallback(
                    path,
                    package.as_ref(),
                    CatalogError::package_load_failed(
                        PackageFailureStage::MissingExeFs,
                        CatalogError::MissingExeFs,
                    ),
                );
            }
            Err(error) => return Err(error),
        };
        let control = updated
            .or(selected.control)
            .map(|control| read_nacp(&control, self.keys(), options))
            .transpose()?;
        Ok((selected.metadata.application_id, target, control))
    }

    fn inspect_exefs_fallback(
        &self,
        path: &Path,
        package: &dyn FileSystem,
        error: CatalogError,
    ) -> Result<(u64, GuestTarget, Option<Nacp>)> {
        // Root ExeFS uses its NPDM identity only for package-load failures;
        // update and control-data errors propagate without this fallback.
        if error.package_failure().is_some()
            && package.entry_type("/main").is_ok()
            && !PackageFormat::of(path).is_some_and(PackageFormat::is_card)
        {
            let opened = self.open_package_exefs(path)?;
            return Ok((opened.program_id(), opened.target(), None));
        }
        Err(error)
    }

    /// Both launch inspection and runtime preparation use the same ordered
    /// application list: zero selects its first application, otherwise only
    /// the requested ID matches.
    pub(crate) fn selected_application(
        &self,
        package: &Arc<dyn FileSystem>,
        options: LaunchOptions,
    ) -> Result<Option<ContentMetadata>> {
        Ok(content_metadata(
            package,
            self.keys(),
            ContentMetaType::APPLICATION,
            options.encoding,
            options.nca_limits,
            options.integrity,
        )?
        .into_iter()
        .find(|application| {
            options.application_id == 0 || application.application_id == options.application_id
        }))
    }
}
