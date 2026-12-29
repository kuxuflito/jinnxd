//! Application-list metadata is read without allocating executable images.
use crate::{
    CatalogError, ContentFormat, ContentLoader, LaunchContent, LaunchOptions, PackageFormat,
    Result, archive, metadata::content_metadata,
};
use jinnxd_content::{
    GuestTarget,
    cnmt::{ContentMetaType, ContentType},
    nacp::Nacp,
    nca::{IntegrityPolicy, NcaContentType, NcaSectionRole},
};
use jinnxd_filesystem::{FileSystem, OpenMode};
use serde::Serialize;
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
#[derive(Clone, Debug, Serialize)]
pub struct ApplicationInfo {
    pub path: PathBuf,
    pub application_id: u64,
    pub name: String,
    pub publisher: String,
    pub display_version: String,
    pub file_size: u64,
    pub control_present: bool,
    /// The file carries an update for the application, which applies while no update
    /// selection is saved.
    pub own_update: bool,
    pub target: GuestTarget,
}
impl LaunchContent {
    /// The title ID shown by the Library, or zero for a file the Library
    /// identifies by path.
    pub fn library_title_id(&self) -> u64 {
        if self.content_metadata.is_some() && self.application_id != 0 {
            self.application_id
        } else if self.content_metadata.is_some() || self.is_standalone_homebrew() {
            control_title_id(&self.control)
        } else {
            0
        }
    }
}
impl ContentLoader {
    pub fn inspect_library(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<ApplicationInfo>> {
        Ok(self
            .inspect_with_control(path, options)?
            .into_iter()
            .map(|(info, _)| info)
            .collect())
    }
    /// The control properties of one application of a library entry, or
    /// `None` when the entry carries none for it.
    pub fn application_control(
        &mut self,
        path: &Path,
        application_id: u64,
        options: LaunchOptions,
    ) -> Result<Option<Nacp>> {
        Ok(self
            .inspect_with_control(path, options)?
            .into_iter()
            .find(|(info, _)| info.application_id == application_id)
            .and_then(|(_, control)| control))
    }
    fn inspect_with_control(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<(ApplicationInfo, Option<Nacp>)>> {
        let mut info = ApplicationInfo {
            path: path.to_owned(),
            application_id: 0,
            name: "Unknown".into(),
            publisher: "Unknown".into(),
            display_version: "0".into(),
            file_size: fs::metadata(path)?.len(),
            control_present: false,
            own_update: false,
            target: GuestTarget::Nx1,
        };
        match ContentFormat::of(path) {
            Some(ContentFormat::Package(format)) => {
                self.inspect_library_package(path, format, options, info)
            }
            Some(ContentFormat::Nca) => {
                let nca = archive::open_nca_reader(
                    Box::new(fs::File::open(path)?),
                    self.keys(),
                    options.encoding,
                    options.nca_limits,
                )?;
                if nca.info().content_type != NcaContentType::Program
                    || nca
                        .section_index(NcaSectionRole::Data)
                        .and_then(|index| nca.sections().find(|section| section.index == index))
                        .is_some_and(|section| section.has_patch)
                {
                    return Ok(Vec::new());
                }
                info.target = self.program_target(&nca, options)?;
                info.name = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                Ok(vec![(info, None)])
            }
            Some(ContentFormat::Nso) => {
                info.name = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                Ok(vec![(info, None)])
            }
            Some(ContentFormat::Nro) => inspect_library_nro(path, options, info),
            Some(ContentFormat::Nup) => self.inspect_nup(path, options),
            None => Err(CatalogError::UnsupportedInput),
        }
    }
    /// The applications of an NSP, PFS0, XCI, NSZ or XCZ, each with its control
    /// properties (an update's when one is selected).
    fn inspect_library_package(
        &mut self,
        path: &Path,
        format: PackageFormat,
        options: LaunchOptions,
        info: ApplicationInfo,
    ) -> Result<Vec<(ApplicationInfo, Option<Nacp>)>> {
        let is_card = format.is_card();
        let package = self.open_package(path)?;
        archive::import_tickets(package.as_ref(), self.keys_mut())?;
        let metadata = content_metadata(
            &package,
            self.keys(),
            ContentMetaType::APPLICATION,
            options.encoding,
            options.nca_limits,
            options.integrity,
        )?;
        let mut applications = Vec::new();
        for application in metadata {
            let base = application.nca_by_type(
                package.as_ref(),
                self.keys(),
                ContentType::PROGRAM,
                0,
                options.encoding,
                options.nca_limits,
            )?;
            let mut control = application.nca_by_type(
                package.as_ref(),
                self.keys(),
                ContentType::CONTROL,
                0,
                options.encoding,
                options.nca_limits,
            )?;
            let mut control_integrity = options.integrity;
            if let Some(base) = &base {
                let (_, updated_control, _) = self.selected_update(
                    path,
                    crate::application_base(base.info().program_id),
                    options,
                )?;
                if updated_control.is_some() {
                    control_integrity = IntegrityPolicy::Unchecked;
                    control = updated_control;
                }
            }
            let Some(control) = control else {
                continue;
            };
            let filesystem =
                archive::data_fs(&control, self.keys(), options.encoding, control_integrity)?;
            let property = read_control(filesystem.as_ref())?;
            let mut entry = info.clone();
            entry.application_id = application.application_id;
            apply_control(&mut entry, &property, options.language)?;
            applications.push((entry, property, base));
        }
        if !is_card {
            applications.truncate(1);
        }
        let mut listed = Vec::with_capacity(applications.len());
        for (mut entry, property, base) in applications {
            if let Some(base) = &base {
                entry.target = self.program_target(base, options)?;
            }
            listed.push((entry, Some(property)));
        }
        if listed.is_empty() && !is_card && package.entry_type("/main").is_ok() {
            // A missing `main.npdm` rejects the package.
            package.open_file("/main.npdm", OpenMode::READ)?;
            let mut entry = info;
            entry.target = crate::launch::read_npdm(package.as_ref())?.view().target();
            listed.push((entry, None));
        }
        Ok(listed)
    }
}
fn inspect_library_nro(
    path: &Path,
    options: LaunchOptions,
    mut info: ApplicationInfo,
) -> Result<Vec<(ApplicationInfo, Option<Nacp>)>> {
    let mut file = fs::File::open(path)?;
    file.seek(SeekFrom::Start(0x18))?;
    let mut asset_offset = [0; 4];
    file.read_exact(&mut asset_offset)?;
    let asset_offset = i32::from_le_bytes(asset_offset);
    seek_nro(&mut file, asset_offset)?;
    let mut magic = [0; 4];
    let has_assets = match file.read_exact(&mut magic) {
        Ok(()) => &magic == b"ASET",
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(error) => return Err(error.into()),
    };
    if has_assets {
        let property = read_nro_control(&mut file, asset_offset)?;
        if property.titles()?[0].name == "Switch Verification" {
            return Ok(Vec::new());
        }
        apply_control(&mut info, &property, options.language)?;
        Ok(vec![(info, Some(property))])
    } else {
        info.name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        Ok(vec![(info, None)])
    }
}
fn seek_nro(file: &mut fs::File, position: i32) -> Result<()> {
    let position = u64::try_from(position).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "negative NRO metadata position",
        )
    })?;
    file.seek(SeekFrom::Start(position))?;
    Ok(())
}
fn read_nro_control(file: &mut fs::File, asset_offset: i32) -> Result<Nacp> {
    // The list caller reads the icon descriptor followed by NACP offset/size;
    // executable and embedded RomFS bytes are never materialized here.
    seek_nro(file, asset_offset.wrapping_add(8))?;
    let mut descriptors = [0; 0x20];
    file.read_exact(&mut descriptors)?;
    let offset = u64::from_le_bytes(descriptors[0x10..0x18].try_into().unwrap()) as i32;
    let size = u64::from_le_bytes(descriptors[0x18..0x20].try_into().unwrap()) as i32;
    if size < 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "negative NRO NACP size",
        )
        .into());
    }
    seek_nro(file, asset_offset.wrapping_add(offset))?;
    let mut data = Vec::new();
    file.take((size as u64).min(0x4001))
        .read_to_end(&mut data)?;
    if data.len() > 0x4000 {
        return Err(CatalogError::ResourceLimit);
    }
    // A short read at the end of the file is copied into a zeroed property
    // block before the metadata is interpreted.
    let mut property = [0; 0x4000];
    property[..data.len()].copy_from_slice(&data);
    Ok(Nacp::parse(&property)?)
}
fn read_control(filesystem: &dyn FileSystem) -> Result<Nacp> {
    let mut bytes = [0; 0x4000];
    filesystem
        .open_file("/control.nacp", OpenMode::READ)?
        .read(0, &mut bytes)?;
    Ok(Nacp::parse(&bytes)?)
}
pub(crate) fn apply_control(
    info: &mut ApplicationInfo,
    control: &Nacp,
    language: usize,
) -> Result<()> {
    info.control_present = !control.is_empty();
    let titles = control.titles()?;
    let requested = titles.get(language);
    info.name = requested
        .map(|title| title.name.clone())
        .unwrap_or_default();
    info.publisher = requested
        .map(|title| title.publisher.clone())
        .unwrap_or_default();
    if info.name.trim().is_empty()
        && let Some(title) = titles.iter().find(|title| !title.name.is_empty())
    {
        info.name = title.name.clone();
    }
    if info.publisher.trim().is_empty()
        && let Some(title) = titles.iter().find(|title| !title.publisher.is_empty())
    {
        info.publisher = title.publisher.clone();
    }
    if info.application_id == 0 {
        info.application_id = control_title_id(control);
    }
    info.display_version = control.display_version();
    Ok(())
}

fn control_title_id(control: &Nacp) -> u64 {
    if control.save_data_owner_id() != 0 {
        control.save_data_owner_id()
    } else if control.presence_group_id() != 0 {
        control.presence_group_id()
    } else if control.add_on_content_base_id() != 0 {
        control.add_on_content_base_id().wrapping_sub(0x1000)
    } else {
        0
    }
}
