use crate::{
    CatalogError, ContentFormat, PackageFailureStage, PackageFormat, Result, SelectionStore,
    archive::{self, Nca, Reader},
    compressed_package::{CompressedPackage, DecompressionMonitor, LaunchDecompression},
    metadata::{ContentMetadata, Versions, content_metadata_versions},
};
use jinnxd_content::{
    ExecutableImage, GuestTarget, NroAssetType, NroReader,
    cnmt::{ContentMetaType, ContentType},
    keys::KeySet,
    nacp::{NACP_SIZE, Nacp},
    nca::{
        IntegrityPolicy, NcaContentType, NcaEncoding, NcaLimits, NcaSectionReader, NcaSectionRole,
    },
    npdm::{self, Npdm},
    parse_nso,
    partition::PartitionArchive,
    xci::FileRange,
};
use jinnxd_filesystem::{
    ContentStream, FileSystem, FsError, HostFileSystem, OpenMode, PartitionFileSystem, Storage,
    StreamStorage,
};
use std::{
    fs,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Copy, Debug)]
pub struct LaunchOptions {
    pub application_id: u64,
    pub program_index: u8,
    pub language: usize,
    pub integrity: IntegrityPolicy,
    pub encoding: NcaEncoding,
    pub nca_limits: NcaLimits,
    /// Bounds eagerly read NSO files and ExeFS modules. NRO asset payloads stay
    /// file-backed; their size does not count toward this allocation limit.
    pub max_file_bytes: usize,
    pub max_image_bytes: u32,
    pub max_total_image_bytes: usize,
}
impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            application_id: 0,
            program_index: 0,
            language: 0,
            integrity: IntegrityPolicy::Verify,
            encoding: NcaEncoding::Encrypted,
            nca_limits: NcaLimits::default(),
            max_file_bytes: 512 << 20,
            max_image_bytes: 512 << 20,
            max_total_image_bytes: 512 << 20,
        }
    }
}
#[derive(Default)]
pub struct ProgramMetadata {
    bytes: Option<Vec<u8>>,
}
impl ProgramMetadata {
    pub fn from_bytes(bytes: Vec<u8>) -> std::result::Result<Self, npdm::NpdmError> {
        npdm::parse_npdm(&bytes)?;
        Ok(Self { bytes: Some(bytes) })
    }
    pub fn view(&self) -> Npdm<'_> {
        match self.bytes.as_deref() {
            Some(bytes) => npdm::parse_npdm(bytes).expect("validated owned NPDM"),
            None => npdm::homebrew_default(),
        }
    }
    pub fn bytes(&self) -> Option<&[u8]> {
        self.bytes.as_deref()
    }
    pub(crate) fn check_target(&self, expected: GuestTarget) -> Result<()> {
        let actual = self.view().target();
        if actual != expected {
            return Err(CatalogError::GuestTargetMismatch { expected, actual });
        }
        Ok(())
    }
}
pub struct ExecutableModule {
    pub name: String,
    pub image: ExecutableImage,
}
/// An opened ExeFS whose original identity is available before partition
/// replacement, executable modules or external RomFS storage are opened.
pub struct OpenedExeFs {
    source: PathBuf,
    exefs: Arc<dyn FileSystem>,
    metadata: ProgramMetadata,
    program_id: u64,
    homebrew: bool,
    add_on_content: crate::AddOnContentCatalog,
}
impl OpenedExeFs {
    pub fn target(&self) -> GuestTarget {
        self.metadata.view().target()
    }
    pub fn program_id(&self) -> u64 {
        self.program_id
    }
    pub fn replace_partition(&mut self, exefs: Arc<dyn FileSystem>) -> Result<()> {
        let metadata = read_npdm(exefs.as_ref())?;
        metadata.check_target(self.target())?;
        self.metadata = metadata;
        self.exefs = exefs;
        Ok(())
    }
    pub fn prepare(self, romfs: Option<&Path>, options: LaunchOptions) -> Result<LaunchContent> {
        let program_id = self.program_id();
        let modules = read_modules(self.exefs.as_ref(), options)?;
        let romfs = romfs
            .map(|path| jinnxd_filesystem::open_romfs_storage(path).map_err(CatalogError::Io))
            .transpose()?;
        Ok(LaunchContent {
            source: self.source,
            application_id: program_id,
            program_id,
            program_index: 0,
            metadata: self.metadata,
            control: Nacp::empty(),
            modules,
            exefs: Some(self.exefs),
            romfs,
            content_metadata: None,
            homebrew: self.homebrew,
            program_name: String::new(),
            display_version: String::new(),
            add_on_content: self.add_on_content,
        })
    }
}
/// Prepared host content, without process creation or permission grants. Each
/// filesystem/storage retains its backing. Runtime owns process creation, rollback,
/// service registration and configuration, and may replace views and modules.
pub struct LaunchContent {
    pub source: PathBuf,
    pub application_id: u64,
    pub program_id: u64,
    pub program_index: u8,
    pub metadata: ProgramMetadata,
    pub control: Nacp,
    pub modules: Vec<ExecutableModule>,
    pub exefs: Option<Arc<dyn FileSystem>>,
    pub romfs: Option<Arc<dyn Storage>>,
    pub content_metadata: Option<ContentMetadata>,
    pub homebrew: bool,
    pub program_name: String,
    pub display_version: String,
    pub add_on_content: crate::AddOnContentCatalog,
}
impl LaunchContent {
    pub fn target(&self) -> GuestTarget {
        self.metadata.view().target()
    }
    /// A metadata-only mod cannot change the selected guest architecture.
    pub fn replace_metadata(&mut self, metadata: ProgramMetadata) -> Result<()> {
        metadata.check_target(self.target())?;
        self.metadata = metadata;
        Ok(())
    }
    /// Standalone NRO/NSO loads bypass ExeFS mods and application caches.
    /// An NSP-as-ExeFS fallback uses those ExeFS loader responsibilities.
    pub fn is_standalone_homebrew(&self) -> bool {
        self.homebrew && self.exefs.is_none()
    }
    /// Reload metadata and executable modules from a mod's ExeFS. The original
    /// program ID remains the identity used for mod selection and process creation.
    pub fn replace_exefs(
        &mut self,
        exefs: Arc<dyn FileSystem>,
        options: LaunchOptions,
    ) -> Result<()> {
        let metadata = read_npdm(exefs.as_ref())?;
        metadata.check_target(self.target())?;
        let modules = read_modules(exefs.as_ref(), options)?;
        self.metadata = metadata;
        self.modules = modules;
        self.exefs = Some(exefs);
        Ok(())
    }
}
struct SelectedNca {
    base: Nca,
    patch: Option<Nca>,
    control: Option<Nca>,
    metadata: Option<ContentMetadata>,
}
pub(crate) struct NcaMetadata {
    pub romfs: Option<Arc<dyn Storage>>,
    pub exefs: Arc<dyn FileSystem>,
    pub metadata: ProgramMetadata,
}
/// An NCA a content meta entry chose, with that entry's content ID.
pub(crate) type ChosenNca = (Nca, [u8; 16]);
pub(crate) struct PackageApplication {
    pub metadata: ContentMetadata,
    pub program: Nca,
    pub program_content_id: [u8; 16],
    pub control: Option<Nca>,
}
pub struct ContentLoader {
    keys: KeySet,
    selections: SelectionStore,
    /// Watches launch-time decompression; launches without one decompress
    /// unwatched.
    decompression: Option<Arc<dyn DecompressionMonitor>>,
    aoc: crate::AddOnContentCatalog,
    overrides: LaunchSelectionOverrides,
}
/// Temporary launch choices. Explicit selection commands use `SelectionStore`
/// to commit durable choices; these overrides never rewrite its files.
#[derive(Clone, Debug, Default)]
pub struct LaunchSelectionOverrides {
    pub selected_update: Option<PathBuf>,
    pub update_version: Option<u32>,
    pub dlc: Option<Vec<crate::DlcContainer>>,
}
impl ContentLoader {
    pub fn new(keys: KeySet, selections: SelectionStore) -> Self {
        let aoc = crate::AddOnContentCatalog::with_selections(selections.clone());
        Self {
            keys,
            selections,
            decompression: None,
            aoc,
            overrides: Default::default(),
        }
    }
    pub fn keys(&self) -> &KeySet {
        &self.keys
    }
    pub fn keys_mut(&mut self) -> &mut KeySet {
        &mut self.keys
    }
    pub fn selections(&self) -> &SelectionStore {
        &self.selections
    }
    pub fn set_selection_overrides(&mut self, overrides: LaunchSelectionOverrides) {
        self.overrides = overrides;
    }
    pub fn add_on_content(&self) -> &crate::AddOnContentCatalog {
        &self.aoc
    }
    pub fn set_decompression_monitor(&mut self, monitor: Arc<dyn DecompressionMonitor>) {
        self.decompression = Some(monitor);
    }
    /// Opens a package; an NSZ or XCZ shows each NCZ entry as its NCA.
    pub(crate) fn open_package(&self, path: &Path) -> Result<Arc<dyn FileSystem>> {
        let package = archive::open_package(path)?;
        if PackageFormat::of(path).is_some_and(PackageFormat::is_compressed) {
            Ok(Arc::new(self.open_compressed_package(package)?))
        } else {
            Ok(package)
        }
    }
    fn open_compressed_package(&self, package: Arc<dyn FileSystem>) -> Result<CompressedPackage> {
        CompressedPackage::open(package, &self.selections, self.keys.key("header_key"))
    }
    /// Decompresses the NCAs a launch runs, named by their content IDs, that
    /// its base and update packages store as NCZ and the cache lacks, so that
    /// the game does not wait for them. An update bundled in the base package
    /// is the same package.
    fn decompress_for_launch(
        &self,
        base: &Path,
        update: Option<&Path>,
        contents: &[String],
    ) -> Result<()> {
        let update = update
            .filter(|update| !jinnxd_filesystem::host_paths_equal(base, update).unwrap_or(false));
        let mut packages = Vec::new();
        for path in std::iter::once(base).chain(update) {
            if PackageFormat::of(path).is_some_and(PackageFormat::is_compressed) {
                packages.push(self.open_compressed_package(archive::open_package(path)?)?);
            }
        }
        let total = packages
            .iter()
            .map(|package| package.uncached_bytes(contents))
            .sum();
        if total == 0 {
            return Ok(());
        }
        let monitor = self.decompression.as_deref();
        let mut launch = LaunchDecompression::new(monitor, total);
        let result = packages
            .iter()
            .try_for_each(|package| package.decompress(contents, &mut launch));
        if let Some(monitor) = monitor {
            monitor.finished();
        }
        result
    }
    /// Dispatch by input kind. Package launches (NSP, PFS0, XCI, NSZ and XCZ) call
    /// `register` after base/control selection and before checking the main program;
    /// other kinds never call it.
    pub fn prepare_with_registration(
        &mut self,
        path: &Path,
        options: LaunchOptions,
        register: impl FnOnce(&dyn FileSystem, &KeySet) -> Result<()>,
    ) -> Result<LaunchContent> {
        if path.is_dir() {
            return self.open_unpacked(path)?.prepare(None, options);
        }
        match ContentFormat::of(path) {
            Some(ContentFormat::Package(_)) => {
                self.prepare_package_with_registration(path, options, register)
            }
            Some(ContentFormat::Nca) => self.prepare_nca_file(path, options),
            Some(ContentFormat::Nup) => self.prepare_nup(path, options),
            Some(format @ (ContentFormat::Nro | ContentFormat::Nso)) => {
                self.prepare_homebrew(path, format, options)
            }
            None => Err(CatalogError::UnsupportedInput),
        }
    }
    /// Raw NCA loading does not select saved updates or clear add-on content.
    fn prepare_nca_file(&self, path: &Path, options: LaunchOptions) -> Result<LaunchContent> {
        let reader: Reader = Box::new(fs::File::open(path)?);
        let base =
            archive::open_nca_reader(reader, &self.keys, options.encoding, options.nca_limits)?;
        self.prepare_nca(
            path,
            SelectedNca {
                base,
                patch: None,
                control: None,
                metadata: None,
            },
            options,
        )
    }
    /// Calls registration after base/control selection and before the main-program
    /// check, update selection or add-on mutation. Runtime callers supply the
    /// program index map registration; errors become caught failed results.
    /// The callback sees the opened package and ticket-imported keys so it can
    /// scan every NCA, including when no application/main program was selected.
    fn prepare_package_with_registration(
        &mut self,
        path: &Path,
        options: LaunchOptions,
        register: impl FnOnce(&dyn FileSystem, &KeySet) -> Result<()>,
    ) -> Result<LaunchContent> {
        let package = self.open_package(path)?;
        let PackageApplication {
            metadata: app,
            program: base,
            program_content_id,
            control,
        } = self.select_package_application(&package, options, register)?;
        let title_base = crate::application_base(base.info().program_id);
        let (patch, updated_control, update_path) =
            self.selected_update(path, title_base, options)?;
        let (patch, patch_content_id) = patch.unzip();
        self.load_selected_add_ons(title_base)?;
        let contents: Vec<String> = [Some(program_content_id), patch_content_id]
            .into_iter()
            .flatten()
            .map(|id| archive::hex(&id))
            .collect();
        self.decompress_for_launch(path, update_path.as_deref(), &contents)?;
        self.prepare_nca(
            path,
            SelectedNca {
                base,
                patch,
                control: updated_control.or(control),
                metadata: Some(app),
            },
            options,
        )
        .map_err(|error| {
            if matches!(error, CatalogError::MissingExeFs) {
                CatalogError::package_load_failed(PackageFailureStage::MissingExeFs, error)
            } else {
                error
            }
        })
    }
    pub(crate) fn selection_overrides(&self) -> &LaunchSelectionOverrides {
        &self.overrides
    }

    pub(crate) fn load_selected_add_ons(&mut self, title_base: u64) -> Result<()> {
        self.aoc.clear();
        let dlc = match &self.overrides.dlc {
            Some(dlc) => dlc.clone(),
            None => self.selections.dlc(title_base)?,
        };
        for container in dlc {
            for content in container.dlc_nca_list.ok_or(CatalogError::NullDlcList)? {
                if let Some(path) = container
                    .path
                    .as_deref()
                    .filter(|path| Path::new(path).is_file())
                    && content.is_enabled
                {
                    self.aoc.add(
                        content.title_id,
                        PathBuf::from(path),
                        content.path,
                        false,
                        &mut self.keys,
                    )?;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn select_package_application(
        &mut self,
        package: &Arc<dyn FileSystem>,
        options: LaunchOptions,
        register: impl FnOnce(&dyn FileSystem, &KeySet) -> Result<()>,
    ) -> Result<PackageApplication> {
        // TryLoad catches selection and registration exceptions. Absent and
        // non-Program main selections also return a failed result.
        let selection = (|| -> Result<_> {
            archive::import_tickets(package.as_ref(), &mut self.keys)?;
            let app = self.selected_application(package, options)?;
            let (base, control) = if let Some(app) = app.as_ref() {
                let base = app.content_by_type(
                    package.as_ref(),
                    &self.keys,
                    ContentType::PROGRAM,
                    options.program_index,
                    options.encoding,
                    options.nca_limits,
                )?;
                let control = app.nca_by_type(
                    package.as_ref(),
                    &self.keys,
                    ContentType::CONTROL,
                    options.program_index,
                    options.encoding,
                    options.nca_limits,
                )?;
                (base, control)
            } else {
                (None, None)
            };
            register(package.as_ref(), &self.keys)?;
            let (base, program_content_id) =
                base.ok_or(CatalogError::MissingProgram(options.application_id))?;
            if base.info().content_type != NcaContentType::Program {
                return Err(CatalogError::MissingProgram(options.application_id));
            }
            Ok(PackageApplication {
                metadata: app.expect("selected program belongs to an application"),
                program: base,
                program_content_id,
                control,
            })
        })();
        selection.map_err(|error| {
            CatalogError::package_load_failed(PackageFailureStage::BaseSelection, error)
        })
    }

    /// The update selected for the title of the package `game`.
    pub(crate) fn selected_update(
        &mut self,
        game: &Path,
        title_base: u64,
        options: LaunchOptions,
    ) -> Result<(Option<ChosenNca>, Option<Nca>, Option<PathBuf>)> {
        let path = match &self.overrides.selected_update {
            Some(path) => path.clone(),
            None => self
                .selections
                .saved_update(title_base, game)?
                .unwrap_or_default(),
        };
        let version = self.overrides.update_version;
        let missing = |version| CatalogError::MissingUpdate {
            application: title_base,
            version,
        };
        if !path.is_file() {
            if let Some(version) = version {
                return Err(missing(version));
            }
            return Ok((None, None, None));
        }
        let package = self.open_package(&path)?;
        archive::import_tickets(package.as_ref(), &mut self.keys)?;
        let versions = if version.is_some() {
            Versions::All
        } else {
            Versions::First
        };
        for meta in content_metadata_versions(
            &package,
            &self.keys,
            ContentMetaType::PATCH,
            options.encoding,
            options.nca_limits,
            options.integrity,
            versions,
        )? {
            if crate::application_base(meta.application_id) != title_base
                || version.is_some_and(|version| meta.version != version)
            {
                continue;
            }
            let program = meta.content_by_type(
                package.as_ref(),
                &self.keys,
                ContentType::PROGRAM,
                options.program_index,
                options.encoding,
                options.nca_limits,
            )?;
            let control = meta.nca_by_type(
                package.as_ref(),
                &self.keys,
                ContentType::CONTROL,
                options.program_index,
                options.encoding,
                options.nca_limits,
            )?;
            if version.is_some() && program.is_none() {
                continue;
            }
            return Ok((program, control, Some(path)));
        }
        if let Some(version) = version {
            return Err(missing(version));
        }
        Ok((None, None, Some(path)))
    }
    fn prepare_nca(
        &self,
        path: &Path,
        selected: SelectedNca,
        options: LaunchOptions,
    ) -> Result<LaunchContent> {
        let SelectedNca {
            base,
            patch,
            control,
            metadata: meta,
        } = selected;
        let NcaMetadata {
            romfs,
            exefs,
            metadata,
        } = self.read_nca_metadata(&base, patch.as_ref(), options)?;
        let control = if let Some(control) = control {
            read_nacp(&control, &self.keys, options)?
        } else {
            Nacp::empty()
        };
        let modules = read_modules(exefs.as_ref(), options)?;
        let program_id = metadata.view().program_id();
        let program_name = runtime_name(&control, options.language, program_id, false)?;
        Ok(LaunchContent {
            source: path.to_owned(),
            application_id: meta
                .as_ref()
                .map_or(base.info().program_id & !0xf, |m| m.application_id),
            program_id,
            program_index: (base.info().program_id & 0xf) as u8,
            metadata,
            display_version: control.display_version(),
            control,
            modules,
            exefs: Some(exefs),
            romfs,
            content_metadata: meta,
            homebrew: false,
            program_name,
            add_on_content: self.aoc.clone(),
        })
    }
    /// Opens data/code section views and NPDM in preparation order, without
    /// reading executable modules or control data.
    pub(crate) fn read_nca_metadata(
        &self,
        base: &Nca,
        patch: Option<&Nca>,
        options: LaunchOptions,
    ) -> Result<NcaMetadata> {
        // Sections open in a fixed order: data before code, NPDM before control,
        // then executable modules.
        let romfs = self
            .open_program_section(base, patch, NcaSectionRole::Data, options)?
            .map(|r| {
                StreamStorage::new(ContentStream::new(r)).map(|r| Arc::new(r) as Arc<dyn Storage>)
            })
            .transpose()?;
        let exefs = self.open_program_exefs(base, patch, options)?;
        let metadata = read_npdm(exefs.as_ref())?;
        if patch.is_some() {
            let base_metadata = read_npdm(self.open_program_exefs(base, None, options)?.as_ref())?;
            metadata.check_target(base_metadata.view().target())?;
        }
        Ok(NcaMetadata {
            romfs,
            exefs,
            metadata,
        })
    }

    /// The console a program NCA is built for, read from its NPDM. An update
    /// must name the same console, so the base program decides.
    pub(crate) fn program_target(
        &self,
        program: &Nca,
        options: LaunchOptions,
    ) -> Result<GuestTarget> {
        let exefs = self.open_program_exefs(program, None, options)?;
        Ok(read_npdm(exefs.as_ref())?.view().target())
    }

    fn open_program_exefs(
        &self,
        base: &Nca,
        patch: Option<&Nca>,
        options: LaunchOptions,
    ) -> Result<Arc<dyn FileSystem>> {
        let code = self
            .open_program_section(base, patch, NcaSectionRole::Code, options)?
            .ok_or(CatalogError::MissingExeFs)?;
        Ok(Arc::new(PartitionFileSystem::new(PartitionArchive::open(
            code,
            archive::PARTITION_LIMITS,
        )?)))
    }

    /// The section `role` of `base`, layered under `patch` when one is given;
    /// `None` when the section is absent or its keys are unavailable.
    fn open_program_section(
        &self,
        base: &Nca,
        patch: Option<&Nca>,
        role: NcaSectionRole,
        options: LaunchOptions,
    ) -> Result<Option<NcaSectionReader<Reader>>> {
        let selected = patch.unwrap_or(base);
        let Some(index) = selected.section_index(role) else {
            return Ok(None);
        };
        if archive::section_keys(selected, index, &self.keys, options.encoding).is_err() {
            return Ok(None);
        }
        let base_keys = archive::section_keys(base, index, &self.keys, options.encoding)?;
        let reader = if let Some(patch) = patch {
            base.open_section_with_patch(
                patch,
                index,
                base_keys,
                archive::section_keys(patch, index, &self.keys, options.encoding)?,
                options.integrity,
            )?
        } else {
            base.open_section(index, base_keys, options.integrity)?
        };
        Ok(Some(reader))
    }

    /// Read the original NPDM before allowing mods to replace the partition.
    pub fn open_package_exefs(&self, path: &Path) -> Result<OpenedExeFs> {
        if PackageFormat::of(path).is_some_and(PackageFormat::is_card) {
            return Err(CatalogError::UnsupportedInput);
        }
        let exefs = self.open_package(path)?;
        let metadata = read_npdm(exefs.as_ref())?;
        Ok(OpenedExeFs {
            source: path.to_owned(),
            exefs,
            program_id: metadata.view().program_id(),
            metadata,
            homebrew: true,
            add_on_content: self.aoc.clone(),
        })
    }
    /// Runtime callers ensure saves using this original NPDM before finishing
    /// content preparation.
    pub fn open_unpacked(&self, path: &Path) -> Result<OpenedExeFs> {
        let exefs: Arc<dyn FileSystem> = Arc::new(HostFileSystem::open(path, false)?);
        let metadata = read_npdm(exefs.as_ref())?;
        Ok(OpenedExeFs {
            source: path.to_owned(),
            exefs,
            program_id: metadata.view().program_id(),
            metadata,
            homebrew: false,
            add_on_content: self.aoc.clone(),
        })
    }
    fn prepare_homebrew(
        &self,
        path: &Path,
        format: ContentFormat,
        options: LaunchOptions,
    ) -> Result<LaunchContent> {
        let image_limit = options
            .max_image_bytes
            .min(options.max_total_image_bytes.min(u32::MAX as usize) as u32);
        let mut control = Nacp::empty();
        let mut program_id = 0;
        let program_name;
        let (image, romfs) = if format == ContentFormat::Nro {
            let mut reader = NroReader::open(fs::File::open(path)?)?;
            let image = reader.read_image(image_limit)?;
            let assets = read_nro_assets(reader)?;
            control = assets.control;
            program_id = homebrew_program_id(&control);
            program_name = runtime_name(&control, options.language, program_id, true)?;
            let romfs = assets
                .romfs
                .map(|range| -> Result<Arc<dyn Storage>> {
                    Ok(Arc::new(StreamStorage::new(FileRange::new(
                        assets.source,
                        range.start,
                        range.end - range.start,
                    )?)?))
                })
                .transpose()?;
            (image, romfs)
        } else {
            let mut bytes = Vec::new();
            fs::File::open(path)?
                .take((options.max_file_bytes as u64).saturating_add(1))
                .read_to_end(&mut bytes)?;
            if bytes.len() > options.max_file_bytes {
                return Err(CatalogError::ResourceLimit);
            }
            program_name = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            (parse_nso(&bytes, image_limit)?, None)
        };
        Ok(LaunchContent {
            source: path.to_owned(),
            application_id: program_id,
            program_id,
            program_index: 0,
            metadata: ProgramMetadata::default(),
            display_version: control.display_version(),
            control,
            modules: vec![ExecutableModule {
                name: if format == ContentFormat::Nro {
                    String::new()
                } else {
                    program_name.clone()
                },
                image,
            }],
            exefs: None,
            romfs,
            content_metadata: None,
            homebrew: true,
            program_name,
            add_on_content: self.aoc.clone(),
        })
    }
}

pub(crate) struct NroAssets {
    pub source: fs::File,
    pub control: Nacp,
    pub romfs: Option<Range<u64>>,
}

pub(crate) fn read_nro_assets(mut reader: NroReader<fs::File>) -> Result<NroAssets> {
    let assets = reader.assets()?;
    let mut source = reader.into_inner();
    let mut control = Nacp::empty();
    let mut romfs = None;
    if let Some(assets) = assets {
        let range = assets.section(NroAssetType::RomFs);
        if !range.is_empty() {
            romfs = Some(range);
        }
        let nacp = assets.section(NroAssetType::Nacp);
        if !nacp.is_empty() {
            if nacp.end - nacp.start < NACP_SIZE as u64 {
                return Err(jinnxd_content::metadata::MetadataError::Truncated.into());
            }
            let mut bytes = [0; NACP_SIZE];
            FileRange::new(&mut source, nacp.start, nacp.end - nacp.start)?
                .read_exact(&mut bytes)?;
            control = Nacp::parse(&bytes)?;
            if control.titles()?[0].name == "Switch Verification" {
                return Err(CatalogError::VerificationHomebrew);
            }
        }
    }
    Ok(NroAssets {
        source,
        control,
        romfs,
    })
}

pub(crate) fn homebrew_program_id(control: &Nacp) -> u64 {
    if control.presence_group_id() != 0 {
        control.presence_group_id()
    } else if control.save_data_owner_id() != 0 {
        control.save_data_owner_id()
    } else if control.add_on_content_base_id() != 0 {
        control.add_on_content_base_id().wrapping_sub(0x1000)
    } else {
        0
    }
}
pub(crate) fn read_npdm(fs: &dyn FileSystem) -> Result<ProgramMetadata> {
    let data = match archive::read_file(fs, "/main.npdm", npdm::MAX_NPDM_SIZE) {
        Ok(b) => b,
        Err(CatalogError::Fs(FsError::PATH_NOT_FOUND)) => {
            log::warn!(target: "Loader", "GetNpdm: NPDM file not found, using default values!");
            return Ok(ProgramMetadata::default());
        }
        Err(e) => return Err(e),
    };
    Ok(ProgramMetadata::from_bytes(data)?)
}
pub(crate) fn read_modules(
    fs: &dyn FileSystem,
    options: LaunchOptions,
) -> Result<Vec<ExecutableModule>> {
    let mut result = Vec::new();
    let mut remaining = options.max_total_image_bytes;
    for name in [
        "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5",
        "subsdk6", "subsdk7", "subsdk8", "subsdk9", "sdk",
    ] {
        let file = match fs.open_file(&format!("/{name}"), OpenMode::READ) {
            Ok(file) => file,
            Err(FsError::PATH_NOT_FOUND) => continue,
            Err(e) => return Err(e.into()),
        };
        let bytes = archive::read_handle(file, options.max_file_bytes)?;
        let limit = options
            .max_image_bytes
            .min(remaining.min(u32::MAX as usize) as u32);
        let image = parse_nso(&bytes, limit)?;
        remaining -= image.program().len();
        result.push(ExecutableModule {
            name: name.into(),
            image,
        });
    }
    Ok(result)
}
pub(crate) fn read_nacp(control: &Nca, keys: &KeySet, options: LaunchOptions) -> Result<Nacp> {
    let fs = archive::data_fs(control, keys, options.encoding, options.integrity)?;
    let file = match fs.open_file("/control.nacp", OpenMode::READ) {
        Ok(f) => f,
        Err(_) => return Ok(Nacp::empty()),
    };
    let mut bytes = [0; 0x4000];
    #[expect(
        clippy::let_underscore_must_use,
        reason = "failed control reads retain zeroed or partially read NACP fields"
    )]
    let _ = file.read(0, &mut bytes);
    Ok(Nacp::parse(&bytes)?)
}
/// The title name for the selected language. When that name is blank, the
/// fallback loop only takes empty names, so the result stays blank. The name
/// also becomes the guest process name, so this fallback changes only together
/// with the console's process naming rule, which needs console evidence.
fn runtime_name(
    control: &Nacp,
    language: usize,
    program_id: u64,
    homebrew: bool,
) -> Result<String> {
    if !homebrew && program_id <= 0x010000000000ffff {
        return Ok(String::new());
    }
    let titles = control.titles()?;
    let mut name = titles
        .get(language)
        .map_or(String::new(), |t| t.name.clone());
    if name.trim().is_empty() {
        for title in titles {
            if title.name.is_empty() {
                name = title.name
            }
        }
    }
    Ok(name)
}
