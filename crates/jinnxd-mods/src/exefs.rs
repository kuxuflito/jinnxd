//! ExeFS mods and executable patches: partition replacement, module
//! replacement and stubs, and NSO and NRO patches.

use crate::{
    LOG_TARGET, Mod, ModError, ModLoader, eq_ignore_case, files, name_of, split_extension,
};
use jinnxd_catalog::{ExecutableModule, LaunchContent, LaunchOptions, ProgramMetadata};
use jinnxd_content::{ExecutableImage, parse_nso, partition::PartitionArchive};
use jinnxd_filesystem::{FileSystem, PartitionFileSystem};
use jinnxd_patches::{IpSwitchPatcher, IpsPatcher, MemPatch};
use md5::{Digest, Md5};
use std::sync::Arc;

/// The executable slots of an ExeFS, in load order.
const EXEFS_PREFIXES: [&str; 13] = [
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];
const PARTITION_LIMITS: jinnxd_content::partition::PartitionLimits =
    jinnxd_content::partition::PartitionLimits {
        max_metadata_bytes: 16 << 20,
        max_entries: 65536,
    };
/// NSO patch offsets count the 0x100-byte NSO header, which the program lacks.
const NSO_PROTECTED_OFFSET: u32 = 0x100;

/// What ExeFS mods changed besides the modules.
#[derive(Default)]
struct ModLoadResult {
    /// A mod's `main.npdm`, which replaces the program's.
    npdm: Option<ProgramMetadata>,
    /// The hash of the replaced modules, the translation cache selector;
    /// `None` when no module was replaced.
    hash: Option<String>,
}

impl ModLoader {
    /// The mod steps for an application launch prepared by the catalog: ExeFS
    /// partition replacement (reloading metadata and modules), module
    /// replacement and stubs, the mod's `main.npdm`, then NSO patches. Returns
    /// the translation cache selector hash.
    ///
    /// Unpacked launches collect mods without search directories first, so
    /// only patches found earlier in that collection apply.
    pub fn apply_exefs_to_launch(
        &self,
        launch: &mut LaunchContent,
        options: LaunchOptions,
    ) -> Result<Option<String>, ModError> {
        let program_id = launch.program_id;
        if let Some(exefs) = self.replace_exefs_partition(program_id)? {
            launch.replace_exefs(exefs, options)?;
        }
        self.apply_exefs_files_to_launch(launch, options)
    }

    /// Apply module replacements, NPDM override and NSO patches after the
    /// caller has selected the whole partition and read its modules.
    pub fn apply_exefs_files_to_launch(
        &self,
        launch: &mut LaunchContent,
        options: LaunchOptions,
    ) -> Result<Option<String>, ModError> {
        let program_id = launch.program_id;
        let result = self.apply_exefs_mods(program_id, &mut launch.modules, options)?;
        if let Some(npdm) = result.npdm {
            launch.replace_metadata(npdm)?;
        }
        let mut images: Vec<_> = launch.modules.iter_mut().map(|m| &mut m.image).collect();
        self.apply_nso_patches(program_id, &mut images)?;
        Ok(result.hash)
    }

    /// After process creation, layers the launch's RomFS with the mods of the
    /// final metadata's program id.
    pub fn apply_romfs_to_launch(&self, launch: &mut LaunchContent) -> Result<(), ModError> {
        if let Some(romfs) = launch.romfs.take() {
            launch.romfs = Some(self.apply_romfs_mods(launch.metadata.view().program_id(), romfs)?);
        }
        Ok(())
    }

    /// The first `exefs.nsp` of the application, enabled or not.
    pub fn replace_exefs_partition(
        &self,
        application_id: u64,
    ) -> Result<Option<Arc<dyn FileSystem>>, ModError> {
        let Some(mods) = self
            .mods(application_id)
            .filter(|mods| !mods.exefs_containers.is_empty())
        else {
            return Ok(None);
        };
        if mods.exefs_containers.len() > 1 {
            log::warn!(target: LOG_TARGET, "ReplaceExefsPartition: Multiple ExeFS partition replacements detected");
        }
        log::info!(target: LOG_TARGET, "ReplaceExefsPartition: Using replacement ExeFS partition");
        let mut file = std::fs::File::open(&mods.exefs_containers[0].path)?;
        // The replacement must be PFS0; HFS0 fails the signature check.
        let mut magic = [0; 4];
        let is_pfs0 = std::io::Read::read_exact(&mut file, &mut magic).is_ok() && magic == *b"PFS0";
        if !is_pfs0 {
            return Err(ModError::Rejected(
                "ResultFs.PartitionSignatureVerificationFailed (2002-4644)".into(),
            ));
        }
        Ok(Some(Arc::new(PartitionFileSystem::new(
            PartitionArchive::open(file, PARTITION_LIMITS)?,
        ))))
    }

    /// Per enabled `exefs` mod directory, a module file replaces the module
    /// (the first mod wins), `<module>.stub` removes it unless replaced, and
    /// `main.npdm` replaces the metadata. A stub for a module the program lacks
    /// fails the launch.
    fn apply_exefs_mods(
        &self,
        application_id: u64,
        modules: &mut Vec<ExecutableModule>,
        options: LaunchOptions,
    ) -> Result<ModLoadResult, ModError> {
        let mut result = ModLoadResult::default();
        let Some(mods) = self
            .mods(application_id)
            .filter(|mods| !mods.exefs_dirs.is_empty())
        else {
            return Ok(result);
        };
        let mut slots: [Option<ExecutableModule>; 13] = Default::default();
        for module in modules.drain(..) {
            if let Some(index) = EXEFS_PREFIXES.iter().position(|name| *name == module.name) {
                slots[index] = Some(module);
            }
        }
        let mut replaced = [false; 13];
        let mut stubbed = [false; 13];
        let mut digests = Vec::new();
        for mod_ in mods.exefs_dirs.iter().filter(|mod_| mod_.enabled) {
            for (index, name) in EXEFS_PREFIXES.iter().enumerate() {
                let file = mod_.path.join(name);
                if file.is_file() {
                    if replaced[index] {
                        log::warn!(target: LOG_TARGET, "ApplyExefsMods: Multiple replacements to '{name}'");
                        continue;
                    }
                    replaced[index] = true;
                    let bytes = std::fs::read(&file)?;
                    slots[index] = Some(ExecutableModule {
                        name: (*name).to_owned(),
                        image: parse_nso(&bytes, options.max_image_bytes)?,
                    });
                    log::info!(target: LOG_TARGET, "ApplyExefsMods: NSO '{name}' replaced");
                    digests.extend_from_slice(&Md5::digest(&bytes));
                }
                stubbed[index] |= mod_.path.join(format!("{name}.stub")).is_file();
            }
            let npdm = mod_.path.join("main.npdm");
            if npdm.is_file() {
                if result.npdm.is_some() {
                    log::warn!(target: LOG_TARGET, "ApplyExefsMods: Multiple replacements to 'main.npdm'");
                    continue;
                }
                result.npdm = Some(ProgramMetadata::from_bytes(std::fs::read(&npdm)?)?);
                log::info!(target: LOG_TARGET, "ApplyExefsMods: main.npdm replaced");
            }
        }
        for index in (0..EXEFS_PREFIXES.len()).rev() {
            if stubbed[index] && !replaced[index] {
                let Some(module) = slots[index].take() else {
                    return Err(ModError::Rejected(
                        "Object reference not set to an instance of an object.".into(),
                    ));
                };
                log::info!(target: LOG_TARGET, "ApplyExefsMods:     NSO '{}' stubbed", module.name);
            }
        }
        modules.extend(slots.into_iter().flatten());
        if !digests.is_empty() {
            result.hash = Some(hex_lower(&Md5::digest(&digests)));
        }
        Ok(result)
    }

    /// Applies `exefs_patches` mods, then the application's `exefs` mod
    /// directories, to the modules in load order. Returns whether anything was
    /// written. On a [`jinnxd_patches::PatchError`] the modules keep what was
    /// written before the error.
    fn apply_nso_patches(
        &self,
        application_id: u64,
        programs: &mut [&mut ExecutableImage],
    ) -> Result<bool, ModError> {
        let app_mods = self
            .mods(application_id)
            .map_or(&[][..], |mods| mods.exefs_dirs.as_slice());
        let mods: Vec<&Mod> = self.patches.nso.iter().chain(app_mods).collect();
        apply_program_patches(&mods, NSO_PROTECTED_OFFSET, programs)
    }

    /// Applies `nro_patches` mods for the `ro` service, with offsets relative
    /// to the start of the NRO.
    pub fn apply_nro_patches(&self, nro: &mut ExecutableImage) -> Result<(), ModError> {
        if self.patches.nro.is_empty() {
            return Ok(());
        }
        let mods: Vec<&Mod> = self.patches.nro.iter().collect();
        apply_program_patches(&mods, 0, &mut [nro]).map(|_| ())
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Applies IPS and IPSwitch patches to the modules whose build id they name.
/// Build ids are the upper-case hex digits without trailing zeros and are
/// compared case-sensitively.
fn apply_program_patches(
    mods: &[&Mod],
    protected_offset: u32,
    programs: &mut [&mut ExecutableImage],
) -> Result<bool, ModError> {
    let build_ids: Vec<String> = programs
        .iter()
        .map(|program| {
            let id: String = program
                .build_id()
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect();
            id.trim_end_matches('0').to_owned()
        })
        .collect();
    let index_of = |build_id: &str| build_ids.iter().position(|id| id == build_id);
    let mut patches: Vec<MemPatch> = programs.iter().map(|_| MemPatch::new()).collect();
    for mod_ in mods.iter().filter(|mod_| mod_.enabled) {
        for file in files(&mod_.path)? {
            let file_name = name_of(&file);
            let (stem, extension) = split_extension(&file_name);
            if eq_ignore_case(".ips", extension) {
                let build_id = stem
                    .split('.')
                    .next()
                    .unwrap_or_default()
                    .trim_end_matches('0');
                let Some(index) = index_of(build_id) else {
                    continue;
                };
                log::info!(
                    target: LOG_TARGET,
                    "ApplyProgramPatches: Matching IPS patch '{file_name}' in '{}' bid={build_id}",
                    mod_.name
                );
                IpsPatcher::new(&std::fs::read(&file)?).add_patches(&mut patches[index]);
            } else if eq_ignore_case(".pchtxt", extension) {
                let patcher = IpSwitchPatcher::new(&std::fs::read(&file)?);
                let Some(build_id) = patcher.build_id() else {
                    continue;
                };
                let Some(index) = index_of(build_id) else {
                    continue;
                };
                log::info!(
                    target: LOG_TARGET,
                    "ApplyProgramPatches: Matching IPSwitch patch '{file_name}' in '{}' bid={build_id}",
                    mod_.name
                );
                patcher.add_patches(&mut patches[index])?;
            }
        }
    }
    let mut count = 0;
    for (program, patch) in programs.iter_mut().zip(&patches) {
        count += patch.patch(program.program_mut(), protected_offset)?;
    }
    Ok(count > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModSettings, test_support::*};

    /// An NSO with a 0x1000-byte text segment of `fill` and the given build id.
    fn nso(fill: u8, build_id: [u8; 32]) -> Vec<u8> {
        let mut bytes = vec![0; 0x100 + 0x1000];
        bytes[..4].copy_from_slice(b"NSO0");
        bytes[0x10..0x14].copy_from_slice(&0x100u32.to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&0x1000u32.to_le_bytes());
        for header in [0x20, 0x30] {
            bytes[header..header + 4].copy_from_slice(&0x1100u32.to_le_bytes());
            bytes[header + 4..header + 8].copy_from_slice(&0x1000u32.to_le_bytes());
        }
        bytes[0x40..0x60].copy_from_slice(&build_id);
        bytes[0x100..].fill(fill);
        bytes
    }

    fn module(name: &str, fill: u8, build_id: [u8; 32]) -> ExecutableModule {
        ExecutableModule {
            name: name.into(),
            image: parse_nso(&nso(fill, build_id), u32::MAX).unwrap(),
        }
    }

    fn id(prefix: &[u8]) -> [u8; 32] {
        let mut id = [0; 32];
        id[..prefix.len()].copy_from_slice(prefix);
        id
    }

    /// An IPS patch writing `data` at `offset`.
    fn ips(offset: u32, data: &[u8]) -> Vec<u8> {
        let mut bytes = b"PATCH".to_vec();
        bytes.extend_from_slice(&offset.to_be_bytes()[1..]);
        bytes.extend_from_slice(&(data.len() as u16).to_be_bytes());
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(b"EOF");
        bytes
    }

    fn loader(root: &std::path::Path) -> ModLoader {
        let mut loader = ModLoader::new(ModSettings::default());
        loader
            .collect_mods([0x0100000000010000], &[root.join("mods")])
            .unwrap();
        loader
    }

    #[test]
    fn replacement_overrides_its_stub_and_stubs_remove_modules() {
        let root = tempfile::tempdir().unwrap();
        let exefs = root.path().join("mods/contents/0100000000010000/Mod/exefs");
        write(&exefs.join("main"), &nso(0xaa, id(b"\x12")));
        write(&exefs.join("subsdk0.stub"), b"");
        write(&exefs.join("main.stub"), b"");
        let loader = loader(root.path());
        let mut modules = vec![
            module("rtld", 1, id(b"\x01")),
            module("main", 2, id(b"\x02")),
            module("subsdk0", 3, id(b"\x03")),
        ];
        let (result, logs) = capture_logs(|| {
            loader.apply_exefs_mods(0x0100000000010000, &mut modules, LaunchOptions::default())
        });
        let result = result.unwrap();
        let names: Vec<_> = modules.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["rtld", "main"]);
        assert_eq!(modules[1].image.program()[0], 0xaa);
        // MD5 over the MD5 of the replaced file.
        let expected = hex_lower(&Md5::digest(Md5::digest(nso(0xaa, id(b"\x12")))));
        assert_eq!(result.hash.as_deref(), Some(expected.as_str()));
        assert_eq!(
            logs,
            [
                ("Info".into(), "ApplyExefsMods: NSO 'main' replaced".into()),
                (
                    "Info".into(),
                    "ApplyExefsMods:     NSO 'subsdk0' stubbed".into()
                )
            ]
        );
    }

    #[test]
    fn stub_of_a_missing_module_fails() {
        let root = tempfile::tempdir().unwrap();
        write(
            &root
                .path()
                .join("mods/contents/0100000000010000/Mod/exefs/sdk.stub"),
            b"",
        );
        let loader = loader(root.path());
        let mut modules = vec![module("main", 2, id(b"\x02"))];
        assert!(matches!(
            loader.apply_exefs_mods(0x0100000000010000, &mut modules, LaunchOptions::default()),
            Err(ModError::Rejected(_))
        ));
    }

    #[test]
    fn patches_match_build_ids_case_sensitively_and_skip_the_header() {
        let root = tempfile::tempdir().unwrap();
        let patches = root.path().join("mods/exefs_patches/Fps");
        // 0xAB12 -> "AB12"; upper case matches, lower case does not.
        write(&patches.join("AB1200.ips"), &ips(0x100 + 4, b"\x99"));
        write(&patches.join("ab12.v2.ips"), &ips(0x100 + 5, b"\x77"));
        let loader = loader(root.path());
        let mut main = module("main", 0, id(b"\xab\x12"));
        let (written, logs) =
            capture_logs(|| loader.apply_nso_patches(0x0100000000010000, &mut [&mut main.image]));
        assert!(written.unwrap());
        assert_eq!(&main.image.program()[4..6], [0x99, 0]);
        assert!(logs.contains(&(
            "Info".into(),
            "ApplyProgramPatches: Matching IPS patch 'AB1200.ips' in 'Fps' bid=AB12".into()
        )));
    }

    #[test]
    fn null_patch_keeps_earlier_programs_and_stops() {
        let root = tempfile::tempdir().unwrap();
        let patches = root.path().join("mods/exefs_patches/Fps");
        write(&patches.join("01.ips"), &ips(0x100, b"\x11"));
        write(
            &patches.join("p.pchtxt"),
            b"@nsobid-02\n@enabled\n00000100 1122\n00000200 123\n",
        );
        write(&patches.join("03.ips"), &ips(0x100, b"\x33"));
        let loader = loader(root.path());
        let mut first = module("rtld", 0, id(b"\x01"));
        let mut second = module("main", 0, id(b"\x02"));
        let mut third = module("sdk", 0, id(b"\x03"));
        let result = loader.apply_nso_patches(
            0x0100000000010000,
            &mut [&mut first.image, &mut second.image, &mut third.image],
        );
        assert!(matches!(result, Err(ModError::Patch(_))));
        assert_eq!(first.image.program()[0], 0x11);
        assert_eq!(&second.image.program()[..2], [0x11, 0x22]);
        assert_eq!(third.image.program()[0], 0);
    }

    /// A PFS0 archive of the given files.
    fn pfs0(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut names = Vec::new();
        let mut entries = Vec::new();
        let mut data = Vec::new();
        for (name, bytes) in files {
            entries.extend_from_slice(&(data.len() as u64).to_le_bytes());
            entries.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            entries.extend_from_slice(&(names.len() as u32).to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            data.extend_from_slice(bytes);
        }
        names.resize(names.len().next_multiple_of(4), 0);
        let mut archive = b"PFS0".to_vec();
        archive.extend_from_slice(&(files.len() as u32).to_le_bytes());
        archive.extend_from_slice(&(names.len() as u32).to_le_bytes());
        archive.extend_from_slice(&0u32.to_le_bytes());
        archive.extend(entries);
        archive.extend(names);
        archive.extend(data);
        archive
    }

    #[test]
    fn launch_uses_the_replacement_partition_then_patches_it() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("mods/contents/0100000000010000");
        write(
            &app.join("exefs.nsp"),
            &pfs0(&[("main", nso(0xee, id(b"\x42")))]),
        );
        write(
            &root.path().join("mods/exefs_patches/Fps/42.ips"),
            &ips(0x100, b"\x01"),
        );
        let loader = loader(root.path());
        let mut launch = LaunchContent {
            source: "game.nsp".into(),
            application_id: 0x0100000000010000,
            program_id: 0x0100000000010000,
            program_index: 0,
            metadata: ProgramMetadata::default(),
            control: jinnxd_content::nacp::Nacp::empty(),
            modules: vec![
                module("main", 2, id(b"\x02")),
                module("sdk", 3, id(b"\x03")),
            ],
            exefs: None,
            romfs: None,
            content_metadata: None,
            homebrew: false,
            program_name: String::new(),
            display_version: String::new(),
            add_on_content: Default::default(),
        };
        let hash = loader
            .apply_exefs_to_launch(&mut launch, LaunchOptions::default())
            .unwrap();
        assert_eq!(hash, None);
        assert_eq!(launch.modules.len(), 1);
        assert_eq!(launch.modules[0].image.program()[..2], [0x01, 0xee]);
        assert!(launch.exefs.is_some());
    }

    #[test]
    fn hfs0_replacement_partition_is_rejected() {
        let root = tempfile::tempdir().unwrap();
        let mut archive = pfs0(&[("main", nso(0xee, id(b"\x42")))]);
        archive[..4].copy_from_slice(b"HFS0");
        write(
            &root.path().join("mods/contents/0100000000010000/exefs.nsp"),
            &archive,
        );
        let loader = loader(root.path());
        assert!(matches!(
            loader.replace_exefs_partition(0x0100000000010000),
            Err(ModError::Rejected(_))
        ));
    }
}
