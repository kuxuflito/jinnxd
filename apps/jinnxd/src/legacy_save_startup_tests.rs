use super::*;
use crate::config::Config;
use jinnxd_filesystem::{EmulatedStorage, ExtraData, SaveAttribute, SaveRepository};
use std::{fs, path::PathBuf, sync::atomic::AtomicU64};

static NEXT: AtomicU64 = AtomicU64::new(0);
const SYSTEM: u64 = 0x8000000000000030;
struct Fixture {
    root: PathBuf,
    saves: Arc<SaveRepository>,
    user: u64,
    healthy: u64,
    healthy_extra: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "save-startup-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let (_, saves) =
            jinnxd_services::filesystem::open_save_repository(EmulatedStorage::new(&root).unwrap())
                .unwrap();
        let user = saves
            .create(
                1,
                SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0),
                ExtraData::default(),
            )
            .unwrap();
        let mut extra = ExtraData::default();
        extra.0[0x40..0x48].copy_from_slice(&0x202u64.to_le_bytes());
        extra.0[511] = 0x5a;
        extra.set_data_size(0x1234);
        extra.set_journal_size(0x5678);
        let healthy = saves
            .create(1, SaveAttribute::new(0x202, [3, 4], 0, 1, 0, 0), extra)
            .unwrap();
        let healthy_extra =
            fs::read(root.join(format!("bis/user/save/{healthy:016x}/ExtraData0"))).unwrap();
        for copy in ["ExtraData0", "ExtraData1"] {
            fs::write(
                root.join(format!("bis/user/save/{user:016x}/{copy}")),
                [0; 512],
            )
            .unwrap();
        }
        fs::write(
            root.join(format!("bis/user/save/{user:016x}/0/sentinel")),
            b"committed user",
        )
        .unwrap();
        let system = root.join(format!("bis/system/save/{SYSTEM:016x}/0"));
        fs::create_dir_all(&system).unwrap();
        fs::write(system.join("profile"), b"legacy profile").unwrap();
        fs::write(root.join("bad.nro"), b"not an executable").unwrap();
        Self {
            root,
            saves,
            user,
            healthy,
            healthy_extra,
        }
    }
    fn launch(&self, mode: jinnxd_runtime::LaunchMode, label: &str) -> (String, String) {
        let mut config = Config::default();
        config.paths.data_directory = Some(self.root.clone());
        config.launch.path = Some(self.root.join("bad.nro"));
        config.logging.console = false;
        config.logging.redact_home = None;
        let logs = self.root.join(label);
        config.logging.file_directory = Some(logs.clone());
        let error = run(
            LaunchCommand {
                config,
                config_path: None,
                overrides: Vec::new(),
                mode,
                shader_device: None,
                frames: None,
                capture: None,
                renderdoc: None,
                validation: false,
            },
            None,
        )
        .unwrap_err();
        let paths: Vec<_> = fs::read_dir(logs)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(paths.len(), 1);
        let text = fs::read_to_string(&paths[0]).unwrap();
        assert!(
            text.ends_with("---- End of Log ----\n"),
            "writer did not join: {text}"
        );
        (error, text)
    }
    fn user_extra(&self) -> Vec<u8> {
        fs::read(
            self.root
                .join(format!("bis/user/save/{:016x}/ExtraData0", self.user)),
        )
        .unwrap()
    }
    fn system_extra(&self) -> Option<Vec<u8>> {
        fs::read(
            self.root
                .join(format!("bis/system/save/{SYSTEM:016x}/ExtraData0")),
        )
        .ok()
    }
    fn check_payload(&self) {
        assert_eq!(
            fs::read(
                self.root
                    .join(format!("bis/user/save/{:016x}/0/sentinel", self.user))
            )
            .unwrap(),
            b"committed user"
        );
        assert_eq!(
            fs::read(
                self.root
                    .join(format!("bis/system/save/{SYSTEM:016x}/0/profile"))
            )
            .unwrap(),
            b"legacy profile"
        );
        assert_eq!(
            fs::read(
                self.root
                    .join(format!("bis/user/save/{:016x}/ExtraData0", self.healthy))
            )
            .unwrap(),
            self.healthy_extra
        );
        let (_, owner) = jinnxd_services::filesystem::open_save_repository(
            EmulatedStorage::new(&self.root).unwrap(),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&self.saves, &owner));
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

#[test]
fn gui_startup_repairs_legacy_saves_before_launch_failure() {
    let fixture = Fixture::new();
    let bad = fixture
        .saves
        .create(
            1,
            SaveAttribute::new(0x80, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let bad_extra = fixture
        .root
        .join(format!("bis/user/save/{bad:016x}/ExtraData1"));
    fs::remove_file(&bad_extra).unwrap();
    fs::create_dir(&bad_extra).unwrap();
    let missing = fixture
        .saves
        .create(
            1,
            SaveAttribute::new(0x303, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    fs::remove_dir_all(fixture.root.join(format!("bis/user/save/{missing:016x}"))).unwrap();
    let (error, first_log) = fixture.launch(jinnxd_runtime::LaunchMode::Run, "first");
    let first_user = fixture.user_extra();
    let first_system = fixture.system_extra();
    let (second_error, second_log) = fixture.launch(jinnxd_runtime::LaunchMode::Run, "second");
    let second_user = fixture.user_extra();
    let second_system = fixture.system_extra();
    fixture.check_payload();
    let indexed = fixture
        .saves
        .list(0)
        .unwrap()
        .iter()
        .any(|(_, value)| value.save_id() == SYSTEM);
    eprintln!(
        "Run errors={error:?}/{second_error:?}; user owner={} system owner={:?} indexed={indexed}",
        word(&first_user, 0x40),
        first_system.as_ref().map(|b| word(b, 0x40))
    );
    assert!(error.contains("content launch") && second_error.contains("content launch"));
    assert_eq!(word(&first_user, 0x40), 0x101);
    assert_eq!(word(&first_user, 0), 0x101);
    assert_eq!(
        &first_user[8..24],
        &[1u64.to_le_bytes(), 2u64.to_le_bytes()].concat()
    );
    let system = first_system
        .as_ref()
        .expect("known physical system save repaired");
    assert_eq!(word(system, 0x40), 0x010000000000001f);
    assert!(indexed);
    assert_eq!((first_user, first_system), (second_user, second_system));
    assert!(first_log.contains("Application RepairSystemSaves: Tried to rebuild extra data for system save data 0x8000000000000030"));
    assert!(first_log.contains(&format!("Application RepairSaveSpace: Fixed extra data for save data 0x{:x} in the User save data space", fixture.user)));
    let warning = first_log
        .lines()
        .find(|line| {
            line.contains("|W|")
                && line.contains("Application RepairSaveSpace: Error FS result")
                && line.contains(&format!("save data 0x{bad:x} in the User save data space"))
        })
        .expect("returned failure warning");
    let recreation = format!(
        "Application RepairSaveSpace: Recreated directory for save data 0x{missing:x} in the User save data space"
    );
    let fixed = format!(
        "Application RepairSaveSpace: Fixed extra data for save data 0x{missing:x} in the User save data space"
    );
    assert!(
        first_log.find(warning).unwrap()
            < first_log
                .find(&format!(
                    "Fixed extra data for save data 0x{:x}",
                    fixture.user
                ))
                .unwrap()
    );
    assert!(first_log.find(&recreation).unwrap() < first_log.find(&fixed).unwrap());
    assert!(
        second_log.contains(&format!("save data 0x{bad:x} in the User save data space")),
        "returned failure is retried on the next startup"
    );
    assert!(
        !second_log.contains("Fixed extra data")
            && !second_log.contains("Tried to rebuild extra data")
    );
}
#[test]
fn preparation_modes_do_not_repair_legacy_extra_data() {
    use jinnxd_runtime::LaunchMode::{PrecompileCpu, PrewarmShaders};
    let mut observed = Vec::new();
    for mode in [PrecompileCpu, PrewarmShaders] {
        let fixture = Fixture::new();
        let (error, text) = fixture.launch(mode, "preparation");
        fixture.check_payload();
        observed.push((
            mode,
            error.contains("content launch"),
            word(&fixture.user_extra(), 0x40),
            fixture.system_extra().is_some(),
            text.contains("Fixed extra data") || text.contains("Tried to rebuild extra data"),
        ));
    }
    eprintln!(
        "preparation (mode, content error, owner, system extra, migration log): {observed:?}"
    );
    assert_eq!(
        observed,
        [
            (PrecompileCpu, true, 0, false, false),
            (PrewarmShaders, true, 0, false, false)
        ]
    );
}

#[test]
fn failed_adoption_preserves_unindexed_legacy_files() {
    use jinnxd_filesystem::{FsError, HostFailure};
    use std::collections::BTreeMap;
    fn tree(root: &std::path::Path) -> Option<BTreeMap<PathBuf, Option<Vec<u8>>>> {
        fn visit(
            root: &std::path::Path,
            at: &std::path::Path,
            entries: &mut BTreeMap<PathBuf, Option<Vec<u8>>>,
        ) {
            for entry in fs::read_dir(at).unwrap() {
                let path = entry.unwrap().path();
                let relative = path.strip_prefix(root).unwrap().to_owned();
                if path.is_dir() {
                    entries.insert(relative, None);
                    visit(root, &path, entries);
                } else {
                    entries.insert(relative, Some(fs::read(path).unwrap()));
                }
            }
        }
        if !root.is_dir() {
            return None;
        }
        let mut entries = BTreeMap::new();
        visit(root, root, &mut entries);
        Some(entries)
    }
    // Separate Run attempts: the file's native error must not prevent the
    // directory's returned-error path from actually executing.
    let mut observed = Vec::new();
    for directory in [false, true] {
        let fixture = Fixture::new();
        let entity = fixture.root.join(format!("bis/system/save/{SYSTEM:016x}"));
        let bytes = b"unindexed legacy image\0\xffpayload";
        let before_user = fixture.user_extra();
        if directory {
            fs::create_dir(entity.join(".lock")).unwrap();
            fs::create_dir_all(entity.join("0/nested/empty")).unwrap();
            fs::write(entity.join("0/nested/second"), b"second committed payload").unwrap();
        } else {
            fs::remove_dir_all(&entity).unwrap();
            fs::write(&entity, bytes).unwrap();
        }
        let before_tree = tree(&entity);
        let initially_indexed = fixture
            .saves
            .list(0)
            .unwrap()
            .iter()
            .any(|(_, value)| value.save_id() == SYSTEM);
        assert!(!initially_indexed, "fixture must reach unindexed adoption");
        let (error, log) = fixture.launch(jinnxd_runtime::LaunchMode::Run, "adoption");
        let indexed = fixture
            .saves
            .list(0)
            .unwrap()
            .iter()
            .any(|(_, value)| value.save_id() == SYSTEM);
        let after_user = fixture.user_extra();
        let after_tree = tree(&entity);
        let after_file = fs::read(&entity).ok();
        let file_size = fs::metadata(&entity).ok().map(|m| m.len());
        let healthy_unchanged = fs::read(
            fixture
                .root
                .join(format!("bis/user/save/{:016x}/ExtraData0", fixture.healthy)),
        )
        .unwrap()
            == fixture.healthy_extra;
        let warning = log.lines().position(|line| {
            line.contains("|W|")
                && line.contains("Application RepairSystemSaves: Error FS result")
                && line.contains("system save data 0x8000000000000030")
        });
        let later_info = log.lines().position(|line| line.contains("|I|") && line.contains(&format!("Application RepairSaveSpace: Fixed extra data for save data 0x{:x} in the User save data space", fixture.user)));
        let accounts_reached = fixture.root.join("system/Profiles.json").exists();
        eprintln!(
            "adoption directory={directory} error={error:?} indexed={indexed} entity={} later_owner={} warning={warning:?} repair_info={later_info:?} accounts={accounts_reached}",
            entity.exists(),
            word(&after_user, 0x40)
        );
        observed.push((
            directory,
            error,
            indexed,
            before_tree,
            after_tree,
            after_file,
            file_size,
            before_user,
            after_user,
            healthy_unchanged,
            warning,
            later_info,
            accounts_reached,
            log.contains("Tried to rebuild extra data"),
        ));
    }
    for (
        directory,
        error,
        indexed,
        before_tree,
        after_tree,
        after_file,
        file_size,
        before_user,
        after_user,
        healthy_unchanged,
        warning,
        later_info,
        accounts_reached,
        rebuilt_info,
    ) in observed
    {
        assert!(!indexed);
        assert!(healthy_unchanged);
        assert!(!rebuilt_info);
        if directory {
            assert!(error.contains("content launch: executable data is truncated"));
            assert_eq!(
                after_tree, before_tree,
                "legacy directory tree must survive failed adoption before writes"
            );
            assert_eq!(word(&after_user, 0x40), 0x101);
            assert!(
                warning
                    .zip(later_info)
                    .is_some_and(|(warning, later)| warning < later)
            );
            assert!(accounts_reached);
        } else {
            let native = FsError::HostFailure(HostFailure::UnimplementedSaveImage);
            assert_eq!(error, format!("save extra-data repair: {native}"));
            assert_eq!(
                after_file.as_deref(),
                Some(b"unindexed legacy image\0\xffpayload".as_slice())
            );
            assert_eq!(
                file_size,
                Some(b"unindexed legacy image\0\xffpayload".len() as u64)
            );
            assert_eq!(
                after_user, before_user,
                "native failure must stop before later User repair"
            );
            assert!(warning.is_none() && later_info.is_none());
            assert!(!accounts_reached);
        }
    }
}
