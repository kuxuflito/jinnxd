use super::*;
use std::{
    fs,
    sync::atomic::{AtomicU64, Ordering},
};
static SERIAL: AtomicU64 = AtomicU64::new(0);
const BUILD: &str = "1111111111111111";

struct Fixture {
    root: PathBuf,
    store: ConfigStore,
    entry: Entry,
    loader: ContentLoader,
    reads: RepositoryReads,
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "mods-service-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("game.nso");
        let mut nso = vec![0u8; 0x1100];
        nso[..4].copy_from_slice(b"NSO0");
        nso[0x10..0x14].copy_from_slice(&0x100u32.to_le_bytes());
        nso[0x18..0x1c].copy_from_slice(&0x1000u32.to_le_bytes());
        for offset in [0x20, 0x30] {
            nso[offset..offset + 4].copy_from_slice(&0x1100u32.to_le_bytes());
            nso[offset + 4..offset + 8].copy_from_slice(&0x1000u32.to_le_bytes());
        }
        nso[0x40..0x60].fill(0x11);
        fs::write(&path, nso).unwrap();
        let store = ConfigStore::new(root.join("config.json"), root.clone(), vec![]);
        let repository = root.join("repository").to_string_lossy().into_owned();
        let mut draft = store.begin().unwrap();
        store
            .edit(&mut draft, "mods.repository", repository.into())
            .unwrap();
        store.commit(&draft).unwrap();
        let loader = ContentLoader::new(
            Default::default(),
            jinnxd_catalog::SelectionStore::new(root.join("games")),
        );
        let entry = Entry {
            path,
            application_id: 0x10000,
            name: String::new(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 0,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        };
        Self {
            root,
            store,
            entry,
            loader,
            reads: RepositoryReads::default(),
        }
    }
    fn write(&self, path: &str, bytes: &[u8]) {
        let path = self.root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    fn load(&mut self, live: bool, disabled: Option<&BTreeSet<String>>) -> GameMods {
        GameMods::load(
            &mut self.loader,
            &self.entry,
            Default::default(),
            &self.store,
            live,
            disabled,
            &mut self.reads,
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn grouped_cheats_keep_unknown_choices_and_apply_enabled_files() {
    let mut fixture = Fixture::new();
    fixture.write("mods/contents/0000000000010000/Speed/romfs/file", b"x");
    fixture.write("mods/contents/0000000000010000/Speed/exefs/file", b"x");
    fixture.write(
        &format!("mods/contents/0000000000010000/Speed/cheats/{BUILD}.txt"),
        b"[Speed]\n04000000 00000000 00000001\n",
    );
    fixture.write(
        "mods/contents/0000000000010000/cheats/2222222222222222.txt",
        b"[Other]\n04000000 00000000 00000001\n",
    );
    fixture.write(
        "mods/contents/0000000000010000/cheats/3333333333333333.txt",
        b"[Broken\n",
    );
    fixture.write(
        "mods/contents/0000000000010000/cheats/enabled.txt",
        b"unknown\n2222222222222222-<Other Cheat>\n",
    );
    let mut mods = fixture.load(false, None);
    let view = mods.view();
    assert_eq!(view.mods.len(), 1);
    assert_eq!(
        view.mods[0].key,
        fixture
            .root
            .join("mods/contents/0000000000010000/Speed")
            .to_string_lossy()
    );
    assert_eq!(view.cheats[0].files[0].state, CheatFileState::OtherVersion);
    assert_eq!(view.cheats[0].files[1].state, CheatFileState::Unreadable);
    assert_eq!(view.cheats[1].files[0].state, CheatFileState::Current);
    let change = mods.prepare_all_cheats(true).unwrap();
    assert_eq!(
        change.keys(),
        &[
            "unknown",
            "2222222222222222-<Other Cheat>",
            "1111111111111111-<Speed Cheat>"
        ]
    );
    // Preparing a selection does not persist it before the runtime accepts it.
    assert!(!mods.view().cheats[1].files[0].cheats[0].enabled);
    mods.save_cheats(change).unwrap();
    assert!(mods.view().cheats[1].files[0].cheats[0].enabled);
    mods.set_mod(&view.mods[0].key, false).unwrap();
    assert!(!mods.view().cheats[1].mod_enabled);
    assert!(
        mods.prepare_cheat("1111111111111111-<Speed Cheat>", false)
            .is_err()
    );
    mods.all_mods(true).unwrap();
    let disabled = BTreeSet::from([view.mods[0].key.clone()]);
    let mut live = fixture.load(true, Some(&disabled));
    assert!(!live.view().cheats[1].mod_enabled);
    assert!(
        live.prepare_cheat("1111111111111111-<Speed Cheat>", false)
            .is_err()
    );
}

#[test]
fn mod_imports_validate_layout_and_deletion_stays_within_list() {
    let mut fixture = Fixture::new();
    fixture.write("source/Inner/romfs/file", b"replacement");
    let mut mods = fixture.load(false, None);
    mods.add(&fixture.root.join("source")).unwrap();
    let view = mods.view();
    assert_eq!(view.mods.len(), 1);
    let key = &view.mods[0].key;
    assert!(view.mods[0].deletable);
    assert_eq!(
        fs::read(Path::new(key).join("romfs/file")).unwrap(),
        b"replacement"
    );
    assert!(mods.add(&fixture.root.join("source")).is_err());
    assert!(
        mods.delete(&Path::new(key).join("romfs").to_string_lossy())
            .is_err()
    );
    mods.delete(key).unwrap();
    assert!(mods.view().mods.is_empty());
    assert!(fixture.root.join("source/Inner/romfs/file").exists());
    let zip_path = fixture.root.join("pack.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
    use std::io::Write;
    zip.start_file("./romfs/file", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.write_all(b"zip replacement").unwrap();
    zip.finish().unwrap();
    mods.add(&zip_path).unwrap();
    assert_eq!(mods.view().mods.len(), 1);
    assert_eq!(
        fs::read(
            fixture
                .root
                .join("sdcard/atmosphere/contents/0000000000010000/pack/romfs/file")
        )
        .unwrap(),
        b"zip replacement"
    );
    let bad = fixture.root.join("bad.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&bad).unwrap());
    zip.start_file("../escape", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.write_all(b"escape").unwrap();
    zip.finish().unwrap();
    assert!(mods.add(&bad).is_err());
    assert!(!fixture.root.join("sdcard/atmosphere/escape").exists());
    fixture.write("second/romfs/file", b"second replacement");
    fixture.write("games/0000000000010000/mods.json", b"{broken");
    mods.add(&fixture.root.join("second")).unwrap();
    let installed = fixture
        .root
        .join("sdcard/atmosphere/contents/0000000000010000/second");
    assert!(installed.join("romfs/file").is_file());
    assert!(
        mods.view()
            .mods
            .iter()
            .any(|item| Path::new(&item.key) == installed)
    );
    mods.delete(&installed.to_string_lossy()).unwrap();
    assert!(!installed.exists());
    assert_eq!(
        fs::read(fixture.root.join("games/0000000000010000/mods.json")).unwrap(),
        b"{broken"
    );
}

#[test]
fn mod_with_only_romfs_patches_is_listed_and_imported() {
    let mut fixture = Fixture::new();
    fixture.write(
        "mods/contents/0000000000010000/Heap/romfs_patches/a.bin.toml",
        b"",
    );
    fixture.write("source/Inner/romfs_patches/b.bin.toml", b"");
    let mut mods = fixture.load(false, None);
    let names = |mods: &GameMods| {
        let mut names: Vec<_> = mods.view().mods.iter().map(|m| m.name.clone()).collect();
        names.sort();
        names
    };
    assert_eq!(names(&mods), ["Heap"]);
    mods.add(&fixture.root.join("source")).unwrap();
    assert_eq!(names(&mods).len(), 2);
    assert!(mods.view().mods.iter().any(|item| {
        Path::new(&item.key)
            .join("romfs_patches/b.bin.toml")
            .is_file()
    }));
}

#[test]
fn installed_mod_succeeds_when_stale_choices_cannot_be_read() {
    let mut fixture = Fixture::new();
    fixture.write("source/romfs/file", b"replacement");
    fs::create_dir_all(fixture.root.join("games/0000000000010000/mods.json")).unwrap();
    let mut mods = fixture.load(false, None);
    mods.add(&fixture.root.join("source")).unwrap();
    let view = mods.view();
    assert_eq!(view.mods.len(), 1);
    assert_eq!(
        fs::read(Path::new(&view.mods[0].key).join("romfs/file")).unwrap(),
        b"replacement"
    );
    assert!(mods.delete(&view.mods[0].key).is_err());
    assert!(mods.view().mods.is_empty());
}

#[cfg(unix)]
#[test]
fn first_import_sweeps_only_old_staging_folders_once_per_root() {
    let mut fixture = Fixture::new();
    let contents = fixture.root.join("sdcard/atmosphere/contents");
    let leftover = |name: &str, age| {
        let path = contents.join(name);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("partial"), b"partial import").unwrap();
        fs::File::open(&path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(std::time::SystemTime::now() - age))
            .unwrap();
        path
    };
    let old = leftover(".import-old", std::time::Duration::from_secs(7200));
    let recent = leftover(".import-recent", std::time::Duration::from_secs(600));
    let unrelated = leftover(".other-old", std::time::Duration::from_secs(7200));
    fixture.write("First/romfs/file", b"first");
    fixture.write("Second/romfs/file", b"second");
    let mut mods = fixture.load(false, None);
    mods.add(&fixture.root.join("First")).unwrap();
    assert!(!old.exists());
    assert!(recent.join("partial").is_file());
    assert!(unrelated.join("partial").is_file());
    let later = leftover(".import-later", std::time::Duration::from_secs(7200));
    mods.add(&fixture.root.join("Second")).unwrap();
    assert!(later.join("partial").is_file());
    assert_eq!(mods.view().mods.len(), 2);
}

#[cfg(unix)]
#[test]
fn discovery_does_not_descend_into_directory_symlink_loops() {
    let mut fixture = Fixture::new();
    fixture.write(
        "mods/contents/0000000000010000/Speed/romfs/file",
        b"replacement",
    );
    let title = fixture.root.join("mods/contents/0000000000010000");
    std::os::unix::fs::symlink(&title, title.join("loop-a")).unwrap();
    std::os::unix::fs::symlink(&title, title.join("loop-b")).unwrap();
    let view = fixture.load(false, None).view();
    assert_eq!(view.mods.len(), 1);
    assert_eq!(view.mods[0].key, title.join("Speed").to_string_lossy());
    assert!(view.mods[0].deletable);
    assert!(title.join("loop-a").is_symlink());
    assert!(title.join("loop-b").is_symlink());
}

#[cfg(unix)]
#[test]
fn linked_mod_alias_is_listed_and_switched_independently() {
    let mut fixture = Fixture::new();
    fixture.write("shared/Title/Speed/romfs/file", b"replacement");
    let shared = fixture.root.join("shared/Title");
    std::os::unix::fs::symlink(shared.join("Speed"), shared.join("Alias")).unwrap();
    let contents = fixture.root.join("mods/contents");
    fs::create_dir_all(&contents).unwrap();
    let title = contents.join("0000000000010000");
    std::os::unix::fs::symlink(&shared, &title).unwrap();
    let mut mods = fixture.load(false, None);
    let view = mods.view();
    assert_eq!(view.mods.len(), 2);
    let alias = title.join("Alias").to_string_lossy().into_owned();
    let original = title.join("Speed").to_string_lossy().into_owned();
    assert!(view.mods.iter().any(|item| item.key == alias));
    assert!(view.mods.iter().any(|item| item.key == original));
    mods.set_mod(&alias, false).unwrap();
    let view = mods.view();
    assert!(
        !view
            .mods
            .iter()
            .find(|item| item.key == alias)
            .unwrap()
            .enabled
    );
    assert!(
        view.mods
            .iter()
            .find(|item| item.key == original)
            .unwrap()
            .enabled
    );
    let choices = mods
        .applications
        .mod_entries(fixture.entry.application_id)
        .unwrap();
    assert!(
        !choices
            .iter()
            .find(|item| item.path == alias)
            .unwrap()
            .enabled
    );
    assert!(
        choices
            .iter()
            .find(|item| item.path == original)
            .unwrap()
            .enabled
    );
}

/// The game the fixture's repository mods are for unless they name another.
const GAME: &str = "0000000000010000";

/// A repository at `<root>/repository` whose index lists `mods`, each `(application id, id,
/// category, variants, version)` with one romfs file per folder; `damaged` names a mod whose files
/// fail their hash.
fn write_repository(
    fixture: &Fixture,
    mods: &[(&str, &str, &str, &[&str], &str)],
    damaged: Option<&str>,
) {
    use sha2::{Digest, Sha256};
    let mut entries = Vec::new();
    for (application, id, category, variants, version) in mods {
        let folders: Vec<Option<&str>> = if variants.is_empty() {
            vec![None]
        } else {
            variants.iter().map(|variant| Some(*variant)).collect()
        };
        let mut files = Vec::new();
        for variant in folders {
            let source = format!(
                "mods/{application}/{id}/{}/romfs/file",
                variant.unwrap_or("files")
            );
            let bytes = format!("{id} {variant:?} {version}");
            fixture.write(&format!("repository/{source}"), bytes.as_bytes());
            let mut hash = Sha256::digest(bytes.as_bytes()).to_vec();
            if damaged == Some(*id) {
                hash[0] ^= 1;
            }
            let hash: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
            files.push(serde_json::json!({
                "source": source, "destination": "mod", "variant": variant,
                "path": "romfs/file", "size": bytes.len(), "sha256": hash,
            }));
        }
        entries.push(serde_json::json!({
            "application_id": application, "id": id, "name": id, "version": version,
            "platform": "nx", "category": category, "summary": "", "authors": ["Author"],
            "licence": "MIT", "url": null, "conflicts": [], "future_key": true,
            "games": [{ "version": "1.0.0", "build_id": "11".repeat(32) }],
            "settings": {},
            "variants": variants.iter().map(|variant| serde_json::json!({ "id": variant, "name": variant, "settings": {} })).collect::<Vec<_>>(),
            "files": files,
        }));
    }
    let index = serde_json::json!({
        "format": 1,
        "categories": [
            { "id": "resolution", "name": "Resolution", "exclusive": true },
            { "id": "graphics", "name": "Graphics", "exclusive": false },
        ],
        "mods": entries,
    });
    fixture.write("repository/index.json", index.to_string().as_bytes());
}

fn options(mods: &GameMods) -> Vec<(String, Option<String>, bool)> {
    mods.view()
        .repository
        .categories
        .iter()
        .flat_map(|category| &category.mods)
        .flat_map(|item| {
            item.options
                .iter()
                .map(|option| (item.id.clone(), option.variant.clone(), option.enabled))
        })
        .collect()
}

#[test]
fn repository_index_of_another_format_is_refused() {
    let mut index = serde_json::json!({ "format": 1, "categories": [], "mods": [], "future": {} });
    assert!(repository::parse("base", index.to_string().as_bytes()).is_ok());
    index["format"] = 2.into();
    assert!(repository::parse("base", index.to_string().as_bytes()).is_err());
}

#[test]
fn install_whose_file_fails_its_hash_leaves_no_folder_or_choice() {
    let mut fixture = Fixture::new();
    write_repository(
        &fixture,
        &[(GAME, "res", "resolution", &["a", "b"], "1")],
        Some("res"),
    );
    let mut mods = fixture.load(false, None);
    assert!(mods.install("res", false).is_err());
    let title = fixture.root.join("mods/contents/0000000000010000");
    let left: Vec<_> = fs::read_dir(&title)
        .map(|entries| {
            entries
                .map(|entry| file_name(&entry.unwrap().path()))
                .collect()
        })
        .unwrap_or_default();
    assert!(left.is_empty(), "{left:?}");
    assert!(mods.mod_selections().unwrap().is_empty());
}

#[test]
fn update_removes_the_folders_of_dropped_variants() {
    let mut fixture = Fixture::new();
    write_repository(
        &fixture,
        &[(GAME, "res", "resolution", &["a", "b"], "1")],
        None,
    );
    let mut mods = fixture.load(false, None);
    mods.install("res", false).unwrap();
    write_repository(&fixture, &[(GAME, "res", "resolution", &["a"], "2")], None);
    mods.reread(&mut fixture.reads, &fixture.root).unwrap();
    mods.install("res", false).unwrap();
    let title = fixture.root.join(format!("mods/contents/{GAME}"));
    assert!(title.join("res.a").is_dir());
    assert!(!title.join("res.b").exists());
    let paths: Vec<_> = mods
        .mod_selections()
        .unwrap()
        .into_iter()
        .map(|entry| entry.path)
        .collect();
    assert_eq!(paths, [title.join("res.a").to_string_lossy()]);
}

#[test]
fn variant_choice_disables_siblings_and_exclusive_category() {
    let mut fixture = Fixture::new();
    // Another game's mod shares an id with this game's `sharpen` and sits in the exclusive
    // category; it must not disable it.
    write_repository(
        &fixture,
        &[
            (GAME, "other", "resolution", &[], "1"),
            (GAME, "res", "resolution", &["a", "b"], "1"),
            (GAME, "sharpen", "graphics", &[], "1"),
            ("0000000000020000", "sharpen", "resolution", &[], "1"),
        ],
        None,
    );
    let mut mods = fixture.load(false, None);
    mods.select("other", None, false, &fixture.store).unwrap();
    mods.select("sharpen", None, false, &fixture.store).unwrap();
    mods.select("res", Some("a"), false, &fixture.store)
        .unwrap();
    mods.select("res", Some("b"), false, &fixture.store)
        .unwrap();
    assert_eq!(
        options(&mods),
        [
            ("other".into(), None, false),
            ("res".into(), Some("a".into()), false),
            ("res".into(), Some("b".into()), true),
            ("sharpen".into(), None, true),
        ]
    );
}
