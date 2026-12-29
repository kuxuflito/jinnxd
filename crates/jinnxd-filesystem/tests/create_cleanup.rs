use jinnxd_filesystem::{EmulatedStorage, ExtraData, FsError, SaveAttribute, SaveRepository};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};
mod support;
use support::Temp;

const ID: u64 = 0x8000000000001234;

fn repository() -> (Temp, Arc<EmulatedStorage>, SaveRepository) {
    let temp = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&temp.0).unwrap());
    let repository = SaveRepository::new(storage.clone());
    repository.list(0).unwrap();
    (temp, storage, repository)
}
fn attribute() -> SaveAttribute {
    SaveAttribute::new(0, [0, 0], ID, 0, 0, 0)
}
fn tree(root: &Path) -> BTreeMap<std::path::PathBuf, Option<Vec<u8>>> {
    fn visit(
        root: &Path,
        path: &Path,
        entries: &mut BTreeMap<std::path::PathBuf, Option<Vec<u8>>>,
    ) {
        for entry in fs::read_dir(path).unwrap() {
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
    let mut entries = BTreeMap::new();
    visit(root, root, &mut entries);
    entries
}
fn no_row(repository: &SaveRepository, storage: &Arc<EmulatedStorage>, space: u8) {
    assert!(repository.list(space).unwrap().is_empty());
    if space != 3 {
        assert!(
            SaveRepository::new(storage.clone())
                .list(space)
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn failed_create_preserves_legacy_directory_before_first_write() {
    let (_temp, storage, repository) = repository();
    let root = storage.save_root(0).unwrap().join(format!("{ID:016x}"));
    fs::create_dir_all(root.join(".lock")).unwrap();
    fs::create_dir_all(root.join("0/nested")).unwrap();
    fs::write(root.join("0/nested/profile"), b"legacy profile").unwrap();
    let before = tree(&root);
    assert!(matches!(
        repository.create(0, attribute(), ExtraData::default()),
        Err(FsError::Horizon(_))
    ));
    assert_eq!(tree(&root), before);
    no_row(&repository, &storage, 0);
    fs::remove_dir(root.join(".lock")).unwrap();
    assert_eq!(
        repository
            .create(0, attribute(), ExtraData::default())
            .unwrap(),
        ID
    );
    assert_eq!(
        fs::read(root.join("0/nested/profile")).unwrap(),
        b"legacy profile"
    );
}
