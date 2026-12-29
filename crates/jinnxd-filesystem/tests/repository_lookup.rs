use jinnxd_filesystem::{
    DirectorySave, EmulatedStorage, FileSystem, FsError, OpenMode, SaveAttribute, SaveIndex,
    SaveOptions, SaveRepository, SaveValue,
};
use std::sync::Arc;
mod support;
use support::Temp;

fn write_index(storage: &EmulatedStorage, space: u8, bytes: &[u8]) {
    let path = storage.save_root(space).unwrap().join("8000000000000000");
    std::fs::create_dir_all(&path).unwrap();
    let save = DirectorySave::open(path, SaveOptions::default()).unwrap();
    if save.entry_type("/imkvdb.arc").is_err() {
        save.create_file("/imkvdb.arc", 0).unwrap();
    }
    let file = save.open_file("/imkvdb.arc", OpenMode::WRITE).unwrap();
    file.set_size(bytes.len() as i64).unwrap();
    file.write(0, bytes, false).unwrap();
    drop(file);
    save.commit().unwrap();
}

#[test]
fn shared_index_lookup_keeps_order_reserved_bytes_and_state() {
    let root = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&root.0).unwrap());
    for (first_space, second_space) in [(0, 1), (2, 4)] {
        let mut first = SaveAttribute::new(10, [1, 2], 0, 1, 0, 0);
        first.0[63] = 0x56;
        let second = SaveAttribute::new(20, [1, 2], 0, 1, 0, 0);
        let excluded = SaveAttribute::new(1, [0, 0], 0, 1, 0, 0);
        let mut index = SaveIndex::default();
        index.insert(excluded, SaveValue::new(17, 99)).unwrap();
        index
            .insert(first, SaveValue::new(17, second_space))
            .unwrap();
        index
            .insert(second, SaveValue::new(17, first_space))
            .unwrap();
        let mutable = SaveAttribute::new(30, [1, 2], 0, 1, 0, 0);
        index
            .insert(mutable, SaveValue::new(23, first_space))
            .unwrap();
        write_index(&storage, first_space, &index.encode());
        let repository = SaveRepository::new(storage.clone());
        for space in [first_space, second_space] {
            let (key, value) = repository.entry_by_id(space, 17).unwrap();
            assert_eq!(key.0, first.0);
            assert_eq!(value.space(), second_space);
            let query = SaveAttribute::new(10, [1, 2], 0, 1, 0, 0);
            assert_eq!(
                repository.entry_by_attribute(space, &query).unwrap().0.0,
                first.0
            );
            assert_eq!(
                repository.entry_by_attribute(space, &excluded),
                Err(FsError::TARGET_NOT_FOUND)
            );
            assert_eq!(
                repository.entry_by_id(space, 18),
                Err(FsError::TARGET_NOT_FOUND)
            );
        }
        repository.set_state(first_space, 23, 4).unwrap();
        assert_eq!(
            repository
                .entry_by_attribute(second_space, &mutable)
                .unwrap()
                .1
                .state(),
            4
        );
        // A warm lookup uses the live index, even if the committed file changes.
        write_index(&storage, first_space, b"invalid");
        assert_eq!(
            repository.entry_by_id(second_space, 17).unwrap().0.0,
            first.0
        );
        if first_space == 2 {
            repository.reset_sd_index();
            assert_eq!(
                repository.entry_by_id(second_space, 17),
                Err(FsError::Horizon(0xa14))
            );
            write_index(&storage, first_space, &index.encode());
            assert_eq!(
                repository
                    .entry_by_attribute(second_space, &first)
                    .unwrap()
                    .0
                    .0,
                first.0
            );
        }
    }
}

#[test]
fn lookup_reports_load_errors_and_retains_temporary_replacement() {
    let root = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&root.0).unwrap());
    write_index(&storage, 0, b"invalid");
    let repository = SaveRepository::new(storage);
    let key = SaveAttribute::new(10, [1, 2], 0, 1, 0, 0);
    assert_eq!(repository.entry_by_id(1, 17), Err(FsError::Horizon(0xa14)));
    assert_eq!(
        repository.entry_by_attribute(0, &key),
        Err(FsError::Horizon(0xa14))
    );
    assert_eq!(
        repository.entry_by_id(99, 17),
        Err(FsError::INVALID_ARGUMENT)
    );
    let key = SaveAttribute::new(10, [0, 0], 0, 4, 0, 0);
    let first = repository.create(3, key, Default::default()).unwrap();
    assert_eq!(
        repository.entry_by_attribute(3, &key).unwrap().1.save_id(),
        first
    );
    let next = SaveAttribute::new(20, [0, 0], 0, 4, 0, 0);
    let second = repository.create(3, next, Default::default()).unwrap();
    assert_eq!(
        repository.entry_by_id(3, first),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(repository.entry_by_id(3, second).unwrap().0, next);
}
