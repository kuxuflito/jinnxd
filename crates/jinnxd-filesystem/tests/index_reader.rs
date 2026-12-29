use jinnxd_filesystem::{
    EmulatedStorage, ExtraData, FsError, SaveAttribute, SaveIndexReader, SaveRepository, SaveValue,
};
use std::sync::Arc;
mod support;
use support::Temp;

fn collect_rows(
    reader: &SaveIndexReader,
    max: usize,
) -> jinnxd_filesystem::Result<Vec<(SaveAttribute, SaveValue)>> {
    let mut rows = Vec::new();
    reader.read_with(max, |attribute, value| {
        rows.push((attribute, value));
        true
    })?;
    Ok(rows)
}

fn attribute(program: u64, system: bool) -> SaveAttribute {
    if system {
        SaveAttribute::new(program, [0, 0], 0x8000000000000000 | program, 0, 0, 0)
    } else {
        SaveAttribute::new(program, [program, 0], 0, 1, 0, 0)
    }
}

#[test]
fn persistent_reader_tracks_shared_cursor_and_rollback() {
    let t = Temp::new();
    let repo = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&t.0).unwrap(),
    )));
    let a = repo
        .create(0, attribute(10, true), ExtraData::default())
        .unwrap();
    let b = repo
        .create(1, attribute(20, false), ExtraData::default())
        .unwrap();
    let c = repo
        .create(0, attribute(30, true), ExtraData::default())
        .unwrap();
    let reader = repo.open_index_reader(0).unwrap();
    assert_eq!(collect_rows(&reader, 1).unwrap()[0].0.program_id(), 10);
    // Inserting before the next entry must not expose the new entry to this cursor.
    repo.create(1, attribute(15, false), ExtraData::default())
        .unwrap();
    repo.create(1, attribute(25, false), ExtraData::default())
        .unwrap();
    repo.delete(1, b).unwrap();
    repo.set_state(0, c, 4).unwrap();
    let rows = collect_rows(&reader, 2).unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.0.program_id())
            .collect::<Vec<_>>(),
        [25, 30]
    );
    assert_eq!(rows[1].1.state(), 4);
    repo.create(1, attribute(40, false), ExtraData::default())
        .unwrap();
    assert!(collect_rows(&reader, 10).unwrap().is_empty());
    // User and System readers select the same index; filtering belongs to the guest adapter.
    let other = repo.open_index_reader(1).unwrap();
    let rows = collect_rows(&other, 10).unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.0.program_id())
            .collect::<Vec<_>>(),
        [10, 15, 25, 30, 40]
    );
    assert_eq!(
        repo.mark_for_deletion(&[a, u64::MAX]),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(collect_rows(&reader, 0), Err(FsError::fs(6068)));
    assert_eq!(collect_rows(&other, 1), Err(FsError::fs(6068)));
    let fresh = repo.open_index_reader(0).unwrap();
    assert_eq!(collect_rows(&fresh, 1).unwrap()[0].1.state(), 0);
}

#[test]
fn sd_index_disposal_releases_pending_values() {
    let t = Temp::new();
    let repo = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&t.0).unwrap(),
    )));
    repo.create(2, attribute(10, true), ExtraData::default())
        .unwrap();
    repo.create(4, attribute(20, false), ExtraData::default())
        .unwrap();
    let pending = repo.open_index_reader(2).unwrap();
    let eof = repo.open_index_reader(4).unwrap();
    assert_eq!(collect_rows(&eof, 10).unwrap().len(), 2);
    repo.reset_sd_index();
    assert!(collect_rows(&pending, 0).unwrap().is_empty());
    assert!(matches!(
        collect_rows(&pending, 1),
        Err(FsError::HostFailure(_))
    ));
    assert!(collect_rows(&eof, 10).unwrap().is_empty());
    let fresh = repo.open_index_reader(2).unwrap();
    let rows = collect_rows(&fresh, 10).unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.0.program_id())
            .collect::<Vec<_>>(),
        [10, 20]
    );
}

#[test]
fn failed_force_load_keeps_reader_generation() {
    let t = Temp::new();
    let repo = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&t.0).unwrap(),
    )));
    let id = repo
        .create(0, attribute(10, true), ExtraData::default())
        .unwrap();
    let pending = repo.open_index_reader(0).unwrap();
    let eof = repo.open_index_reader(0).unwrap();
    assert_eq!(collect_rows(&eof, 10).unwrap().len(), 1);
    std::fs::write(
        t.0.join("bis/system/save/8000000000000000/0/imkvdb.arc"),
        b"invalidindex",
    )
    .unwrap();
    assert_eq!(
        repo.mark_for_deletion(&[id, u64::MAX]),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert!(collect_rows(&pending, 0).unwrap().is_empty());
    assert!(matches!(
        collect_rows(&pending, 1),
        Err(FsError::HostFailure(_))
    ));
    assert!(collect_rows(&eof, 10).unwrap().is_empty());
    assert_eq!(repo.list(0), Err(FsError::Horizon(0xa14)));
    assert!(matches!(
        repo.open_index_reader(0),
        Err(FsError::Horizon(0xa14))
    ));
}

#[test]
fn shorter_repaired_index_corrects_reader_length() {
    let t = Temp::new();
    let repo = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&t.0).unwrap(),
    )));
    let id = repo
        .create(0, attribute(10, true), ExtraData::default())
        .unwrap();
    repo.create(0, attribute(20, true), ExtraData::default())
        .unwrap();
    let reader = repo.open_index_reader(0).unwrap();
    assert_eq!(collect_rows(&reader, 1).unwrap()[0].0.program_id(), 10);
    let path = t.0.join("bis/system/save/8000000000000000/0/imkvdb.arc");
    std::fs::write(&path, b"invalidindex").unwrap();
    assert_eq!(
        repo.mark_for_deletion(&[id, u64::MAX]),
        Err(FsError::TARGET_NOT_FOUND)
    );
    std::fs::write(&path, jinnxd_filesystem::SaveIndex::default().encode()).unwrap();
    repo.create(0, attribute(5, true), ExtraData::default())
        .unwrap();
    assert_eq!(collect_rows(&reader, 1).unwrap()[0].0.program_id(), 5);
    assert!(collect_rows(&reader, 1).unwrap().is_empty());
}

#[test]
fn failed_force_load_keeps_decoded_prefix() {
    let t = Temp::new();
    let repo = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&t.0).unwrap(),
    )));
    let id = repo
        .create(0, attribute(10, true), ExtraData::default())
        .unwrap();
    repo.create(0, attribute(20, true), ExtraData::default())
        .unwrap();
    let reader = repo.open_index_reader(0).unwrap();
    let path = t.0.join("bis/system/save/8000000000000000/0/imkvdb.arc");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[152..156].copy_from_slice(b"BAD!");
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(
        repo.mark_for_deletion(&[id, u64::MAX]),
        Err(FsError::TARGET_NOT_FOUND)
    );
    let rows = collect_rows(&reader, 1).unwrap();
    assert_eq!(rows[0].0.program_id(), 10);
    assert_eq!(rows[0].1.state(), 0);
    assert!(matches!(
        collect_rows(&reader, 1),
        Err(FsError::HostFailure(_))
    ));
    assert!(matches!(
        repo.open_index_reader(0),
        Err(FsError::Horizon(0xa14))
    ));
}
