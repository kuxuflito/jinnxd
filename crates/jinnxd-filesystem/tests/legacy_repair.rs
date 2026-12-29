mod support;
use jinnxd_filesystem::{
    EmulatedStorage, ExtraData, ExtraDataRepairEvent as Event, FsError, HostFailure, SaveAttribute,
    SaveRepository,
};
use std::{fs, sync::Arc};
use support::Temp;
const SYSTEM: u64 = 0x8000000000000030;
fn repository(root: &Temp) -> SaveRepository {
    SaveRepository::new(Arc::new(EmulatedStorage::new(&root.0).unwrap()))
}
fn create_user(repo: &SaveRepository, program: u64, owner: u64) -> u64 {
    let mut extra = ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&owner.to_le_bytes());
    extra.0[511] = 0x5a;
    repo.create(1, SaveAttribute::new(program, [1, 2], 0, 1, 0, 0), extra)
        .unwrap()
}
fn user_extra(root: &Temp, id: u64) -> Vec<u8> {
    fs::read(root.0.join(format!("bis/user/save/{id:016x}/ExtraData0"))).unwrap()
}
fn owner(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[0x40..0x48].try_into().unwrap())
}
#[test]
fn extra_data_repair_preserves_healthy_records() {
    let root = Temp::new();
    let repo = repository(&root);
    let legacy = create_user(&repo, 0x101, 0);
    let healthy = create_user(&repo, 0x202, 0x202);
    let missing = create_user(&repo, 0x303, 0);
    let healthy_before = user_extra(&root, healthy);
    fs::write(
        root.0
            .join(format!("bis/user/save/{legacy:016x}/0/sentinel")),
        b"committed payload",
    )
    .unwrap();
    fs::remove_dir_all(root.0.join(format!("bis/user/save/{missing:016x}"))).unwrap();
    let system = root.0.join(format!("bis/system/save/{SYSTEM:016x}/0"));
    fs::create_dir_all(&system).unwrap();
    fs::write(system.join("profile"), b"legacy profile").unwrap();
    let mut events = Vec::new();
    repo.repair_extra_data_with_report(|event| events.push(event))
        .unwrap();
    assert_eq!(
        events,
        [
            Event::SystemResult {
                id: SYSTEM,
                changed: true,
                result: Ok(())
            },
            Event::EntryResult {
                space: 0,
                id: SYSTEM,
                changed: false,
                result: Ok(())
            },
            Event::EntryResult {
                space: 1,
                id: legacy,
                changed: true,
                result: Ok(())
            },
            Event::EntryResult {
                space: 1,
                id: healthy,
                changed: false,
                result: Ok(())
            },
            Event::DirectoryResult {
                space: 1,
                id: missing,
                result: Ok(())
            },
            Event::EntryResult {
                space: 1,
                id: missing,
                changed: true,
                result: Ok(())
            },
        ]
    );
    let legacy_after = user_extra(&root, legacy);
    let system_after = fs::read(system.parent().unwrap().join("ExtraData0")).unwrap();
    assert_eq!(owner(&legacy_after), 0x101);
    assert_eq!(legacy_after[511], 0x5a);
    assert_eq!(owner(&user_extra(&root, missing)), 0x303);
    assert_eq!(owner(&system_after), 0x010000000000001f);
    assert_eq!(fs::read(system.join("profile")).unwrap(), b"legacy profile");
    assert_eq!(
        fs::read(
            root.0
                .join(format!("bis/user/save/{legacy:016x}/0/sentinel"))
        )
        .unwrap(),
        b"committed payload"
    );
    assert_eq!(user_extra(&root, healthy), healthy_before);
    let mut second = Vec::new();
    repo.repair_extra_data_with_report(|e| second.push(e))
        .unwrap();
    assert_eq!(second.len(), 5);
    assert!(second.iter().all(|e| matches!(
        e,
        Event::SystemResult {
            changed: false,
            result: Ok(()),
            ..
        } | Event::EntryResult {
            changed: false,
            result: Ok(()),
            ..
        }
    )));
    assert_eq!(user_extra(&root, legacy), legacy_after);
    assert_eq!(user_extra(&root, healthy), healthy_before);
    assert_eq!(
        fs::read(system.parent().unwrap().join("ExtraData0")).unwrap(),
        system_after
    );
}
#[test]
fn extra_data_repair_continues_after_returned_failure() {
    let root = Temp::new();
    let repo = repository(&root);
    let bad = create_user(&repo, 0x101, 0);
    let good = create_user(&repo, 0x202, 0);
    let extra = root.0.join(format!("bis/user/save/{bad:016x}/ExtraData1"));
    fs::remove_file(&extra).unwrap();
    fs::create_dir(&extra).unwrap();
    let mut events = Vec::new();
    let result = repo.repair_extra_data_with_report(|e| events.push(e));
    eprintln!(
        "returned failure result={result:?} events={events:?} later owner={}",
        owner(&user_extra(&root, good))
    );
    assert_eq!(result, Ok(()));
    assert_eq!(events.len(), 2);
    assert!(
        matches!(events[0], Event::EntryResult { space: 1, id, changed: false, result: Err(FsError::Horizon(_)) } if id == bad)
    );
    assert_eq!(
        events[1],
        Event::EntryResult {
            space: 1,
            id: good,
            changed: true,
            result: Ok(())
        }
    );
    assert_eq!(owner(&user_extra(&root, good)), 0x202);
}
#[test]
fn extra_data_repair_native_failure_stops_before_later_rows() {
    let root = Temp::new();
    let repo = repository(&root);
    repo.create(
        0,
        SaveAttribute::new(0, [0, 0], SYSTEM, 0, 0, 0),
        ExtraData::default(),
    )
    .unwrap();
    let later = create_user(&repo, 0x202, 0);
    let image = root.0.join(format!("bis/system/save/{SYSTEM:016x}"));
    fs::remove_dir_all(&image).unwrap();
    fs::write(&image, b"indexed save image").unwrap();
    assert!(
        repo.list(0)
            .unwrap()
            .iter()
            .any(|(_, value)| value.save_id() == SYSTEM)
    );
    let mut events = Vec::new();
    let result = repo.repair_extra_data_with_report(|e| events.push(e));
    eprintln!(
        "native failure result={result:?} events={events:?} later owner={}",
        owner(&user_extra(&root, later))
    );
    assert_eq!(
        result,
        Err(FsError::HostFailure(HostFailure::UnimplementedSaveImage))
    );
    assert!(events.is_empty());
    assert_eq!(owner(&user_extra(&root, later)), 0);
}
