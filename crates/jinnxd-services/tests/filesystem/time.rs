use super::*;
use jinnxd_filesystem::{ExtraData, SaveAttribute};

fn time_request(time: i64, difference: i32) -> Vec<u8> {
    let mut data = vec![0xa5; 16];
    data[..4].copy_from_slice(&difference.to_le_bytes());
    data[8..16].copy_from_slice(&time.to_le_bytes());
    request(611, &data, &[], &[], &[])
}

#[test]
fn filesystem_time_checks_captured_permission_and_base_lifetime() {
    let (temp, owners, storage, romfs) = owners("time-policy");
    let mut guest = Guest::new();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    assert_eq!(
        call(&mut denied, &mut guest, &time_request(1700000000, 3600)).result,
        2 | (6400 << 9)
    );
    owners
        .initialize_application(&loaded(43, 1 << 10, 1 << 10, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut allowed = session(object.clone());
    assert_eq!(
        call(&mut allowed, &mut guest, &time_request(1700000000, 3600)).result,
        0
    );
    object.close().unwrap();
    assert!(matches!(
        allowed.dispatch(
            &Message::decode(&time_request(1700000001, 0)).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    allowed.close().unwrap();
    denied.close().unwrap();
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn filesystem_time_updates_commit_without_difference() {
    let (temp, owners, storage, romfs) = owners("time-save-commit");
    owners
        .initialize_application(&loaded(42, 1 << 10, 1 << 10, 1))
        .unwrap();
    let mut proxy = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let repository = owners.save_repository();
    let attribute = SaveAttribute::new(42, [1, 2], 0, 1, 0, 0);
    let mut extra = ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    extra.set_data_size(4096);
    extra.set_journal_size(4096);
    let id = repository.create(1, attribute, extra).unwrap();
    let mut data = 1u64.to_le_bytes().to_vec();
    data.extend(attribute.0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(51, &data, &[], &[], &[])).result,
        0
    );
    let mut save = guest.sessions.remove(0);
    assert_eq!(
        call(&mut save, &mut guest, &request(10, &[], &[], &[], &[])).result,
        0
    );
    assert_eq!(
        SaveRepository::new(storage.clone())
            .read_extra_data(1, id, 1)
            .unwrap()
            .timestamp(),
        0
    );
    let started = std::time::Instant::now();
    let current_time = 1700000000i64;
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &time_request(current_time, i32::MIN)
        )
        .result,
        0
    );
    proxy.close().unwrap();
    drop(proxy);
    drop(repository);
    drop(owners);
    drop(romfs);
    assert_eq!(
        call(&mut save, &mut guest, &request(10, &[], &[], &[], &[])).result,
        0
    );
    // Read from a fresh repository so a disconnected service cache cannot satisfy
    // the assertion. Bound actual elapsed time across IPC and filesystem work.
    let timestamp = SaveRepository::new(storage.clone())
        .read_extra_data(1, id, 1)
        .unwrap()
        .timestamp();
    let elapsed_bound = started.elapsed().as_secs().saturating_add(2) as i64;
    assert!(
        timestamp >= current_time && timestamp <= current_time + elapsed_bound,
        "durable timestamp {timestamp}, bound {elapsed_bound}"
    );
    save.close().unwrap();
    drop(storage);
    std::fs::remove_dir_all(temp).unwrap();
}
