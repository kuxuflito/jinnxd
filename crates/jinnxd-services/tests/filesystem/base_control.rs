use super::*;

fn fault(root: &mut ServiceSession, guest: &mut Guest, id: u32, data: &[u8]) -> DispatchOutcome {
    root.dispatch(
        &Message::decode(&request(id, data, &[], &[], &[])).unwrap(),
        CmifAlignment::MessageStart,
        guest,
    )
}

#[test]
fn raw_bis_and_image_permissions_precede_missing_creators() {
    let (temp, owners, storage, romfs) = owners("base-control-policy");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    for (id, argument, expected) in [
        (12, 36i32, 6001),
        (12, 28, 6400),
        (13, 0, 6400),
        (19, 0, 6400),
        (100, 255, 6400),
        (101, 2, 6400),
    ] {
        assert_eq!(
            call(
                &mut denied,
                &mut guest,
                &request(id, &argument.to_le_bytes(), &[], &[], &[])
            )
            .result,
            2 | (expected << 9)
        );
    }
    let flags = (1 << 1) | (1 << 2) | (1 << 7) | (1 << 12) | (1 << 26);
    owners
        .initialize_application(&loaded(43, flags, flags, 1))
        .unwrap();
    let mut allowed = session(owners.proxy().unwrap());
    for partition in [0i32, 10, 20, 21, 26, 27, 28, 29, 30, 31, 32, 33] {
        assert!(matches!(
            fault(&mut allowed, &mut guest, 12, &partition.to_le_bytes()),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(100, &255u32.to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6001 << 9)
    );
    for (id, data) in [
        (13, vec![]),
        (19, vec![]),
        (26, vec![]),
        (100, 0u32.to_le_bytes().to_vec()),
    ] {
        assert!(matches!(
            fault(&mut allowed, &mut guest, id, &data),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    assert_eq!(
        call(&mut denied, &mut guest, &request(27, &[], &[], &[], &[])).data,
        vec![0]
    );
    assert!(matches!(
        fault(&mut denied, &mut guest, 26, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(!temp.join("sdcard").exists());
    denied.close().unwrap();
    allowed.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn boot_bis_storage_checks_update_and_application_permissions() {
    let (temp, owners, storage, romfs) = owners("boot-bis-bits");
    let mut guest = Guest::new();
    owners
        .initialize_application(&loaded(42, 1 << 16, 1 << 16, 1))
        .unwrap();
    let mut update = session(owners.proxy().unwrap());
    for partition in [0i32, 10, 21, 26] {
        assert!(matches!(
            fault(&mut update, &mut guest, 12, &partition.to_le_bytes()),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    owners.initialize_application(&loaded(43, 1, 1, 1)).unwrap();
    let mut application = session(owners.proxy().unwrap());
    assert_eq!(
        call(
            &mut application,
            &mut guest,
            &request(12, &10u32.to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6400 << 9)
    );
    update.close().unwrap();
    application.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn device_operator_retains_insertion_owner_after_proxy_close() {
    let (temp, owners, storage, romfs) = owners("device-operator");
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut root, &mut guest, &request(400, &[], &[], &[], &[])).result,
        0
    );
    let mut device = guest.sessions.remove(0);
    assert_eq!(
        call(&mut device, &mut guest, &request(0, &[], &[], &[], &[])).data,
        vec![1]
    );
    assert_eq!(
        call(&mut root, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    assert_eq!(
        call(&mut device, &mut guest, &request(0, &[], &[], &[], &[])).data,
        vec![1]
    );
    object.close().unwrap();
    assert_eq!(
        call(&mut device, &mut guest, &request(200, &[], &[], &[], &[])).data,
        vec![0]
    );
    let handle = call(&mut device, &mut guest, &request(202, &[], &[], &[], &[]));
    assert_eq!(handle.result, 2 | (2951 << 9));
    assert_eq!(handle.data.len(), 4);
    assert!(matches!(
        fault(&mut root, &mut guest, 400, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    drop(owners);
    drop(storage);
    drop(romfs);
    assert_eq!(
        call(&mut device, &mut guest, &request(0, &[], &[], &[], &[])).data,
        vec![1]
    );
    let mut retained = device.clone();
    device.close().unwrap();
    assert!(matches!(
        fault(&mut retained, &mut guest, 0, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    retained.close().unwrap();
    root.close().unwrap();
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn gamecard_mount_checks_permissions_before_partition() {
    let (temp, owners, storage, romfs) = owners("gamecard-default");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let mut data = vec![0; 8];
    data[4..8].copy_from_slice(&255u32.to_le_bytes());
    for id in [30, 31] {
        assert_eq!(
            call(&mut denied, &mut guest, &request(id, &data, &[], &[], &[])).result,
            2 | (6400 << 9)
        );
    }
    owners
        .initialize_application(&loaded(43, (1 << 4) | (1 << 8), (1 << 4) | (1 << 8), 1))
        .unwrap();
    let mut allowed = session(owners.proxy().unwrap());
    assert_eq!(
        call(&mut allowed, &mut guest, &request(30, &data, &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    assert_eq!(
        call(&mut allowed, &mut guest, &request(31, &data, &[], &[], &[])).result,
        2 | (2520 << 9)
    );
    for partition in [0u32, 1] {
        data[4..8].copy_from_slice(&partition.to_le_bytes());
        assert_eq!(
            call(&mut allowed, &mut guest, &request(30, &data, &[], &[], &[])).result,
            2 | (2520 << 9)
        );
    }
    data[..4].copy_from_slice(&123u32.to_le_bytes());
    data[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        call(&mut allowed, &mut guest, &request(30, &data, &[], &[], &[])).result,
        0
    );
    let mut writer = guest.sessions.remove(0);
    allowed.close().unwrap();
    denied.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    assert_eq!(
        call(&mut writer, &mut guest, &request(4, &[], &[], &[], &[])).data,
        0x1000u64.to_le_bytes()
    );
    let mut read = vec![0; 16];
    read[8..16].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(
        call(
            &mut writer,
            &mut guest,
            &request(0, &read, &[], &[], &[(0x800, 1)])
        )
        .result,
        2 | (6348 << 9)
    );
    assert_eq!(guest.memory[0x800], 0xcc);
    read[..8].copy_from_slice(&0x1000u64.to_le_bytes());
    assert_eq!(
        call(
            &mut writer,
            &mut guest,
            &request(0, &read, &[], &[], &[(0x800, 1)])
        )
        .result,
        2 | (3005 << 9)
    );
    writer.close().unwrap();
    std::fs::remove_dir_all(temp).unwrap();
}
