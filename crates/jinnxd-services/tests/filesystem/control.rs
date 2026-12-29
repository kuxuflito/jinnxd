use super::*;

fn dispatch(root: &mut ServiceSession, guest: &mut Guest, bytes: &[u8]) -> DispatchOutcome {
    root.dispatch(
        &Message::decode(bytes).unwrap(),
        CmifAlignment::MessageStart,
        guest,
    )
}
fn index(root: &mut ServiceSession, guest: &mut Guest) -> (i32, i32) {
    let reply = call(root, guest, &request(1011, &[], &[], &[], &[]));
    assert_eq!(reply.result, 0);
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        i32::from_le_bytes(reply.data[4..8].try_into().unwrap()),
    )
}

#[test]
fn program_map_zero_or_invalid_count_keeps_old_entries() {
    let (temp, owners, storage, romfs) = owners("program-map-wire");
    owners
        .initialize_application(&loaded(42, 1 << 34, 1 << 34, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    assert_eq!(index(&mut root, &mut guest), (0, 0));
    for (offset, program, program_index) in [(0usize, 42u64, 7u8), (32, 43, 2)] {
        let bytes = &mut guest.memory[0x800 + offset..0x820 + offset];
        bytes.fill(0xab);
        bytes[..8].copy_from_slice(&program.to_le_bytes());
        bytes[8..16].copy_from_slice(&100u64.to_le_bytes());
        bytes[16] = program_index;
    }
    let register =
        |count: i32, size: u32| request(810, &count.to_le_bytes(), &[], &[(0x800, size)], &[]);
    assert_eq!(call(&mut root, &mut guest, &register(2, 65)).result, 0);
    assert_eq!(index(&mut root, &mut guest), (7, 2));
    assert_eq!(owners.program_index_map().get_program_id(42, 2), 43);
    assert_eq!(call(&mut root, &mut guest, &register(0, 0)).result, 0);
    assert_eq!(
        call(&mut root, &mut guest, &register(2, 63)).result,
        2 | (6062 << 9)
    );
    assert!(matches!(
        dispatch(&mut root, &mut guest, &register(-1, 32)),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(index(&mut root, &mut guest), (7, 2));
    assert_eq!(call(&mut root, &mut guest, &set_process(777)).result, 0);
    assert_eq!(index(&mut root, &mut guest), (7, 2));
    owners.initialize_application(&loaded(44, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    assert_eq!(index(&mut denied, &mut guest), (0, 2));
    assert_eq!(
        call(&mut denied, &mut guest, &register(-1, 32)).result,
        2 | (6400 << 9)
    );
    let unmapped = request(810, &0i32.to_le_bytes(), &[], &[(0x4000, 32)], &[]);
    assert!(matches!(
        dispatch(&mut denied, &mut guest, &unmapped),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    object.close().unwrap();
    assert!(matches!(
        dispatch(&mut root, &mut guest, &unmapped),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    assert!(matches!(
        dispatch(&mut root, &mut guest, &register(0, 0)),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    denied.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn event_and_failure_stubs_check_permission_before_closed_base() {
    let (temp, owners, storage, romfs) = owners("control-native-policy");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    for (id, data) in [
        (511, vec![]),
        (523, vec![0; 12]),
        (702, vec![0; 8]),
        (710, vec![0; 8]),
        (720, vec![0; 8]),
        (1007, vec![]),
        (1008, vec![]),
    ] {
        assert_eq!(
            call(&mut denied, &mut guest, &request(id, &data, &[], &[], &[])).result,
            2 | (6400 << 9)
        );
    }
    let flags = (1 << 16) | (1 << 29) | (1 << 32) | (1 << 62) | (1 << 63);
    owners
        .initialize_application(&loaded(43, flags, flags, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut allowed = session(object.clone());
    for (id, data) in [
        (511, vec![]),
        (702, vec![0; 8]),
        (710, vec![0; 8]),
        (720, vec![0; 8]),
        (1014, vec![]),
        (1017, vec![0; 32]),
    ] {
        assert!(matches!(
            dispatch(&mut allowed, &mut guest, &request(id, &data, &[], &[], &[])),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    for id in [523, 1007, 1008] {
        assert_eq!(
            call(
                &mut allowed,
                &mut guest,
                &request(id, &[0; 12], &[], &[], &[])
            )
            .result,
            2 | (6400 << 9)
        );
    }
    for kind in [0u32, 1, 2, 255] {
        let stack = call(
            &mut allowed,
            &mut guest,
            &request(1012, &kind.to_le_bytes(), &[], &[], &[]),
        );
        assert_eq!(stack.result, 0);
        assert_eq!(u32::from_le_bytes(stack.data.try_into().unwrap()), 0);
    }
    let report = call(&mut allowed, &mut guest, &request(1009, &[], &[], &[], &[]));
    assert_eq!(report.result, 0);
    assert_eq!(report.data.len(), 128);
    for value in report.data[..96].chunks_exact(8) {
        assert_eq!(i64::from_le_bytes(value.try_into().unwrap()), 0);
    }
    object.close().unwrap();
    assert!(matches!(
        dispatch(
            &mut allowed,
            &mut guest,
            &request(1012, &255u32.to_le_bytes(), &[], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    guest.memory[0x100..0x401].fill(0);
    assert!(matches!(
        dispatch(
            &mut allowed,
            &mut guest,
            &request(1000, &30u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(matches!(
        dispatch(
            &mut allowed,
            &mut guest,
            &request(1000, &30u32.to_le_bytes(), &[(0x4000, 0x301)], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    allowed.close().unwrap();
    denied.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn access_logs_remain_available_after_base_disposal() {
    let (temp, owners, storage, romfs) = owners("access-log-global");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let object = owners.proxy().unwrap();
    let mut first = session(object.clone());
    let mut second = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut first, &mut guest, &request(1005, &[], &[], &[], &[])).data,
        0i32.to_le_bytes()
    );
    object.close().unwrap();
    assert_eq!(
        call(
            &mut first,
            &mut guest,
            &request(1004, &(-7i32).to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(&mut second, &mut guest, &request(1005, &[], &[], &[], &[])).data,
        (-7i32).to_le_bytes()
    );
    guest.memory[0x3ffe..].copy_from_slice(b"q\0");
    assert_eq!(
        call(
            &mut first,
            &mut guest,
            &request(1006, &[], &[], &[(0x3ffe, 100)], &[])
        )
        .result,
        0
    );
    guest.memory[0x3fff] = b'q';
    assert!(matches!(
        dispatch(
            &mut first,
            &mut guest,
            &request(1006, &[], &[], &[(0x3ffe, 3)], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    assert_eq!(
        call(&mut first, &mut guest, &request(1016, &[], &[], &[], &[])).result,
        0
    );
    first.close().unwrap();
    second.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn access_log_sink_uses_lossy_text_and_trims_trailing_lf() {
    let (temp, owners, storage, romfs) = owners("access-log-sink");
    let lines = Arc::new(Mutex::new(Vec::new()));
    let observed = lines.clone();
    let owners = Arc::new(
        Arc::try_unwrap(owners)
            .ok()
            .unwrap()
            .with_access_log_sink(Arc::new(move |text| {
                observed.lock().unwrap().push(text.to_owned());
            })),
    );
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    let text = b"log \xff\r\n\n\0ignored";
    guest.memory[0x800..0x800 + text.len()].copy_from_slice(text);
    object.close().unwrap();
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(1006, &[], &[], &[(0x800, text.len() as u32)], &[])
        )
        .result,
        0
    );
    assert_eq!(&*lines.lock().unwrap(), &["log \u{fffd}\r"]);
    guest.memory[0x3ffe..].copy_from_slice(b"qq");
    assert!(matches!(
        dispatch(
            &mut root,
            &mut guest,
            &request(1006, &[], &[], &[(0x3ffe, 3)], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    assert_eq!(lines.lock().unwrap().len(), 1);
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
