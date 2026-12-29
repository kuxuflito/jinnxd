use jinnxd_ipc::*;

// Scalar fields are decoded values recorded from a reference implementation,
// not wire snapshots.
fn field(name: &str, key: &str) -> &'static str {
    include_str!("../../../tests/fixtures/ipc-wire.tsv")
        .lines()
        .find_map(|line| {
            let mut parts = line.split('\t');
            let scenario = parts.next()?;
            let path = parts.next()?;
            let value = parts.next()?;
            (scenario == name && path == key).then_some(value)
        })
        .unwrap_or_else(|| panic!("missing source observation {name}/{key}"))
}
fn number(name: &str, key: &str) -> u64 {
    field(name, key).parse().unwrap()
}
fn handle(name: &str, key: &str) -> u32 {
    field(name, key).parse::<i64>().unwrap() as u32
}
fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn first(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}
fn compare_service(name: &str, prefix: &str, message: &Message<'_>, alignment: CmifAlignment) {
    assert_eq!(
        u64::from(message.command_type()),
        number(name, &format!("{prefix}.type"))
    );
    let raw = message.cmif_data(alignment).unwrap();
    assert_eq!(
        raw.len() as u64,
        number(name, &format!("{prefix}.rawLength"))
    );
    assert_eq!(
        u64::from(first(raw)),
        number(name, &format!("{prefix}.rawFirst"))
    );
    for (index, x) in message.pointers().enumerate() {
        assert_eq!(
            x.address,
            number(name, &format!("{prefix}.x.{index}.address"))
        );
        assert_eq!(
            u64::from(x.size),
            number(name, &format!("{prefix}.x.{index}.size"))
        );
    }
}
fn compare_header(name: &str, message: &Message<'_>) {
    assert_eq!(message.message_len() as u64, number(name, "kernel.bytes"));
    let mode = match message.receive_mode() {
        ReceiveMode::None => 0,
        ReceiveMode::Inline => 1,
        ReceiveMode::Auto => 2,
        ReceiveMode::Explicit(n) => u64::from(n) + 2,
    };
    assert_eq!(mode, number(name, "kernel.mode"));
}
fn compare_c(name: &str, prefix: &str, message: &Message<'_>) {
    let list = message
        .receive_list(ReceivePlacement::AfterRawData)
        .unwrap();
    assert_eq!(
        list.len() as u64,
        number(name, &format!("{prefix}.c.count"))
    );
    for (index, c) in list.enumerate() {
        assert_eq!(
            c.address,
            number(name, &format!("{prefix}.c.{index}.address"))
        );
        assert_eq!(
            u64::from(c.size),
            number(name, &format!("{prefix}.c.{index}.size"))
        );
    }
}
#[test]
fn c_descriptor_placement_differs_from_alignment() {
    let b = words(&[
        4, 0x00a00804, 0, 0, 0x49434653, 0, 0x11223344, 0x0020abcd, 0, 0, 0x55667788, 0x0040eeee,
    ]);
    let m = Message::decode(&b).unwrap();
    for (name, address) in [
        ("explicit-c-offset", 0x1000),
        ("absolute-cmif-alignment", 0x1004),
    ] {
        compare_header(name, &m);
        compare_service(name, "hle", &m, CmifAlignment::AbsoluteAddress(address));
        compare_service(name, "horizon", &m, CmifAlignment::MessageStart);
        compare_c(name, "hle", &m);
        let c = m
            .receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .next()
            .unwrap();
        assert_eq!(
            c.address | u64::from(c.size) << 48,
            number(name, "horizon.cPacked.0")
        );
        assert_eq!(number(name, "kernel.cOffset"), 40);
        assert_eq!(
            m.receive_list(ReceivePlacement::HeaderOffset)
                .unwrap()
                .next()
                .unwrap()
                .address,
            0xeeee55667788
        );
    }
}
#[test]
fn source_receive_modes_preserve_list_counts_and_transport_mode() {
    for mode in 0..=4 {
        let name = format!("receive-mode-{mode}");
        let b = words(&[
            4,
            4 | mode << 10,
            0,
            0,
            0x49434653,
            0,
            1,
            0x00200000,
            2,
            0x00300000,
        ]);
        let m = Message::decode(&b).unwrap();
        compare_header(&name, &m);
        compare_service(&name, "hle", &m, CmifAlignment::AbsoluteAddress(0x1000));
        compare_service(&name, "horizon", &m, CmifAlignment::MessageStart);
        compare_c(&name, "hle", &m);
        let c = m.receive_list(ReceivePlacement::AfterRawData).unwrap();
        assert_eq!(c.len() as u64, number(&name, "horizon.cPacked.count"));
        for (i, c) in c.enumerate() {
            assert_eq!(
                c.address | u64::from(c.size) << 48,
                number(&name, &format!("horizon.cPacked.{i}"))
            );
        }
    }
}
#[test]
fn mixed_fields_and_kernel_routing_match_numeric_views() {
    let b = words(&[
        0x11110004, 0x80000c04, 0x23, 0x89abcdef, 0x12345678, 0x80000001, 0xffffffff, 0x0020fe3f,
        0x12345678, 0x89abcdef, 0x76543210, 0xf900001f, 0, 0, 0, 1, 2, 0, 0, 0, 0x49434653, 0,
        0x12345678, 0x0030ffff,
    ]);
    let m = Message::decode(&b).unwrap();
    compare_header("mixed", &m);
    for prefix in ["hle", "horizon"] {
        compare_service("mixed", prefix, &m, CmifAlignment::MessageStart);
        assert_eq!(m.pid().unwrap(), number("mixed", &format!("{prefix}.pid")));
        assert_eq!(
            m.copy_handles().next().unwrap(),
            handle("mixed", &format!("{prefix}.copy.0"))
        );
        assert_eq!(
            m.move_handles().next().unwrap(),
            handle("mixed", &format!("{prefix}.move.0"))
        );
        let a = m.buffers(BufferKind::Send).next().unwrap();
        assert_eq!(
            (a.address, a.size, u64::from(a.mode)),
            (
                number("mixed", &format!("{prefix}.a.0.address")),
                number("mixed", &format!("{prefix}.a.0.size")),
                number("mixed", &format!("{prefix}.a.0.mode"))
            )
        );
    }
    compare_c("mixed", "hle", &m);
    let x = m.pointers().next().unwrap();
    assert_eq!(
        u64::from(x.receive_index()),
        number("mixed", "horizon.x.0.index")
    );
    assert_eq!(
        (x.address, u64::from(x.size), u64::from(x.receive_index())),
        (
            number("kernel-x", "address"),
            number("kernel-x", "size"),
            number("kernel-x", "index")
        )
    );
    let source_index = (x.words[0] & 0x3f) | ((x.words[0] >> 3) & 0x1c0);
    assert_eq!(u64::from(source_index), number("mixed", "hle.x.0.index"));
}
#[test]
fn host_truncation_does_not_select_guest_results() {
    assert_eq!(
        field("short-header", "hle.error"),
        "\"EndOfStreamException\""
    );
    assert_eq!(
        field("short-header", "horizon.error"),
        "\"IndexOutOfRangeException\""
    );
    assert!(matches!(
        Message::decode(&[0; 7]),
        Err(WireError::Truncated {
            offset: 0,
            required: 8,
            available: 7
        })
    ));
    let b = words(&[4, 8, 0, 0, 0x49434653]);
    assert_eq!(number("raw-truncated", "hle.rawLength"), 4);
    assert_eq!(
        field("raw-truncated", "horizon.error"),
        "\"ArgumentOutOfRangeException\""
    );
    assert!(matches!(
        Message::decode(&b),
        Err(WireError::Truncated {
            offset: 8,
            required: 32,
            available: 12
        })
    ));
    let b = words(&[4, 1, 0]);
    let m = Message::decode(&b).unwrap();
    for prefix in ["hle", "horizon"] {
        assert_eq!(
            field("raw-shorter-than-padding", &format!("{prefix}.error")),
            "\"ArgumentOutOfRangeException\""
        );
    }
    assert_eq!(
        m.cmif_data(CmifAlignment::MessageStart),
        Err(WireError::InvalidLayout)
    );
}
#[test]
fn source_tipc_raw_is_available_without_horizon_cmif_alignment() {
    let b = words(&[0x12, 1, 0xdeadbeef]);
    let m = Message::decode(&b).unwrap();
    compare_header("tipc-unaligned", &m);
    assert_eq!(
        m.raw_data().len() as u64,
        number("tipc-unaligned", "hle.rawLength")
    );
    assert_eq!(
        u64::from(first(m.raw_data())),
        number("tipc-unaligned", "hle.rawFirst")
    );
    assert_eq!(
        field("tipc-unaligned", "horizon.error"),
        "\"ArgumentOutOfRangeException\""
    );
}
fn reply<'a>(data: &'a [u8]) -> CmifReply<'a> {
    CmifReply {
        result: 0,
        version: 0,
        token: 0,
        data,
        objects: None,
        handles: ReplyHandles {
            copy: &[],
            move_: &[],
        },
        pointers: &[],
        auto_receive: None,
    }
}
#[test]
fn hle_and_horizon_replies_match_native_envelopes() {
    for (name, address) in [
        ("hle-cmif-write-1000", 0x1000),
        ("hle-cmif-write-1004", 0x1004),
    ] {
        let data = 0x42u32.to_le_bytes();
        let mut r = reply(&data);
        r.auto_receive = Some(ReceiveEntry {
            address: 0x2000,
            size: 128,
        });
        let mut b = [0xa5; 64];
        let n = write_cmif_reply(&mut b, address, &r).unwrap();
        let m = Message::decode(&b[..n]).unwrap();
        assert_eq!(n as u64, number(name, "bytes"));
        assert_eq!(
            u64::from(m.header_words()[1] & 0x3ff),
            number(name, "words")
        );
        compare_service(name, "parsed", &m, CmifAlignment::AbsoluteAddress(address));
        compare_c(name, "parsed", &m);
    }
    let pointers = [ReplyPointer {
        address: 0x123456789a,
        size: 32,
        receive_index: 3,
    }];
    let mut r = reply(&[]);
    r.pointers = &pointers;
    r.handles = ReplyHandles {
        copy: &[7],
        move_: &[9],
    };
    let mut b = [0xa5; 64];
    let n = write_cmif_reply(&mut b, 0x1000, &r).unwrap();
    let m = Message::decode(&b[..n]).unwrap();
    compare_header("horizon-response", &m);
    for prefix in ["hle", "horizon"] {
        compare_service("horizon-response", prefix, &m, CmifAlignment::MessageStart);
        assert_eq!(
            m.copy_handles().next().unwrap(),
            handle("horizon-response", &format!("{prefix}.copy.0"))
        );
        assert_eq!(
            m.move_handles().next().unwrap(),
            handle("horizon-response", &format!("{prefix}.move.0"))
        );
        assert_eq!(
            u64::from(m.pointers().next().unwrap().receive_index()),
            number("horizon-response", &format!("{prefix}.x.0.index"))
        );
    }
}
#[test]
fn odd_tipc_tails_and_partial_outputs_are_host_differences() {
    assert_eq!(number("hle-tipc-write-five-bytes", "bytes"), 13);
    assert_eq!(number("hle-tipc-write-five-bytes", "words"), 2);
    assert_eq!(number("hle-tipc-write-five-bytes", "parsed.rawLength"), 5);
    let r = TipcReply {
        command_type: 0x12,
        result: 0x04030201,
        data: &[5],
        handles: ReplyHandles {
            copy: &[],
            move_: &[],
        },
        auto_receive: None,
    };
    let mut b = [0xa5; 64];
    assert_eq!(write_tipc_reply(&mut b, &r), Err(WireError::InvalidLayout));
    assert_eq!(b, [0xa5; 64]);
    assert_eq!(
        field("horizon-short-output", "error"),
        "\"ArgumentOutOfRangeException\""
    );
    assert_eq!(field("horizon-short-output", "headerChanged"), "true");
    let mut r = reply(&[]);
    r.handles.copy = &[7];
    let mut b = [0xa5; 12];
    assert_eq!(
        write_cmif_reply(&mut b, 0, &r),
        Err(WireError::OutputTooSmall {
            required: 48,
            available: 12
        })
    );
    assert_eq!(b, [0xa5; 12]);
}
