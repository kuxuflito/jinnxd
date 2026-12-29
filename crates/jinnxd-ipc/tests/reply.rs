use jinnxd_ipc::*;
fn base(data: &[u8]) -> CmifReply<'_> {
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
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

#[test]
fn hle_close_keeps_receive_pointers_without_cmif_header() {
    let pointer = ReplyPointer {
        address: 0x321000,
        size: 24,
        receive_index: 1,
    };
    let receive = ReceiveEntry {
        address: 0x120000,
        size: 0x8000,
    };
    for address in [0x1000, 0x1004] {
        for pointers in [&[][..], std::slice::from_ref(&pointer)] {
            let mut output = [0xa5; 64];
            let length =
                write_hle_session_close_reply(&mut output, address, pointers, receive).unwrap();
            let message = Message::decode(&output[..length]).unwrap();
            assert_eq!(message.command_type(), 0);
            assert_eq!(message.raw_data(), &[0; 16]);
            assert_eq!(message.pointers().len(), pointers.len());
            if let Some(actual) = message.pointers().next() {
                assert_eq!(
                    (actual.address, actual.size, actual.receive_index()),
                    (0x321000, 24, 1)
                );
            }
            assert_eq!(
                message
                    .receive_list(ReceivePlacement::AfterRawData)
                    .unwrap()
                    .collect::<Vec<_>>(),
                [receive]
            );
            assert!(output[length..].iter().all(|byte| *byte == 0xa5));
        }
    }
}
#[test]
fn hle_reply_absolute_alignment_and_auto_c_match_caller_fields() {
    for (address, magic) in [(0x1000, 16), (0x1004, 12)] {
        let data = 0x42u32.to_le_bytes();
        let mut r = base(&data);
        r.auto_receive = Some(ReceiveEntry {
            address: 0x2000,
            size: 128,
        });
        let mut b = [0xa5; 64];
        assert_eq!(write_cmif_reply(&mut b, address, &r), Ok(52));
        let m = Message::decode(&b).unwrap();
        assert_eq!(m.header_words(), [0, 0x809]);
        assert_eq!(m.message_len(), 44);
        assert_eq!(u32_at(&b, magic), 0x4f434653);
        assert_eq!(u32_at(&b, magic + 16), 0x42);
        let c = m
            .receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .next()
            .unwrap();
        assert_eq!(c, r.auto_receive.unwrap());
        assert_eq!(&b[52..], &[0xa5; 12]);
        assert!(b[8..magic].iter().all(|v| *v == 0));
        assert!(b[magic + 20..44].iter().all(|v| *v == 0));
    }
}
#[test]
fn horizon_reply_has_handles_x_and_no_receive_list() {
    let pointers = [ReplyPointer {
        address: 0x123456789a,
        size: 32,
        receive_index: 3,
    }];
    let mut r = base(&[]);
    r.handles = ReplyHandles {
        copy: &[7],
        move_: &[9],
    };
    r.pointers = &pointers;
    r.result = 0x80000001;
    r.version = 1;
    r.token = 9;
    let mut b = [0xa5; 72];
    assert_eq!(write_cmif_reply(&mut b, 0x1000, &r), Ok(60));
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.header_words(), [0x10000, 0x80000008]);
    assert_eq!(m.special_header_word(), Some(0x22));
    assert_eq!(m.copy_handles().collect::<Vec<_>>(), [7]);
    assert_eq!(m.move_handles().collect::<Vec<_>>(), [9]);
    let x = m.pointers().next().unwrap();
    assert_eq!(
        (x.address, x.size, x.receive_index()),
        (0x123456789a, 32, 3)
    );
    assert_eq!(m.receive_mode(), ReceiveMode::None);
    assert_eq!(u32_at(&b, 32), 0x4f434653);
    assert_eq!(
        (u32_at(&b, 36), u32_at(&b, 40), u32_at(&b, 44)),
        (1, 0x80000001, 9)
    );
    assert!(b[28..32].iter().chain(b[48..60].iter()).all(|v| *v == 0));
    assert_eq!(&b[60..], &[0xa5; 12]);
}
#[test]
fn domain_object_ids_follow_data_without_abi_padding() {
    for size in [0, 4, 5] {
        let data = [0x42; 5];
        let mut r = base(&data[..size]);
        r.objects = Some(&[0x12345678, 0x80000001]);
        let mut b = [0xa5; 100];
        let n = write_cmif_reply(&mut b, 0x1000, &r).unwrap();
        assert_eq!(
            n,
            match size {
                0 => 64,
                4 => 68,
                _ => 72,
            }
        );
        assert_eq!(u32_at(&b, 16), 2);
        assert!(b[20..32].iter().all(|v| *v == 0));
        assert_eq!(u32_at(&b, 32), 0x4f434653);
        assert_eq!(&b[48..48 + size], &data[..size]);
        assert_eq!(u32_at(&b, 48 + size), 0x12345678);
        assert_eq!(u32_at(&b, 52 + size), 0x80000001);
        assert!(b[56 + size..n].iter().all(|v| *v == 0));
        assert!(b[n..].iter().all(|v| *v == 0xa5));
    }
    let mut r = base(&[]);
    r.objects = Some(&[]);
    let mut b = [0xa5; 56];
    assert_eq!(write_cmif_reply(&mut b, 0x1000, &r), Ok(56));
    assert_eq!(u32_at(&b, 16), 0);
    assert_eq!(u32_at(&b, 32), 0x4f434653);
}
#[test]
fn tipc_result_precedes_word_sized_data_without_cmif_padding() {
    let data = 0x42u32.to_le_bytes();
    let mut r = TipcReply {
        command_type: 0x12,
        result: 0x80000001,
        data: &data,
        handles: ReplyHandles {
            copy: &[],
            move_: &[],
        },
        auto_receive: None,
    };
    let mut b = [0xa5; 32];
    assert_eq!(write_tipc_reply(&mut b, &r), Ok(16));
    assert_eq!(
        [u32_at(&b, 0), u32_at(&b, 4), u32_at(&b, 8), u32_at(&b, 12)],
        [0x12, 2, 0x80000001, 0x42]
    );
    assert_eq!(&b[16..], &[0xa5; 16]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.special_header_word(), None);
    assert_eq!(m.raw_data().len(), 8);
    r.handles = ReplyHandles {
        copy: &[0x80000001],
        move_: &[0xffffffff],
    };
    assert_eq!(write_tipc_reply(&mut b, &r), Ok(28));
}
#[test]
fn short_cmif_output_is_unchanged_at_every_capacity() {
    let data = [1, 2, 3, 4, 5];
    let pointers = [ReplyPointer {
        address: 0x7fffffffff,
        size: 0xffff,
        receive_index: 15,
    }];
    let mut r = base(&data);
    r.handles = ReplyHandles {
        copy: &[7],
        move_: &[9],
    };
    r.pointers = &pointers;
    r.objects = Some(&[8, 10]);
    r.auto_receive = Some(ReceiveEntry {
        address: 0xffffffffffff,
        size: 0xffff,
    });
    let mut full = [0xa5; 128];
    let n = write_cmif_reply(&mut full, u64::MAX, &r).unwrap();
    assert_eq!(n, 100);
    for capacity in 0..n {
        let mut output = vec![0xa5; capacity];
        assert_eq!(
            write_cmif_reply(&mut output, u64::MAX, &r),
            Err(WireError::OutputTooSmall {
                required: n,
                available: capacity
            })
        );
        assert!(output.iter().all(|v| *v == 0xa5));
    }
    let mut exact = vec![0xa5; n];
    assert_eq!(write_cmif_reply(&mut exact, u64::MAX, &r), Ok(n));
    assert_eq!(data, [1, 2, 3, 4, 5]);
    assert_eq!(pointers[0].address, 0x7fffffffff);
}
#[test]
fn tipc_short_and_invalid_inputs_never_mutate_output() {
    let mut r = TipcReply {
        command_type: 0x12,
        result: 0,
        data: &[1, 2, 3, 4],
        handles: ReplyHandles {
            copy: &[7],
            move_: &[9],
        },
        auto_receive: None,
    };
    for capacity in 0..28 {
        let mut b = vec![0xa5; capacity];
        assert_eq!(
            write_tipc_reply(&mut b, &r),
            Err(WireError::OutputTooSmall {
                required: 28,
                available: capacity
            })
        );
        assert!(b.iter().all(|v| *v == 0xa5));
    }
    let mut b = [0xa5; 64];
    r.command_type = 15;
    assert!(write_tipc_reply(&mut b, &r).is_err());
    assert_eq!(b, [0xa5; 64]);
    r.command_type = 16;
    r.data = &[1];
    assert!(write_tipc_reply(&mut b, &r).is_err());
    assert_eq!(b, [0xa5; 64]);
    r.data = &[];
    r.handles.copy = &[0; 16];
    assert!(write_tipc_reply(&mut b, &r).is_err());
    assert_eq!(b, [0xa5; 64]);
    r.handles = ReplyHandles {
        copy: &[],
        move_: &[0; 16],
    };
    assert!(write_tipc_reply(&mut b, &r).is_err());
    assert_eq!(b, [0xa5; 64]);
}
#[test]
fn invalid_cmif_count_address_and_index_are_atomic() {
    let mut b = [0xa5; 512];
    let mut r = base(&[]);
    r.handles.copy = &[0; 16];
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
    r.handles = ReplyHandles {
        copy: &[],
        move_: &[0; 16],
    };
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
    r.handles.move_ = &[];
    let valid = ReplyPointer {
        address: 0,
        size: 0,
        receive_index: 0,
    };
    let too_many = [valid; 16];
    r.pointers = &too_many;
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
    let bad_address = [ReplyPointer {
        address: 1 << 39,
        ..valid
    }];
    r.pointers = &bad_address;
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
    let bad_index = [ReplyPointer {
        receive_index: 16,
        ..valid
    }];
    r.pointers = &bad_index;
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
    r.pointers = &[];
    r.auto_receive = Some(ReceiveEntry {
        address: 1 << 48,
        size: 0,
    });
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert_eq!(b, [0xa5; 512]);
}
#[test]
fn raw_word_limit_accepts_1023_and_rejects_1024_atomically() {
    let mut b = vec![0xa5; 4200];
    let good = vec![0x42; 4060];
    let r = base(&good);
    assert_eq!(write_cmif_reply(&mut b, 0, &r), Ok(4100));
    assert_eq!(Message::decode(&b).unwrap().raw_data().len(), 4092);
    let bad = vec![0x42; 4061];
    let r = base(&bad);
    b.fill(0xa5);
    assert!(write_cmif_reply(&mut b, 0, &r).is_err());
    assert!(b.iter().all(|v| *v == 0xa5));
    let good = vec![0x42; 4088];
    let mut r = TipcReply {
        command_type: 16,
        result: 0,
        data: &good,
        handles: ReplyHandles {
            copy: &[],
            move_: &[],
        },
        auto_receive: None,
    };
    assert_eq!(write_tipc_reply(&mut b, &r), Ok(4100));
    let bad = vec![0x42; 4092];
    r.data = &bad;
    b.fill(0xa5);
    assert!(write_tipc_reply(&mut b, &r).is_err());
    assert!(b.iter().all(|v| *v == 0xa5));
}
#[test]
fn maximum_valid_handle_and_pointer_fields_round_trip() {
    let copies = [0x80000001; 15];
    let moves = [0xffffffff; 15];
    let pointers = [ReplyPointer {
        address: 0x7fffffffff,
        size: 0xffff,
        receive_index: 15,
    }; 15];
    let mut r = base(&[]);
    r.handles = ReplyHandles {
        copy: &copies,
        move_: &moves,
    };
    r.pointers = &pointers;
    let mut b = [0xa5; 512];
    let n = write_cmif_reply(&mut b, 0, &r).unwrap();
    let m = Message::decode(&b[..n]).unwrap();
    assert_eq!(m.copy_handles().collect::<Vec<_>>(), copies);
    assert_eq!(m.move_handles().collect::<Vec<_>>(), moves);
    for x in m.pointers() {
        assert_eq!(
            (x.address, x.size, x.receive_index()),
            (0x7fffffffff, 0xffff, 15)
        );
    }
}

#[test]
fn reply_padding_aligns_addresses_and_preserves_suffix() {
    let leading = [8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9];
    let data = [0x42];
    let reply = base(&data);
    for (residue, pad) in leading.into_iter().enumerate() {
        let mut output = [0xa5; 64];
        assert_eq!(
            write_cmif_reply(&mut output, 0x1000 + residue as u64, &reply),
            Ok(44)
        );
        assert_eq!(u32_at(&output, 8 + pad), 0x4f434653);
        assert_eq!(output[24 + pad], 0x42);
        assert!(
            output[8..8 + pad]
                .iter()
                .chain(output[25 + pad..44].iter())
                .all(|byte| *byte == 0)
        );
        assert_eq!(&output[44..], &[0xa5; 20]);
    }
}
