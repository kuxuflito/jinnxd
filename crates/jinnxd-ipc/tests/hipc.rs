use jinnxd_ipc::*;
fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn mixed() -> Vec<u8> {
    words(&[
        0x11110004, 0x80000c04, 0x23, 0x89abcdef, 0x12345678, 0x80000001, 0xffffffff, 0x0020fe3f,
        0x12345678, 0x89abcdef, 0x76543210, 0xf900001f, 0, 0, 0, 1, 2, 0, 0, 0, 0x49434653, 0,
        0x12345678, 0x0030ffff,
    ])
}
#[test]
fn mixed_fields_keep_unsigned_values_and_descriptor_order() {
    let b = mixed();
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.command_type(), 4);
    assert_eq!(m.pid(), Some(0x1234567889abcdef));
    assert_eq!(m.copy_handles().collect::<Vec<_>>(), [0x80000001]);
    assert_eq!(m.move_handles().collect::<Vec<_>>(), [0xffffffff]);
    let x = m.pointers().next().unwrap();
    assert_eq!(x.words, [0x0020fe3f, 0x12345678]);
    assert_eq!(x.receive_index(), 15);
    assert_eq!(x.address, 0x0f12345678);
    assert_eq!(x.size, 32);
    let a = m.buffers(BufferKind::Send).next().unwrap();
    assert_eq!((a.address, a.size, a.mode), (0x7f76543210, 0x989abcdef, 3));
    let b = m.buffers(BufferKind::Receive).next().unwrap();
    assert_eq!((b.address, b.size, b.mode), (0, 0, 0));
    let w = m.buffers(BufferKind::Exchange).next().unwrap();
    assert_eq!((w.address, w.size, w.mode), (2, 1, 0));
    assert_eq!(m.message_len(), 88);
    assert_eq!(m.raw_data().len(), 16);
}
#[test]
fn c_placement_remains_a_caller_choice() {
    let mut b = words(&[
        4, 0x00a00804, 0, 0, 0x49434653, 0, 0x11223344, 0x0020abcd, 0, 0, 0x55667788, 0x0040eeee,
    ]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.message_len(), 24);
    assert_eq!(m.receive_mode(), ReceiveMode::Auto);
    assert_eq!(
        m.receive_list(ReceivePlacement::HeaderOffset)
            .unwrap()
            .next(),
        Some(ReceiveEntry {
            address: 0xeeee55667788,
            size: 64
        })
    );
    assert_eq!(
        m.receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .next(),
        Some(ReceiveEntry {
            address: 0xabcd11223344,
            size: 32
        })
    );
    b[4..8].copy_from_slice(&0x00100804u32.to_le_bytes());
    let m = Message::decode(&b).unwrap();
    assert!(matches!(
        m.receive_list(ReceivePlacement::HeaderOffset),
        Err(WireError::InvalidLayout)
    ));
    assert_eq!(
        m.receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .len(),
        1
    );
}
#[test]
fn every_mode_checks_its_own_list_extent() {
    for mode in 0..16u32 {
        let count = if mode < 2 {
            0
        } else if mode == 2 {
            1
        } else {
            mode as usize - 2
        };
        let mut b = words(&[0xabcd, mode << 10]);
        b.resize(8 + count * 8, 0);
        let m = Message::decode(&b).unwrap();
        assert_eq!(
            m.receive_mode(),
            match mode {
                0 => ReceiveMode::None,
                1 => ReceiveMode::Inline,
                2 => ReceiveMode::Auto,
                _ => ReceiveMode::Explicit(count as u8),
            }
        );
        assert_eq!(
            m.receive_list(ReceivePlacement::HeaderOffset)
                .unwrap()
                .len(),
            count
        );
        for end in 8..b.len() {
            let m = Message::decode(&b[..end]).unwrap();
            assert!(m.receive_list(ReceivePlacement::AfterRawData).is_err());
        }
    }
    for mode in 0..2u32 {
        let b = words(&[0, (10 << 20) | (mode << 10)]);
        let m = Message::decode(&b).unwrap();
        assert!(m.receive_list(ReceivePlacement::HeaderOffset).is_err());
        assert_eq!(
            m.receive_list(ReceivePlacement::AfterRawData)
                .unwrap()
                .len(),
            0
        );
    }
}
#[test]
fn incomplete_frame_prefixes_cannot_create_views() {
    let b = mixed();
    for end in 0..88 {
        assert!(
            matches!(Message::decode(&b[..end]), Err(WireError::Truncated { .. })),
            "prefix {end}"
        );
    }
    let m = Message::decode(&b[..88]).unwrap();
    assert!(m.receive_list(ReceivePlacement::AfterRawData).is_err());
}
#[test]
fn reserved_bits_are_preserved_without_becoming_policy() {
    let b = words(&[0xffff, 0x800fc000, 0xfffffe00]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.header_words(), [0xffff, 0x800fc000]);
    assert_eq!(m.special_header_word(), Some(0xfffffe00));
    assert_eq!(m.raw_data(), []);
    let b = words(&[0x00100000, 0, 0, 0, 0x00ffffe0]);
    let m = Message::decode(&b).unwrap();
    let d = m.buffers(BufferKind::Send).next().unwrap();
    assert_eq!(d.words[2], 0x00ffffe0);
    assert_eq!((d.address, d.size, d.mode), (0, 0, 0));
}

#[test]
fn declared_maximum_frame_is_not_limited_to_tls_storage() {
    let mut bytes = words(&[0xffffabcd, 0x80003fff, 0x1ff]);
    bytes.resize(4996, 0);
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.command_type(), 0xabcd);
    assert_eq!(message.pid(), Some(0));
    assert_eq!(message.copy_handles().len(), 15);
    assert_eq!(message.move_handles().len(), 15);
    assert_eq!(message.pointers().len(), 15);
    for kind in [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange] {
        assert_eq!(message.buffers(kind).len(), 15);
    }
    assert_eq!(message.raw_data().len(), 4092);
    assert_eq!(message.message_len(), 4892);
    assert_eq!(message.receive_mode(), ReceiveMode::Explicit(13));
    assert_eq!(
        message
            .receive_list(ReceivePlacement::HeaderOffset)
            .unwrap()
            .len(),
        13
    );
    for end in 0..4892 {
        assert!(Message::decode(&bytes[..end]).is_err(), "prefix {end}");
    }
}
