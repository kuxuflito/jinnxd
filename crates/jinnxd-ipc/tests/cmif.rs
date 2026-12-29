use jinnxd_ipc::*;
fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
#[test]
fn all_address_residues_align_only_the_selected_cmif_view() {
    let padding = [0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    for (prefix, offset) in [
        (vec![4, 16], 8),
        (vec![0x00010004, 16, 0, 0], 16),
        (vec![4, 0x80000010, 0x22, 7, 9], 20),
        (vec![0x00010004, 0x80000010, 0x22, 7, 9, 0, 0], 28),
    ] {
        let mut b = words(&prefix);
        b.extend(0..64u8);
        let m = Message::decode(&b).unwrap();
        assert_eq!(m.raw_data(), (0..64u8).collect::<Vec<_>>());
        for residue in 0..16 {
            let pad = padding[(residue + offset) % 16];
            let data = m
                .cmif_data(CmifAlignment::AbsoluteAddress(0x1000 + residue as u64))
                .unwrap();
            assert_eq!(data.len(), 64 - pad);
            assert_eq!(data[0], pad as u8);
        }
        let pad = padding[offset % 16];
        assert_eq!(
            m.cmif_data(CmifAlignment::MessageStart).unwrap()[0],
            pad as u8
        );
    }
    let b = words(&[4, 4, 0, 0, 0x49434653, 0]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(
        m.cmif_data(CmifAlignment::AbsoluteAddress(0x1004))
            .unwrap()
            .len(),
        12
    );
    assert_eq!(m.cmif_data(CmifAlignment::MessageStart).unwrap().len(), 8);
    // Absolute alignment needs only address low bits, even at u64::MAX.
    assert_eq!(
        m.cmif_data(CmifAlignment::AbsoluteAddress(u64::MAX))
            .unwrap()
            .len(),
        7
    );
}
#[test]
fn empty_and_too_short_raw_have_distinct_alignment_outcomes() {
    let b = words(&[4, 0]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.cmif_data(CmifAlignment::MessageStart).unwrap(), []);
    let b = words(&[4, 1, 0]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(
        m.cmif_data(CmifAlignment::MessageStart),
        Err(WireError::InvalidLayout)
    );
    let b = words(&[0x12, 1, 0xdeadbeef]);
    let m = Message::decode(&b).unwrap();
    assert_eq!(m.raw_data(), [0xef, 0xbe, 0xad, 0xde]);
}
#[test]
fn cmif_framing_preserves_unknown_fields_and_argument_tail() {
    let mut b = words(&[0x12345678, 99, 0x80000001, 7]);
    b.extend([1, 2, 3]);
    let c = CmifRequest::decode(&b).unwrap();
    assert_eq!(
        c.header,
        CmifHeader {
            magic: 0x12345678,
            version: 99,
            command_id: 0x80000001,
            token: 7
        }
    );
    assert_eq!(c.data, [1, 2, 3]);
    for end in 0..16 {
        assert!(CmifRequest::decode(&b[..end]).is_err());
    }
}
#[test]
fn domain_ids_follow_exact_declared_bytes_without_rounding() {
    let mut b = words(&[0x00110201, 7, 0xaabbccdd, 9, 0x49434653, 1, 3, 4]);
    b.push(0x42);
    b.extend(words(&[0x12345678, 0x80000001]));
    b.extend([0xaa, 0xbb]);
    let d = DomainRequest::decode(&b).unwrap();
    assert_eq!(
        d.header,
        DomainHeader {
            command: 1,
            object_count: 2,
            data_size: 17,
            object_id: 7,
            padding: 0xaabbccdd,
            token: 9
        }
    );
    assert_eq!(d.data().len(), 17);
    assert_eq!(CmifRequest::decode(d.data()).unwrap().data, [0x42]);
    assert_eq!(d.object_ids().collect::<Vec<_>>(), [0x12345678, 0x80000001]);
    for end in 0..41 {
        assert!(DomainRequest::decode(&b[..end]).is_err(), "prefix {end}");
    }
    assert!(DomainRequest::decode(&b[..41]).is_ok());
}
#[test]
fn close_and_unknown_domain_commands_do_not_require_inner_cmif() {
    for command in [2, 255] {
        let b = words(&[command, 7, 0, 9]);
        let d = DomainRequest::decode(&b).unwrap();
        assert_eq!(d.header.command, command as u8);
        assert!(d.data().is_empty());
        assert_eq!(d.object_ids().len(), 0);
    }
    let b = words(&[0x00010102, 7, 0, 9]);
    assert!(DomainRequest::decode(&b).is_err());
}
