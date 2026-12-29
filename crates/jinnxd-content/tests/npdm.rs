use jinnxd_content::npdm::{MAX_NPDM_SIZE, NpdmError, homebrew_default, parse_npdm};

fn put(b: &mut [u8], p: usize, value: u32) {
    b[p..p + 4].copy_from_slice(&value.to_le_bytes());
}

fn fixture() -> Vec<u8> {
    let mut b = vec![0; 0x310];
    b[..4].copy_from_slice(b"META");
    b[0xc] = 0x3f;
    b[0xe] = 44;
    b[0xf] = 2;
    put(&mut b, 0x14, 0x4000);
    put(&mut b, 0x18, 0x12345678);
    put(&mut b, 0x1c, 0x100000);
    b[0x20..0x24].copy_from_slice(b"A\xff\0B");
    put(&mut b, 0x70, 0x2c8);
    put(&mut b, 0x74, 0x48);
    put(&mut b, 0x78, 0x80);
    put(&mut b, 0x7c, 0x248);
    b[0x280..0x284].copy_from_slice(b"ACID");
    put(&mut b, 0x28c, 0xfffffff1);
    b[0x290..0x298].copy_from_slice(&9u64.to_le_bytes());
    b[0x298..0x2a0].copy_from_slice(&3u64.to_le_bytes());
    b[0x2c8..0x2cc].copy_from_slice(b"ACI0");
    b[0x2d8..0x2e0].copy_from_slice(&0x0100000000001234u64.to_le_bytes());
    for (header, field, start) in [(0x80, 0x220, 0x240), (0x2c8, 0x20, 0x40)] {
        for (i, (offset, size)) in [(start, 2), (start + 2, 3), (start + 5, 3)]
            .into_iter()
            .enumerate()
        {
            put(&mut b, header + field + 8 * i, offset);
            put(&mut b, header + field + 8 * i + 4, size);
        }
        b[header + start as usize..header + start as usize + 8]
            .copy_from_slice(&[1, 2, 3, 4, 5, 0xff, 0, 0x81]);
    }
    b
}

#[test]
fn decodes_borrowed_process_fields_and_raw_regions() {
    let b = fixture();
    let n = parse_npdm(&b).unwrap();
    assert_eq!(n.program_id(), 0x0100000000001234);
    assert_eq!(n.program_name(), b"A\xff");
    assert_eq!(n.program_name().as_ptr(), b[0x20..].as_ptr());
    assert_eq!(n.flags(), 0x3f);
    assert!(n.is_64_bit());
    assert_eq!(n.main_thread_priority(), 44);
    assert_eq!(n.default_cpu_id(), 2);
    assert_eq!(n.system_resource_size(), 0x4000);
    assert_eq!(n.version(), 0x12345678);
    assert_eq!(n.main_thread_stack_size(), 0x100000);
    assert_eq!(n.acid_flags(), 0xfffffff1);
    for a in [n.descriptors(), n.access_control()] {
        assert_eq!(a.filesystem, [1, 2]);
        assert_eq!(a.services, [3, 4, 5]);
        assert_eq!(a.kernel_capabilities, [0xff, 0, 0x81]);
    }
}

#[test]
fn checks_sizes_magics_and_only_source_meta_flag_mask() {
    for len in [0, 0x7f] {
        assert_eq!(parse_npdm(&vec![0; len]).unwrap_err(), NpdmError::Truncated);
    }
    let mut b = fixture();
    b.resize(MAX_NPDM_SIZE, 0);
    assert!(parse_npdm(&b).is_ok());
    b.push(0);
    assert_eq!(parse_npdm(&b).unwrap_err(), NpdmError::TooLarge);
    for p in [0, 0x280, 0x2c8] {
        let mut b = fixture();
        b[p] ^= 1;
        assert_eq!(parse_npdm(&b).unwrap_err(), NpdmError::InvalidMagic);
    }
    for flags in 0..=255 {
        let mut b = fixture();
        b[0xc] = flags;
        assert_eq!(parse_npdm(&b).is_ok(), flags <= 0x3f);
    }
}

#[test]
fn rejects_invalid_declared_extents_without_panicking() {
    for field in [
        0x70, 0x74, 0x78, 0x7c, 0x2a0, 0x2a4, 0x2a8, 0x2ac, 0x2b0, 0x2b4, 0x2e8, 0x2ec, 0x2f0,
        0x2f4, 0x2f8, 0x2fc,
    ] {
        for value in [u32::MAX, i32::MAX as u32, 0x80000000] {
            let mut b = fixture();
            put(&mut b, field, value);
            assert!(parse_npdm(&b).is_err(), "field {field:x}, value {value:x}");
        }
    }
    for (field, value) in [
        (0x70, 0x7f),
        (0x78, 0x7f),
        (0x74, 0x3f),
        (0x7c, 0x23f),
        (0x2a0, 0x23f),
        (0x2e8, 0x3f),
        (0x2fc, 4),
    ] {
        let mut b = fixture();
        put(&mut b, field, value);
        assert!(parse_npdm(&b).is_err());
    }
    let b = fixture();
    for len in 0..b.len() {
        assert!(parse_npdm(&b[..len]).is_err(), "{len}");
    }
}

#[test]
fn accepts_source_permissive_layouts() {
    let mut b = fixture();
    for field in [0x2a0, 0x2a8, 0x2b0] {
        put(&mut b, field, 0x248);
        put(&mut b, field + 4, 0);
    }
    assert!(parse_npdm(&b).is_ok());
    let mut b = fixture();
    for field in [0x2a0, 0x2a8, 0x2b0] {
        put(&mut b, field, 0x241);
        put(&mut b, field + 4, 3);
    }
    assert!(parse_npdm(&b).is_ok());
    let mut b = fixture();
    // ACI and ACID declared containers overlap, while each header stays intact.
    put(&mut b, 0x7c, 0x290);
    assert!(parse_npdm(&b).is_ok());
    let mut b = fixture();
    b[0x20..0x30].fill(0xfe);
    assert_eq!(parse_npdm(&b).unwrap().program_name(), &[0xfe; 16]);
}

#[test]
fn homebrew_defaults_preserve_fields_and_raw_capabilities() {
    let n = homebrew_default();
    assert_eq!(n.program_name(), b"Application");
    assert_eq!(n.program_id(), 0x010000000000100d);
    assert_eq!(n.flags(), 3);
    assert_eq!(n.main_thread_priority(), 44);
    assert_eq!(n.default_cpu_id(), 0);
    assert_eq!(n.main_thread_stack_size(), 0x100000);
    assert_eq!(n.access_control().kernel_capabilities.len(), 44);
    assert_eq!(
        &n.access_control().kernel_capabilities[..4],
        &0x020073b7u32.to_le_bytes()
    );
    assert_eq!(
        n.descriptors().kernel_capabilities,
        n.access_control().kernel_capabilities
    );
    assert_eq!(n.access_control().services, [0x80, b'*', 0, b'*']);
    assert_eq!(&n.access_control().filesystem[4..12], &[0xff; 8]);
}

#[test]
fn nx2_layout_preserves_access_control_bounds() {
    use jinnxd_content::GuestTarget;
    let mut bytes = fixture();
    bytes.splice(0x280..0x280, [0; 0x100]);
    put(&mut bytes, 0x70, 0x3c8);
    put(&mut bytes, 0x7c, 0x348);
    for (field, offset) in [(0x3a0, 0x340), (0x3a8, 0x342), (0x3b0, 0x345)] {
        put(&mut bytes, field, offset);
    }
    let metadata = parse_npdm(&bytes).unwrap();
    assert_eq!(metadata.target(), GuestTarget::Nx2);
    assert_eq!(metadata.program_id(), 0x0100000000001234);
    assert_eq!(metadata.acid_flags(), 0xfffffff1);
    assert_eq!(metadata.descriptors(), metadata.access_control());
    assert_eq!(metadata.descriptors().filesystem, [1, 2]);
    assert_eq!(metadata.descriptors().services, [3, 4, 5]);
    assert_eq!(metadata.descriptors().kernel_capabilities, [0xff, 0, 0x81]);
    for (field, value) in [(0x7c, 0x33f), (0x3a0, 0x33f), (0x3b4, u32::MAX)] {
        let mut invalid = bytes.clone();
        put(&mut invalid, field, value);
        assert!(parse_npdm(&invalid).is_err());
    }
    // Signature data holding the NX1 magic does not form a valid NX1 layout.
    bytes[0x280..0x284].copy_from_slice(b"ACID");
    assert_eq!(parse_npdm(&bytes).unwrap().target(), GuestTarget::Nx2);
    assert_eq!(parse_npdm(&fixture()).unwrap().target(), GuestTarget::Nx1);
    assert_eq!(homebrew_default().target(), GuestTarget::Nx1);
}
