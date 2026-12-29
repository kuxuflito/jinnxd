use jinnxd_content::nca::{NcaArchive, NcaEncoding, NcaError, NcaLimits, NcaSectionRole};
use std::io::Cursor;

const KEY: [u8; 32] = [
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f,
];
const PLAIN: &[u8] = include_bytes!("fixtures/nca/decrypted.bin");
fn open(b: Vec<u8>) -> Result<NcaArchive<Cursor<Vec<u8>>>, NcaError> {
    NcaArchive::open(
        Cursor::new(b),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
}

#[test]
fn encrypted_nca2_and_nca3_use_their_distinct_fs_tweaks() {
    for bytes in [
        include_bytes!("fixtures/nca/nca2.bin"),
        include_bytes!("fixtures/nca/nca3.bin"),
    ] {
        let archive = NcaArchive::open(
            Cursor::new(bytes),
            NcaEncoding::Encrypted,
            Some(&KEY),
            NcaLimits::default(),
        )
        .unwrap();
        assert_eq!(archive.info().program_id, 0x0102030405060708);
        assert_eq!(archive.info().content_index, 7);
        assert_eq!(archive.info().sdk_version, 0x12345678);
        assert_eq!(archive.info().key_generation, 3);
        assert_eq!(archive.info().master_key_revision, 2);
        assert_eq!(archive.sections().len(), 4);
        for (i, section) in archive.sections().enumerate() {
            assert_eq!(
                section.extent,
                Some((0xc00 + i as u64 * 512)..(0xe00 + i as u64 * 512))
            );
            assert_eq!(section.upper_counter, 0x0123456789abcdef + i as u64);
        }
    }
}

#[test]
fn plaintext_needs_no_key_and_header_keys_are_not_guessed() {
    assert!(open(PLAIN.to_vec()).is_ok());
    assert!(matches!(
        NcaArchive::open(
            Cursor::new(PLAIN),
            NcaEncoding::Encrypted,
            None,
            NcaLimits::default()
        ),
        Err(NcaError::MissingKey(_))
    ));
    assert!(matches!(
        NcaArchive::open(
            Cursor::new(include_bytes!("fixtures/nca/nca3.bin")),
            NcaEncoding::Encrypted,
            Some(&[0; 32]),
            NcaLimits::default()
        ),
        Err(NcaError::HeaderDecryption)
    ));
}

#[test]
fn generations_and_categories_are_metadata_not_registry_lookups() {
    for category in 0..3 {
        for (first, second, generation, revision) in [
            (0, 0, 0, 0),
            (1, 0, 1, 0),
            (2, 0, 2, 1),
            (2, 3, 3, 2),
            (255, 3, 255, 254),
        ] {
            let mut b = PLAIN.to_vec();
            b[0x207] = category;
            b[0x206] = first;
            b[0x220] = second;
            let a = open(b).unwrap();
            assert_eq!(a.info().key_area_index as u8, category);
            assert_eq!(
                (a.info().key_generation, a.info().master_key_revision),
                (generation, revision)
            );
        }
    }
}

#[test]
fn disabled_slots_and_content_roles_are_preserved() {
    let mut b = PLAIN.to_vec();
    b[0x250..0x258].fill(0);
    let a = open(b.clone()).unwrap();
    assert_eq!(a.sections().len(), 4);
    assert_eq!(a.section_index(NcaSectionRole::Code), Some(0));
    assert_eq!(a.section_index(NcaSectionRole::Data), None);
    assert_eq!(a.section_index(NcaSectionRole::Logo), Some(2));
    b[0x205] = 2;
    let a = open(b).unwrap();
    assert_eq!(a.section_index(NcaSectionRole::Code), None);
    assert_eq!(a.section_index(NcaSectionRole::Data), Some(0));
}

#[test]
fn malformed_sizes_extents_and_signed_fields_are_rejected() {
    for (offset, bytes) in [
        (0x208, 0xbffu64.to_le_bytes().to_vec()),
        (0x208, 0x1401u64.to_le_bytes().to_vec()),
        (0x208, u64::MAX.to_le_bytes().to_vec()),
        (0x240, 5u32.to_le_bytes().to_vec()),
        (0x244, 6u32.to_le_bytes().to_vec()),
        (0x244, u32::MAX.to_le_bytes().to_vec()),
        (0x250, 6u32.to_le_bytes().to_vec()),
        (0x218, u32::MAX.to_le_bytes().to_vec()),
    ] {
        let mut b = PLAIN.to_vec();
        b[offset..offset + bytes.len()].copy_from_slice(&bytes);
        assert!(
            matches!(open(b), Err(NcaError::InvalidLayout)),
            "offset {offset:x}"
        );
    }
    assert!(matches!(
        open(PLAIN[..0xbff].to_vec()),
        Err(NcaError::Truncated)
    ));
    let mut trailing = PLAIN.to_vec();
    trailing.extend_from_slice(&[0; 32]);
    assert!(open(trailing).is_ok());
}

#[test]
fn unsupported_versions_and_tags_return_typed_errors() {
    let mut b = PLAIN.to_vec();
    b[0x203] = b'1';
    assert!(matches!(open(b), Err(NcaError::UnsupportedVersion(_))));
    for offset in [0x204, 0x205, 0x207] {
        let mut b = PLAIN.to_vec();
        b[offset] = 255;
        assert!(matches!(open(b), Err(NcaError::InvalidHeader)));
    }
}

#[test]
fn bad_unrelated_fs_digest_does_not_prevent_header_inspection() {
    let mut b = PLAIN.to_vec();
    b[0x806] ^= 1;
    assert!(open(b).is_ok());
}

#[test]
fn header_reads_are_bounded_and_io_failures_are_preserved() {
    use std::io::{self, Read, Seek, SeekFrom};
    struct Source {
        bytes: Cursor<Vec<u8>>,
        length: u64,
        fail: bool,
        read_bytes: usize,
    }
    impl Read for Source {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.fail {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "synthetic read failure",
                ));
            }
            let count = out.len().min(13);
            let n = self.bytes.read(&mut out[..count])?;
            self.read_bytes += n;
            Ok(n)
        }
    }
    impl Seek for Source {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            if position == SeekFrom::End(0) {
                Ok(self.length)
            } else {
                self.bytes.seek(position)
            }
        }
    }
    let mut source = Source {
        bytes: Cursor::new(PLAIN.to_vec()),
        length: 1 << 40,
        fail: false,
        read_bytes: 0,
    };
    let archive = NcaArchive::open(
        &mut source,
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    assert_eq!(archive.sections().len(), 4);
    drop(archive);
    assert_eq!(source.read_bytes, 0xc00);
    source.fail = true;
    assert!(
        matches!(NcaArchive::open(&mut source,NcaEncoding::Decrypted,None,NcaLimits::default()),Err(NcaError::Io(e)) if e.kind()==io::ErrorKind::PermissionDenied)
    );
    source.length = u64::MAX;
    source.read_bytes = 0;
    assert!(matches!(
        NcaArchive::open(
            &mut source,
            NcaEncoding::Decrypted,
            None,
            NcaLimits::default()
        ),
        Err(NcaError::InvalidLayout)
    ));
    assert_eq!(source.read_bytes, 0);
}
