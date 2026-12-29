use super::*;
use sha2::{Digest, Sha256};
use std::io::Cursor;
const PLAIN: &[u8] = include_bytes!("../../tests/fixtures/nca/decrypted.bin");
const CTR: &[u8; 65] = include_bytes!("../../tests/fixtures/nca/ctr.bin");
const XTS: &[u8; 512] = include_bytes!("../../tests/fixtures/nca/xts.bin");
fn plain(i: usize) -> u8 {
    (i as u8).wrapping_mul(29).wrapping_add(7)
}
fn header(rights: bool, encryption: u8) -> header::Header {
    let mut b = PLAIN.to_vec();
    b[0x404] = encryption;
    b[0x300..0x340].copy_from_slice(include_bytes!("../../tests/fixtures/nca/key-area.bin"));
    if rights {
        b[0x230] = 1;
    }
    let digest = Sha256::digest(&b[0x400..0x600]);
    b[0x280..0x2a0].copy_from_slice(&digest);
    header::Header::read(
        &mut Cursor::new(b),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap()
}
#[test]
fn aes_unwrap_matches_fips_197_known_answer() {
    let key = std::array::from_fn(|i| i as u8);
    let encrypted = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5,
        0x5a,
    ];
    assert_eq!(
        *crypto::unwrap_key(&key, &encrypted),
        [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff
        ]
    );
}
#[test]
fn ctr_uses_absolute_64_bit_counter_and_unaligned_byte_skip() {
    let h = header(false, 3);
    let mut t = h
        .transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::KeyAreaKey(&[0; 16]),
        )
        .unwrap();
    let mut b = *CTR;
    t.ctr((1 << 36) + 15, &mut b).unwrap();
    assert_eq!(b, std::array::from_fn(plain));
    let mut tail = CTR[18..].to_vec();
    t.ctr((1 << 36) + 33, &mut tail).unwrap();
    assert_eq!(tail, (18..65).map(plain).collect::<Vec<_>>());
    assert!(matches!(
        t.ctr(i64::MAX as u64, &mut [0; 1]),
        Err(NcaError::OutOfRange)
    ));
}
#[test]
fn xts_selects_slots_zero_and_one_with_big_endian_nonzero_tweak() {
    let h = header(false, 2);
    let t = h
        .transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::KeyAreaKey(&[0; 16]),
        )
        .unwrap();
    let mut b = *XTS;
    t.xts(0x123456789, &mut b).unwrap();
    assert_eq!(b, std::array::from_fn(plain));
}
#[test]
fn explicit_zero_key_is_present_and_missing_key_is_distinct() {
    let h = header(false, 3);
    assert!(matches!(
        h.transform(0, NcaEncoding::Encrypted, NcaSectionKeys::None),
        Err(NcaError::MissingKey(NcaKeyKind::KeyArea))
    ));
    assert!(
        h.transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::KeyAreaKey(&[0; 16])
        )
        .is_ok()
    );
    assert!(matches!(
        h.transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::DecryptedTitleKey(&[0; 16])
        ),
        Err(NcaError::IncompatibleKeyInput)
    ));
}
#[test]
fn rights_keys_reject_missing_title_and_area_keys() {
    let h = header(true, 3);
    let key = std::array::from_fn(|i| i as u8);
    for keys in [
        NcaSectionKeys::DecryptedTitleKey(&key),
        NcaSectionKeys::EncryptedTitleKey {
            title_key: include_bytes!("../../tests/fixtures/nca/title.bin"),
            title_kek: &[0; 16],
        },
    ] {
        let mut t = h.transform(0, NcaEncoding::Encrypted, keys).unwrap();
        let mut b = *CTR;
        t.ctr((1 << 36) + 15, &mut b).unwrap();
        assert_eq!(b, std::array::from_fn(plain));
    }
    assert!(matches!(
        h.transform(0, NcaEncoding::Encrypted, NcaSectionKeys::None),
        Err(NcaError::MissingKey(NcaKeyKind::Title))
    ));
    assert!(matches!(
        h.transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::KeyAreaKey(&[0; 16])
        ),
        Err(NcaError::IncompatibleKeyInput)
    ));
    let h = header(true, 2);
    assert!(matches!(
        h.transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::DecryptedTitleKey(&key)
        )
        .unwrap(),
        crypto::Transform::Xts(_)
    ));
}
#[test]
fn decrypted_archives_skip_retained_crypto_tags() {
    for tag in [1, 2, 3] {
        let h = header(true, tag);
        assert!(matches!(
            h.transform(0, NcaEncoding::Decrypted, NcaSectionKeys::None),
            Ok(crypto::Transform::None)
        ));
    }
}
#[test]
fn section_digest_is_independent_of_payload_policy() {
    let mut b = PLAIN.to_vec();
    b[0x806] ^= 1;
    let h = header::Header::read(
        &mut Cursor::new(b),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    assert!(h.checked_section(0).is_ok());
    assert!(matches!(
        h.checked_section(2),
        Err(NcaError::FsHeaderHashMismatch(2))
    ));
}
#[test]
fn unsupported_sections_are_reported_as_present() {
    for (offset, value, feature) in [
        (2, 9, NcaUnsupportedFeature::Format(9)),
        (3, 9, NcaUnsupportedFeature::Hash(9)),
        (4, 9, NcaUnsupportedFeature::Encryption(9)),
    ] {
        let mut b = PLAIN.to_vec();
        b[0x400 + offset] = value;
        let digest = Sha256::digest(&b[0x400..0x600]);
        b[0x280..0x2a0].copy_from_slice(&digest);
        let h = header::Header::read(
            &mut Cursor::new(b),
            NcaEncoding::Decrypted,
            None,
            NcaLimits::default(),
        )
        .unwrap();
        assert!(h.sections[0].extent.is_some());
        assert!(matches!(h.checked_section(0),Err(NcaError::UnsupportedFeature(f)) if f==feature));
    }
}
#[test]
fn header_working_limit_rejects_before_reading_header() {
    let limits = NcaLimits {
        max_working_bytes: 1,
        ..NcaLimits::default()
    };
    assert!(matches!(
        NcaArchive::open(Cursor::new(PLAIN), NcaEncoding::Decrypted, None, limits),
        Err(NcaError::ResourceLimit)
    ));
}

#[test]
#[ignore = "requires recorded reference cases; set JINNXD_NCA_REFERENCE_FIXTURES"]
fn native_crypto_matches_recorded_verified_payload_reads() {
    let directory = std::path::PathBuf::from(
        std::env::var_os("JINNXD_NCA_REFERENCE_FIXTURES").expect("reference fixture directory"),
    );
    let key = std::array::from_fn(|i| 0x10 + i as u8);
    let area = std::array::from_fn(|i| 0x50 + i as u8);
    for version in [2, 3] {
        for encryption in ["None", "AesCtr", "AesXts"] {
            for format in ["sha-pfs", "ivfc-romfs"] {
                let name = format!("nca{version}-{encryption}-{format}");
                let bytes = std::fs::read(directory.join(format!("{name}.nca"))).unwrap();
                let expected = std::fs::read(directory.join(format!("{name}.decoded"))).unwrap();
                let h = header::Header::read(
                    &mut Cursor::new(&bytes),
                    NcaEncoding::Encrypted,
                    Some(&key),
                    NcaLimits::default(),
                )
                .unwrap();
                let mut transform = h
                    .transform(0, NcaEncoding::Encrypted, NcaSectionKeys::KeyAreaKey(&area))
                    .unwrap();
                let mut actual = bytes[0xc00..].to_vec();
                if encryption == "AesXts" {
                    for (i, sector) in actual.chunks_exact_mut(512).enumerate() {
                        transform.xts(i as u64, sector.try_into().unwrap()).unwrap();
                    }
                } else {
                    transform.ctr(0xc00, &mut actual).unwrap();
                }
                assert_eq!(&actual[0x200..0x200 + expected.len()], expected, "{name}");
            }
        }
    }
}

#[test]
fn invalid_indices_differ_from_unsupported_sections() {
    let mut b = PLAIN.to_vec();
    b[0x250..0x258].fill(0);
    let h = header::Header::read(
        &mut Cursor::new(b),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    assert!(matches!(
        h.checked_section(1),
        Err(NcaError::AbsentSection(1))
    ));
    assert!(matches!(h.checked_section(4), Err(NcaError::OutOfRange)));
}

#[test]
fn zero_header_keys_are_supplied_and_body_keys_are_redacted() {
    let mut b = PLAIN.to_vec();
    let cipher = crypto::xts_cipher(&[0; 16], &[0; 16]);
    for (i, sector) in b[..0xc00].chunks_exact_mut(512).enumerate() {
        cipher.encrypt_sector(sector, aes::cipher::Array((i as u128).to_be_bytes()));
    }
    let h = header::Header::read(
        &mut Cursor::new(b),
        NcaEncoding::Encrypted,
        Some(&[0; 32]),
        NcaLimits::default(),
    )
    .unwrap();
    assert_eq!(h.info.program_id, 0x0102030405060708);
    let secret = [0x35; 16];
    for keys in [
        NcaSectionKeys::KeyAreaKey(&secret),
        NcaSectionKeys::DecryptedTitleKey(&secret),
        NcaSectionKeys::EncryptedTitleKey {
            title_key: &secret,
            title_kek: &secret,
        },
    ] {
        let debug = format!("{keys:?}");
        assert!(debug.contains("redacted"));
        assert!(!debug.contains("53"));
    }
    let h = header(true, 3);
    assert!(
        h.transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::DecryptedTitleKey(&[0; 16])
        )
        .is_ok()
    );
}

#[test]
fn xts_rejects_sector_arithmetic_outside_signed_offset_domain() {
    let h = header(false, 2);
    let transform = h
        .transform(
            0,
            NcaEncoding::Encrypted,
            NcaSectionKeys::KeyAreaKey(&[0; 16]),
        )
        .unwrap();
    let mut bytes = *XTS;
    assert!(matches!(
        transform.xts(u64::MAX, &mut bytes),
        Err(NcaError::OutOfRange)
    ));
    assert_eq!(bytes, *XTS);
}
