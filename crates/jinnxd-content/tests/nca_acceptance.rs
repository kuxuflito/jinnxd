//! Independently Rust-encrypted synthetic NCA input through archive consumers.
#[path = "support/nca_synthetic.rs"]
mod synthetic;
use jinnxd_content::{
    nca::*,
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use std::io::{Cursor, Read};
use synthetic::*;

#[test]
fn independent_synthetic_archives_decode_and_compose() {
    for (case, spec) in cases().into_iter().enumerate() {
        let (bytes, plain) = build(spec);
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let nca = NcaArchive::open(
                Cursor::new(bytes.clone()),
                if spec[2] == 1 {
                    NcaEncoding::Decrypted
                } else {
                    NcaEncoding::Encrypted
                },
                Some(&HEADER),
                NcaLimits::default(),
            )
            .unwrap();
            let wrapped = ecb(&KEK, &TITLE);
            let keys = || {
                if spec[2] == 1 || spec[1] == 1 {
                    NcaSectionKeys::None
                } else {
                    match spec[5] {
                        1 => NcaSectionKeys::DecryptedTitleKey(&TITLE),
                        2 => NcaSectionKeys::EncryptedTitleKey {
                            title_key: &wrapped,
                            title_kek: &KEK,
                        },
                        _ => NcaSectionKeys::KeyAreaKey(&AREA),
                    }
                }
            };
            for (section, expected) in plain.iter().enumerate() {
                let expects_integrity_failure = policy == IntegrityPolicy::Verify
                    && (matches!(spec[7], 1 | 2) || (spec[7] == 3 && section == 1));
                let mut reader = match nca.open_section(section, keys(), policy) {
                    Ok(reader) => reader,
                    Err(error) => {
                        assert!(expects_integrity_failure, "{case}/{section}: {error:?}");
                        assert!(matches!(error, NcaError::IntegrityMismatch { .. }));
                        continue;
                    }
                };
                let mut full = vec![0; reader.len() as usize];
                if let Err(error) = reader.read_exact(&mut full) {
                    assert!(expects_integrity_failure, "{case}/{section}: {error:?}");
                    assert!(matches!(
                        error
                            .get_ref()
                            .and_then(|inner| inner.downcast_ref::<NcaError>()),
                        Some(NcaError::IntegrityMismatch { .. })
                    ));
                    continue;
                }
                assert!(
                    !expects_integrity_failure,
                    "{case}/{section}: corrupted data was accepted"
                );
                if spec[7] == 0 {
                    assert_eq!(&full, expected);
                }
                if spec[7] == 0 || policy == IntegrityPolicy::Unchecked {
                    let mut out = vec![0; 1099];
                    if section == 0 {
                        let mut archive = PartitionArchive::open(
                            nca.open_section(0, keys(), policy).unwrap(),
                            PartitionLimits {
                                max_metadata_bytes: 4096,
                                max_entries: 8,
                            },
                        )
                        .unwrap();
                        let id = archive.find(b"payload").unwrap();
                        assert_eq!(archive.read(id, 0, &mut out).unwrap(), 1099);
                    } else {
                        let mut archive = RomFsArchive::open(
                            nca.open_section(1, keys(), policy).unwrap(),
                            RomFsLimits {
                                max_metadata_bytes: 4096,
                                max_entries: 8,
                            },
                        )
                        .unwrap();
                        let id = archive.find_file(b"/payload").unwrap().unwrap();
                        assert_eq!(archive.read(id, 0, &mut out).unwrap(), 1099);
                    }
                    let mut expected = payload();
                    if spec[7] == 2 {
                        expected[513 - if section == 0 { 48 } else { 176 }] ^= 1;
                    }
                    assert_eq!(out, expected);
                }
            }
        }
    }
}
