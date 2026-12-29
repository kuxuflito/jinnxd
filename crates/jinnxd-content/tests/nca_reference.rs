//! Opt-in decoded comparisons against NCA cases recorded from a reference
//! implementation.
#[path = "support/nca_stream.rs"]
mod stream;
use jinnxd_content::{
    nca::*,
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use std::{io::Cursor, path::PathBuf};
use stream::read_range;
fn directory() -> PathBuf {
    std::env::var_os("JINNXD_NCA_REFERENCE_FIXTURES")
        .expect("fresh reference fixture directory")
        .into()
}
fn open(bytes: Vec<u8>, encoding: NcaEncoding) -> NcaArchive<Cursor<Vec<u8>>> {
    NcaArchive::open(
        Cursor::new(bytes),
        encoding,
        Some(&std::array::from_fn(|i| 0x10 + i as u8)),
        NcaLimits::default(),
    )
    .unwrap()
}
#[test]
#[ignore = "requires recorded reference cases; set JINNXD_NCA_REFERENCE_FIXTURES"]
fn strict_reads_match_recorded_files_and_cross_block_ranges() {
    let directory = directory();
    let area = std::array::from_fn(|i| 0x50 + i as u8);
    for version in [2, 3] {
        for encryption in ["None", "AesCtr", "AesXts"] {
            for format in ["sha-pfs", "ivfc-romfs"] {
                let name = format!("nca{version}-{encryption}-{format}");
                let bytes = std::fs::read(directory.join(format!("{name}.nca"))).unwrap();
                let expected = std::fs::read(directory.join(format!("{name}.decoded"))).unwrap();
                let nca = open(bytes, NcaEncoding::Encrypted);
                let mut reader = nca
                    .open_section(
                        0,
                        NcaSectionKeys::KeyAreaKey(&area),
                        IntegrityPolicy::Verify,
                    )
                    .unwrap();
                let mut actual = vec![0; reader.len() as usize];
                read_range(&mut reader, 0, &mut actual).unwrap();
                assert_eq!(actual, expected, "{name}");
                for (suffix, offset, count) in [
                    ("cross-block", 509, 33),
                    ("tail", expected.len() as u64 - 3, 3),
                ] {
                    let mut read = vec![0; count];
                    read_range(&mut reader, offset, &mut read).unwrap();
                    assert_eq!(
                        read,
                        std::fs::read(directory.join(format!("{name}-{suffix}.read"))).unwrap()
                    );
                }
                // Feed the retained section directly into the existing filesystem readers.
                let mut nested = [0; 33];
                if format == "sha-pfs" {
                    let mut fs = PartitionArchive::open(
                        reader,
                        PartitionLimits {
                            max_metadata_bytes: 1 << 20,
                            max_entries: 100,
                        },
                    )
                    .unwrap();
                    let id = fs.find(b"payload").unwrap();
                    assert_eq!(fs.read(id, 503, &mut nested).unwrap(), 33);
                } else {
                    let mut fs = RomFsArchive::open(
                        reader,
                        RomFsLimits {
                            max_metadata_bytes: 1 << 20,
                            max_entries: 100,
                        },
                    )
                    .unwrap();
                    let id = fs.find_file(b"/payload").unwrap().unwrap();
                    assert_eq!(fs.read(id, 503, &mut nested).unwrap(), 33);
                }
                assert_eq!(
                    nested[..],
                    std::fs::read(directory.join(format!("{name}-nested-file.read"))).unwrap()
                );
            }
        }
    }
}
#[test]
#[ignore = "requires recorded reference cases; set JINNXD_NCA_REFERENCE_FIXTURES"]
fn reference_failures_and_unchecked_corruption_agree() {
    let directory = directory();
    let area = std::array::from_fn(|i| 0x50 + i as u8);
    let title = std::array::from_fn(|i| 0xc0 + i as u8);
    for name in [
        "missing-area-key",
        "wrong-area-key",
        "bad-fs-header",
        "bad-master",
        "bad-payload",
        "missing-title",
        "wrong-title",
        "bad-payload-unchecked",
        "decrypted-archive-no-keys",
    ] {
        let bytes = std::fs::read(directory.join(format!("{name}.case.nca"))).unwrap();
        let keys = match name {
            "missing-area-key" | "missing-title" | "decrypted-archive-no-keys" => {
                NcaSectionKeys::None
            }
            "wrong-area-key" => NcaSectionKeys::KeyAreaKey(&[0x99; 16]),
            "wrong-title" => NcaSectionKeys::DecryptedTitleKey(&[0; 16]),
            _ => NcaSectionKeys::KeyAreaKey(&area),
        };
        let nca = open(
            bytes,
            if name == "decrypted-archive-no-keys" {
                NcaEncoding::Decrypted
            } else {
                NcaEncoding::Encrypted
            },
        );
        if name == "decrypted-archive-no-keys" {
            let reader = nca
                .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
                .unwrap();
            let mut fs = PartitionArchive::open(
                reader,
                PartitionLimits {
                    max_metadata_bytes: 1 << 20,
                    max_entries: 100,
                },
            )
            .unwrap();
            let id = fs.find(b"payload").unwrap();
            let mut actual = [0; 33];
            assert_eq!(fs.read(id, 503, &mut actual).unwrap(), 33);
            assert_eq!(
                actual[..],
                std::fs::read(directory.join(format!("{name}.read"))).unwrap()
            );
            assert_eq!(
                std::fs::read_to_string(directory.join(format!("{name}.result"))).unwrap(),
                "ok"
            );
            continue;
        }
        let policy = if name == "bad-payload-unchecked" {
            IntegrityPolicy::Unchecked
        } else {
            IntegrityPolicy::Verify
        };
        let section = nca.open_section(0, keys, policy);
        let count = if name.starts_with("bad-payload") {
            33
        } else {
            16
        };
        let offset = if name.starts_with("bad-payload") {
            509
        } else {
            0
        };
        let mut actual = vec![0xcc; count];
        let result = section.and_then(|mut r| read_range(&mut r, offset, &mut actual));
        let reference_ok =
            std::fs::read_to_string(directory.join(format!("{name}.result"))).unwrap() == "ok";
        assert_eq!(result.is_ok(), reference_ok, "{name}: {result:?}");
        match name {
            "missing-area-key" => assert!(matches!(
                result,
                Err(NcaError::MissingKey(NcaKeyKind::KeyArea))
            )),
            "missing-title" => assert!(matches!(
                result,
                Err(NcaError::MissingKey(NcaKeyKind::Title))
            )),
            "bad-fs-header" => assert!(matches!(result, Err(NcaError::FsHeaderHashMismatch(0)))),
            "bad-master" | "bad-payload" | "wrong-area-key" | "wrong-title" => {
                assert!(matches!(result, Err(NcaError::IntegrityMismatch { .. })))
            }
            "bad-payload-unchecked" => assert_eq!(
                actual,
                std::fs::read(directory.join(format!("{name}.read"))).unwrap()
            ),
            _ => {}
        }
    }
    let bytes = std::fs::read(directory.join("rights-key.case.nca")).unwrap();
    let nca = open(bytes, NcaEncoding::Encrypted);
    let mut r = nca
        .open_section(
            0,
            NcaSectionKeys::DecryptedTitleKey(&title),
            IntegrityPolicy::Verify,
        )
        .unwrap();
    let mut payload = vec![0; r.len() as usize];
    read_range(&mut r, 0, &mut payload).unwrap();
    let mut fs = PartitionArchive::open(
        Cursor::new(payload),
        PartitionLimits {
            max_metadata_bytes: 1 << 20,
            max_entries: 100,
        },
    )
    .unwrap();
    let id = fs.find(b"payload").unwrap();
    let mut actual = [0; 33];
    fs.read(id, 503, &mut actual).unwrap();
    assert_eq!(
        actual[..],
        std::fs::read(directory.join("rights-key.read")).unwrap()
    );
}
#[test]
#[ignore = "requires recorded reference cases; set JINNXD_NCA_REFERENCE_FIXTURES"]
fn counter_and_relocated_ciphertext_changes_fail_integrity() {
    use aes::{
        Aes128,
        cipher::{Array, KeyInit},
    };
    use sha2::{Digest, Sha256};
    use xts_mode::Xts128;
    let directory = directory();
    let original = std::fs::read(directory.join("nca3-AesCtr-sha-pfs.nca")).unwrap();
    let area = std::array::from_fn(|i| 0x50 + i as u8);
    let key: [u8; 32] = std::array::from_fn(|i| 0x10 + i as u8);
    let cipher = Xts128::new(
        Aes128::new_from_slice(&key[..16]).unwrap(),
        Aes128::new_from_slice(&key[16..]).unwrap(),
    );
    for relocate in [false, true] {
        let mut bytes = original.clone();
        for (i, sector) in bytes[..0xc00].chunks_exact_mut(512).enumerate() {
            cipher.decrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
        if relocate {
            bytes.splice(0xc00..0xc00, [0; 512]);
            let length = bytes.len() as u64;
            bytes[0x208..0x210].copy_from_slice(&length.to_le_bytes());
            bytes[0x240..0x244].copy_from_slice(&7u32.to_le_bytes());
            bytes[0x244..0x248].copy_from_slice(&((length / 512) as u32).to_le_bytes());
        } else {
            bytes[0x540] ^= 1;
            let digest = Sha256::digest(&bytes[0x400..0x600]);
            bytes[0x280..0x2a0].copy_from_slice(&digest);
        }
        for (i, sector) in bytes[..0xc00].chunks_exact_mut(512).enumerate() {
            cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
        assert!(matches!(
            open(bytes, NcaEncoding::Encrypted).open_section(
                0,
                NcaSectionKeys::KeyAreaKey(&area),
                IntegrityPolicy::Verify
            ),
            Err(NcaError::IntegrityMismatch { level: 0, .. })
        ));
    }
}
