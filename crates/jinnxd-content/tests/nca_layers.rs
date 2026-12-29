//! Independently built synthetic layer tables and ciphertext. No game or user key data.
#[path = "support/nca_stream.rs"]
mod stream;
use stream::read_range;
#[path = "support/nca_layers.rs"]
mod fixture;
#[path = "support/live_allocations.rs"]
mod live_allocations;
#[path = "support/synthetic_rng.rs"]
mod synthetic_rng;
use aes::{
    Aes128,
    cipher::{Array, KeyInit},
};
use fixture::*;
use jinnxd_content::nca::*;
use std::io::{Cursor, Read, Seek, SeekFrom};
use xts_mode::Xts128;

fn dump<R: Read + Seek>(mut reader: NcaSectionReader<R>) -> Vec<u8> {
    reader.rewind().unwrap();
    let mut b = Vec::new();
    reader.read_to_end(&mut b).unwrap();
    b
}

#[test]
fn composed_ctr_ex_verifies_patch_hashes_across_base_ranges() {
    for encrypted in [false, true] {
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let (base, patch, expected) = patch_fixture(encrypted);
            let base = open(base, encrypted);
            let patch = open(patch, encrypted);
            let keys = || {
                if encrypted {
                    NcaSectionKeys::KeyAreaKey(&AREA)
                } else {
                    NcaSectionKeys::None
                }
            };
            let mut reader = base
                .open_section_with_patch(&patch, 0, keys(), keys(), policy)
                .unwrap();
            drop(base);
            drop(patch);
            let mut middle = [0; 47];
            read_range(&mut reader, 500, &mut middle).unwrap();
            assert_eq!(&middle, &expected[500..547]);
            reader.seek(SeekFrom::End(-17)).unwrap();
            let mut tail = Vec::new();
            reader.read_to_end(&mut tail).unwrap();
            assert_eq!(&tail, &expected[expected.len() - 17..]);
            reader.rewind().unwrap();
            assert_eq!(dump(reader), expected);
        }
    }
}
#[test]
fn standalone_ctr_ex_skips_composite_hashes() {
    let (_, patch, _) = patch_fixture(true);
    let archive = open(patch, true);
    let bytes = dump(
        archive
            .open_section(
                0,
                NcaSectionKeys::KeyAreaKey(&AREA),
                IntegrityPolicy::Verify,
            )
            .unwrap(),
    );
    assert_eq!(bytes.len(), 0x1000);
    assert_eq!(&bytes[512..1024], &[0xa5; 512]);
    assert_eq!(&bytes[1536..2012], &[0x5a; 476]);
}

#[test]
fn ctr_ex_counter_coverage_can_include_relocation_metadata() {
    for encrypted in [false, true] {
        let base_data: Vec<_> = (0..150_000).map(|i| (i * 17) as u8).collect();
        let mut expected = base_data.clone();
        expected[..512].fill(0xa5);
        expected[149_488..].fill(0x5a);
        let (mut base_fs, mut base_raw) = sha(&base_data);
        base_fs[4] = if encrypted { 3 } else { 1 };
        if encrypted {
            ctr(&mut base_raw, 0xc00, UPPER);
        }
        let base = open(archive(&base_fs, base_raw, encrypted), encrypted);

        let (mut fs, updated_raw) = sha(&expected);
        fs[4] = 4;
        let first_end = updated_raw.len() - expected.len() + 512;
        let last_start = updated_raw.len() - 512;
        let mut body = updated_raw[..first_end].to_vec();
        body.extend_from_slice(&updated_raw[last_start..]);
        body.resize(body.len().div_ceil(0x1000) * 0x1000, 0);
        let data_end = body.len();
        let raw_patch = body.clone();
        let relocation = tree(
            &mut fs[0x110..0x120],
            20,
            &[
                (0, 0, 1, 0),
                (first_end as u64, first_end as u64, 0, 0),
                (last_start as u64, first_end as u64, 1, 0),
            ],
            updated_raw.len() as u64,
        );
        p64(&mut fs, 0x100, body.len() as u64);
        p64(&mut fs, 0x108, relocation.len() as u64);
        body.extend_from_slice(&relocation);
        let counters = tree(
            &mut fs[0x130..0x140],
            16,
            &[(0, 0, 1, 0), (first_end as u64, 0, 2, 0)],
            body.len() as u64,
        );
        p64(&mut fs, 0x120, body.len() as u64);
        p64(&mut fs, 0x128, counters.len() as u64);
        body.extend_from_slice(&counters);
        assert!(body.len() < updated_raw.len());
        if encrypted {
            ctr(
                &mut body[..first_end],
                0xc00,
                (UPPER & 0xffff_ffff_0000_0000) | 1,
            );
            ctr(
                &mut body[first_end..data_end],
                0xc00 + first_end as u64,
                (UPPER & 0xffff_ffff_0000_0000) | 2,
            );
            ctr(&mut body[data_end..], 0xc00 + data_end as u64, UPPER);
        }
        let patch = open(archive(&fs, body, encrypted), encrypted);
        let keys = if encrypted {
            NcaSectionKeys::KeyAreaKey(&AREA)
        } else {
            NcaSectionKeys::None
        };
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let composed = base
                .open_section_with_patch(&patch, 0, keys, keys, policy)
                .unwrap();
            assert_eq!(dump(composed), expected);
            let standalone = patch.open_section(0, keys, policy).unwrap();
            assert_eq!(dump(standalone), raw_patch);
        }
    }
}

#[test]
fn composite_integrity_errors_do_not_copy_failed_blocks() {
    let (mut base, patch, _) = patch_fixture(false);
    base[0xc00 + 1024] ^= 1;
    let base = open(base, false);
    let patch = open(patch, false);
    let mut reader = base
        .open_section_with_patch(
            &patch,
            0,
            NcaSectionKeys::None,
            NcaSectionKeys::None,
            IntegrityPolicy::Verify,
        )
        .unwrap();
    let mut bytes = [0xcc; 20];
    assert!(matches!(
        read_range(&mut reader, 520, &mut bytes),
        Err(NcaError::IntegrityMismatch { .. })
    ));
    assert_eq!(bytes, [0xcc; 20]);
    let reader = base
        .open_section_with_patch(
            &patch,
            0,
            NcaSectionKeys::None,
            NcaSectionKeys::None,
            IntegrityPolicy::Unchecked,
        )
        .unwrap();
    assert_eq!(dump(reader).len(), 1500);
}

#[test]
fn compression_resolves_entries_after_hash_verification() {
    let (nca, expected) = compression_fixture();
    let archive = open(nca.clone(), false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    assert_eq!(reader.len(), 1222);
    let mut cross = [0xcc; 30];
    read_range(&mut reader, 1190, &mut cross).unwrap();
    assert_eq!(&cross, &expected[1190..1220]);
    assert_eq!(dump(reader), expected);
    let data_offset = u64::from_le_bytes(nca[0x440..0x448].try_into().unwrap()) as usize;
    let mut damaged = nca;
    damaged[0xc00 + data_offset] ^= 1;
    let archive = open(damaged, false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut output = [0xcc; 10];
    assert!(matches!(
        read_range(&mut reader, 0, &mut output),
        Err(NcaError::IntegrityMismatch { .. })
    ));
    assert_eq!(output, [0xcc; 10]);
}

#[test]
fn sparse_storage_keeps_holes_and_absolute_counters() {
    for encrypted in [false, true] {
        let (nca, expected) = sparse_fixture(encrypted);
        let archive = open(nca, encrypted);
        let policy = if encrypted {
            IntegrityPolicy::Unchecked
        } else {
            IntegrityPolicy::Verify
        };
        assert_eq!(
            dump(
                archive
                    .open_section(0, NcaSectionKeys::KeyAreaKey(&AREA), policy)
                    .unwrap()
            ),
            expected
        );
    }
}

#[test]
fn nca0_uses_body_xts_tweaks_and_section_local_fs_headers() {
    for encrypted in [false, true] {
        for romfs in [false, true] {
            let (data, expected) = nca0(encrypted, romfs);
            let archive = open(data, encrypted);
            let reader = archive
                .open_section(
                    0,
                    if encrypted {
                        NcaSectionKeys::KeyAreaKey(&AREA)
                    } else {
                        NcaSectionKeys::None
                    },
                    IntegrityPolicy::Verify,
                )
                .unwrap();
            assert_eq!(
                reader.format(),
                if romfs {
                    NcaSectionFormat::RomFs
                } else {
                    NcaSectionFormat::Pfs0
                }
            );
            assert_eq!(dump(reader), expected);
        }
    }
}
#[test]
fn malformed_layers_and_compression_budgets_fail_cleanly() {
    let (base, patch, _) = patch_fixture(false);
    for mutation in [0, 1, 2] {
        let mut bad = patch.clone();
        match mutation {
            0 => p32(&mut bad, 0x400 + 0x118, u32::MAX),
            1 => p64(&mut bad, 0x400 + 0x100, u64::MAX),
            _ => p64(&mut bad, 0xc00 + 0x1000 + 0x4000 + 16 + 20 + 8, u64::MAX),
        }
        hash_header(&mut bad);
        let base = open(base.clone(), false);
        let bad = open(bad, false);
        assert!(matches!(
            base.open_section_with_patch(
                &bad,
                0,
                NcaSectionKeys::None,
                NcaSectionKeys::None,
                IntegrityPolicy::Verify
            ),
            Err(NcaError::InvalidLayout | NcaError::ResourceLimit)
        ));
    }
    let (mut fs, mut raw) = sha(b"short");
    fs[4] = 4;
    p64(&mut fs, 0x100, raw.len() as u64);
    p64(&mut fs, 0x120, 0);
    p64(&mut fs, 0x128, 0);
    raw.resize(1024, 0);
    let mut encrypted = archive(&fs, raw, true); // Missing table must fail before reading an unbounded count.
    encrypted[0xc00] ^= 1;
    let a = open(encrypted, true);
    assert!(
        a.open_section(
            0,
            NcaSectionKeys::KeyAreaKey(&AREA),
            IntegrityPolicy::Verify
        )
        .is_err()
    );
}
#[test]
fn synthetic_layers_export_for_reference_comparison() {
    let Ok(directory) = std::env::var("JINNXD_NCA_LAYERS_OUTPUT") else {
        return;
    };
    let root = std::path::PathBuf::from(directory);
    assert!(root.is_absolute());
    std::fs::create_dir_all(&root).unwrap();
    for encrypted in [false, true] {
        let encoding = if encrypted { "encrypted" } else { "decrypted" };
        for (name, fixture) in [
            ("romfs-update", romfs_update_fixture(encrypted)),
            ("combined", combined_layers_fixture(encrypted)),
        ] {
            let (base, patch, expected) = fixture;
            std::fs::write(root.join(format!("{name}-base-{encoding}.nca")), base).unwrap();
            std::fs::write(root.join(format!("{name}-patch-{encoding}.nca")), patch).unwrap();
            std::fs::write(root.join(format!("{name}-{encoding}.expected")), expected).unwrap();
        }
    }
    let (data, expected) = compression_fixture();
    std::fs::write(root.join("compressed.nca"), data).unwrap();
    std::fs::write(root.join("compressed.expected"), expected).unwrap();
    for encrypted in [false, true] {
        let (data, expected) = sparse_fixture(encrypted);
        let name = if encrypted {
            "sparse-encrypted"
        } else {
            "sparse-decrypted"
        };
        std::fs::write(root.join(format!("{name}.nca")), data).unwrap();
        std::fs::write(root.join(format!("{name}.expected")), expected).unwrap();
    }
    for encrypted in [false, true] {
        let (base, patch, expected) = patch_fixture(encrypted);
        let suffix = if encrypted { "encrypted" } else { "decrypted" };
        std::fs::write(root.join(format!("base-{suffix}.nca")), base).unwrap();
        std::fs::write(root.join(format!("patch-{suffix}.nca")), patch).unwrap();
        std::fs::write(root.join(format!("patch-{suffix}.expected")), expected).unwrap();
        for romfs in [false, true] {
            let (data, expected) = nca0(encrypted, romfs);
            let name = format!("nca0-{suffix}-{}", if romfs { "ivfc" } else { "sha" });
            std::fs::write(root.join(format!("{name}.nca")), data).unwrap();
            std::fs::write(root.join(format!("{name}.expected")), expected).unwrap();
        }
    }
}
#[test]
fn derived_generation_and_header_keys_load_encrypted_content() {
    use jinnxd_content::keys::KeySet;
    let master = [0x77; 16];
    let kek = [0x88; 16];
    let source_kek = [0x99; 16];
    let mut keys = KeySet::default();
    for (name, key) in [
        ("master_key_00", master),
        ("aes_kek_generation_source", ecb(&master, &kek)),
        ("aes_key_generation_source", ecb(&source_kek, &AREA)),
        ("key_area_key_application_source", ecb(&kek, &source_kek)),
        ("header_kek_source", ecb(&kek, &source_kek)),
    ] {
        keys.insert(name, &key).unwrap();
    }
    let mut header_source = Vec::new();
    for part in HEADER.chunks_exact(16) {
        header_source.extend_from_slice(&ecb(&AREA, part.try_into().unwrap()));
    }
    keys.insert("header_key_source", &header_source).unwrap();
    assert!(keys.derive_content_keys().is_empty());
    let (mut fs, mut body) = sha(b"native derived keys");
    fs[4] = 3;
    ctr(&mut body, 0xc00, UPPER);
    let bytes = archive(&fs, body, true);
    let archive = NcaArchive::open(
        Cursor::new(bytes),
        NcaEncoding::Encrypted,
        keys.key("header_key"),
        NcaLimits::default(),
    )
    .unwrap();
    assert_eq!(
        dump(
            archive
                .open_section(
                    0,
                    keys.section_keys(archive.info()).unwrap(),
                    IntegrityPolicy::Verify
                )
                .unwrap()
        ),
        b"native derived keys"
    );
}

#[test]
fn compression_metadata_budgets_precede_payload_reads() {
    let mut fs = [0; 512];
    let entries: Vec<_> = (0..1200).map(|offset| (offset, 0, 1, 0)).collect();
    let table = tree(&mut fs[0x188..0x198], 24, &entries, 1200);
    let mut physical = vec![0; 0x1000];
    physical.extend_from_slice(&table);
    let (mut verified, raw) = sha(&physical);
    verified[0x188..0x198].copy_from_slice(&fs[0x188..0x198]);
    p64(&mut verified, 0x178, 0x1000);
    p64(&mut verified, 0x180, table.len() as u64);
    let nca = archive(&verified, raw, false);
    assert_eq!(
        dump(
            open(nca.clone(), false)
                .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
                .unwrap()
        ),
        vec![0; 1200]
    );
    let limited = NcaArchive::open(
        Cursor::new(nca),
        NcaEncoding::Decrypted,
        None,
        NcaLimits {
            max_hash_table_bytes: 0x8000,
            ..NcaLimits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify),
        Err(NcaError::ResourceLimit)
    ));
}
#[test]
fn empty_sparse_archive_exposes_unbacked_virtual_holes() {
    let mut fs = [0; 512];
    fs[2] = 1;
    fs[3] = 2;
    p32(&mut fs, 0x28, 1 << 20);
    p32(&mut fs, 0x2c, 2);
    p64(&mut fs, 0x38, 0x20000);
    p64(&mut fs, 0x40, 0x20000);
    let virtual_size = (1u64 << 32) - 0x20000;
    p64(&mut fs, 0x48, virtual_size);
    fs[4] = 1;
    fs[0x158..0x15c].copy_from_slice(b"BKTR");
    fs[0x170..0x172].copy_from_slice(&1u16.to_le_bytes());
    let mut nca = archive(&fs, Vec::new(), false);
    p32(&mut nca, 0x244, 6 + (1 << 23));
    hash_header(&mut nca);
    let archive = open(nca, false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked)
        .unwrap();
    assert_eq!(reader.len(), virtual_size);
    let mut output = [0xaa; 23];
    read_range(&mut reader, virtual_size - 23, &mut output).unwrap();
    assert_eq!(output, [0; 23]);
}
#[test]
fn malformed_lz4_preserves_destination() {
    let (nca, _) = compression_fixture();
    let old_fs = &nca[0x400..0x600];
    let at = u64::from_le_bytes(old_fs[0x40..0x48].try_into().unwrap()) as usize;
    let size = u64::from_le_bytes(old_fs[0x48..0x50].try_into().unwrap()) as usize;
    let mut physical = nca[0xc00 + at..0xc00 + at + size].to_vec();
    physical[0] = 0xf0;
    p32(&mut physical, 0x1000 + 0x4000 + 16 + 20, 1);
    let (mut fs, raw) = sha(&physical);
    fs[0x178..0x198].copy_from_slice(&old_fs[0x178..0x198]);
    let archive = open(archive(&fs, raw, false), false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut output = [0xaa; 23];
    assert!(matches!(
        read_range(&mut reader, 0, &mut output),
        Err(NcaError::InvalidCompression)
    ));
    assert_eq!(output, [0xaa; 23]);
}

#[test]
fn legacy_rsa_oaep_key_area_loads_and_rejects_wrong_padding() {
    let mut rng = synthetic_rng::TestRng(0x123456789abcdef);
    let key = rsa::RsaPrivateKey::new(&mut rng, 2048).unwrap();
    let (mut data, expected) = nca0(true, false);
    let header_cipher = Xts128::new(
        Aes128::new_from_slice(&HEADER[..16]).unwrap(),
        Aes128::new_from_slice(&HEADER[16..]).unwrap(),
    );
    for (i, sector) in data[..0x400].chunks_exact_mut(512).enumerate() {
        header_cipher.decrypt_sector(sector, Array((i as u128).to_be_bytes()));
    }
    let area: Vec<_> = [0x44; 16].into_iter().chain([0x55; 16]).collect();
    let wrapped = rsa::RsaPublicKey::from(&key)
        .encrypt(&mut rng, rsa::Oaep::new::<sha2_legacy::Sha256>(), &area)
        .unwrap();
    data[0x300..0x400].copy_from_slice(&wrapped);
    let mut damaged = data.clone();
    damaged[0x304] ^= 1;
    for bytes in [&mut data, &mut damaged] {
        for (i, sector) in bytes[..0x400].chunks_exact_mut(512).enumerate() {
            header_cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
    }
    let archive = open(data, true);
    assert!(matches!(
        archive.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify),
        Err(NcaError::MissingKey(NcaKeyKind::KeyArea))
    ));
    assert_eq!(
        dump(
            archive
                .open_section(
                    0,
                    NcaSectionKeys::Nca0RsaOaep(&key),
                    IntegrityPolicy::Verify
                )
                .unwrap()
        ),
        expected
    );
    assert!(matches!(
        open(damaged, true).open_section(
            0,
            NcaSectionKeys::Nca0RsaOaep(&key),
            IntegrityPolicy::Verify
        ),
        Err(NcaError::KeyAreaDecryption)
    ));
}

#[test]
fn compressed_stream_keeps_prefix_and_cursor_on_failure() {
    let (mut nca, expected) = compression_fixture();
    let data_offset = u64::from_le_bytes(nca[0x440..0x448].try_into().unwrap()) as usize;
    nca[0xc00 + data_offset + 512] ^= 1;
    let archive = open(nca, false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    reader.seek(SeekFrom::Start(1190)).unwrap();
    let mut output = [0xcc; 30];
    assert_eq!(reader.read(&mut output).unwrap(), 10);
    assert_eq!(&output[..10], &expected[1190..1200]);
    assert_eq!(&output[10..], &[0xcc; 20]);
    assert_eq!(reader.read(&mut output).unwrap(), 16);
    assert_eq!(&output[..16], &[0; 16]);
    output.fill(0xcc);
    assert_eq!(reader.stream_position().unwrap(), 1216);
    assert!(reader.read(&mut output).is_err());
    assert_eq!(output, [0xcc; 30]);
    assert_eq!(reader.stream_position().unwrap(), 1216);
}

#[test]
fn counter_and_relocation_budgets_precede_allocation() {
    for limit in [42000, 60000, 90000] {
        let (base, patch) = many_patch_tables();
        let (base, _, _) = observed(base, NcaLimits::default());
        let (patch, _, fail) = observed_encoding(
            patch,
            NcaEncoding::Encrypted,
            NcaLimits {
                max_working_bytes: limit,
                ..NcaLimits::default()
            },
        );
        if limit == 60000 {
            // An attempted relocation-table read would fail. Budget rejection must precede its allocation/read.
            fail.set(Some(0xc00 + 0x1000));
        }
        let (result, peak, _) = live_allocations::measure(|| {
            base.open_section_with_patch(
                &patch,
                0,
                NcaSectionKeys::None,
                NcaSectionKeys::KeyAreaKey(&AREA),
                IntegrityPolicy::Verify,
            )
        });
        assert!(
            peak <= limit,
            "live requested bytes {peak} exceeded {limit}"
        );
        if limit < 90000 {
            assert!(matches!(result, Err(NcaError::ResourceLimit)));
        } else {
            assert_eq!(dump(result.unwrap()), vec![1; 1500]);
        }
    }
}

#[test]
fn compressed_raw_mappings_stop_at_integrity_boundaries() {
    let mut physical = vec![0x5a; 1100];
    let expected = physical[500..1100].to_vec();
    let mut data = compression_storage(std::mem::take(&mut physical), &[(0, 500, 0, 0)], 600);
    let at = u64::from_le_bytes(data[0x440..0x448].try_into().unwrap()) as usize;
    data[0xc00 + at + 1024] ^= 1;
    let archive = open(data, false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut output = [0xcc; 30];
    assert_eq!(reader.read(&mut output).unwrap(), 12);
    assert_eq!(&output[..12], &expected[..12]);
    assert_eq!(&output[12..], &[0xcc; 18]);
    reader.seek(SeekFrom::Start(512)).unwrap();
    assert_eq!(reader.read(&mut output).unwrap(), 12);
    assert_eq!(&output[..12], &expected[512..524]);
    output.fill(0xcc);
    assert!(reader.read(&mut output).is_err());
    assert_eq!(output, [0xcc; 30]);
    assert_eq!(reader.stream_position().unwrap(), 524);
}
#[test]
fn malformed_lz4_after_zero_mapping_preserves_destination() {
    let data = compression_storage(vec![0xf0], &[(0, 0, 1, 0), (16, 0, 3, 1)], 32);
    let archive = open(data, false);
    let mut reader = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    reader.seek(SeekFrom::Start(10)).unwrap();
    let mut output = [0xcc; 30];
    assert_eq!(reader.read(&mut output).unwrap(), 6);
    assert_eq!(&output[..6], &[0; 6]);
    assert_eq!(&output[6..], &[0xcc; 24]);
    output.fill(0xcc);
    let error = reader.read(&mut output).unwrap_err();
    assert!(matches!(
        error.get_ref().and_then(|e| e.downcast_ref()),
        Some(NcaError::InvalidCompression)
    ));
    assert_eq!(output, [0xcc; 30]);
    assert_eq!(reader.stream_position().unwrap(), 16);
}

#[test]
fn stream_failures_do_not_copy_partial_backing_reads() {
    for logical in [0, 1216] {
        let (data, expected) = compression_fixture();
        let physical = u64::from_le_bytes(data[0x440..0x448].try_into().unwrap())
            + 0xc00
            + if logical == 0 { 0 } else { 512 };
        let (archive, _, fail) = observed(data, NcaLimits::default());
        let mut reader = archive
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        fail.set(Some(physical));
        reader.seek(SeekFrom::Start(logical)).unwrap();
        let mut output = [0xcc; 30];
        let error = reader.read(&mut output).unwrap_err();
        assert!(matches!(
            error.get_ref().and_then(|e| e.downcast_ref()),
            Some(NcaError::Io(_))
        ));
        assert_eq!(output, [0xcc; 30]);
        assert_eq!(reader.stream_position().unwrap(), logical);
        fail.set(None);
        let count = reader.read(&mut output).unwrap();
        assert_eq!(&output[..count], &expected[logical as usize..][..count]);
        assert_eq!(reader.stream_position().unwrap(), logical + count as u64);
    }
}

#[test]
fn ivfc_romfs_updates_read_files_across_base_and_patch_ranges() {
    use jinnxd_content::romfs::{RomFsArchive, RomFsLimits};
    for encrypted in [false, true] {
        let (base, patch, expected) = romfs_update_fixture(encrypted);
        let base = open(base, encrypted);
        let patch = open(patch, encrypted);
        let keys = if encrypted {
            NcaSectionKeys::KeyAreaKey(&AREA)
        } else {
            NcaSectionKeys::None
        };
        let reader = base
            .open_section_with_patch(&patch, 0, keys, keys, IntegrityPolicy::Verify)
            .unwrap();
        drop(base);
        drop(patch);
        let mut romfs = RomFsArchive::open(
            reader,
            RomFsLimits {
                max_metadata_bytes: 4096,
                max_entries: 32,
            },
        )
        .unwrap();
        let file = romfs.find_file(b"/payload").unwrap().unwrap();
        let mut reader = romfs.reader(file).unwrap();
        let mut cross = [0; 47];
        reader.seek(SeekFrom::Start(500)).unwrap();
        reader.read_exact(&mut cross).unwrap();
        assert_eq!(&cross, &expected[176 + 500..176 + 547]);
        reader.rewind().unwrap();
        let mut data = Vec::new();
        reader.read_to_end(&mut data).unwrap();
        assert_eq!(&data, &expected[176..]);
    }
}

#[test]
fn composed_layers_resolve_before_integrity_and_decoding() {
    for encrypted in [false, true] {
        let (base, patch, expected) = combined_layers_fixture(encrypted);
        let base = open(base, encrypted);
        let patch = open(patch, encrypted);
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let keys = if encrypted {
                NcaSectionKeys::KeyAreaKey(&AREA)
            } else {
                NcaSectionKeys::None
            };
            let mut reader = base
                .open_section_with_patch(&patch, 0, keys, NcaSectionKeys::KeyAreaKey(&AREA), policy)
                .unwrap();
            let mut cross = [0; 30];
            read_range(&mut reader, 1190, &mut cross).unwrap();
            assert_eq!(&cross, &expected[1190..1220]);
            assert_eq!(dump(reader), expected);
        }
    }
}

#[test]
fn combined_layer_admission_precedes_table_reads() {
    for limit in [60000, 90000, 120000] {
        let base = many_sparse_base();
        let (_, patch) = many_patch_tables();
        let (base, _, base_failure) = observed(base, NcaLimits::default());
        let (patch, _, patch_failure) = observed_encoding(
            patch,
            NcaEncoding::Encrypted,
            NcaLimits {
                max_working_bytes: limit,
                ..NcaLimits::default()
            },
        );
        if limit == 60000 {
            base_failure.set(Some(0x1400));
        } // Base sparse table must not be allocated/read under this budget.
        if limit == 90000 {
            patch_failure.set(Some(0x1c00));
        } // Relocation admission must include the already retained base table.
        let (result, peak, _) = live_allocations::measure(|| {
            base.open_section_with_patch(
                &patch,
                0,
                NcaSectionKeys::KeyAreaKey(&AREA),
                NcaSectionKeys::KeyAreaKey(&AREA),
                IntegrityPolicy::Verify,
            )
        });
        assert!(
            peak <= limit,
            "combined sources used {peak} live requested bytes"
        );
        if limit < 120000 {
            assert!(matches!(result, Err(NcaError::ResourceLimit)));
        } else {
            assert_eq!(dump(result.unwrap()), vec![1; 1500]);
        }
    }
}
