use aes::{
    Aes128,
    cipher::{Array, BlockCipherEncrypt, KeyInit, KeyIvInit, StreamCipher},
};
use cmac::Mac;
use jinnxd_content::keys::{DerivationDiagnostic, KeyMode, KeySet};
fn encrypt(key: &[u8; 16], plain: &[u8; 16]) -> [u8; 16] {
    let mut block = Array(*plain);
    Aes128::new(key.into()).encrypt_block(&mut block);
    block.into()
}
fn synthetic_blob(bad_mac: bool) -> (KeySet, Vec<u8>) {
    let mut keys = KeySet::default();
    keys.insert("keyblob_key_00", &[0x11; 16]).unwrap();
    keys.insert("keyblob_mac_key_00", &[0x22; 16]).unwrap();
    let mut plain = vec![0; 0x90];
    plain[..16].fill(0x33);
    plain[0x80..].fill(0x44);
    let mut blob = vec![0; 0xb0];
    blob[0x10..0x20].fill(0x55);
    blob[0x20..].copy_from_slice(&plain);
    ctr::Ctr128BE::<Aes128>::new((&[0x11; 16]).into(), (&[0x55; 16]).into())
        .apply_keystream(&mut blob[0x20..]);
    let mut mac = <cmac::Cmac<Aes128> as cmac::KeyInit>::new((&[0x22; 16]).into());
    mac.update(&blob[0x10..]);
    blob[..16].copy_from_slice(&mac.finalize().into_bytes());
    if bad_mac {
        blob[0] ^= 1;
    }
    keys.insert("encrypted_keyblob_00", &blob).unwrap();
    (keys, blob)
}
#[test]
fn keyblob_authentication_preserves_baseline_decryption() {
    for bad in [false, true] {
        let (mut keys, _) = synthetic_blob(bad);
        let diagnostics = keys.derive_content_keys();
        assert_eq!(
            diagnostics,
            if bad {
                vec![DerivationDiagnostic::KeyBlobMacMismatch(0)]
            } else {
                vec![]
            }
        );
        assert_eq!(keys.key::<16>("master_kek_00"), Some(&[0x33; 16]));
        assert_eq!(keys.key::<16>("package1_key_00"), Some(&[0x44; 16]));
    }
}
#[test]
fn dev_roots_skip_encrypted_keyblobs() {
    let (mut keys, _) = synthetic_blob(true);
    keys.set_mode(KeyMode::Development);
    keys.insert("master_key_00", &[0x66; 16]).unwrap();
    assert!(keys.derive_content_keys().is_empty());
    assert_eq!(keys.key::<16>("master_key_00"), Some(&[0x66; 16]));
    assert!(keys.key::<16>("master_kek_00").is_none());
    keys.set_mode(KeyMode::Production);
    assert!(keys.key::<16>("master_key_00").is_none());
    assert_eq!(keys.key::<16>("keyblob_key_00"), Some(&[0x11; 16]));
}
#[test]
fn sd_seed_changes_storage_keys_and_bis_three_inherits_two() {
    let master = [0x11; 16];
    let kek = [0x22; 16];
    let source_kek = [0x33; 16];
    let final_kek = [0x44; 16];
    let mut keys = KeySet::default();
    for (name, key) in [
        ("master_key_00", master),
        ("device_key", master),
        ("aes_kek_generation_source", encrypt(&master, &kek)),
        (
            "aes_key_generation_source",
            encrypt(&source_kek, &final_kek),
        ),
        ("sd_card_kek_source", encrypt(&kek, &source_kek)),
        ("bis_kek_source", encrypt(&kek, &source_kek)),
        (
            "retail_specific_aes_key_source",
            encrypt(&master, &final_kek),
        ),
    ] {
        keys.insert(name, &key).unwrap();
    }
    let mut source = Vec::new();
    for _ in 0..2 {
        source.extend_from_slice(&encrypt(&final_kek, &[0x55; 16]));
    }
    keys.insert("sd_card_nca_key_source", &source).unwrap();
    keys.insert("bis_key_source_02", &source).unwrap();
    keys.derive_storage_keys();
    assert_eq!(keys.key::<32>("sd_card_nca_key"), Some(&[0x55; 32]));
    assert_eq!(keys.key::<32>("bis_key_02"), Some(&[0x55; 32]));
    assert_eq!(keys.key::<32>("bis_key_03"), Some(&[0x55; 32]));
    keys.insert("sd_seed", &[0x66; 16]).unwrap();
    keys.derive_storage_keys();
    assert_ne!(keys.key::<32>("sd_card_nca_key"), Some(&[0x55; 32]));
    assert_eq!(keys.key::<32>("bis_key_03"), Some(&[0x55; 32]));
}
#[test]
fn encrypted_keyblob_fixtures_can_be_exported_for_the_reference() {
    let Ok(directory) = std::env::var("JINNXD_KEY_REFERENCE_OUTPUT") else {
        return;
    };
    let root = std::path::PathBuf::from(directory);
    assert!(root.is_absolute());
    std::fs::create_dir_all(&root).unwrap();
    for bad in [false, true] {
        let (_, blob) = synthetic_blob(bad);
        std::fs::write(
            root.join(if bad { "bad-mac.blob" } else { "valid.blob" }),
            blob,
        )
        .unwrap();
    }
}

#[test]
fn importer_derives_both_modes_and_restores_selection() {
    let mut keys = KeySet::default();
    let source = [0x5a; 16];
    keys.insert("titlekek_source", &source).unwrap();
    keys.insert("master_key_00", &[0x11; 16]).unwrap();
    keys.set_mode(KeyMode::Development);
    keys.insert("master_key_00", &[0x22; 16]).unwrap();
    assert!(keys.derive_all_keys().is_empty());
    assert_eq!(keys.mode(), KeyMode::Development);
    assert!(keys.key::<16>("titlekek_00").is_some());
    let development = *keys.key::<16>("titlekek_00").unwrap();
    keys.set_mode(KeyMode::Production);
    assert_ne!(*keys.key::<16>("titlekek_00").unwrap(), development);
}

#[test]
fn sd_keys_survive_rederivation_and_seed_changes() {
    use aes::cipher::BlockCipherDecrypt;
    fn expected(master: &[u8; 16], source: &[u8; 32], seed: &[u8; 16]) -> [u8; 32] {
        fn unwrap(key: &[u8; 16], value: &[u8; 16]) -> [u8; 16] {
            let mut value = Array(*value);
            Aes128::new(key.into()).decrypt_block(&mut value);
            value.into()
        }
        let root_kek = unwrap(master, &[3; 16]);
        let source_kek = unwrap(&root_kek, &[5; 16]);
        let kek = unwrap(&source_kek, &[4; 16]);
        let mut result = *source;
        for (i, byte) in result.iter_mut().enumerate() {
            *byte ^= seed[i % 16];
        }
        for block in result.chunks_exact_mut(16) {
            Aes128::new((&kek).into()).decrypt_block(Array::slice_as_mut_array(block).unwrap());
        }
        result
    }
    let mut keys = KeySet::default();
    keys.insert("master_key_00", &[0x11; 16]).unwrap();
    keys.insert("master_key_00_dev", &[0x22; 16]).unwrap();
    for (name, value) in [
        ("aes_kek_generation_source", [3; 16]),
        ("aes_key_generation_source", [4; 16]),
        ("sd_card_kek_source", [5; 16]),
    ] {
        keys.insert(name, &value).unwrap();
    }
    let kinds = ["save", "nca", "custom_storage"];
    for (index, kind) in kinds.iter().enumerate() {
        keys.insert(
            &format!("sd_card_{kind}_key_source"),
            &[0x40 + index as u8; 32],
        )
        .unwrap();
    }
    for seed in [[0; 16], [0x6a; 16], [0; 16]] {
        keys.insert("sd_seed", &seed).unwrap();
        for selected in [KeyMode::Development, KeyMode::Production] {
            keys.set_mode(selected);
            assert!(keys.derive_all_keys().is_empty());
            assert_eq!(keys.mode(), selected);
            for mode in [
                KeyMode::Production,
                KeyMode::Development,
                KeyMode::Production,
                KeyMode::Development,
            ] {
                keys.set_mode(mode);
                let master = if mode == KeyMode::Production {
                    [0x11; 16]
                } else {
                    [0x22; 16]
                };
                for (index, kind) in kinds.iter().enumerate() {
                    let source = [0x40 + index as u8; 32];
                    assert_eq!(
                        keys.key::<32>(&format!("sd_card_{kind}_key")),
                        Some(&expected(&master, &source, &seed))
                    );
                }
            }
        }
    }
}
