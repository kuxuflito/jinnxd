use super::*;
use aes::cipher::{BlockCipherEncrypt, KeyIvInit, StreamCipher};
use cmac::Mac;
impl KeySet {
    /// Derives content keys from supplied roots and sources. Missing roots remain absent.
    /// The baseline continues decoding key blobs after a MAC mismatch; diagnostics preserve that policy.
    pub fn derive_content_keys(&mut self) -> Vec<DerivationDiagnostic> {
        let mut diagnostics = Vec::new();
        self.derive_key_blobs(&mut diagnostics);
        self.derive_tsec();
        for revision in 0..32 {
            let kek_name = format!("master_kek_{revision:02x}");
            if revision >= 6
                && let (Some(root), Some(source)) = (
                    self.key::<16>(&format!("tsec_root_key_{:02x}", revision.min(8) - 6)),
                    self.key::<16>(&format!("master_kek_source_{revision:02x}")),
                )
            {
                let kek = decrypt(root, source);
                self.store(&kek_name, &kek[..]);
            }
            if let (Some(root), Some(source)) = (
                self.key::<16>("mariko_kek"),
                self.key::<16>(&format!("mariko_master_kek_source_{revision:02x}")),
            ) {
                let kek = decrypt(root, source);
                self.store(&kek_name, &kek[..]);
            }
            if let (Some(kek), Some(source)) = (
                self.key::<16>(&kek_name),
                self.key::<16>("master_key_source"),
            ) {
                let key = decrypt(kek, source);
                self.store(&format!("master_key_{revision:02x}"), &key[..]);
            }
        }
        self.populate_old_masters();
        for revision in 0..32 {
            let Some(master) = self
                .key::<16>(&format!("master_key_{revision:02x}"))
                .copied()
                .map(Zeroizing::new)
            else {
                continue;
            };
            for (source, output) in [
                ("titlekek_source", "titlekek"),
                ("package2_key_source", "package2_key"),
            ] {
                if let Some(source) = self.key::<16>(source) {
                    let key = decrypt(&master, source);
                    self.store(&format!("{output}_{revision:02x}"), &key[..]);
                }
            }
            for area in ["application", "ocean", "system"] {
                if let Some(key) =
                    self.generate_kek(&master, &format!("key_area_key_{area}_source"), true)
                {
                    self.store(&format!("key_area_key_{area}_{revision:02x}"), &key[..]);
                }
            }
            if revision == 0
                && let (Some(kek), Some(source)) = (
                    self.generate_kek(&master, "header_kek_source", true),
                    self.key::<32>("header_key_source"),
                )
            {
                let key = decrypt_blocks(&kek, source);
                self.store("header_key", &key);
            }
        }
        diagnostics
    }
    fn derive_key_blobs(&mut self, diagnostics: &mut Vec<DerivationDiagnostic>) {
        for revision in 0..6 {
            let name = format!("keyblob_key_{revision:02x}");
            if let (Some(sbk), Some(tsec), Some(source)) = (
                self.key::<16>("secure_boot_key"),
                self.key::<16>("tsec_key"),
                self.key::<16>(&format!("keyblob_key_source_{revision:02x}")),
            ) {
                let temp = decrypt(tsec, source);
                let key = decrypt(sbk, &temp);
                self.store(&name, &key[..]);
                // The step depends on master_key_source; a missing
                // keyblob_mac_key_source reads as zeros.
                if self.key::<16>("master_key_source").is_some() {
                    let source = self
                        .key::<16>("keyblob_mac_key_source")
                        .copied()
                        .unwrap_or([0; 16]);
                    let mac_key = decrypt(&key, &source);
                    self.store(&format!("keyblob_mac_key_{revision:02x}"), &mac_key[..]);
                }
            }
            if self.mode == KeyMode::Production
                && let (Some(key), Some(mac_key), Some(blob)) = (
                    self.key::<16>(&name),
                    self.key::<16>(&format!("keyblob_mac_key_{revision:02x}")),
                    self.key::<0xb0>(&format!("encrypted_keyblob_{revision:02x}")),
                )
            {
                let mut mac = <cmac::Cmac<Aes128> as cmac::KeyInit>::new(mac_key.into());
                mac.update(&blob[0x10..]);
                if mac.verify_slice(&blob[..0x10]).is_err() {
                    diagnostics.push(DerivationDiagnostic::KeyBlobMacMismatch(revision as u8));
                }
                let mut plain = Zeroizing::new(blob[0x20..].to_vec());
                ctr::Ctr128BE::<Aes128>::new(
                    key.into(),
                    (<&[u8; 16]>::try_from(&blob[0x10..0x20]).unwrap()).into(),
                )
                .apply_keystream(&mut plain);
                self.store(&format!("keyblob_{revision:02x}"), &plain);
            }
            if let Some(blob) = self.key::<0x90>(&format!("keyblob_{revision:02x}")) {
                let master = Zeroizing::new(<[u8; 16]>::try_from(&blob[..16]).unwrap());
                let package = Zeroizing::new(<[u8; 16]>::try_from(&blob[0x80..0x90]).unwrap());
                self.store(&format!("master_kek_{revision:02x}"), &master[..]);
                self.store(&format!("package1_key_{revision:02x}"), &package[..]);
            }
        }
    }
    fn derive_tsec(&mut self) {
        for revision in 0..8 {
            let Some(signature) = self
                .key::<16>(&format!("tsec_auth_signature_{revision:02x}"))
                .copied()
                .map(Zeroizing::new)
            else {
                continue;
            };
            for (kind, kek, output) in [
                ("ENC", "package1_kek", "package1_key"),
                ("SIG", "package1_mac_kek", "package1_mac_key"),
                ("KEK", "tsec_root_kek", "tsec_root_key"),
            ] {
                let name = format!("{kek}_{revision:02x}");
                if let Some(secret) = self.key::<16>("tsec_secret_26") {
                    let seed: [u8; 16] = format!(
                        "HOVI_{kind}_KEY_{}",
                        if self.mode == KeyMode::Production {
                            "PRD"
                        } else {
                            "DEV"
                        }
                    )
                    .as_bytes()
                    .try_into()
                    .unwrap();
                    let key = if revision <= 1 {
                        encrypt(secret, &seed)
                    } else {
                        decrypt(secret, &seed)
                    };
                    self.store(&name, &key[..]);
                }
                if let Some(kek) = self.key::<16>(&name) {
                    let key = encrypt(kek, &signature);
                    let index = if output == "tsec_root_key" {
                        revision
                    } else {
                        revision + 6
                    };
                    self.store(&format!("{output}_{index:02x}"), &key[..]);
                }
            }
        }
    }
    fn populate_old_masters(&mut self) {
        let vectors = if self.mode == KeyMode::Production {
            &vectors::PROD
        } else {
            &vectors::DEV
        };
        let Some(newest) = (0..vectors.len())
            .rev()
            .find(|i| self.key::<16>(&format!("master_key_{i:02x}")).is_some())
        else {
            return;
        };
        let mut key = Zeroizing::new(*self.key::<16>(&format!("master_key_{newest:02x}")).unwrap());
        for i in (1..=newest).rev() {
            key = decrypt(&key, &vectors[i]);
        }
        if decrypt(&key, &vectors[0])[..] != [0; 16] {
            return;
        }
        key = Zeroizing::new(*self.key::<16>(&format!("master_key_{newest:02x}")).unwrap());
        for i in (1..=newest).rev() {
            key = decrypt(&key, &vectors[i]);
            self.store(&format!("master_key_{:02x}", i - 1), &key[..]);
        }
    }
    pub(super) fn generate_kek(
        &self,
        master: &[u8; 16],
        name: &str,
        use_key_seed: bool,
    ) -> Option<Zeroizing<[u8; 16]>> {
        let source = self.key::<16>(name)?;
        let kek = decrypt(
            master,
            self.key("aes_kek_generation_source").unwrap_or(&[0; 16]),
        );
        let source_kek = decrypt(&kek, source);
        Some(if use_key_seed {
            match self.key("aes_key_generation_source") {
                Some(seed) => decrypt(&source_kek, seed),
                None => source_kek,
            }
        } else {
            source_kek
        })
    }
}
pub(super) fn decrypt_blocks(key: &[u8; 16], source: &[u8]) -> Zeroizing<Vec<u8>> {
    let mut data = Zeroizing::new(Vec::with_capacity(source.len()));
    for block in source.chunks_exact(16) {
        data.extend_from_slice(&decrypt(key, block.try_into().unwrap())[..]);
    }
    data
}
fn encrypt(key: &[u8; 16], source: &[u8; 16]) -> Zeroizing<[u8; 16]> {
    let mut out = Zeroizing::new(*source);
    Aes128::new(key.into()).encrypt_block(Array::slice_as_mut_array(&mut out[..]).unwrap());
    out
}
