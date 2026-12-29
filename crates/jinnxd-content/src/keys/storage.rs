use super::derivation::decrypt_blocks;
use super::*;
impl KeySet {
    /// Derives BIS, SD and save MAC keys; call again after changing the SD seed.
    pub fn derive_storage_keys(&mut self) {
        if let (Some(blob_key), Some(source)) = (
            self.key::<16>("keyblob_key_00"),
            self.key::<16>("per_console_key_source"),
        ) {
            let key = decrypt(blob_key, source);
            self.store("device_key", &key[..]);
        }
        if let Some(device) = self.key::<16>("device_key").copied().map(Zeroizing::new) {
            for index in 0..2 {
                if let (Some(kek), Some(source)) = (
                    self.generate_kek(&device, "save_mac_kek_source", false),
                    self.key::<16>(&format!("save_mac_key_source_{index:02x}")),
                ) {
                    let key = decrypt(&kek, source);
                    self.store(&format!("save_mac_key_{index:02x}"), &key[..]);
                }
            }
            if self.key::<32>("bis_key_source_03").is_none()
                && let Some(source) = self
                    .key::<32>("bis_key_source_02")
                    .copied()
                    .map(Zeroizing::new)
            {
                self.store("bis_key_source_03", &source[..]);
            }
            if self.key::<16>("bis_kek_source").is_some()
                && self.key::<16>("aes_kek_generation_source").is_some()
                && self.key::<16>("aes_key_generation_source").is_some()
                && self.key::<16>("retail_specific_aes_key_source").is_some()
            {
                for index in 0..4 {
                    let kek = if index == 0 {
                        Some(decrypt(
                            &device,
                            self.key("retail_specific_aes_key_source").unwrap(),
                        ))
                    } else {
                        self.generate_kek(&device, "bis_kek_source", true)
                    };
                    if let (Some(kek), Some(source)) =
                        (kek, self.key::<32>(&format!("bis_key_source_{index:02x}")))
                    {
                        let key = decrypt_blocks(&kek, source);
                        self.store(&format!("bis_key_{index:02x}"), &key);
                    }
                }
            }
        }
        if let Some(master) = self.key::<16>("master_key_00").copied().map(Zeroizing::new) {
            if let Some(kek) = self.generate_kek(&master, "sd_card_kek_source", true) {
                for kind in ["save", "nca", "custom_storage"] {
                    if let Some(source) = self.key::<32>(&format!("sd_card_{kind}_key_source")) {
                        let mut mixed = Zeroizing::new(*source);
                        let seed = self.key::<16>("sd_seed").unwrap_or(&[0; 16]);
                        for (i, byte) in mixed.iter_mut().enumerate() {
                            *byte ^= seed[i % 16];
                        }
                        let key = decrypt_blocks(&kek, &mixed[..]);
                        self.store(&format!("sd_card_{kind}_key"), &key);
                    }
                }
            }
            if let (Some(kek), Some(source)) = (
                self.generate_kek(&master, "save_mac_sd_card_kek_source", false),
                self.key::<16>("save_mac_sd_card_key_source"),
            ) {
                let mut mixed = Zeroizing::new(*source);
                let seed = self.key::<16>("sd_seed").unwrap_or(&[0; 16]);
                for (i, byte) in mixed.iter_mut().enumerate() {
                    *byte ^= seed[i];
                }
                let key = decrypt(&kek, &mixed);
                self.store("save_mac_sd_card_key", &key[..]);
            }
        }
    }
}
