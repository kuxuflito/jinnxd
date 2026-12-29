//! Runtime key material. Discovery and persistence belong to the host/catalog owners.
use aes::{
    Aes128,
    cipher::{Array, BlockCipherDecrypt, KeyInit},
};
use std::{collections::BTreeMap, fmt};
use zeroize::Zeroizing;
mod derivation;
mod storage;
#[path = "keys_vectors.rs"]
mod vectors;

use crate::nca::{NcaError, NcaInfo, NcaKeyAreaIndex, NcaKeyKind, NcaSectionKeys, NcaVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyError {
    InvalidName,
    InvalidHex,
    InvalidSize,
    ResourceLimit,
    Conflict,
}
impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "key input: {self:?}")
    }
}
impl std::error::Error for KeyError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyDiagnostic {
    pub line: usize,
    pub error: KeyError,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyMode {
    #[default]
    Production,
    Development,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivationDiagnostic {
    KeyBlobMacMismatch(u8),
}

#[derive(Clone, Default)]
pub struct KeySet {
    mode: KeyMode,
    keys: BTreeMap<String, Zeroizing<Vec<u8>>>,
    titles: BTreeMap<[u8; 16], Zeroizing<[u8; 16]>>,
    ticket_rsa: Option<rsa::RsaPrivateKey>,
    /// The private key that decrypts NCA0 RSA-OAEP key areas. Nothing fills it:
    /// the default key set has no NCA0 key-area key.
    nca0_rsa: Option<rsa::RsaPrivateKey>,
}
impl fmt::Debug for KeySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KeySet([redacted])")
    }
}
impl KeySet {
    /// Derives both production and development key sets and restores the selected mode.
    /// Key import runs this once after reading all key files.
    pub fn derive_all_keys(&mut self) -> Vec<DerivationDiagnostic> {
        let original = self.mode;
        let mut diagnostics = Vec::new();
        for mode in [KeyMode::Production, KeyMode::Development] {
            self.mode = mode;
            diagnostics.extend(self.derive_content_keys());
            self.derive_storage_keys();
        }
        self.mode = original;
        diagnostics
    }
    pub fn mode(&self) -> KeyMode {
        self.mode
    }
    pub fn set_mode(&mut self, mode: KeyMode) {
        self.mode = mode;
    }
    fn storage_name(&self, name: &str) -> String {
        let base = name.strip_suffix("_dev").unwrap_or(name);
        let indexed = base
            .rsplit_once('_')
            .filter(|(_, i)| i.len() == 2 && i.bytes().all(|b| b.is_ascii_hexdigit()))
            .map_or(base, |(b, _)| b);
        if MODE_KEY_NAMES.contains(&indexed) {
            if name.ends_with("_dev") || self.mode == KeyMode::Development {
                format!("{base}_dev")
            } else {
                base.to_owned()
            }
        } else {
            base.to_owned()
        }
    }
    fn store(&mut self, name: &str, data: &[u8]) {
        self.keys
            .insert(self.storage_name(name), Zeroizing::new(data.to_vec()));
    }
    pub fn insert(&mut self, name: &str, data: &[u8]) -> Result<(), KeyError> {
        if name.len() > 64
            || name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(KeyError::InvalidName);
        }
        if data.is_empty() || data.len() > 0x300 {
            return Err(KeyError::InvalidSize);
        }
        let name = match name.to_ascii_lowercase().as_str() {
            "save_mac_key" => "save_mac_key_00".to_owned(),
            "save_mac_key_source" => "save_mac_key_source_00".to_owned(),
            name => name.to_owned(),
        };
        if name == "eticket_rsa_keypair" {
            if data.len() != 0x210 {
                return Err(KeyError::InvalidSize);
            }
            self.ticket_rsa = rsa_pair(&data[..0x204]);
        }
        self.store(&name, data);
        Ok(())
    }
    /// Key names are public identifiers; returned values must not enter diagnostics.
    pub fn key<const N: usize>(&self, name: &str) -> Option<&[u8; N]> {
        self.keys
            .get(&self.storage_name(name))
            .filter(|v| v.iter().any(|&b| b != 0))
            .and_then(|v| v.as_slice().try_into().ok())
    }
    /// Reads an already bounded text buffer. Malformed lines are skipped.
    /// A later duplicate main key replaces its earlier value.
    pub fn read_main(
        &mut self,
        text: &str,
        max_bytes: usize,
    ) -> Result<Vec<KeyDiagnostic>, KeyError> {
        self.read_text(text, max_bytes, false)
    }
    pub fn read_titles(
        &mut self,
        text: &str,
        max_bytes: usize,
    ) -> Result<Vec<KeyDiagnostic>, KeyError> {
        self.read_text(text, max_bytes, true)
    }
    fn read_text(
        &mut self,
        text: &str,
        max_bytes: usize,
        titles: bool,
    ) -> Result<Vec<KeyDiagnostic>, KeyError> {
        if text.len() > max_bytes {
            return Err(KeyError::ResourceLimit);
        }
        let mut diagnostics = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let parsed = (|| {
                if line.len() > 2048 {
                    return Err(KeyError::ResourceLimit);
                }
                let (name, value) = line
                    .split_once('=')
                    .or_else(|| line.split_once(','))
                    .ok_or(KeyError::InvalidName)?;
                let value = value.trim();
                if !value.len().is_multiple_of(2) || value.len() > 0x600 {
                    return Err(KeyError::InvalidSize);
                }
                let data = decode_hex(value)?;
                if titles {
                    let rights = decode_hex(name.trim())?;
                    let rights: [u8; 16] = rights
                        .as_slice()
                        .try_into()
                        .map_err(|_| KeyError::InvalidSize)?;
                    let key: [u8; 16] = data
                        .as_slice()
                        .try_into()
                        .map_err(|_| KeyError::InvalidSize)?;
                    self.add_title_key(rights, key)
                } else {
                    let name = name.trim().to_ascii_lowercase();
                    let size = key_size(&name).ok_or(KeyError::InvalidName)?;
                    if data.len() != size {
                        return Err(KeyError::InvalidSize);
                    }
                    self.insert(&name, &data)
                }
            })();
            if let Err(error) = parsed {
                diagnostics.push(KeyDiagnostic { line: i + 1, error });
            }
        }
        Ok(diagnostics)
    }
    /// External title keys contain the encrypted AES title key, including personalized ticket output.
    /// Conflicting rights IDs do not silently change decryption of an already opened title.
    pub fn add_title_key(&mut self, rights: [u8; 16], key: [u8; 16]) -> Result<(), KeyError> {
        if let Some(existing) = self.titles.get(&rights) {
            if existing.as_ref() != key {
                return Err(KeyError::Conflict);
            }
        } else {
            self.titles.insert(rights, Zeroizing::new(key));
        }
        Ok(())
    }
    pub fn section_keys(&self, info: &NcaInfo) -> Result<NcaSectionKeys<'_>, NcaError> {
        match info.version {
            NcaVersion::Nca0FixedKey => return Ok(NcaSectionKeys::None),
            NcaVersion::Nca0RsaOaep => {
                return self
                    .nca0_rsa
                    .as_ref()
                    .map(NcaSectionKeys::Nca0RsaOaep)
                    .ok_or(NcaError::MissingKey(NcaKeyKind::KeyArea));
            }
            _ => {}
        }
        if info.rights_id != [0; 16] {
            let title_key = self
                .titles
                .get(&info.rights_id)
                .ok_or(NcaError::MissingKey(NcaKeyKind::Title))?;
            let title_kek = self
                .key(&format!("titlekek_{:02x}", info.master_key_revision))
                .ok_or(NcaError::MissingKey(NcaKeyKind::Title))?;
            Ok(NcaSectionKeys::EncryptedTitleKey {
                title_key,
                title_kek,
            })
        } else {
            let area = match info.key_area_index {
                NcaKeyAreaIndex::Application => "application",
                NcaKeyAreaIndex::Ocean => "ocean",
                NcaKeyAreaIndex::System => "system",
            };
            let key = self
                .key(&format!(
                    "key_area_key_{area}_{:02x}",
                    info.master_key_revision
                ))
                .ok_or(NcaError::MissingKey(NcaKeyKind::KeyArea))?;
            Ok(NcaSectionKeys::KeyAreaKey(key))
        }
    }
    pub(crate) fn ticket_rsa(&self) -> Option<&rsa::RsaPrivateKey> {
        self.ticket_rsa.as_ref()
    }
}
fn decode_hex(text: &str) -> Result<Zeroizing<Vec<u8>>, KeyError> {
    if !text.len().is_multiple_of(2) {
        return Err(KeyError::InvalidHex);
    }
    let mut data = Zeroizing::new(Vec::with_capacity(text.len() / 2));
    for pair in text.as_bytes().chunks_exact(2) {
        let nibble = |b: u8| {
            (b as char)
                .to_digit(16)
                .map(|n| n as u8)
                .ok_or(KeyError::InvalidHex)
        };
        data.push(nibble(pair[0])? * 16 + nibble(pair[1])?);
    }
    Ok(data)
}
fn decrypt(key: &[u8; 16], source: &[u8; 16]) -> Zeroizing<[u8; 16]> {
    let mut out = Zeroizing::new(*source);
    Aes128::new(key.into()).decrypt_block(Array::slice_as_mut_array(&mut out[..]).unwrap());
    out
}

fn rsa_pair(data: &[u8]) -> Option<rsa::RsaPrivateKey> {
    if data.len() != 0x204 || data[0x200..0x204].iter().all(|&b| b == 0) {
        return None;
    }
    rsa::RsaPrivateKey::from_components(
        rsa::BigUint::from_bytes_be(&data[0x100..0x200]),
        rsa::BigUint::from_bytes_be(&data[0x200..0x204]),
        rsa::BigUint::from_bytes_be(&data[..0x100]),
        Vec::new(),
    )
    .ok()
}
const MODE_KEY_NAMES: &[&str] = &[
    "device_key",
    "tsec_root_kek",
    "package1_mac_kek",
    "package1_kek",
    "tsec_root_key",
    "keyblob_key",
    "keyblob_mac_key",
    "keyblob",
    "mariko_bek",
    "mariko_kek",
    "mariko_aes_class_key",
    "mariko_master_kek_source",
    "master_kek",
    "master_key",
    "package1_key",
    "package1_mac_key",
    "package2_key",
    "bis_key",
    "titlekek",
    "header_key",
    "save_mac_key",
    "save_mac_sd_card_key",
    "sd_card_save_key",
    "sd_card_nca_key",
    "sd_card_custom_storage_key",
    "xci_header_key",
    "xci_t1_titlekey_kek",
    "eticket_rsa_kek",
    "ssl_rsa_kek",
    "eticket_rsa_keypair",
    "key_area_key_application",
    "key_area_key_ocean",
    "key_area_key_system",
];
fn key_size(name: &str) -> Option<usize> {
    let name = name.strip_suffix("_dev").unwrap_or(name);
    if let Some((_, size, _)) = KEY_LAYOUT
        .iter()
        .find(|(n, _, count)| *n == name && *count == 0)
    {
        return Some(*size);
    }
    let (base, index) = name.rsplit_once('_')?;
    if index.len() != 2 {
        return None;
    }
    let index = u8::from_str_radix(index, 16).ok()? as usize;
    KEY_LAYOUT
        .iter()
        .find(|(n, _, count)| *n == base && index < *count)
        .map(|(_, size, _)| *size)
}
const KEY_LAYOUT: &[(&str, usize, usize)] = &[
    ("secure_boot_key", 16, 0),
    ("tsec_key", 16, 0),
    ("device_key", 16, 0),
    ("tsec_secret", 16, 64),
    ("tsec_root_kek", 16, 8),
    ("package1_mac_kek", 16, 8),
    ("package1_kek", 16, 8),
    ("tsec_auth_signature", 16, 8),
    ("tsec_root_key", 16, 8),
    ("keyblob_mac_key_source", 16, 0),
    ("keyblob_key_source", 16, 6),
    ("keyblob_key", 16, 6),
    ("keyblob_mac_key", 16, 6),
    ("encrypted_keyblob", 176, 6),
    ("keyblob", 144, 6),
    ("master_kek_source", 16, 32),
    ("mariko_bek", 16, 0),
    ("mariko_kek", 16, 0),
    ("mariko_aes_class_key", 16, 12),
    ("mariko_master_kek_source", 16, 32),
    ("master_kek", 16, 32),
    ("master_key_source", 16, 0),
    ("master_key", 16, 32),
    ("package1_key", 16, 32),
    ("package1_mac_key", 16, 32),
    ("package2_key_source", 16, 0),
    ("package2_key", 16, 32),
    ("bis_kek_source", 16, 0),
    ("bis_key_source", 32, 4),
    ("bis_key", 32, 4),
    ("per_console_key_source", 16, 0),
    ("retail_specific_aes_key_source", 16, 0),
    ("aes_kek_generation_source", 16, 0),
    ("aes_key_generation_source", 16, 0),
    ("titlekek_source", 16, 0),
    ("titlekek", 16, 32),
    ("header_kek_source", 16, 0),
    ("header_key_source", 32, 0),
    ("header_key", 32, 0),
    ("key_area_key_application_source", 16, 0),
    ("key_area_key_ocean_source", 16, 0),
    ("key_area_key_system_source", 16, 0),
    ("save_mac_kek_source", 16, 0),
    ("save_mac_key_source", 16, 2),
    ("save_mac_key", 16, 2),
    ("save_mac_key", 16, 0),
    ("save_mac_key_source", 16, 0),
    ("save_mac_sd_card_kek_source", 16, 0),
    ("save_mac_sd_card_key_source", 16, 0),
    ("save_mac_sd_card_key", 16, 0),
    ("sd_seed", 16, 0),
    ("sd_card_kek_source", 16, 0),
    ("sd_card_save_key_source", 32, 0),
    ("sd_card_nca_key_source", 32, 0),
    ("sd_card_custom_storage_key_source", 32, 0),
    ("xci_header_key", 16, 0),
    ("xci_t1_titlekey_kek", 16, 16),
    ("eticket_rsa_kek", 16, 0),
    ("ssl_rsa_kek", 16, 0),
    ("eticket_rsa_keypair", 528, 0),
    ("key_area_key_application", 16, 32),
    ("key_area_key_ocean", 16, 32),
    ("key_area_key_system", 16, 32),
];
