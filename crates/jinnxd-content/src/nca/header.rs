use super::*;
use sha2::{Digest, Sha256};
use std::{io::SeekFrom, mem::size_of};
use zeroize::Zeroizing;

pub(super) const HEADER_SIZE: usize = 0xc00;
pub(super) struct Header {
    pub info: NcaInfo,
    pub sections: [NcaSectionInfo; 4],
    bytes: Zeroizing<[u8; HEADER_SIZE]>,
}
impl Header {
    pub(super) fn fs_bytes(&self, index: usize) -> &[u8] {
        &self.bytes[0x400 + index * 512..0x600 + index * 512]
    }
    pub(super) fn read<R: Read + Seek>(
        source: &mut R,
        encoding: NcaEncoding,
        key: Option<&[u8; 32]>,
        limits: NcaLimits,
    ) -> Result<Self, NcaError> {
        // Include the temporary header transform and the retained descriptors.
        let fixed = size_of::<NcaArchive<R>>()
            + size_of::<Mutex<R>>()
            + 3 * size_of::<usize>()
            + std::mem::align_of::<Mutex<R>>()
            + size_of::<crypto::Transform>()
            + HEADER_SIZE;
        if fixed > limits.max_working_bytes {
            return Err(NcaError::ResourceLimit);
        }
        let source_len = source.seek(SeekFrom::End(0))?;
        if source_len > i64::MAX as u64 {
            return Err(NcaError::InvalidLayout);
        }
        if source_len < HEADER_SIZE as u64 {
            return Err(NcaError::Truncated);
        }
        source.seek(SeekFrom::Start(0))?;
        let mut bytes = Zeroizing::new([0; HEADER_SIZE]);
        source.read_exact(&mut bytes[..])?;
        if encoding == NcaEncoding::Encrypted {
            decrypt_header(
                &mut bytes,
                key.ok_or(NcaError::MissingKey(NcaKeyKind::Header))?,
            )?;
        }
        if &bytes[0x200..0x203] != b"NCA" {
            return Err(NcaError::InvalidHeader);
        }
        let size = u64_at(&bytes[..], 0x208);
        let content_index = u32_at(&bytes[..], 0x218);
        if size < HEADER_SIZE as u64
            || size > source_len
            || size > i64::MAX as u64
            || content_index > i32::MAX as u32
        {
            return Err(NcaError::InvalidLayout);
        }
        let generation = bytes[0x206].max(bytes[0x220]);
        let info = NcaInfo {
            version: detect_version(&bytes[..])?,
            distribution_type: match bytes[0x204] {
                0 => NcaDistributionType::Download,
                1 => NcaDistributionType::GameCard,
                _ => return Err(NcaError::InvalidHeader),
            },
            content_type: match bytes[0x205] {
                0 => NcaContentType::Program,
                1 => NcaContentType::Meta,
                2 => NcaContentType::Control,
                3 => NcaContentType::Manual,
                4 => NcaContentType::Data,
                5 => NcaContentType::PublicData,
                _ => return Err(NcaError::InvalidHeader),
            },
            size,
            program_id: u64_at(&bytes[..], 0x210),
            content_index,
            sdk_version: u32_at(&bytes[..], 0x21c),
            key_generation: generation,
            master_key_revision: generation.saturating_sub(1),
            key_area_index: match bytes[0x207] {
                0 => NcaKeyAreaIndex::Application,
                1 => NcaKeyAreaIndex::Ocean,
                2 => NcaKeyAreaIndex::System,
                _ => return Err(NcaError::InvalidHeader),
            },
            rights_id: bytes[0x230..0x240].try_into().unwrap(),
        };
        let mut sections =
            std::array::from_fn(|i| section_metadata(i, &bytes[0x400 + i * 512..0x600 + i * 512]));
        for (i, section) in sections.iter_mut().enumerate() {
            let start = u32_at(&bytes[..], 0x240 + i * 16);
            let end = u32_at(&bytes[..], 0x244 + i * 16);
            if start == 0 && end == 0 {
                continue;
            }
            if start > i32::MAX as u32
                || end > i32::MAX as u32
                || start < if is_nca0(info.version) { 2 } else { 6 }
                || end <= start
                || (!section.has_sparse && u64::from(end) * 512 > size)
            {
                return Err(NcaError::InvalidLayout);
            }
            section.extent = Some(u64::from(start) * 512..u64::from(end) * 512);
        }
        for (i, section) in sections.iter().enumerate() {
            if !section.has_sparse
                && let Some(a) = &section.extent
            {
                for other in &sections[i + 1..] {
                    if !other.has_sparse
                        && let Some(b) = &other.extent
                        && a.start < b.end
                        && b.start < a.end
                    {
                        return Err(NcaError::InvalidLayout);
                    }
                }
            }
        }
        Ok(Self {
            info,
            sections,
            bytes,
        })
    }
    /// Verify retained bytes before interpreting a section's integrity metadata.
    pub(super) fn checked_section(&self, index: usize) -> Result<&NcaSectionInfo, NcaError> {
        let section = self.sections.get(index).ok_or(NcaError::OutOfRange)?;
        if section.extent.is_none() {
            return Err(NcaError::AbsentSection(index));
        }
        if is_nca0(self.info.version) {
            return Ok(section);
        }
        let fs = &self.bytes[0x400 + index * 512..0x600 + index * 512];
        let actual = Sha256::digest(fs);
        if actual[..] != self.bytes[0x280 + index * 32..0x2a0 + index * 32] {
            return Err(NcaError::FsHeaderHashMismatch(index));
        }
        let unsupported = if section.format.is_none() {
            Some(NcaUnsupportedFeature::Format(section.format_tag))
        } else if let NcaEncryptionType::Unsupported(tag) = section.encryption {
            Some(NcaUnsupportedFeature::Encryption(tag))
        } else if let NcaHashType::Unsupported(tag) = section.hash {
            Some(NcaUnsupportedFeature::Hash(tag))
        } else {
            None
        };
        if let Some(feature) = unsupported {
            return Err(NcaError::UnsupportedFeature(feature));
        }
        Ok(section)
    }
    pub(super) fn transform(
        &self,
        index: usize,
        encoding: NcaEncoding,
        keys: NcaSectionKeys<'_>,
    ) -> Result<crypto::Transform, NcaError> {
        let section = self.checked_section(index)?;
        if is_nca0(self.info.version) {
            if encoding == NcaEncoding::Decrypted {
                return Ok(crypto::Transform::None);
            }
            let area = match self.info.version {
                NcaVersion::Nca0FixedKey => Zeroizing::new(self.bytes[0x300..0x320].to_vec()),
                NcaVersion::Nca0RsaOaep => {
                    let key = match keys {
                        NcaSectionKeys::Nca0RsaOaep(key) => key,
                        _ => return Err(NcaError::MissingKey(NcaKeyKind::KeyArea)),
                    };
                    Zeroizing::new(
                        key.decrypt(
                            rsa::Oaep::new::<sha2_legacy::Sha256>(),
                            &self.bytes[0x300..0x400],
                        )
                        .map_err(|_| NcaError::KeyAreaDecryption)?,
                    )
                }
                _ => {
                    let key = match keys {
                        NcaSectionKeys::KeyAreaKey(key) => key,
                        _ => return Err(NcaError::MissingKey(NcaKeyKind::KeyArea)),
                    };
                    let mut area = Zeroizing::new(Vec::with_capacity(32));
                    for block in self.bytes[0x300..0x320].chunks_exact(16) {
                        area.extend_from_slice(
                            &crypto::unwrap_key(key, block.try_into().unwrap())[..],
                        );
                    }
                    area
                }
            };
            if area.len() < 32 {
                return Err(NcaError::KeyAreaDecryption);
            }
            return Ok(crypto::Transform::Xts(crypto::xts_cipher(
                &area[..16],
                &area[16..32],
            )));
        }
        self.modern_transform(section, encoding, keys, section.encryption)
    }
    /// Sparse metadata is always CTR-encrypted, independently of payload encoding.
    pub(super) fn metadata_ctr_transform(
        &self,
        index: usize,
        keys: NcaSectionKeys<'_>,
    ) -> Result<crypto::Transform, NcaError> {
        self.modern_transform(
            self.checked_section(index)?,
            NcaEncoding::Encrypted,
            keys,
            NcaEncryptionType::AesCtr,
        )
    }
    fn modern_transform(
        &self,
        section: &NcaSectionInfo,
        encoding: NcaEncoding,
        keys: NcaSectionKeys<'_>,
        encryption: NcaEncryptionType,
    ) -> Result<crypto::Transform, NcaError> {
        if encoding == NcaEncoding::Decrypted || encryption == NcaEncryptionType::None {
            return Ok(crypto::Transform::None);
        }
        if self.info.rights_id != [0; 16] {
            let title = match keys {
                NcaSectionKeys::None => return Err(NcaError::MissingKey(NcaKeyKind::Title)),
                NcaSectionKeys::KeyAreaKey(_) | NcaSectionKeys::Nca0RsaOaep(_) => {
                    return Err(NcaError::IncompatibleKeyInput);
                }
                NcaSectionKeys::DecryptedTitleKey(key) => Zeroizing::new(*key),
                NcaSectionKeys::EncryptedTitleKey {
                    title_key,
                    title_kek,
                } => crypto::unwrap_key(title_kek, title_key),
            };
            return if encryption == NcaEncryptionType::AesXts {
                Ok(crypto::Transform::Xts(crypto::xts_cipher(
                    &title[..],
                    &title[..],
                )))
            } else {
                Ok(crypto::Transform::new_ctr(&title, section.upper_counter))
            };
        }

        let area = match keys {
            NcaSectionKeys::KeyAreaKey(key) => key,
            NcaSectionKeys::None => return Err(NcaError::MissingKey(NcaKeyKind::KeyArea)),
            _ => return Err(NcaError::IncompatibleKeyInput),
        };
        let slot = |index: usize| {
            crypto::unwrap_key(
                area,
                self.bytes[0x300 + index * 16..0x310 + index * 16]
                    .try_into()
                    .unwrap(),
            )
        };
        match encryption {
            NcaEncryptionType::AesXts => Ok(crypto::Transform::Xts(crypto::xts_cipher(
                &slot(0)[..],
                &slot(1)[..],
            ))),
            NcaEncryptionType::AesCtr | NcaEncryptionType::AesCtrEx => {
                Ok(crypto::Transform::new_ctr(&slot(2), section.upper_counter))
            }
            _ => Err(NcaError::InvalidLayout),
        }
    }
}

fn decrypt_header(bytes: &mut [u8; HEADER_SIZE], key: &[u8; 32]) -> Result<(), NcaError> {
    let cipher = crypto::xts_cipher(&key[..16], &key[16..]);
    for sector in 0..2 {
        crypto::decrypt_sector(
            &cipher,
            sector as u64,
            (&mut bytes[sector * 512..(sector + 1) * 512])
                .try_into()
                .unwrap(),
        );
    }
    if &bytes[0x200..0x203] != b"NCA" {
        return Err(NcaError::HeaderDecryption);
    }
    let version = version(bytes[0x203])?;
    for sector in 2..if version == NcaVersion::Nca0 { 2 } else { 6 } {
        let tweak = if version == NcaVersion::Nca2 {
            0
        } else {
            sector as u64
        };
        crypto::decrypt_sector(
            &cipher,
            tweak,
            (&mut bytes[sector * 512..(sector + 1) * 512])
                .try_into()
                .unwrap(),
        );
    }
    Ok(())
}
fn version(tag: u8) -> Result<NcaVersion, NcaError> {
    match tag {
        b'0' => Ok(NcaVersion::Nca0),
        b'2' => Ok(NcaVersion::Nca2),
        b'3' => Ok(NcaVersion::Nca3),
        _ => Err(NcaError::UnsupportedVersion(tag)),
    }
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
pub(super) fn section_metadata(index: usize, fs: &[u8]) -> NcaSectionInfo {
    NcaSectionInfo {
        index,
        extent: None,
        format: match fs[2] {
            0 => Some(NcaSectionFormat::RomFs),
            1 => Some(NcaSectionFormat::Pfs0),
            _ => None,
        },
        format_tag: fs[2],
        hash: match fs[3] {
            1 => NcaHashType::None,
            2 => NcaHashType::Sha256,
            3 => NcaHashType::Ivfc,
            tag => NcaHashType::Unsupported(tag),
        },
        encryption: match fs[4] {
            1 => NcaEncryptionType::None,
            2 => NcaEncryptionType::AesXts,
            3 => NcaEncryptionType::AesCtr,
            4 => NcaEncryptionType::AesCtrEx,
            tag => NcaEncryptionType::Unsupported(tag),
        },
        upper_counter: u64_at(fs, 0x140),
        has_patch: u64_at(fs, 0x108) != 0,
        has_sparse: u16::from_le_bytes(fs[0x170..0x172].try_into().unwrap()) != 0,
        has_compression: u64_at(fs, 0x178) != 0 && u64_at(fs, 0x180) != 0,
    }
}

pub(super) fn is_nca0(version: NcaVersion) -> bool {
    matches!(
        version,
        NcaVersion::Nca0 | NcaVersion::Nca0FixedKey | NcaVersion::Nca0RsaOaep
    )
}
fn detect_version(bytes: &[u8]) -> Result<NcaVersion, NcaError> {
    let version = version(bytes[0x203])?;
    if version != NcaVersion::Nca0 {
        return Ok(version);
    }
    if bytes[0x380..0x390].iter().any(|&b| b != 0) {
        return Ok(NcaVersion::Nca0RsaOaep);
    }
    const FIXED_KEY_DIGEST: [u8; 32] = [
        0x9a, 0xbb, 0xd2, 0x11, 0x86, 0x00, 0x21, 0x9d, 0x7a, 0xdc, 0x5b, 0x43, 0x95, 0xf8, 0x4e,
        0xfd, 0xff, 0x6b, 0x25, 0xef, 0x9f, 0x96, 0x85, 0x28, 0x18, 0x9e, 0x76, 0xb0, 0x92, 0xf0,
        0x6a, 0xcb,
    ];
    Ok(
        if Sha256::digest(&bytes[0x300..0x320])[..] == FIXED_KEY_DIGEST {
            NcaVersion::Nca0FixedKey
        } else {
            version
        },
    )
}
