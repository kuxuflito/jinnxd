use super::{NupError, Result, u16_at, u32_at};
use std::collections::BTreeMap;

/// Optional application metadata. Unknown TLVs are skipped, not interpreted.
#[derive(Debug, Default)]
pub struct NupMetadata {
    pub control: Option<Vec<u8>>,
    pub name: Option<String>,
    pub publisher: Option<String>,
    pub display_version: Option<String>,
    pub icon: Option<Vec<u8>>,
    pub titles: BTreeMap<String, String>,
    pub icons: BTreeMap<String, Vec<u8>>,
}
impl NupMetadata {
    /// Counts each localized title and icon against `localized_entries`, the entries the archive
    /// has left.
    pub(super) fn parse(bytes: Vec<u8>, localized_entries: &mut usize) -> Result<Self> {
        let mut result = Self::default();
        let mut remaining = bytes.as_slice();
        while remaining.len() >= 8 {
            let kind = u16_at(remaining, 0);
            if u16_at(remaining, 2) != 0 {
                return Err(NupError::InvalidMetadata);
            }
            let length = u32_at(remaining, 4) as usize;
            remaining = &remaining[8..];
            let value = remaining.get(..length).ok_or(NupError::InvalidMetadata)?;
            remaining = &remaining[length..];
            match kind {
                2 => result.control = Some(value.to_vec()),
                3 => result.icon = Some(value.to_vec()),
                4 => result.display_version = Some(text(value)?.to_owned()),
                5 => result.name = Some(text(value)?.to_owned()),
                6 => result.publisher = Some(text(value)?.to_owned()),
                9 | 10 => {
                    let mut localized = value;
                    while !localized.is_empty() {
                        let language_length = localized[0] as usize;
                        localized = &localized[1..];
                        let language = text(
                            localized
                                .get(..language_length)
                                .ok_or(NupError::InvalidMetadata)?,
                        )?
                        .to_ascii_lowercase();
                        if language.is_empty()
                            || !language
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                        {
                            return Err(NupError::InvalidMetadata);
                        }
                        localized = &localized[language_length..];
                        if localized.len() < 4 {
                            return Err(NupError::InvalidMetadata);
                        }
                        let length = u32_at(localized, 0) as usize;
                        localized = &localized[4..];
                        let value = localized.get(..length).ok_or(NupError::InvalidMetadata)?;
                        localized = &localized[length..];
                        *localized_entries = localized_entries
                            .checked_sub(1)
                            .ok_or(NupError::ResourceLimit)?;
                        let duplicate = if kind == 9 {
                            result
                                .titles
                                .insert(language, text(value)?.to_owned())
                                .is_some()
                        } else {
                            result.icons.insert(language, value.to_vec()).is_some()
                        };
                        if duplicate {
                            return Err(NupError::InvalidMetadata);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(result)
    }
}
fn text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| NupError::InvalidMetadata)
}
