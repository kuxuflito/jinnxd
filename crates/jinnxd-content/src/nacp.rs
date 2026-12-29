//! Application control properties, retaining the complete IPC-visible property block.
use crate::metadata::{MetadataError, bytes, u16_at, u32_at, u64_at};
use std::io::Read;

pub const NACP_SIZE: usize = 0x4000;
const USER_SAVE_SIZE: usize = 0x3080;
const USER_SAVE_JOURNAL_SIZE: usize = 0x3088;
const DEVICE_SAVE_SIZE: usize = 0x3090;
const DEVICE_SAVE_JOURNAL_SIZE: usize = 0x3098;
/// Save data and journal size of a save no control data sizes: large enough
/// for any title, as in the reference implementations.
pub const SUFFICIENT_SAVE_SIZE: i64 = 0xF000_0000;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApplicationTitle {
    pub name: String,
    pub publisher: String,
}
#[derive(Clone)]
pub struct Nacp {
    data: Box<[u8; NACP_SIZE]>,
}
impl Nacp {
    /// Reads one complete property block; trailing container bytes are ignored.
    pub fn parse(data: &[u8]) -> Result<Self, MetadataError> {
        let data = bytes(data, 0, NACP_SIZE)?;
        Ok(Self {
            data: data.try_into().map(Box::new).unwrap(),
        })
    }
    /// Missing control files are represented by a zeroed property block in the baseline loader.
    pub fn empty() -> Self {
        Self {
            data: Box::new([0; NACP_SIZE]),
        }
    }
    /// Whether this is the zeroed block that stands for missing control data.
    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|&byte| byte == 0)
    }
    /// An otherwise empty NACP that declares one user account save.
    pub fn with_user_save(owner: u64, size: i64, journal_size: i64) -> Self {
        let mut nacp = Self::empty();
        nacp.data[0x3078..0x3080].copy_from_slice(&owner.to_le_bytes());
        nacp.set_i64(USER_SAVE_SIZE, size);
        nacp.set_i64(USER_SAVE_JOURNAL_SIZE, journal_size);
        nacp
    }
    /// This NACP with the account save and device save sizes, each a data size
    /// and a journal size, replaced.
    pub fn with_save_sizes(&self, user: (i64, i64), device: (i64, i64)) -> Self {
        let mut nacp = self.clone();
        nacp.set_i64(USER_SAVE_SIZE, user.0);
        nacp.set_i64(USER_SAVE_JOURNAL_SIZE, user.1);
        nacp.set_i64(DEVICE_SAVE_SIZE, device.0);
        nacp.set_i64(DEVICE_SAVE_JOURNAL_SIZE, device.1);
        nacp
    }
    fn set_i64(&mut self, offset: usize, value: i64) {
        self.data[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub fn as_bytes(&self) -> &[u8; NACP_SIZE] {
        &self.data
    }
    pub fn titles(&self) -> Result<Vec<ApplicationTitle>, MetadataError> {
        let mut decoded = [0; 0x6000];
        if self.data[0x3215] == 1 {
            let length = u16_at(&self.data[..], 0) as usize;
            let compressed = bytes(&self.data[..0x3000], 2, length)?;
            flate2::read::DeflateDecoder::new(compressed)
                .read_exact(&mut decoded)
                .map_err(|_| MetadataError::InvalidCompression)?;
        } else {
            decoded[..0x3000].copy_from_slice(&self.data[..0x3000]);
        }
        Ok(decoded
            .chunks_exact(0x300)
            .map(|title| ApplicationTitle {
                name: String::from_utf8_lossy(&title[..0x200])
                    .trim_end_matches('\0')
                    .to_owned(),
                publisher: String::from_utf8_lossy(&title[0x200..])
                    .trim_end_matches('\0')
                    .to_owned(),
            })
            .collect())
    }
    /// Requested language first, then the first populated name in format order.
    pub fn title(&self, language: usize) -> Result<Option<ApplicationTitle>, MetadataError> {
        let titles = self.titles()?;
        Ok(titles
            .get(language)
            .filter(|t| !t.name.is_empty())
            .cloned()
            .or_else(|| titles.into_iter().find(|t| !t.name.is_empty())))
    }
    pub fn user_account_switch_lock(&self) -> u8 {
        self.data[0x3026]
    }
    pub fn parental_control_flags(&self) -> u32 {
        u32_at(&self.data[..], 0x3030)
    }
    pub fn rating_ages(&self) -> [i8; 32] {
        std::array::from_fn(|i| self.data[0x3040 + i] as i8)
    }
    /// The wire field retains embedded NULs, invalid UTF-8 and trailing bytes.
    pub fn display_version_bytes(&self) -> &[u8; 16] {
        self.data[0x3060..0x3070].try_into().unwrap()
    }
    pub fn display_version(&self) -> String {
        let bytes = self.display_version_bytes();
        let end = bytes
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }
    pub fn supported_language_flags(&self) -> u32 {
        u32_at(&self.data[..], 0x302c)
    }
    pub fn presence_group_id(&self) -> u64 {
        u64_at(&self.data[..], 0x3038)
    }
    pub fn add_on_content_base_id(&self) -> u64 {
        u64_at(&self.data[..], 0x3070)
    }
    pub fn save_data_owner_id(&self) -> u64 {
        u64_at(&self.data[..], 0x3078)
    }
    pub fn user_save_size(&self) -> i64 {
        u64_at(&self.data[..], USER_SAVE_SIZE) as i64
    }
    pub fn user_save_journal_size(&self) -> i64 {
        u64_at(&self.data[..], USER_SAVE_JOURNAL_SIZE) as i64
    }
    /// The account save's data and journal size, or [`SUFFICIENT_SAVE_SIZE`]
    /// for both when the control data is missing.
    pub fn default_save_sizes(&self) -> (i64, i64) {
        if self.is_empty() {
            (SUFFICIENT_SAVE_SIZE, SUFFICIENT_SAVE_SIZE)
        } else {
            (self.user_save_size(), self.user_save_journal_size())
        }
    }
    pub fn device_save_size(&self) -> i64 {
        u64_at(&self.data[..], DEVICE_SAVE_SIZE) as i64
    }
    pub fn device_save_journal_size(&self) -> i64 {
        u64_at(&self.data[..], DEVICE_SAVE_JOURNAL_SIZE) as i64
    }
    pub fn bcat_size(&self) -> i64 {
        u64_at(&self.data[..], 0x30a0) as i64
    }
    pub fn local_communication_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.identifiers(0x30b0..0x30f0)
    }
    pub fn temporary_storage_size(&self) -> i64 {
        u64_at(&self.data[..], 0x3168) as i64
    }
    pub fn cache_storage_size(&self) -> i64 {
        u64_at(&self.data[..], 0x3170) as i64
    }
    pub fn cache_storage_journal_size(&self) -> i64 {
        u64_at(&self.data[..], 0x3178) as i64
    }
    pub fn cache_storage_data_and_journal_size_max(&self) -> i64 {
        u64_at(&self.data[..], 0x3180) as i64
    }
    pub fn cache_storage_index_max(&self) -> u16 {
        u16_at(&self.data[..], 0x3188)
    }
    pub fn play_log_queryable_application_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.identifiers(0x3190..0x3210)
    }
    fn identifiers(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = u64> + '_ {
        self.data[range]
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
    }
    pub fn play_log_query_capability(&self) -> u8 {
        self.data[0x3210]
    }
    pub fn program_index(&self) -> u8 {
        self.data[0x3212]
    }
}
