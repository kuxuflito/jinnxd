use super::crypto::{self, RetailKeys};
use base64ct::{Base64, Encoding};
use chrono::{Datelike, Local, NaiveDate, Timelike};
use jinnxd_catalog::write_file_atomically as atomic_write;
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    io::Read,
    path::{Path, PathBuf},
};

mod bytes {
    use super::*;
    pub fn serialize<S: serde::Serializer>(data: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&Base64::encode_string(data))
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let encoded = String::deserialize(d)?;
        Base64::decode_vec(&encoded).map_err(serde::de::Error::custom)
    }
}
/// A backed-up figure: its virtual tag and the raw figure file with its path.
type Backup = (Option<VirtualTag>, Option<(PathBuf, Vec<u8>)>);
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub(super) struct VirtualTag {
    pub file_version: u32,
    #[serde(with = "bytes")]
    pub tag_uuid: Vec<u8>,
    pub amiibo_id: String,
    #[serde(rename = "NickName")]
    pub nickname: Option<String>,
    #[serde(default)]
    pub owner_name: Option<String>,
    #[serde(default)]
    pub unregistered: bool,
    pub first_write_date: String,
    pub last_write_date: String,
    pub write_counter: u16,
    pub application_areas: Vec<ApplicationArea>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub(super) struct ApplicationArea {
    pub application_area_id: u32,
    #[serde(with = "bytes")]
    pub application_area: Vec<u8>,
}

/// Shared current application area and one-shot binary tag data.
pub(super) struct TagStorage {
    directory: PathBuf,
    key_path: PathBuf,
    pub opened_area: u32,
    pub application_bytes: Vec<u8>,
    pub input_bin: Option<PathBuf>,
    pub nickname: String,
}
impl TagStorage {
    pub fn new(base: &Path, key_path: PathBuf) -> Self {
        Self {
            directory: base.join("system/amiibo"),
            key_path,
            opened_area: 0,
            application_bytes: Vec::new(),
            input_bin: None,
            nickname: String::new(),
        }
    }
    pub fn has_keys(&self) -> bool {
        self.key_path.is_file()
    }
    fn path(&self, id: &str) -> PathBuf {
        self.directory.join(format!("{id}.json"))
    }
    pub fn load(&self, id: &str) -> io::Result<VirtualTag> {
        fs::create_dir_all(&self.directory)?;
        let path = self.path(id);
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(io::Error::other),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let date = tag_timestamp();
                let tag = VirtualTag {
                    file_version: 0,
                    tag_uuid: Vec::new(),
                    amiibo_id: id.to_owned(),
                    nickname: None,
                    owner_name: None,
                    unregistered: false,
                    first_write_date: date.clone(),
                    last_write_date: date,
                    write_counter: 0,
                    application_areas: Vec::new(),
                };
                self.save(&tag)?;
                Ok(tag)
            }
            Err(error) => Err(error),
        }
    }
    fn save(&self, tag: &VirtualTag) -> io::Result<()> {
        atomic_write(
            &self.path(&tag.amiibo_id),
            &serde_json::to_vec(tag).map_err(io::Error::other)?,
        )
    }
    pub(super) fn nickname(&self, id: &str) -> io::Result<String> {
        Ok(self.load(id)?.nickname.unwrap_or_default())
    }
    fn backup_path(&self, id: &str) -> PathBuf {
        self.directory.join(format!("{id}.backup"))
    }
    fn backup(&self, id: &str) -> io::Result<()> {
        let mut nonce = [0; 16];
        getrandom::getrandom(&mut nonce).map_err(io::Error::other)?;
        let stamp: String = nonce.iter().map(|byte| format!("{byte:02x}")).collect();
        let building = self.directory.join(format!(".{id}.backup.{stamp}.tmp"));
        let replaced = self.directory.join(format!(".{id}.backup.{stamp}.old"));
        fs::create_dir_all(&building)?;
        let result = self.build_backup(id, &stamp, &building).and_then(|()| {
            let folder = self.backup_path(id);
            if folder.exists() {
                fs::rename(&folder, &replaced)?;
            }
            if let Err(error) = fs::rename(&building, &folder) {
                if replaced.exists() {
                    fs::rename(&replaced, folder)?;
                }
                return Err(error);
            }
            Ok(())
        });
        for path in [&building, &replaced] {
            if path.exists()
                && let Err(error) = fs::remove_dir_all(path)
            {
                log::warn!(target: "ServiceNfp", "Couldn't clean Amiibo backup staging folder: {error}");
            }
        }
        result
    }
    fn build_backup(&self, id: &str, stamp: &str, folder: &Path) -> io::Result<()> {
        let json = self.path(id).exists();
        if json {
            fs::copy(self.path(id), folder.join("figure.json"))?;
        }
        let mut bin_target = String::new();
        if let Some(path) = &self.input_bin {
            let output = modified_path(path)?;
            let source = if output.is_file() { &output } else { path };
            fs::write(folder.join("figure.bin"), read_figure(source)?)?;
            bin_target = output.to_string_lossy().into_owned();
        }
        if !json && bin_target.is_empty() {
            return Err(io::Error::other("No Amiibo figure to back up"));
        }
        atomic_write(
            &folder.join("manifest"),
            format!(
                "stamp={stamp}\njson={}\nbin={bin_target}\n",
                usize::from(json)
            )
            .as_bytes(),
        )
    }
    fn take_backup(&self, id: &str) {
        if let Err(error) = self.backup(id) {
            log::warn!(target: "ServiceNfp", "Couldn't back up Amiibo figure: {error}");
        }
    }
    pub(super) fn has_backup(&self, id: &str) -> bool {
        self.read_backup(id).is_ok()
    }
    fn read_backup(&self, id: &str) -> io::Result<Backup> {
        let folder = self.backup_path(id);
        let manifest = fs::read_to_string(folder.join("manifest"))?;
        let field = |key: &str| manifest.lines().find_map(|line| line.strip_prefix(key));
        let stamp =
            field("stamp=").ok_or_else(|| io::Error::other("Amiibo backup has no stamp"))?;
        if stamp.is_empty() {
            return Err(io::Error::other("Invalid Amiibo backup stamp"));
        }
        let json = match field("json=") {
            Some("1") => {
                let tag: VirtualTag =
                    serde_json::from_slice(&fs::read(folder.join("figure.json"))?)
                        .map_err(io::Error::other)?;
                if tag.amiibo_id != id {
                    return Err(io::Error::other("Amiibo backup figure mismatch"));
                }
                Some(tag)
            }
            Some("0") => None,
            _ => return Err(io::Error::other("Invalid Amiibo backup manifest")),
        };
        let target =
            field("bin=").ok_or_else(|| io::Error::other("Incomplete Amiibo backup manifest"))?;
        let bin = if target.is_empty() {
            None
        } else {
            let bytes = read_figure(&folder.join("figure.bin"))?;
            Some((PathBuf::from(target), bytes))
        };
        if json.is_none() && bin.is_none() {
            return Err(io::Error::other("Empty Amiibo backup"));
        }
        Ok((json, bin))
    }
    pub(super) fn restore(&mut self, id: &str) -> io::Result<()> {
        let (tag, bin) = self.read_backup(id)?;
        if let Some(tag) = tag {
            self.save(&tag)?;
        }
        if let Some((path, bytes)) = bin {
            atomic_write(&path, &bytes)?;
        }
        self.application_bytes.clear();
        self.nickname.clear();
        Ok(())
    }
    pub(super) fn edit_settings(
        &mut self,
        id: &str,
        operation: crate::applet::provider::AmiiboOperation,
        nickname: Option<&str>,
        owner: &str,
    ) -> io::Result<()> {
        use crate::applet::provider::AmiiboOperation;
        if operation == AmiiboOperation::Restore {
            return self.restore(id);
        }
        let mut tag = self.load(id)?;
        self.take_backup(id);
        let nickname = nickname.map(str::to_owned).unwrap_or_else(|| {
            if self.nickname.is_empty() {
                tag.nickname.clone().unwrap_or_default()
            } else {
                self.nickname.clone()
            }
        });
        match operation {
            AmiiboOperation::NicknameAndOwner => {
                tag.nickname = Some(nickname.clone());
                tag.owner_name = Some(owner.to_owned());
                tag.unregistered = false;
            }
            AmiiboOperation::EraseGameData => tag.application_areas.clear(),
            AmiiboOperation::Format => {
                tag.application_areas.clear();
                tag.nickname = None;
                tag.owner_name = None;
                tag.unregistered = true;
            }
            _ => return Err(io::Error::other("Unknown Amiibo settings operation")),
        }
        tag.last_write_date = tag_timestamp();
        tag.write_counter = tag.write_counter.saturating_add(1);
        if self.input_bin.is_some() {
            let cleared = [0; 216];
            let area = matches!(
                operation,
                AmiiboOperation::EraseGameData | AmiiboOperation::Format
            )
            .then_some(cleared.as_slice());
            let name = match operation {
                AmiiboOperation::NicknameAndOwner => Some(nickname.as_str()),
                AmiiboOperation::Format => Some(""),
                _ => None,
            };
            self.write_bin(area, name)?
                .ok_or_else(|| io::Error::other("Couldn't save Amiibo figure"))?;
        }
        self.save(&tag)?;
        self.application_bytes.clear();
        self.nickname.clear();
        Ok(())
    }
    pub fn uuid(&self, id: &str, random: bool) -> io::Result<Vec<u8>> {
        if random {
            return random_uuid();
        }
        let mut tag = self.load(id)?;
        if tag.tag_uuid.is_empty() {
            tag.tag_uuid = random_uuid()?;
            self.save(&tag)?;
        }
        Ok(tag.tag_uuid)
    }
    pub fn open_area(&mut self, id: &str, area: u32) -> io::Result<bool> {
        let tag = self.load(id)?;
        if !self.application_bytes.is_empty()
            || tag
                .application_areas
                .iter()
                .any(|a| a.application_area_id == area)
        {
            self.opened_area = area;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    pub fn get_area(&mut self, id: &str) -> io::Result<Vec<u8>> {
        if !self.application_bytes.is_empty() {
            return Ok(std::mem::take(&mut self.application_bytes));
        }
        Ok(self
            .load(id)?
            .application_areas
            .into_iter()
            .find(|a| a.application_area_id == self.opened_area)
            .map(|a| a.application_area)
            .unwrap_or_default())
    }
    pub fn create_area(&self, id: &str, area: u32, bytes: Vec<u8>) -> io::Result<bool> {
        let mut tag = self.load(id)?;
        if tag
            .application_areas
            .iter()
            .any(|a| a.application_area_id == area)
        {
            return Ok(false);
        }
        self.take_backup(id);
        tag.application_areas.push(ApplicationArea {
            application_area_id: area,
            application_area: bytes,
        });
        self.save(&tag)?;
        Ok(true)
    }
    pub fn set_area(&self, id: &str, bytes: Vec<u8>) -> io::Result<()> {
        self.take_backup(id);
        if self.input_bin.is_some() {
            // A failed bin write is logged without changing the successful guest result.
            self.write_bin(Some(&bytes), None)?;
            return Ok(());
        }
        let mut tag = self.load(id)?;
        if let Some(area) = tag
            .application_areas
            .iter_mut()
            .find(|a| a.application_area_id == self.opened_area)
        {
            area.application_area = bytes;
            self.save(&tag)?;
        }
        Ok(())
    }
    pub fn update_nickname(&self, id: &str, name: &str) -> io::Result<()> {
        let mut tag = self.load(id)?;
        self.take_backup(id);
        tag.nickname = Some(name.to_owned());
        if self.input_bin.is_some() {
            self.write_bin(None, Some(name))?;
            Ok(())
        } else {
            self.save(&tag)
        }
    }
    pub fn register_info(&mut self, id: &str, username: &str) -> io::Result<[u8; 0x100]> {
        let tag = self.load(id)?;
        let nickname = if self.nickname.is_empty() {
            tag.nickname.as_deref().unwrap_or("Player").to_owned()
        } else {
            std::mem::take(&mut self.nickname)
        };
        let bytes = nickname.as_bytes();
        if bytes.len() > 41 {
            return Err(io::Error::other(
                "amiibo nickname exceeds registration buffer",
            ));
        }
        let mut out = [0; 0x100];
        out[..0x58].copy_from_slice(&crate::application::mii::default_char_info(
            tag.owner_name.as_deref().unwrap_or(username),
        )?);
        put_date(&mut out[0x58..0x5c], parse_date(&tag.first_write_date)?);
        out[0x5c..0x5c + bytes.len()].copy_from_slice(bytes);
        Ok(out)
    }
    pub fn common_info(&self, id: &str) -> io::Result<[u8; 0x40]> {
        let tag = self.load(id)?;
        let mut out = [0; 0x40];
        put_date(&mut out[..4], parse_date(&tag.last_write_date)?);
        out[4..6].copy_from_slice(&tag.write_counter.to_le_bytes());
        out[6..8].copy_from_slice(&1u16.to_le_bytes());
        out[8..12].copy_from_slice(&216u32.to_le_bytes());
        Ok(out)
    }
    pub fn read_bin(&mut self, path: &Path) -> io::Result<String> {
        let bytes = read_figure(path)?;
        let keys = RetailKeys::from_bytes(&fs::read(&self.key_path)?)?;
        let data = keys.decrypt(&bytes)?;
        self.input_bin = Some(path.to_owned());
        self.application_bytes.clear();
        log_read_bin(&data);
        self.nickname = crypto::nickname(&data);
        if u16::from_le_bytes(data[264..266].try_into().unwrap()) > 0 {
            // Copy pages 76..127, leaving the last eight bytes zero.
            self.application_bytes.resize(216, 0);
            self.application_bytes[..208].copy_from_slice(&data[304..512]);
        }
        // Scanning does not save the metadata read from the tag.
        Ok(format!(
            "{}02",
            data[84..91]
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect::<String>()
        ))
    }
    fn write_bin(&self, area: Option<&[u8]>, name: Option<&str>) -> io::Result<Option<PathBuf>> {
        let path = self
            .input_bin
            .as_deref()
            .ok_or_else(|| io::Error::other("no input bin"))?;
        log::info!(target: "ServiceNfp", "SaveBinFile: Saving bin file.");
        let output_path = modified_path(path)?;
        let source = if output_path.is_file() {
            output_path.as_path()
        } else {
            path
        };
        let bytes = match read_figure(source) {
            Ok(bytes) => bytes,
            Err(error) => {
                log::error!(target: "ServiceNfp", "SaveBinFile: Error reading file: {error}");
                return Ok(None);
            }
        };
        if let Some(area) = area
            && area.len() != 216
        {
            log::error!(
                target: "ServiceNfp",
                "SaveBinFile: Invalid application data length. Expected 216 bytes."
            );
            return Ok(None);
        }
        let keys = RetailKeys::from_bytes(&fs::read(&self.key_path)?)?;
        let mut data = keys.decrypt(&bytes)?;
        if let Some(area) = area {
            data[304..520].copy_from_slice(area);
        }
        if let Some(name) = name {
            crypto::set_nickname(&mut data, name)?;
        }
        let output = keys.encrypt(data)?;
        if let Err(error) = atomic_write(&output_path, &output) {
            log::error!(target: "ServiceNfp", "SaveBinFile: Error saving file: {error}");
            return Ok(None);
        }
        log::info!(
            target: "ServiceNfp",
            "SaveBinFile: Modified Amiibo data saved to {}.",
            output_path.display()
        );
        Ok(Some(output_path))
    }
}
fn modified_path(path: &Path) -> io::Result<PathBuf> {
    let clean = PathBuf::from(path.as_os_str().to_string_lossy().replace("_modified", ""));
    let stem = clean
        .file_stem()
        .ok_or_else(|| io::Error::other("input bin has no filename"))?
        .to_string_lossy();
    Ok(clean.with_file_name(format!("{stem}_modified.bin")))
}
fn tag_timestamp() -> String {
    let now = Local::now().naive_local();
    format!(
        "{}.{:07}",
        now.format("%Y-%m-%dT%H:%M:%S"),
        now.nanosecond() / 100
    )
}
pub(super) fn read_figure(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(540);
    fs::File::open(path)?.take(541).read_to_end(&mut bytes)?;
    if !matches!(bytes.len(), 532 | 540) {
        return Err(io::Error::other("Invalid Amiibo figure size"));
    }
    Ok(bytes)
}
/// Log tag contents with dates formatted as month/day/year and 24-hour time.
fn log_read_bin(data: &[u8; 540]) {
    if !log::log_enabled!(target: "ServiceNfp", log::Level::Debug) {
        return;
    }
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02X}")).collect::<String>();
    let debug = |args: std::fmt::Arguments| log::debug!(target: "ServiceNfp", "{args}");
    debug(format_args!(
        "ReadBinFile: Data Full Length: {}",
        data.len()
    ));
    let uid = &data[..7];
    let bcc0 = uid[0] ^ uid[1] ^ uid[2] ^ 0x88;
    let bcc1 = uid[3] ^ uid[4] ^ uid[5] ^ uid[6];
    let dashed = uid
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join("-");
    debug(format_args!("LogDebugData: UID: {dashed}"));
    debug(format_args!(
        "LogDebugData: BCC0: 0x{bcc0:02X}, BCC1: 0x{bcc1:02X}"
    ));
    debug(format_args!("ReadBinFile: Page 0: UID and BCC0."));
    let internal_value = data[9];
    debug(format_args!(
        "ReadBinFile: Page 2: BCC1 + Internal Value 0x{internal_value:02X} (Expected 0x48)."
    ));
    let date = |offset: usize| {
        let tag = u16::from_le_bytes([data[offset], data[offset + 1]]);
        let (day, month, year) = (tag & 0x1f, (tag >> 5) & 0x0f, (tag >> 9) & 0x7f);
        NaiveDate::from_ymd_opt(2000 + i32::from(year), month.into(), day.into())
            .map(|date| date.and_time(chrono::NaiveTime::MIN))
            .unwrap_or_else(|| Local::now().naive_local())
            .format("%m/%d/%Y %H:%M:%S")
            .to_string()
    };
    let head = hex(&data[84..88]);
    let tail = format!("{}02", hex(&data[88..91]));
    let title_id = hex(&data[256..264]);
    debug(format_args!("LogFinalData: Title ID: 0x{title_id}"));
    debug(format_args!(
        "LogFinalData: Application Program ID: 0x{}",
        hex(&[0; 8])
    ));
    debug(format_args!("LogFinalData: Head: {head}"));
    debug(format_args!("LogFinalData: Tail: {tail}"));
    debug(format_args!("LogFinalData: Final ID: {head}{tail}"));
    debug(format_args!(
        "LogFinalData: Nickname: {}",
        crypto::nickname(data)
    ));
    debug(format_args!("LogFinalData: Init Date: {}", date(24)));
    debug(format_args!("LogFinalData: Write Date: {}", date(26)));
    debug(format_args!("LogFinalData: Settings: 0x{:04X}", 0));
    let write_counter = u16::from_le_bytes([data[264], data[265]]);
    debug(format_args!("LogFinalData: Write Counter: {write_counter}"));
    debug(format_args!(
        "LogFinalData: Length of Application Areas: 216"
    ));
}
fn random_uuid() -> io::Result<Vec<u8>> {
    let mut uuid = vec![0; 9];
    getrandom::getrandom(&mut uuid).map_err(io::Error::other)?;
    uuid[3] = 0x88 ^ uuid[0] ^ uuid[1] ^ uuid[2];
    uuid[8] = uuid[3] ^ uuid[4] ^ uuid[5] ^ uuid[6];
    Ok(uuid)
}
fn parse_date(date: &str) -> io::Result<NaiveDate> {
    NaiveDate::parse_from_str(date.get(..10).unwrap_or(date), "%Y-%m-%d").map_err(io::Error::other)
}
fn put_date(out: &mut [u8], date: NaiveDate) {
    out[..2].copy_from_slice(&(date.year() as u16).to_le_bytes());
    out[2] = date.month() as u8;
    out[3] = date.day() as u8;
}
