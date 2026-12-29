//! Host state shared by launch, reporting and maintenance callers.
use crate::{CatalogError, Result, selection};
use chrono::{DateTime, Local, NaiveDateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::{io, path::PathBuf, time::Duration};

/// A stored time without an offset.
const UNZONED_DATETIME: &str = "%Y-%m-%dT%H:%M:%S%.f";

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModSelection {
    pub name: Option<String>,
    pub path: String,
    pub enabled: bool,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Mods {
    mods: Vec<ModSelection>,
}

/// Timespan ticks are signed 100 ns units, as the metadata file stores them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplicationMetadata {
    pub title: Option<String>,
    pub favorite: bool,
    #[serde(rename = "timespan_played", with = "timespan")]
    pub played_ticks: i64,
    #[serde(rename = "last_played_utc")]
    #[serde(with = "datetime")]
    pub last_played: Option<String>,
    #[serde(rename = "time_played", skip_serializing_if = "is_zero")]
    legacy_played_seconds: f64,
    #[serde(rename = "last_played", skip_serializing_if = "Option::is_none")]
    legacy_last_played: Option<String>,
}
fn is_zero(value: &f64) -> bool {
    *value == 0.0
}
impl ApplicationMetadata {
    fn migrate(&mut self, culture: &str) -> Result<bool> {
        let mut changed = false;
        if self.played_ticks == 0 && self.legacy_played_seconds != 0.0 {
            let ticks = self.legacy_played_seconds * 10_000_000.0;
            if !ticks.is_finite() || ticks < i64::MIN as f64 || ticks > i64::MAX as f64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "stored play time in seconds is out of range",
                )
                .into());
            }
            // Fractional ticks are truncated toward zero.
            self.played_ticks = ticks as i64;
            self.legacy_played_seconds = 0.0;
            changed = true;
        }
        if self.last_played.is_none()
            && let Some(legacy) = self.legacy_last_played.as_deref()
            && let Some(parsed) = legacy_datetime(legacy, culture)
        {
            self.last_played = Some(parsed);
            self.legacy_last_played = None;
            changed = true;
        }
        Ok(changed)
    }
    /// When the application was last played, in microseconds since the Unix
    /// epoch; a time stored without an offset counts as UTC.
    pub fn last_played_micros(&self) -> Option<i64> {
        let value = self.last_played.as_deref()?;
        let time = DateTime::parse_from_rfc3339(value)
            .map(|time| time.with_timezone(&Utc))
            .or_else(|_| {
                NaiveDateTime::parse_from_str(value, UNZONED_DATETIME).map(|time| time.and_utc())
            })
            .ok()?;
        Some(time.timestamp_micros())
    }
    pub fn record_launch(&mut self, now: DateTime<Utc>) {
        self.last_played = Some(now.to_rfc3339_opts(SecondsFormat::AutoSi, true));
    }
    pub fn record_played(&mut self, now: DateTime<Utc>, active: Duration) -> Result<()> {
        let ticks = i64::try_from(active.as_nanos() / 100).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "play time exceeds the signed 64-bit tick range",
            )
        })?;
        self.played_ticks = self.played_ticks.checked_add(ticks).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "total play time exceeds the signed 64-bit tick range",
            )
        })?;
        self.record_launch(now);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ApplicationStore {
    games: PathBuf,
    legacy_culture: String,
}
impl ApplicationStore {
    pub fn new(games_directory: PathBuf) -> Self {
        Self {
            games: games_directory,
            legacy_culture: user_locale(LocaleCategory::Time),
        }
    }
    pub fn application_directory(&self, application_id: u64) -> PathBuf {
        self.games.join(format!("{application_id:016x}"))
    }
    pub fn mod_metadata_path(&self, application_id: u64) -> PathBuf {
        self.application_directory(application_id).join("mods.json")
    }
    pub fn mod_entries(&self, application_id: u64) -> Result<Vec<ModSelection>> {
        Ok(selection::read::<Mods>(&self.mod_metadata_path(application_id))?.mods)
    }
    pub fn save_mod_entries(&self, application_id: u64, entries: &[ModSelection]) -> Result<()> {
        selection::write(
            &self.mod_metadata_path(application_id),
            &Mods {
                mods: entries.to_vec(),
            },
        )
    }
    pub fn metadata(&self, application_id: u64) -> Result<ApplicationMetadata> {
        let path = self
            .application_directory(application_id)
            .join("gui/metadata.json");
        let absent = !path.is_file();
        let mut value = match selection::read::<ApplicationMetadata>(&path) {
            Ok(value) => value,
            Err(CatalogError::Json(_)) => {
                log::warn!(target: "Application", "LoadAndSaveMetaData: Failed to parse metadata json for {application_id:016x}. Loading defaults.");
                ApplicationMetadata::default()
            }
            Err(error) => return Err(error),
        };
        let migrated = value.migrate(&self.legacy_culture)?;
        if absent || migrated {
            self.save_metadata(application_id, &value)?;
        }
        Ok(value)
    }
    pub fn save_metadata(&self, application_id: u64, value: &ApplicationMetadata) -> Result<()> {
        selection::write(
            &self
                .application_directory(application_id)
                .join("gui/metadata.json"),
            value,
        )
    }
}

// Metadata files may hold a last-played time written as a culture-formatted UTC
// date without an offset. Such a value is read as an offsetless wall clock;
// adding a timezone would change what the stored value means.
fn legacy_datetime(value: &str, culture: &str) -> Option<String> {
    if let Ok(value) = DateTime::parse_from_rfc3339(value) {
        return Some(value.with_timezone(&Local).to_rfc3339());
    }
    if let Ok(value) = NaiveDateTime::parse_from_str(value, UNZONED_DATETIME) {
        return Some(value.format(UNZONED_DATETIME).to_string());
    }
    let value = value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_uppercase()
        .replace("P. M.", "PM")
        .replace("A. M.", "AM");
    let culture = culture.replace('_', "-").to_ascii_lowercase();
    let month_first = culture.is_empty()
        || culture == "c"
        || culture.starts_with("c.")
        || culture == "posix"
        || culture.starts_with("en-us")
        || culture.starts_with("en-ph");
    for separator in ['/', '-', '.'] {
        let date = if month_first {
            format!("%m{separator}%d{separator}%Y")
        } else {
            format!("%d{separator}%m{separator}%Y")
        };
        for time in ["%H:%M:%S", "%I:%M:%S %p"] {
            if let Ok(value) = NaiveDateTime::parse_from_str(&value, &format!("{date} {time}")) {
                return Some(value.format("%Y-%m-%dT%H:%M:%S").to_string());
            }
        }
    }
    None
}
/// What a locale is asked for; POSIX systems can set a locale per category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocaleCategory {
    Time,
    Collation,
}
/// The user's locale name for `category`: the POSIX locale variables
/// (for example `de_DE.UTF-8`), or the user default locale on Windows (for
/// example `de-DE`), which has one locale for every category. Empty when
/// none is set.
pub fn user_locale(
    #[cfg_attr(
        windows,
        expect(
            unused_variables,
            reason = "Windows uses one user-default locale for every category"
        )
    )]
    category: LocaleCategory,
) -> String {
    #[cfg(windows)]
    {
        windows_locale()
    }
    #[cfg(not(windows))]
    {
        let variable = match category {
            LocaleCategory::Time => "LC_TIME",
            LocaleCategory::Collation => "LC_COLLATE",
        };
        ["LC_ALL", variable, "LANG"]
            .into_iter()
            .find_map(|name| std::env::var(name).ok().filter(|s| !s.is_empty()))
            .unwrap_or_default()
    }
}
#[cfg(windows)]
fn windows_locale() -> String {
    use windows_sys::Win32::Globalization::GetUserDefaultLocaleName;
    let mut name = [0u16; 85];
    // SAFETY: name is a writable UTF-16 buffer of the length passed; the API
    // retains no pointer and includes the terminating NUL in its result.
    let length = unsafe { GetUserDefaultLocaleName(name.as_mut_ptr(), name.len() as i32) };
    if length > 0 {
        String::from_utf16_lossy(&name[..length as usize - 1])
    } else {
        String::new()
    }
}
mod datetime {
    use super::*;
    use serde::{Deserializer, Serializer};
    pub(super) fn serialize<S: Serializer>(
        value: &Option<String>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.serialize(serializer)
    }
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<String>, D::Error> {
        let value = Option::<String>::deserialize(deserializer)?;
        if let Some(value) = &value
            && DateTime::parse_from_rfc3339(value).is_err()
            && NaiveDateTime::parse_from_str(value, UNZONED_DATETIME).is_err()
        {
            return Err(serde::de::Error::custom("invalid DateTime"));
        }
        Ok(value)
    }
}

mod timespan {
    use serde::{Deserialize, Deserializer, Serializer};
    pub(super) fn serialize<S: Serializer>(ticks: &i64, serializer: S) -> Result<S::Ok, S::Error> {
        let absolute = ticks.unsigned_abs();
        let seconds = absolute / 10_000_000;
        let days = seconds / 86400;
        let sign = if *ticks < 0 { "-" } else { "" };
        let day = if days == 0 {
            String::new()
        } else {
            format!("{days}.")
        };
        let fraction = absolute % 10_000_000;
        let fraction = if fraction == 0 {
            String::new()
        } else {
            format!(".{fraction:07}")
        };
        serializer.serialize_str(&format!(
            "{sign}{day}{:02}:{:02}:{:02}{fraction}",
            seconds / 3600 % 24,
            seconds / 60 % 60,
            seconds % 60
        ))
    }
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
        let text = String::deserialize(deserializer)?;
        parse(&text).ok_or_else(|| serde::de::Error::custom("invalid TimeSpan"))
    }
    fn parse(text: &str) -> Option<i64> {
        let (negative, text) = text.strip_prefix('-').map_or((false, text), |s| (true, s));
        let mut parts = text.split(':');
        let first = parts.next()?;
        let minutes: u64 = parts.next()?.parse().ok()?;
        let seconds = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let (days, hours) = first.split_once('.').map_or(("0", first), |(d, h)| (d, h));
        let days: u64 = days.parse().ok()?;
        let hours: u64 = hours.parse().ok()?;
        let (seconds, fraction) = seconds.split_once('.').unwrap_or((seconds, ""));
        let seconds: u64 = seconds.parse().ok()?;
        if hours > 23
            || minutes > 59
            || seconds > 59
            || fraction.len() > 7
            || !fraction.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let fraction = if fraction.is_empty() {
            0
        } else {
            fraction
                .parse::<u64>()
                .ok()?
                .checked_mul(10u64.pow(7 - fraction.len() as u32))?
        };
        let ticks = days
            .checked_mul(86400)?
            .checked_add(hours * 3600 + minutes * 60 + seconds)?
            .checked_mul(10_000_000)?
            .checked_add(fraction)?;
        if negative && ticks == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            let ticks = i64::try_from(ticks).ok()?;
            Some(if negative { -ticks } else { ticks })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn root(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("jinnxd-state-{}-{name}", std::process::id()));
        drop(std::fs::remove_dir_all(&p));
        std::fs::create_dir_all(&p).unwrap();
        p
    }
    #[test]
    fn metadata_restarts_in_compatible_files() {
        let root = root("metadata");
        let store = ApplicationStore::new(root.clone());
        let dir = store.application_directory(0x100);
        std::fs::create_dir_all(dir.join("gui")).unwrap();
        std::fs::write(dir.join("gui/metadata.json"), br#"{"title":"Game","favorite":true,"time_played":1.25,"last_played":"2026-10-12T12:00:00Z"}"#).unwrap();
        let mut metadata = store.metadata(0x100).unwrap();
        assert_eq!(metadata.played_ticks, 12_500_000);
        let now = "2026-10-12T13:00:00Z".parse().unwrap();
        metadata
            .record_played(now, Duration::from_millis(750))
            .unwrap();
        store.save_metadata(0x100, &metadata).unwrap();
        let restarted = ApplicationStore::new(root.clone());
        assert_eq!(restarted.metadata(0x100).unwrap().played_ticks, 20_000_000);
        assert_eq!(
            restarted.metadata(0x100).unwrap().last_played,
            Some(now.to_rfc3339_opts(SecondsFormat::AutoSi, true))
        );
        assert!(restarted.metadata(0x100).unwrap().favorite);
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("gui/metadata.json")).unwrap()).unwrap();
        assert_eq!(json["timespan_played"], "00:00:02");
        assert!(json.get("time_played").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn metadata_defaults_preserve_mod_selection_errors() {
        let root = root("errors");
        let store = ApplicationStore::new(root.clone());
        store
            .save_metadata(1, &ApplicationMetadata::default())
            .unwrap();
        std::fs::write(
            store.application_directory(1).join("gui/metadata.json"),
            "bad",
        )
        .unwrap();
        assert_eq!(store.metadata(1).unwrap(), ApplicationMetadata::default());
        std::fs::write(store.mod_metadata_path(1), "bad").unwrap();
        assert!(store.mod_entries(1).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn legacy_dates_migrate_without_inventing_timezone() {
        let root = root("legacy");
        for (index, (culture, date)) in [
            ("", "10/12/2026 13:25:07"),
            ("en-US", "10/12/2026 1:25:07\u{202f}PM"),
            ("en-GB", "12/10/2026 13:25:07"),
            ("es-CL", "12-10-2026 1:25:07\u{202f}p.\u{00a0}m."),
            ("de-DE", "12.10.2026 13:25:07"),
            ("fr-FR", "12/10/2026 13:25:07"),
        ]
        .into_iter()
        .enumerate()
        {
            let id = index as u64;
            let store = ApplicationStore {
                games: root.clone(),
                legacy_culture: culture.into(),
            };
            let path = store.application_directory(id).join("gui/metadata.json");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(
                &path,
                serde_json::to_vec(
                    &serde_json::json!({"last_played": date, "time_played": 0.00000016}),
                )
                .unwrap(),
            )
            .unwrap();
            let migrated = store.metadata(id).unwrap();
            assert_eq!(migrated.played_ticks, 1);
            assert_eq!(migrated.last_played.as_deref(), Some("2026-10-12T13:25:07"));
            let restarted = ApplicationStore::new(root.clone()).metadata(id).unwrap();
            assert_eq!(restarted.last_played, migrated.last_played);
            assert_eq!(restarted.played_ticks, 1);
            let json: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert!(json.get("last_played").is_none());
            assert!(json.get("time_played").is_none());
        }
        let mut negative = ApplicationMetadata {
            legacy_played_seconds: -1.23456789,
            ..Default::default()
        };
        negative.migrate("").unwrap();
        assert_eq!(negative.played_ticks, -12_345_678);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn played_ticks_round_trip_through_metadata() {
        for ticks in [i64::MIN, -1, 0, 864_000_000_001, i64::MAX] {
            let value = ApplicationMetadata {
                played_ticks: ticks,
                ..Default::default()
            };
            let json = serde_json::to_vec(&value).unwrap();
            assert_eq!(
                serde_json::from_slice::<ApplicationMetadata>(&json)
                    .unwrap()
                    .played_ticks,
                ticks
            );
        }
    }
}
