//! The date and time games see: an offset from this computer's clock, or a
//! fixed start on every launch, shown and set in this computer's time zone.
use super::super::store::{Result, lookup};
use crate::config::{FIXED_START_TIME, MATCH_HOST_TIME, TIME_OFFSET};
use chrono::{
    DateTime, Datelike, Local, LocalResult, NaiveDate, SecondsFormat, TimeZone, Timelike,
};
use jinnxd_host::frontend::services::{ClockParts, SettingEditor};
use serde_json::Value as Json;

const SHOWN: &str = "%Y-%m-%d %H:%M:%S";

/// The Date and time field's value, display, help and editor at `now`
/// (Unix seconds), with the date Set clock staged, if any.
pub(super) struct Described {
    pub value: String,
    pub display: String,
    pub help: &'static str,
    pub editor: SettingEditor,
}
pub(super) fn follows_host(values: &Json) -> bool {
    lookup(values, MATCH_HOST_TIME).and_then(Json::as_bool) == Some(true)
}
/// The stored fixed start.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FixedStart {
    Off,
    /// Unix seconds.
    At(i64),
    /// Set to a value that is not an RFC 3339 time.
    Unreadable,
}
pub(super) fn fixed_start(values: &Json) -> FixedStart {
    match lookup(values, FIXED_START_TIME) {
        None | Some(Json::Null) => FixedStart::Off,
        Some(start) => start
            .as_str()
            .and_then(|start| DateTime::parse_from_rfc3339(start).ok())
            .map_or(FixedStart::Unreadable, |start| {
                FixedStart::At(start.timestamp())
            }),
    }
}
/// Date and time can be set: a fixed start replaces Use system time.
pub(super) fn editable(values: &Json) -> bool {
    fixed_start(values) != FixedStart::Off || !follows_host(values)
}
/// The instant Date and time shows at `now`, with `target` staged.
pub(super) fn shown_instant(values: &Json, target: Option<i64>, now: i64) -> Option<i64> {
    match fixed_start(values) {
        FixedStart::At(start) => return Some(target.unwrap_or(start)),
        // An unreadable start shows as invalid until a date is staged.
        FixedStart::Unreadable => return target,
        FixedStart::Off => {}
    }
    if follows_host(values) {
        return Some(now);
    }
    target.or_else(|| {
        lookup(values, TIME_OFFSET)
            .and_then(Json::as_i64)
            .and_then(|offset| now.checked_add(offset))
    })
}
/// The stored fixed start for `instant` (Unix seconds).
pub(super) fn fixed_value(instant: i64) -> Json {
    DateTime::from_timestamp(instant, 0).map_or(Json::Null, |start| {
        start.to_rfc3339_opts(SecondsFormat::Secs, true).into()
    })
}
pub(super) fn describe(values: &Json, global: bool, target: Option<i64>, now: i64) -> Described {
    let editable = editable(values);
    let fixed = fixed_start(values) != FixedStart::Off;
    let instant = shown_instant(values, target, now);
    let local = instant
        .and_then(|seconds| DateTime::from_timestamp(seconds, 0))
        .map(|time| time.with_timezone(&Local))
        .filter(|time| (1..=9999).contains(&time.year()));
    let help = match (global, editable, local.is_some()) {
        (false, _, _) => "Set in All games.",
        (true, false, _) => "Turn off Use system time to edit.",
        (true, true, false) => "Saved date is invalid. Set a new one.",
        (true, true, true) if fixed => "Games start at this date and time on every launch.",
        (true, true, true) => "Date and time reported to games.",
    };
    // An unreadable offset shows as invalid and edits from the present.
    let shown = local.unwrap_or_else(Local::now);
    Described {
        value: shown.format(SHOWN).to_string(),
        display: local.map_or_else(
            || "Invalid date".into(),
            |time| time.format(SHOWN).to_string(),
        ),
        help,
        editor: if global && editable {
            SettingEditor::Clock {
                parts: ClockParts([
                    shown.year() as u32,
                    shown.month(),
                    shown.day(),
                    shown.hour(),
                    shown.minute(),
                    shown.second(),
                ]),
                valid: local.is_some(),
            }
        } else {
            SettingEditor::Fixed
        },
    }
}
/// The instant (Unix seconds) `parts` name in this computer's time zone. A
/// local time that occurs twice is read as standard time, the later instant.
pub(super) fn target(parts: ClockParts) -> Result<i64> {
    let [year, month, day, hour, minute, second] = parts.0;
    let local = NaiveDate::from_ymd_opt(year as i32, month, day)
        .filter(|_| (1..=9999).contains(&year))
        .and_then(|date| date.and_hms_opt(hour, minute, second))
        .ok_or("Enter a valid date and time, with a year from 1 to 9999.")?;
    match Local.from_local_datetime(&local) {
        LocalResult::Single(time) => Ok(time.timestamp()),
        LocalResult::Ambiguous(earlier, later) => Ok(earlier.timestamp().max(later.timestamp())),
        LocalResult::None => Err("That time is skipped by daylight saving.".into()),
    }
}
