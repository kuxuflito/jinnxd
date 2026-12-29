//! Profile file format and validation before loading account state.
use base64ct::{Base64, Encoding};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error, IgnoredAny, MapAccess, Visitor},
};
use serde_json::Value;

#[derive(Clone, Serialize)]
pub(super) struct SavedProfile {
    pub(super) user_id: Option<String>,
    pub name: Option<String>,
    #[serde(with = "image")]
    pub image: Option<Vec<u8>>,
    pub last_modified_timestamp: i64,
    pub account_state: String,
    pub online_play_state: String,
}
/// Absent account and online states default to `Closed` when saved again.
impl Default for SavedProfile {
    fn default() -> Self {
        Self {
            user_id: None,
            name: None,
            image: None,
            last_modified_timestamp: 0,
            account_state: "Closed".into(),
            online_play_state: "Closed".into(),
        }
    }
}
#[derive(Clone, Default, Serialize)]
pub(super) struct SavedAccounts {
    pub profiles: Option<Vec<SavedProfile>>,
    pub last_opened: Option<String>,
}
fn state<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    match Value::deserialize(d)? {
        Value::String(s) if valid_state(&s) => Ok(s),
        Value::Number(n) if n.as_i64().is_some_and(|v| i32::try_from(v).is_ok()) => {
            Ok(n.to_string())
        }
        _ => Err(D::Error::custom("invalid account state")),
    }
}
fn valid_state(value: &str) -> bool {
    let value = value.trim();
    let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return value.parse::<i32>().is_ok();
    }
    let mut rest = value;
    loop {
        let (name, next) = if let Some((name, next)) = rest.split_once(',') {
            (name.trim_end(), next.trim_start())
        } else {
            (rest, "")
        };
        if !(name.eq_ignore_ascii_case("open") || name.eq_ignore_ascii_case("closed")) {
            return false;
        }
        if next.is_empty() {
            return true;
        }
        rest = next;
    }
}
struct State(String);
impl<'de> Deserialize<'de> for State {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        state(d).map(Self)
    }
}
impl<'de> Deserialize<'de> for SavedProfile {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ProfileVisitor;
        impl<'de> Visitor<'de> for ProfileVisitor {
            type Value = SavedProfile;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a profile object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut p = SavedProfile::default();
                // Validate each occurrence before replacing the preceding value.
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "user_id" => p.user_id = map.next_value()?,
                        "name" => p.name = map.next_value()?,
                        "image" => {
                            p.image = map
                                .next_value::<Option<String>>()?
                                .map(|s| Base64::decode_vec(&s).map_err(M::Error::custom))
                                .transpose()?
                        }
                        "last_modified_timestamp" => {
                            p.last_modified_timestamp = map.next_value()?
                        }
                        "account_state" => p.account_state = map.next_value::<State>()?.0,
                        "online_play_state" => p.online_play_state = map.next_value::<State>()?.0,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(p)
            }
        }
        d.deserialize_map(ProfileVisitor)
    }
}
impl<'de> Deserialize<'de> for SavedAccounts {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct AccountsVisitor;
        impl<'de> Visitor<'de> for AccountsVisitor {
            type Value = SavedAccounts;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an accounts object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut p = SavedAccounts::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "profiles" => p.profiles = map.next_value()?,
                        "last_opened" => p.last_opened = map.next_value()?,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(p)
            }
        }
        d.deserialize_map(AccountsVisitor)
    }
}

mod image {
    use super::*;
    pub fn serialize<S: Serializer>(v: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().map(|b| Base64::encode_string(b)).serialize(s)
    }
}
/// Reads UTF-8 with an optional BOM, comments and trailing commas.
pub(super) fn load(bytes: &[u8]) -> Result<SavedAccounts, ()> {
    let mut bytes = bytes
        .strip_prefix(&[0xef, 0xbb, 0xbf])
        .unwrap_or(bytes)
        .to_vec();
    let mut string = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        if string {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                string = false;
            }
            i += 1;
        } else if bytes[i] == b'"' {
            string = true;
            i += 1;
        } else if bytes.get(i..i + 2) == Some(b"//") {
            while i < bytes.len() && !matches!(bytes[i], b'\r' | b'\n') {
                bytes[i] = b' ';
                i += 1;
            }
        } else if bytes.get(i..i + 2) == Some(b"/*") {
            bytes[i..i + 2].fill(b' ');
            i += 2;
            while bytes.get(i..i + 2) != Some(b"*/") {
                if i >= bytes.len() {
                    return Err(());
                }
                if !matches!(bytes[i], b'\r' | b'\n') {
                    bytes[i] = b' ';
                }
                i += 1;
            }
            bytes[i..i + 2].fill(b' ');
            i += 2;
        } else {
            i += 1;
        }
    }
    string = false;
    escaped = false;
    for i in 0..bytes.len() {
        if string {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                string = false;
            }
        } else if bytes[i] == b'"' {
            string = true;
        } else if bytes[i] == b','
            && bytes[i + 1..]
                .iter()
                .find(|b| !b.is_ascii_whitespace())
                .is_some_and(|b| matches!(b, b']' | b'}'))
        {
            bytes[i] = b' ';
        }
    }
    serde_json::from_slice(&bytes).map_err(|_| ())
}
