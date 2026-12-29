use super::{Dlc, basename};
use std::collections::{BTreeMap, BTreeSet};

fn separator(c: char) -> bool {
    c.is_whitespace() || "-_.,:;·–—()".contains(c)
}
fn metadata_tag(tag: &str) -> bool {
    let tag = tag.trim();
    tag.len() == 16 && tag.bytes().all(|b| b.is_ascii_hexdigit())
        || tag
            .strip_prefix(['v', 'V'])
            .is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
        || matches!(
            tag.to_ascii_uppercase().as_str(),
            "US" | "USA"
                | "EU"
                | "EUR"
                | "JP"
                | "JPN"
                | "UK"
                | "KR"
                | "KOR"
                | "CN"
                | "CHN"
                | "HK"
                | "TW"
                | "AU"
                | "AUS"
                | "ASIA"
                | "WORLD"
                | "GLOBAL"
        )
}
fn strip_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let mut chars = text.char_indices().peekable();
    for wanted in prefix.chars().filter(|c| c.is_alphanumeric()) {
        let (_, actual) = chars.find(|(_, c)| c.is_alphanumeric())?;
        if actual.to_uppercase().to_string() != wanted.to_uppercase().to_string() {
            return None;
        }
    }
    let at = chars.peek().map_or(text.len(), |(at, _)| *at);
    if chars.peek().is_some_and(|(_, c)| c.is_alphanumeric()) {
        return None;
    }
    let rest = text[at..].trim_matches(separator);
    (!rest.is_empty()).then_some(rest)
}
pub(super) fn dlc_name(path: &str) -> String {
    let file = basename(path);
    let game = file
        .find('[')
        .map(|at| file[..at].trim_matches(separator))
        .unwrap_or("");
    let mut remaining = file.as_str();
    let mut kept = String::new();
    while let Some(start) = remaining.find('[') {
        kept.push_str(&remaining[..start]);
        let tail = &remaining[start + 1..];
        let Some(end) = tail.find(']') else {
            kept.push_str(&remaining[start..]);
            remaining = "";
            break;
        };
        kept.push(' ');
        if !metadata_tag(&tail[..end]) {
            kept.push_str(&tail[..end]);
            kept.push(' ');
        }
        remaining = &tail[end + 1..];
    }
    kept.push_str(remaining);
    let name = kept.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut name = name.trim_matches(separator);
    if !game.is_empty() {
        while let Some(rest) = strip_prefix(name, game) {
            name = rest;
        }
    }
    if name.is_empty() {
        file.trim().into()
    } else {
        name.into()
    }
}
pub(super) fn distinct_dlc_names(dlc: &mut [Dlc]) {
    let mut titles: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for item in dlc.iter() {
        titles
            .entry(item.name.to_lowercase())
            .or_default()
            .insert(item.title);
    }
    for item in dlc {
        if titles[&item.name.to_lowercase()].len() > 1 {
            item.name = format!("{} · DLC {}", item.name, item.title & 0xfff);
        }
    }
}
