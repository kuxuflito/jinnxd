//! The markup around the library's tiles: the lists, the row's hints, and the selected game's
//! card with what each button does. The menu and the details show the same facts.
use super::{
    Library,
    lists::{List, initial},
};
use crate::frontend::services::Preparation;
use crate::ui::{
    Entry, TitleFacts,
    hints::Device,
    input::Action,
    markup::{ActionIcon, push_escaped},
    sheets::prep,
};
use chrono::{DateTime, Local, NaiveDate};
use jinnxd_content::GuestTarget;
use std::fmt::Write;

/// The most lines of mods on the card; with more mods, the last line counts the rest.
const MOD_LINES: usize = 4;

/// Something the player can do here, with its icon and, where the icon alone is not enough,
/// its label.
#[derive(Clone, Copy, Debug)]
pub(in crate::ui) struct Cue {
    pub(in crate::ui) action: Action,
    pub(in crate::ui) icon: Option<ActionIcon>,
    pub(in crate::ui) label: Option<&'static str>,
    /// The icon has the colour of a favorite's star.
    pub(in crate::ui) gold: bool,
}

/// The game's name, or its title ID when the catalog has no name.
pub(in crate::ui) fn display_name(entry: &Entry) -> String {
    if entry.name.trim().is_empty() {
        format!("{:016x}", entry.application_id)
    } else {
        entry.name.clone()
    }
}

/// Writes the name: what comes before its first colon on a line of its own, and the rest as
/// the title, which scrolls on the card when it is too wide and wraps in the details.
pub(in crate::ui) fn write_name(out: &mut String, entry: &Entry, title_class: &str) {
    let name = display_name(entry);
    let (series, title) = match name.split_once(": ") {
        Some((series, title)) if !title.trim().is_empty() => (Some(series), title),
        _ => (None, name.as_str()),
    };
    if let Some(series) = series {
        out.push_str("<p class=\"series\">");
        push_escaped(out, series);
        out.push_str("</p>");
    }
    write!(out, "<h1 class=\"{title_class}\"><span class=\"marquee\">").expect("String formatting");
    push_escaped(out, title);
    out.push_str("</span></h1>");
}

/// Writes how long and when the game was last played.
pub(in crate::ui) fn write_played(out: &mut String, facts: &TitleFacts) {
    out.push_str("<div class=\"played\">");
    ActionIcon::Clock.write(out, "played-icon");
    let last = facts.last_played.and_then(DateTime::from_timestamp_micros);
    if facts.played_seconds == 0 && last.is_none() {
        out.push_str("<span>Never played</span></div>");
        return;
    }
    let (hours, minutes) = (
        facts.played_seconds / 3600,
        facts.played_seconds % 3600 / 60,
    );
    out.push_str("<span>");
    match (hours, minutes) {
        (0, 0) => out.push_str("Under a minute"),
        (0, _) => write!(out, "{minutes} min").expect("String formatting"),
        _ => write!(out, "{hours} h").expect("String formatting"),
    }
    out.push_str("</span>");
    if let Some(last) = last {
        let day = last.with_timezone(&Local).date_naive();
        write!(
            out,
            "<span class=\"last-played\">{}</span>",
            day_name(day, Local::now().date_naive())
        )
        .expect("String formatting");
    }
    out.push_str("</div>");
}
fn day_name(day: NaiveDate, today: NaiveDate) -> String {
    match today.signed_duration_since(day).num_days() {
        0 => "Today".into(),
        1 => "Yesterday".into(),
        _ => day.format("%-d %b %Y").to_string(),
    }
}

/// Writes the lists' names over each other, the shown one with its label.
pub(in crate::ui) fn write_lists(out: &mut String, library: &Library, device: Device) {
    let step = |out: &mut String, icon: ActionIcon| {
        if device != Device::Touch {
            icon.write(out, "list-step");
        }
    };
    step(out, ActionIcon::Up);
    for &list in List::ALL {
        let icon = match list {
            List::Recent => ActionIcon::Clock,
            List::Favorites => ActionIcon::Favorite,
            List::Names => ActionIcon::Letters,
        };
        out.push_str("<div class=\"button list\">");
        if list == library.list() {
            icon.write_tinted(out, "list-icon", library.selected_highlight());
            write!(out, "<span>{}</span>", list.label()).expect("String formatting");
        } else {
            icon.write(out, "list-icon");
        }
        out.push_str("</div>");
    }
    step(out, ActionIcon::Down);
}

/// Writes the buttons of the row: a page at either side that has more games, and the letters
/// over the selected tile in the list by name.
pub(in crate::ui) fn write_row_hints(out: &mut String, library: &Library, device: Device) {
    if device != Device::Touch {
        for (action, class) in page_buttons(library) {
            write!(out, "<div class=\"button edge {class}\">").expect("String formatting");
            device.write_button(out, action);
            out.push_str("</div>");
        }
    }
    if library.list() == List::Names
        && let Some(entry) = library.selected_entry()
    {
        out.push_str("<div class=\"initial\">");
        device.write_button(out, Action::PreviousLetter);
        out.push_str("<span class=\"initial-letter\">");
        push_escaped(out, &initial(&entry.name));
        out.push_str("</span>");
        device.write_button(out, Action::NextLetter);
        out.push_str("</div>");
    }
}
/// The page buttons `write_row_hints` writes, in order, each with its side.
pub(in crate::ui) fn page_buttons(
    library: &Library,
) -> impl Iterator<Item = (Action, &'static str)> {
    let [before, after] = library.continues();
    [
        before.then_some((Action::PreviousPage, "before")),
        after.then_some((Action::NextPage, "after")),
    ]
    .into_iter()
    .flatten()
}

/// Writes the selected game's card.
pub(in crate::ui) fn write_card(
    out: &mut String,
    library: &Library,
    preparation: &Preparation,
    entry: &Entry,
) {
    let facts = &entry.facts;
    out.push_str("<div class=\"card-info\"><div class=\"card-name\">");
    write_name(out, entry, "game-title");
    out.push_str("<div class=\"card-line\">");
    write_played(out, facts);
    write_tags(out, library, entry);
    out.push_str("</div></div>");
    write_mods(out, &facts.mods);
    out.push_str("<div class=\"card-column card-options\"><div class=\"state-icons\">");
    mode_icon(facts).write(out, "");
    for badge in library.driver_badges(entry) {
        badge.write_icon(out);
    }
    prep::write_state_icon(out, preparation, entry);
    out.push_str("</div><div class=\"card-words\">");
    if !entry.display_version.is_empty() {
        out.push_str("<span>v");
        push_escaped(out, &entry.display_version);
        out.push_str("</span>");
    }
    if facts.dlc > 0 {
        write!(out, "<span>{} DLC</span>", facts.dlc).expect("String formatting");
    }
    if facts.cheats > 0 {
        let noun = if facts.cheats == 1 { "cheat" } else { "cheats" };
        write!(out, "<span>{} {noun}</span>", facts.cheats).expect("String formatting");
    }
    out.push_str("</div></div></div>");
}
/// The icon of the console mode the game starts in.
pub(in crate::ui) fn mode_icon(facts: &TitleFacts) -> ActionIcon {
    if facts.docked {
        ActionIcon::Docked
    } else {
        ActionIcon::Handheld
    }
}
fn write_tags(out: &mut String, library: &Library, entry: &Entry) {
    let sync = library.release_sync(entry);
    let tags = [
        (entry.target == GuestTarget::Nx2).then_some(("tag-console", "Switch 2")),
        library
            .needs_download(&entry.path)
            .then_some(("", "Server only")),
        sync.is_some_and(|sync| sync.pending)
            .then_some(("tag-warning", "Sync pending")),
        sync.is_some_and(|sync| sync.conflict)
            .then_some(("tag-conflict", "Save conflict")),
    ];
    for (class, text) in tags.into_iter().flatten() {
        write!(out, "<span class=\"tag {class}\">{text}</span>").expect("String formatting");
    }
}
fn write_mods(out: &mut String, mods: &[String]) {
    if mods.is_empty() {
        return;
    }
    out.push_str("<div class=\"card-column card-mods\">");
    ActionIcon::Mods.write(out, "mods-icon");
    out.push_str("<div class=\"mods-names\">");
    let named = if mods.len() > MOD_LINES {
        MOD_LINES - 1
    } else {
        mods.len()
    };
    for name in &mods[..named] {
        out.push_str("<p>");
        push_escaped(out, name);
        out.push_str("</p>");
    }
    if named < mods.len() {
        write!(out, "<p class=\"mods-more\">+{}</p>", mods.len() - named)
            .expect("String formatting");
    }
    out.push_str("</div></div>");
}

/// Writes the buttons under the card and, with games, the selected one's number.
pub(in crate::ui) fn write_cues(
    out: &mut String,
    cues: &[Cue],
    device: Device,
    place: Option<(usize, usize)>,
) {
    out.push_str("<div class=\"cues\">");
    for cue in cues {
        out.push_str("<div class=\"button cue\">");
        device.write_button(out, cue.action);
        if let Some(icon) = cue.icon {
            icon.write(
                out,
                if cue.gold {
                    "cue-icon gold"
                } else {
                    "cue-icon"
                },
            );
        }
        if let Some(label) = cue.label {
            write!(out, "<span class=\"cue-label\">{label}</span>").expect("String formatting");
        }
        out.push_str("</div>");
    }
    if let Some((place, games)) = place {
        write!(
            out,
            "<span class=\"cue-place\">{} / {games}</span>",
            place + 1
        )
        .expect("String formatting");
    }
    out.push_str("</div>");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_days_have_names_and_others_their_date() {
        let day = |day| NaiveDate::from_ymd_opt(2026, 3, day).unwrap();
        assert_eq!(day_name(day(1), day(1)), "Today");
        assert_eq!(
            day_name(NaiveDate::from_ymd_opt(2026, 2, 28).unwrap(), day(1)),
            "Yesterday"
        );
        let older = day_name(day(1), day(3));
        assert!(older.contains("2026"), "{older}");
        // A clock set back since then must not call it today.
        assert!(day_name(day(3), day(1)).contains("2026"));
    }
}
