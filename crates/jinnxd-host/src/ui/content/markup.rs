use super::{
    Content, GameContentDocument, GameContentPage, Question,
    cells::{self, Kind},
};
use crate::{
    frontend::services::{
        CheatFileState, ContentDocument, ModsDocument, RepositoryMod, RepositoryState,
    },
    ui::markup::push_escaped,
};
use std::fmt::Write;

fn escaped(text: &str) -> String {
    let mut out = String::new();
    push_escaped(&mut out, text);
    out
}
fn name(text: &str) -> String {
    format!("<span class=\"content-name\">{}</span>", escaped(text))
}
fn toggle(text: &str, enabled: bool) -> String {
    format!(
        "{}<span class=\"value\">{}</span>",
        name(text),
        if enabled { "On" } else { "Off" }
    )
}

const CHECK: &str = "<svg class=\"content-check\" src=\"icons/check.svg\" />";

/// A choice row's body: `label`, with a check when `active`.
fn choice(label: &str, active: bool) -> String {
    name(label) + if active { CHECK } else { "" }
}

/// A repository mod's authors, licence, version and limits, in one line.
fn facts(item: &RepositoryMod) -> String {
    let mut facts = vec![format!("By {}. {} licence.", item.authors, item.licence)];
    facts.push(match &item.installed {
        None => format!("Version {}. Turning it on installs it.", item.version),
        Some(version) if *version == item.version => format!("Version {version} installed."),
        Some(version) => format!("Version {version} installed, {} available.", item.version),
    });
    if !item.conflicts.is_empty() {
        facts.push(format!(
            "Turning it on turns off {}.",
            item.conflicts.join(", ")
        ));
    }
    if item.host_driver_only {
        facts.push("Works with the host driver only.".into());
    }
    facts.join(" ")
}

struct Controls<'a> {
    content: &'a Content,
    out: &'a mut String,
}
impl Controls<'_> {
    fn row(&mut self, kind: Kind, key: &str, classes: &str, body: &str) {
        let index = self
            .content
            .cells
            .iter()
            .position(|cell| cell.kind == kind && cell.key == key)
            .expect("rendered control belongs to the page");
        if self.content.confirmation.is_some() {
            write!(
                self.out,
                "<div class=\"scenery {classes}{}\">{body}</div>",
                if index == self.content.selected {
                    " selected"
                } else {
                    ""
                }
            )
            .expect("String formatting");
        } else {
            write!(self.out, "<div class=\"control {classes} scroll-row\" data-nav-index=\"{index}\">{body}</div>").expect("String formatting");
        }
    }

    fn pair(&mut self, on: Kind, off: Kind, prefix: &str) {
        self.out.push_str("<div class=\"content-pair\">");
        self.row(on, "", &format!("{prefix}-all-on"), &name("All on"));
        self.row(off, "", &format!("{prefix}-all-off"), &name("All off"));
        self.out.push_str("</div>");
    }

    fn unreadable(&mut self, classes: &str, label: &str, reason: &str) {
        write!(self.out, "<div class=\"content-row {classes}\">{}<span class=\"unreadable-value\">{}</span></div>", name(label), escaped(reason)).expect("String formatting");
    }

    fn updates(&mut self, document: &ContentDocument) {
        self.out.push_str("<div class=\"content-sections\"><div class=\"content-section\"><p class=\"eyebrow\">Update</p><div class=\"content-list\">");
        let active = document.active.is_none();
        self.row(
            Kind::NoUpdate,
            "",
            if active {
                "content-no-update active"
            } else {
                "content-no-update"
            },
            &(name("No update") + if active { CHECK } else { "" }),
        );
        for update in &document.updates {
            if update.unreadable {
                self.unreadable(
                    "content-update unreadable",
                    &update.version,
                    "Couldn't read file.",
                );
            } else {
                let active = document.active.as_ref() == Some(&update.key);
                self.row(
                    Kind::Update,
                    &update.key,
                    if active {
                        "content-update active"
                    } else {
                        "content-update"
                    },
                    &(name(&update.version) + if active { CHECK } else { "" }),
                );
            }
        }
        self.row(Kind::UpdateAdd, "", "content-add", &name("Add file"));
        self.out.push_str("</div></div><div class=\"content-section\"><p class=\"eyebrow\">DLC</p><div class=\"content-list\">");
        for dlc in &document.dlc {
            if dlc.unreadable {
                self.unreadable("content-dlc unreadable", &dlc.name, "Couldn't read file.");
            } else {
                self.row(
                    Kind::Dlc,
                    &dlc.key,
                    if dlc.enabled {
                        "content-dlc on"
                    } else {
                        "content-dlc off"
                    },
                    &toggle(&dlc.name, dlc.enabled),
                );
            }
        }
        if document.dlc.iter().any(|dlc| !dlc.unreadable) {
            self.pair(Kind::DlcOn, Kind::DlcOff, "content");
        }
        self.row(Kind::DlcAdd, "", "content-add", &name("Add file"));
        self.out.push_str("</div></div></div>");
    }

    /// The repository's rows at the top of the mods list: its state, its categories with a card
    /// per mod, the mods for other versions and Refresh, then the heading of the mods added by
    /// hand when there are any.
    fn repository(&mut self, document: &ModsDocument) {
        let repository = &document.repository;
        if repository.state == RepositoryState::Off {
            return;
        }
        match &repository.state {
            RepositoryState::OutOfDate => {
                self.note("Couldn't read the mod repository. The list may be out of date.")
            }
            RepositoryState::Unavailable(reason) => self.note(reason),
            RepositoryState::Current if repository.categories.is_empty() => {
                self.note("The repository has no mods for this version of the game.")
            }
            _ => {}
        }
        for category in &repository.categories {
            write!(
                self.out,
                "<p class=\"mods-category\">{}",
                escaped(&category.name)
            )
            .expect("String formatting");
            if category.exclusive && category.mods.len() > 1 {
                self.out
                    .push_str("<span class=\"mods-category-rule\">One mod at a time</span>");
            }
            self.out.push_str("</p>");
            for item in &category.mods {
                self.repository_mod(item);
            }
        }
        if !repository.other_versions.is_empty() {
            self.out
                .push_str("<p class=\"mods-category\">For other versions of the game</p>");
            for name in &repository.other_versions {
                self.note(name);
            }
        }
        self.row(
            Kind::RepositoryRefresh,
            "",
            "mods-refresh",
            &name("Refresh"),
        );
        if !document.mods.is_empty() {
            self.out
                .push_str("<p class=\"mods-category\">Added by hand</p>");
        }
    }

    /// A repository mod as one card: its name and state, its description, its choices (Off, then
    /// On or each variant) and its Update and Remove actions.
    fn repository_mod(&mut self, item: &RepositoryMod) {
        let chosen = item.options.iter().find(|option| option.enabled);
        let state = match (chosen, &item.installed) {
            (Some(option), _) if option.variant.is_some() => escaped(&option.name),
            (Some(_), _) => "On".to_owned(),
            (None, None) => "Not installed".to_owned(),
            (None, Some(_)) => "Off".to_owned(),
        };
        write!(
            self.out,
            "<div class=\"mods-card{}\"><div class=\"mods-card-head\"><span class=\"mods-card-name\">{}</span><span class=\"mods-card-state\">{state}</span></div>",
            if chosen.is_some() { " on" } else { "" },
            escaped(&item.name)
        )
        .expect("String formatting");
        write!(
            self.out,
            "<p class=\"mods-details\">{}</p><p class=\"mods-facts\">{}</p>",
            escaped(&item.summary),
            escaped(&facts(item))
        )
        .expect("String formatting");
        self.row(
            Kind::ModOff,
            &item.id,
            "mods-choice",
            &choice("Off", chosen.is_none()),
        );
        for option in &item.options {
            let label = match option.variant {
                Some(_) => option.name.as_str(),
                None => "On",
            };
            self.row(
                Kind::ModOption,
                &cells::option_key(&item.id, option.variant.as_deref()),
                "mods-choice",
                &choice(label, option.enabled),
            );
        }
        let (update, remove) = cells::mod_actions(item);
        if update || remove {
            self.out.push_str("<div class=\"content-pair\">");
            if update {
                self.row(Kind::ModUpdate, &item.id, "mods-update", &name("Update"));
            }
            if remove {
                self.row(Kind::ModRemove, &item.id, "mods-remove", &name("Remove"));
            }
            self.out.push_str("</div>");
        }
        self.out.push_str("</div>");
    }

    fn note(&mut self, text: &str) {
        write!(self.out, "<p class=\"mods-note\">{}</p>", escaped(text))
            .expect("String formatting");
    }

    fn mods(&mut self, document: &ModsDocument) {
        self.out.push_str("<div class=\"content-sections\">");
        if !document.live {
            self.out.push_str("<div class=\"content-section mods-section\"><p class=\"eyebrow\">Mods</p><div class=\"content-list\">");
            self.repository(document);
            for item in &document.mods {
                let classes = format!(
                    "mods-mod {}{}",
                    if item.enabled { "on" } else { "off" },
                    if item.deletable { " deletable" } else { "" }
                );
                self.row(
                    Kind::Mod,
                    &item.key,
                    &classes,
                    &toggle(&item.name, item.enabled),
                );
            }
            if !document.mods.is_empty() {
                self.pair(Kind::ModsOn, Kind::ModsOff, "mods");
            }
            self.row(Kind::ModsAdd, "", "mods-add", &name("Add mod"));
            self.out.push_str("</div></div>");
        }
        self.out
            .push_str("<div class=\"content-section mods-section\">");
        if !document.live {
            self.out.push_str("<p class=\"eyebrow\">Cheats</p>");
        }
        self.out.push_str("<div class=\"content-list\">");
        self.cheats(document);
        self.out.push_str("</div></div></div>");
    }

    fn cheats(&mut self, document: &ModsDocument) {
        let entries = cells::cheat_entries(document);
        let mut labelled = None;
        for entry in &entries {
            let group = entry.group as *const _;
            if labelled != Some(group) {
                labelled = Some(group);
                if !entry.group.name.is_empty() {
                    write!(
                        self.out,
                        "<p class=\"mods-group{}\">{}</p>",
                        if entry.group.mod_enabled { "" } else { " off" },
                        escaped(&entry.group.name)
                    )
                    .expect("String formatting");
                }
            }
            match entry.cheat {
                None => {
                    let other = entry.file.state == CheatFileState::OtherVersion;
                    self.unreadable(
                        if other {
                            "mods-file other-version"
                        } else {
                            "mods-file unreadable"
                        },
                        &entry.file.name,
                        if other {
                            "Other version"
                        } else {
                            "Couldn't read file."
                        },
                    );
                }
                Some(cheat) if !entry.group.mod_enabled => {
                    write!(
                        self.out,
                        "<div class=\"content-row mods-cheat dimmed {}\">{}</div>",
                        if cheat.enabled { "on" } else { "off" },
                        toggle(&cheat.name, cheat.enabled)
                    )
                    .expect("String formatting");
                }
                Some(cheat) => self.row(
                    Kind::Cheat,
                    &entry.id,
                    if cheat.enabled {
                        "mods-cheat on"
                    } else {
                        "mods-cheat off"
                    },
                    &toggle(&cheat.name, cheat.enabled),
                ),
            }
        }
        if self
            .content
            .cells
            .iter()
            .any(|cell| cell.kind == Kind::CheatsOn)
        {
            self.pair(Kind::CheatsOn, Kind::CheatsOff, "cheats");
        }
        if self
            .content
            .cells
            .first()
            .is_some_and(|cell| cell.kind == Kind::Empty)
            && self.content.confirmation.is_none()
        {
            self.row(
                Kind::Empty,
                "",
                "online-state mods-empty",
                if entries.is_empty() {
                    "<span>No cheats.</span>"
                } else {
                    ""
                },
            );
        }
    }
}

pub(super) fn render(content: &Content, out: &mut String, running: Option<u64>) {
    let live = content.page == GameContentPage::LiveCheats;
    let mods = content.page != GameContentPage::Updates;
    let note = !live
        && running.is_some_and(|title| title & !0x1fff == content.entry.application_id & !0x1fff);
    write!(
        out,
        "<div class=\"sheet content-page{}{}{}{}\"><h1>{}</h1><p class=\"subtitle\">{}</p>",
        if mods { " mods-page" } else { "" },
        if live { " mods-live" } else { "" },
        if note { " with-note" } else { "" },
        if content.confirmation.is_some() {
            " covered"
        } else {
            ""
        },
        match content.page {
            GameContentPage::Updates => "Updates and DLC",
            GameContentPage::Mods => "Mods and cheats",
            GameContentPage::LiveCheats => "Cheats",
        },
        escaped(&content.entry.name)
    )
    .expect("String formatting");
    if note {
        out.push_str("<p class=\"applies-next-launch\">Applies next launch</p>");
    }
    let mut controls = Controls { content, out };
    match &content.document {
        Some(GameContentDocument::Updates(document)) => controls.updates(document),
        Some(GameContentDocument::Mods(document)) => controls.mods(document),
        _ => {}
    }
    if let Some(error) = &content.error {
        write!(
            out,
            "<p class=\"operation-error content-error\">{}</p>",
            escaped(error)
        )
        .expect("String formatting");
    }
    if content.confirmation.is_none() {
        hint(content, out);
    }
    out.push_str("</div>");
    if let Some(confirmation) = &content.confirmation {
        confirm(content, &confirmation.question, out);
    }
}

fn confirm(content: &Content, question: &Question, out: &mut String) {
    let (title, yes, no) = match question {
        Question::Delete { name, .. } => (format!("Delete {}?", escaped(name)), "Delete", "Cancel"),
        Question::Remove { name, .. } => (format!("Remove {}?", escaped(name)), "Remove", "Cancel"),
        Question::Settings => ("Use the suggested settings?".to_owned(), "Use", "Keep mine"),
    };
    write!(out, "<div class=\"mods-dim\"></div><div class=\"details-frame\"><div class=\"sheet mods-confirm\"><h1>{title}</h1>").expect("String formatting");
    if let (Question::Settings, Some(GameContentDocument::Mods(mods))) =
        (question, &content.document)
        && let Some(offer) = &mods.repository.settings_offer
    {
        write!(
            out,
            "<p class=\"subtitle\">{} suggests these settings for this game.</p>",
            escaped(&offer.mod_name)
        )
        .expect("String formatting");
        for change in &offer.changes {
            write!(
                out,
                "<div class=\"content-row mods-setting\">{}<span class=\"value\">{} to {}</span></div>",
                name(&change.label),
                escaped(&change.current),
                escaped(&change.suggested)
            )
            .expect("String formatting");
        }
    }
    write!(out, "<div class=\"mods-confirm-actions\"><div class=\"control confirm-delete\" data-nav-index=\"0\">{yes}</div><div class=\"control confirm-cancel\" data-nav-index=\"1\">{no}</div></div>").expect("String formatting");
    hint(content, out);
    out.push_str("</div></div>");
}

fn hint(content: &Content, out: &mut String) {
    out.push_str("<p class=\"modal-hint\">");
    content.prompts().write(out);
    out.push_str("</p>");
}
