//! The markup of the panels' rows, a game's details, the launch prompts and
//! the Precompile page. The menu and Problems write their markup in their own
//! modules.
use super::{Details, Prompt, PromptKind, Sheet, Sheets, prep, same_game};
use crate::frontend::services::PrecompileState;
use crate::ui::{
    Entry, Library,
    hints::Device,
    input::Action,
    library::card,
    markup::{ActionIcon, push_action_icon, push_colour, push_escaped},
    prompts::Prompts,
    view::{Group, Slot, View},
};
use std::fmt::Write;
pub(super) fn push_control(out: &mut String, classes: &str, text: &str) {
    open_control(out, classes);
    push_escaped(out, text);
    out.push_str("</div>");
}
pub(super) fn push_icon_control(out: &mut String, classes: &str, text: &str, icon: ActionIcon) {
    open_control(out, classes);
    push_action_icon(out, icon);
    push_escaped(out, text);
    out.push_str("</div>");
}
fn open_control(out: &mut String, classes: &str) {
    out.push_str("<div class=\"control");
    if !classes.is_empty() {
        out.push(' ');
        out.push_str(classes);
    }
    out.push_str("\">");
}
fn push_hint(out: &mut String, prompts: &Prompts) {
    out.push_str("<p class=\"modal-hint\">");
    prompts.write(out);
    out.push_str("</p>");
}

/// One row of a panel.
#[derive(Clone, Copy, Default)]
pub(super) struct Item<'a> {
    pub(super) icon: ActionIcon,
    pub(super) text: &'a str,
    /// What the row is set to, at its end.
    pub(super) value: &'a str,
    /// The markup of a state icon after the value.
    pub(super) state: &'a str,
    pub(super) disabled: bool,
    pub(super) look: ItemLook,
}
/// How a panel's row draws its icon and text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ItemLook {
    #[default]
    Labelled,
    /// The icon alone, in the text's colour.
    Icon,
    /// The icon alone, in a favorite's gold.
    GoldIcon,
}

/// Writes the rows of a panel, the focused one in the selected game's colour.
pub(super) struct Panel {
    focus: usize,
    highlight: [u8; 3],
    device: Device,
    /// The number of rows written.
    rows: usize,
}
impl Panel {
    pub(super) fn new(focus: usize, shown: &Shown) -> Self {
        Self {
            focus,
            highlight: shown.library.selected_highlight(),
            device: shown.device,
            rows: 0,
        }
    }
    /// Writes `items` beside each other.
    pub(super) fn write_line(&mut self, out: &mut String, items: &[Item]) {
        out.push_str("<div class=\"panel-row\">");
        for (place, item) in items.iter().enumerate() {
            out.push_str("<div class=\"control panel-item scroll-row");
            if place > 0 {
                out.push_str(" second");
            }
            if item.look != ItemLook::Labelled {
                out.push_str(" icon-only");
            }
            if item.disabled {
                out.push_str(" disabled row-disabled");
            }
            out.push('"');
            if self.rows == self.focus {
                out.push_str(" style=\"background-color: ");
                push_colour(out, self.highlight);
                out.push('"');
            }
            out.push('>');
            let icon_class = match item.look {
                ItemLook::GoldIcon => "action-icon gold",
                ItemLook::Labelled | ItemLook::Icon => "action-icon",
            };
            item.icon.write(out, icon_class);
            if item.look == ItemLook::Labelled {
                out.push_str("<span class=\"panel-text\">");
                push_escaped(out, item.text);
                out.push_str("</span>");
            }
            if !item.value.is_empty() || !item.state.is_empty() {
                out.push_str("<span class=\"panel-value\"><span>");
                push_escaped(out, item.value);
                out.push_str("</span>");
                out.push_str(item.state);
                out.push_str("</span>");
            }
            out.push_str("</div>");
            self.rows += 1;
        }
        out.push_str("</div>");
    }
    /// Writes the buttons that act on the panel; a finger needs none.
    pub(super) fn write_hints(&self, out: &mut String) {
        out.push_str("<div class=\"panel-hints\">");
        if self.device != Device::Touch {
            for (action, icon) in [
                (Action::Accept, ActionIcon::Check),
                (Action::Back, ActionIcon::Back),
            ] {
                out.push_str("<div class=\"panel-hint\">");
                self.device.write_button(out, action);
                icon.write(out, "");
                out.push_str("</div>");
            }
        }
        out.push_str("</div>");
    }
}

/// What a sheet shows of the frontend besides itself.
pub(in crate::ui) struct Shown<'a> {
    pub(in crate::ui) library: &'a Library,
    pub(in crate::ui) active: Option<&'a Entry>,
    pub(in crate::ui) scanning: bool,
    pub(in crate::ui) nx2_supported: bool,
    pub(in crate::ui) device: Device,
    /// What the Full screen row does, and the shortcut's key.
    pub(in crate::ui) fullscreen_label: &'static str,
    pub(in crate::ui) fullscreen_key: Option<&'static str>,
}

impl Sheets {
    pub(in crate::ui) fn render(
        &self,
        view: &mut View,
        prompts: &Prompts,
        shown: &Shown,
    ) -> jinnxd_vulkan::Result<()> {
        let Some(sheet) = &self.sheet else {
            return Ok(());
        };
        view.slot(Slot::Sheet, |out| match sheet {
            Sheet::Details(details) => self.write_details(out, details, shown),
            Sheet::SaveConflict { .. } => self.write_save_conflict(out, prompts),
            Sheet::Prompt(prompt) => self.write_prompt(out, prompt, prompts),
            Sheet::Precompile { .. } => self.write_precompile(out, prompts),
            Sheet::Menu { focus } => self.write_menu(out, *focus, shown),
            Sheet::Exit { .. } => Self::write_exit(out, shown, prompts),
            Sheet::Servers { .. } => self.write_servers(out, prompts),
            Sheet::ServerIdentity { server, .. } => {
                self.write_server_identity(out, server, prompts)
            }
            Sheet::Search(_) | Sheet::ServerAddress(_) | Sheet::ServerFingerprint { .. } => {}
            Sheet::Problems { page, .. } => Self::write_problems(
                out,
                *page,
                shown.library.problems(),
                shown.scanning,
                prompts,
            ),
        })?;
        let focus = match sheet {
            Sheet::Details(details) => details
                .focus
                .min(super::detail_rows(&details.entry, shown.library) - 1),
            Sheet::SaveConflict { focus, .. } => *focus,
            Sheet::Prompt(prompt) => prompt.focus,
            Sheet::Precompile { focus }
            | Sheet::Menu { focus }
            | Sheet::Exit { focus }
            | Sheet::Servers { focus }
            | Sheet::ServerIdentity { focus, .. }
            | Sheet::Problems { focus, .. } => *focus,
            Sheet::Search(_) | Sheet::ServerAddress(_) | Sheet::ServerFingerprint { .. } => 0,
        };
        view.focus(Group::SheetControls, Some(focus))
    }

    fn write_details(&self, out: &mut String, details: &Details, shown: &Shown) {
        let entry = &details.entry;
        let (facts, title) = (&entry.facts, entry.application_id);
        out.push_str("<div class=\"panel details\">");
        card::write_name(out, entry, "details-title");
        card::write_played(out, facts);
        out.push_str("<div class=\"details-modes\">");
        card::mode_icon(facts).write(out, "");
        out.push_str(if facts.docked {
            "<span>Docked</span>"
        } else {
            "<span>Handheld</span>"
        });
        for badge in shown.library.driver_badges(entry) {
            badge.write_named(out);
        }
        out.push_str("</div>");
        let unsupported = super::unsupported_nx2(entry, shown.nx2_supported);
        let error = details
            .error
            .as_deref()
            .or(unsupported.then_some(crate::frontend::services::SWITCH2_CPU_REQUIRED));
        if let Some(error) = error {
            out.push_str("<p class=\"operation-error\">");
            push_escaped(out, error);
            out.push_str("</p>");
        }
        prep::write_reason(out, &self.preparation, title);

        let mut panel = Panel::new(details.focus, shown);
        let resumes = shown.active.is_some_and(|active| same_game(active, entry));
        let needs_download = shown.library.needs_download(&entry.path);
        let play = Item {
            icon: ActionIcon::Play,
            text: if resumes {
                "Resume"
            } else if needs_download {
                "Download"
            } else {
                "Play"
            },
            disabled: unsupported && !resumes && !needs_download,
            ..Default::default()
        };
        let favorite = Item {
            icon: ActionIcon::Favorite,
            look: if facts.favorite {
                ItemLook::GoldIcon
            } else {
                ItemLook::Icon
            },
            disabled: details.saving,
            ..Default::default()
        };
        out.push_str("<div class=\"panel-group\">");
        panel.write_line(out, &[play, favorite]);
        out.push_str("</div><div class=\"panel-rows\">");

        let extras = facts.mods.len() + facts.cheats;
        let extras = match extras {
            0 => String::new(),
            count => count.to_string(),
        };
        let mut content = String::new();
        if !entry.display_version.is_empty() {
            write!(content, "v{}", entry.display_version).expect("String formatting");
        }
        if facts.dlc > 0 {
            let separator = if content.is_empty() { "" } else { ", " };
            write!(content, "{separator}{} DLC", facts.dlc).expect("String formatting");
        }
        let game = prep::game(&self.preparation, title);
        let mut progress = String::new();
        if let Some(game) = game.filter(|game| {
            matches!(
                game.state,
                PrecompileState::Running | PrecompileState::Queued
            )
        }) {
            prep::write_job_status(&mut progress, Some(game));
        }
        let mut state = String::new();
        prep::write_state_icon(&mut state, &self.preparation, entry);
        let row = |icon, text, value| Item {
            icon,
            text,
            value,
            ..Default::default()
        };
        let rows = [
            row(
                ActionIcon::Settings,
                "Game settings",
                if facts.custom_settings { "Custom" } else { "" },
            ),
            row(ActionIcon::Mods, "Mods and cheats", &extras),
            row(ActionIcon::Updates, "Updates and DLC", &content),
            row(ActionIcon::Save, "Saves", ""),
            Item {
                state: &state,
                disabled: shown.scanning || title == 0 || unsupported,
                ..row(
                    ActionIcon::Precompile,
                    prep::action_label(game.map(|game| game.state)),
                    &progress,
                )
            },
            row(ActionIcon::Toolbox, "Game tools", ""),
            row(ActionIcon::Refresh, "Sync", ""),
            row(ActionIcon::Warning, "Resolve save conflict", ""),
        ];
        let shown_rows = super::detail_rows(entry, shown.library) - super::SETTINGS;
        for item in &rows[..shown_rows] {
            panel.write_line(out, std::slice::from_ref(item));
        }
        out.push_str("</div>");
        panel.write_hints(out);
        out.push_str("</div>");
    }

    fn write_save_conflict(&self, out: &mut String, prompts: &Prompts) {
        out.push_str("<div class=\"sheet launch-prompt\"><h1>Save conflict</h1>");
        out.push_str("<p class=\"launch-reason\">Choose the save to keep active. The other version is preserved.</p><div class=\"prep-actions\">");
        push_icon_control(out, "", "Keep local save", ActionIcon::Save);
        push_icon_control(out, "", "Use server save", ActionIcon::Save);
        push_icon_control(out, "", "Back", ActionIcon::Back);
        out.push_str("</div>");
        push_hint(out, prompts);
        out.push_str("</div>");
    }

    /// The compact prompt: title, game, body, two stacked actions, hint.
    fn write_prompt(&self, out: &mut String, prompt: &Prompt, prompts: &Prompts) {
        let preparation = &self.preparation;
        out.push_str("<div class=\"sheet launch-prompt\"><h1>");
        let actions = match prompt.kind {
            PromptKind::StopPrecompiling => {
                // The running job, or the next in the gap between two jobs.
                let job = preparation
                    .running
                    .or_else(|| preparation.queue.first().copied());
                out.push_str("Stop precompiling?</h1><p class=\"subtitle\">");
                push_escaped(
                    out,
                    job.map_or("Unknown game", |job| prep::name(preparation, job)),
                );
                out.push_str("</p>");
                if let Some(game) = job.and_then(|job| prep::game(preparation, job)) {
                    prep::write_rows(out, game);
                }
                ["Stop and play", "Cancel"]
            }
            PromptKind::NotPrecompiled => {
                let game = prep::game(preparation, prompt.entry.application_id);
                let stale = game.filter(|game| game.state == PrecompileState::Stale);
                out.push_str(if stale.is_some() {
                    "Needs precompiling again"
                } else {
                    "Partly precompiled"
                });
                out.push_str("</h1><p class=\"subtitle\">");
                let name = &prompt.entry.name;
                push_escaped(
                    out,
                    if name.trim().is_empty() {
                        "Unknown game"
                    } else {
                        name
                    },
                );
                out.push_str("</p><p class=\"launch-reason\">");
                if let Some(game) = stale {
                    push_escaped(out, prep::reason_text(game.reason));
                    out.push_str(". ");
                }
                out.push_str("The game may stutter.</p>");
                ["Precompile first", "Play now"]
            }
        };
        out.push_str("<div class=\"launch-actions\">");
        for action in actions {
            push_control(out, "", action);
        }
        out.push_str("</div>");
        push_hint(out, prompts);
        out.push_str("</div>");
    }

    /// The Precompile page: the summary, the jobs, the queue's toggle, Back.
    fn write_precompile(&self, out: &mut String, prompts: &Prompts) {
        let preparation = &self.preparation;
        let jobs = prep::jobs(preparation);
        out.push_str("<div class=\"sheet preparation\"><h1>Precompile</h1><p class=\"subtitle\">");
        if jobs.is_empty() {
            out.push_str("Nothing to precompile");
        } else {
            push_escaped(
                out,
                &prep::job_summary(preparation, prep::StoppedQueue::Told),
            );
        }
        out.push_str("</p><div class=\"prep-jobs\">");
        for &title in &jobs {
            prep::write_job(out, preparation, title);
        }
        push_control(
            out,
            "",
            if preparation.paused {
                "Start queue"
            } else {
                "Stop queue"
            },
        );
        push_control(out, "", "Back");
        out.push_str("</div>");
        push_hint(out, prompts);
        out.push_str("</div>");
    }
}
