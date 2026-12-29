//! Mapping sheet and controller diagram markup in `mappings.rml`.
use super::{
    Device, MappingSheet, View,
    bindings::{self, Binding, Kind},
};
use crate::native_input::PAUSE_CHORD_HINT;
use crate::ui::{
    markup::{number_controls, push_escaped, push_preview},
    prompts::Prompts,
    view::{Group, Slot, View as Document},
};
use std::fmt::Write;

/// Graphemes shown of the scope line and the help line.
const SCOPE_LENGTH: usize = 70;
const HELP_LENGTH: usize = 170;

/// What the sheet shows besides its own state.
pub(in crate::ui::controllers) struct Shown<'a> {
    pub(in crate::ui::controllers) sheet: &'a MappingSheet,
    pub(in crate::ui::controllers) device: Device<'a>,
    /// "Player 1 · This controller"; the shortcuts have none.
    pub(in crate::ui::controllers) scope: Option<String>,
    /// A request is out: the rows wait for its answer.
    pub(in crate::ui::controllers) pending: bool,
}

pub(in crate::ui::controllers) fn render(
    view: &mut Document,
    shown: &Shown<'_>,
    prompts: &Prompts,
) -> jinnxd_vulkan::Result<()> {
    view.slot(Slot::MappingSheet, |out| shown.write(out, prompts))?;
    view.focus(Group::MappingControls, Some(shown.sheet.focus))
}

impl Shown<'_> {
    fn write(&self, out: &mut String, prompts: &Prompts) {
        let sheet = self.sheet;
        let start = out.len();
        out.push_str("<div class=\"sheet mapping-sheet\"><h1>");
        out.push_str(if sheet.shortcuts() {
            "Keyboard shortcuts"
        } else {
            "Mappings"
        });
        out.push_str("</h1>");
        if let Some(scope) = &self.scope {
            out.push_str("<p class=\"settings-scope\">");
            push_preview(out, scope, SCOPE_LENGTH);
            out.push_str("</p>");
        }
        out.push_str("<div class=\"mapping-tabs\">");
        for group in sheet.groups() {
            let active = if group == sheet.group { "active" } else { "" };
            write!(out, "<span class=\"{active}\">").expect("String formatting");
            push_escaped(out, group);
            out.push_str("</span>");
        }
        out.push_str("</div><div class=\"mapping-body\"><div class=\"mapping-left\">");
        self.write_diagram(out);
        let testing = sheet.view == View::Test;
        let (name, source) = match sheet.current() {
            _ if testing => ("Test inputs".into(), String::new()),
            Some(binding) => (
                binding.entry.label.to_owned(),
                self.physical(binding, &binding.value),
            ),
            None => ("Select a control".into(), String::new()),
        };
        out.push_str("<h2>");
        push_escaped(out, &name);
        out.push_str("</h2><p class=\"mapping-source\">");
        push_escaped(out, &source);
        out.push_str("</p></div><div class=\"mapping-right\">");
        let help = self.write_right(out);
        out.push_str("</div></div>");
        if sheet.view == View::Bindings && !self.pending {
            out.push_str("<div class=\"mapping-tools\">");
            for tool in ["Guided setup", "Test inputs", "Mapping options"] {
                write!(out, "<div class=\"control\">{tool}</div>").expect("String formatting");
            }
            out.push_str(
                "</div><div class=\"mapping-save\"><div class=\"control\">Back</div></div>",
            );
        }
        out.push_str("<p class=\"mapping-help\">");
        push_preview(out, sheet.error.as_deref().unwrap_or(help), HELP_LENGTH);
        out.push_str("</p><p class=\"mapping-hint\">");
        if matches!(sheet.view, View::Capture | View::Test) {
            // They end only through the input owner.
            write!(out, "Esc / {PAUSE_CHORD_HINT} Cancel").expect("String formatting");
        } else {
            prompts.write(out);
        }
        out.push_str("</p></div>");
        number_controls(out, start);
    }
    /// The controller with the focused control lit, or in the input test
    /// every mapped control that is pressed; the shortcuts light nothing.
    pub(super) fn write_diagram(&self, out: &mut String) {
        let sheet = self.sheet;
        out.push_str("<div class=\"mapping-diagram\"><svg class=\"controller-base\" src=\"controller/base.svg\" />");
        let parts: Vec<&str> = if sheet.view == View::Test {
            sheet
                .bindings
                .iter()
                .filter(|binding| sheet.test_pressed(binding))
                .filter_map(|binding| bindings::diagram_part(binding.entry.key))
                .collect()
        } else {
            bindings::diagram_part(sheet.key).into_iter().collect()
        };
        let unique = parts
            .iter()
            .enumerate()
            .filter(|&(at, part)| !parts[..at].contains(part));
        for (_, part) in unique.filter(|_| !sheet.shortcuts()) {
            write!(
                out,
                "<svg class=\"controller-highlight\" src=\"controller/{part}.svg\" />"
            )
            .expect("String formatting");
        }
        out.push_str("</div>");
    }
    /// The right column of the open view; returns the help line under it.
    fn write_right(&self, out: &mut String) -> &'static str {
        let sheet = self.sheet;
        if self.pending {
            out.push_str("<div id=\"settings-list\">");
            row(out, "Working…", "");
            out.push_str("</div>");
            return "";
        }
        let current = sheet.current();
        let target = current.map_or("Select a control", |binding| binding.entry.label);
        match sheet.view {
            View::Bindings => return self.write_bindings(out),
            View::Capture => self.write_capture(out, current, target),
            View::Conflict => self.write_conflict(out, current, target),
            View::Test => self.write_test(out),
            View::Values => {
                out.push_str("<div id=\"settings-list\">");
                if let Some(binding) = current {
                    for option in sheet.table.options(&binding.entry) {
                        row(out, &self.physical(binding, option), "");
                    }
                }
                out.push_str("</div>");
            }
            View::Options => {
                out.push_str("<div id=\"settings-list\">");
                for option in ["Rebind", "Choose from list", "Clear", "Reset", "Back"] {
                    row(out, option, "");
                }
                out.push_str("</div>");
            }
        }
        ""
    }
    /// The open group's bindings under their column heads.
    fn write_bindings(&self, out: &mut String) -> &'static str {
        let sheet = self.sheet;
        let (control, input) = if sheet.shortcuts() {
            ("Action", "Keyboard key")
        } else {
            ("Control", "Mapped to")
        };
        write!(
            out,
            "<div class=\"mapping-columns\"><span>{control}</span><span>{input}</span></div><div id=\"settings-list\">"
        )
        .expect("String formatting");
        let rows = sheet.group_bindings();
        for binding in &rows {
            row(
                out,
                binding.entry.label,
                &self.physical(binding, &binding.value),
            );
        }
        out.push_str("</div>");
        if rows.is_empty() {
            "Connect this controller first."
        } else {
            ""
        }
    }
    fn write_capture(&self, out: &mut String, current: Option<&Binding>, target: &str) {
        let sheet = self.sheet;
        out.push_str("<h2>");
        match &sheet.guide {
            Some(guide) => write!(
                out,
                "Face button setup · {} of {}",
                guide.step + 1,
                guide.keys.len()
            )
            .expect("String formatting"),
            None => {
                out.push_str("Rebind ");
                push_escaped(out, target);
            }
        }
        out.push_str("</h2>");
        let press = match current.map(|binding| binding.entry.kind) {
            Some(Kind::Key) => "Press a key for ",
            Some(Kind::Stick) => "Move a stick for ",
            _ => "Press a button for ",
        };
        paragraph(out, &format!("{press}{target}."));
        let listening = if sheet.ready {
            "Listening for input…"
        } else {
            "Release all controls…"
        };
        write!(out, "<p class=\"mapping-listening\">{listening}</p>").expect("String formatting");
        let cancel = if current.is_some_and(|binding| binding.entry.kind == Kind::Key) {
            "Press Esc"
        } else {
            PAUSE_CHORD_HINT
        };
        row(out, cancel, "Cancel");
    }
    fn write_conflict(&self, out: &mut String, current: Option<&Binding>, target: &str) {
        let sheet = self.sheet;
        out.push_str("<h2>Already in use</h2>");
        if let Some(binding) = current {
            let users = bindings::duplicates(&sheet.bindings, &binding.entry, &sheet.candidate);
            let occupied = match users[..] {
                [one] => one.entry.label.to_owned(),
                [first, second] => format!("{} and {}", first.entry.label, second.entry.label),
                _ => format!("{} controls", users.len()),
            };
            let input = self.physical(binding, &sheet.candidate);
            paragraph(
                out,
                &format!("{input} is used by {occupied}. Move it to {target}?"),
            );
        }
        row(out, "Move", "");
        if !sheet.shortcuts() {
            row(out, "Keep both", "");
        }
        row(out, "Cancel", "");
    }
    fn write_test(&self, out: &mut String) {
        let sheet = self.sheet;
        out.push_str("<h2>Test inputs</h2>");
        paragraph(
            out,
            if sheet.ready {
                "Press controls on the selected device."
            } else {
                "Release all controls to start."
            },
        );
        let active: Vec<&str> = sheet
            .bindings
            .iter()
            .filter(|binding| sheet.test_pressed(binding))
            .map(|binding| binding.entry.label)
            .collect();
        let status = match active.len() {
            0 if sheet.test_inputs.is_empty() => "Waiting for input…".to_owned(),
            0 => "Not mapped.".to_owned(),
            1..=3 => active.join(" + "),
            count => format!("{count} mapped controls active"),
        };
        paragraph(out, &status);
        let finish = if sheet.shortcuts() || self.device.keyboard {
            "Press Esc"
        } else {
            PAUSE_CHORD_HINT
        };
        row(out, finish, "Finish testing");
    }
    fn physical(&self, binding: &Binding, value: &str) -> String {
        bindings::physical_input(binding.entry.kind, value, self.device.layout())
    }
}

impl MappingSheet {
    /// The input test sees `binding`'s input pressed.
    fn test_pressed(&self, binding: &Binding) -> bool {
        binding.entry.kind != Kind::Toggle
            && self
                .test_inputs
                .iter()
                .any(|input| bindings::same_input(binding.entry.kind, &binding.value, input))
    }
}

fn row(out: &mut String, label: &str, value: &str) {
    out.push_str("<div class=\"control setting-row\"><span class=\"setting-label\">");
    push_escaped(out, label);
    out.push_str("</span><span class=\"setting-value\">");
    push_escaped(out, value);
    out.push_str("</span></div>");
}
fn paragraph(out: &mut String, text: &str) {
    out.push_str("<p class=\"mapping-prompt\">");
    push_escaped(out, text);
    out.push_str("</p>");
}
