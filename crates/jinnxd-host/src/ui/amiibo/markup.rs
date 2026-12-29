use super::{
    Amiibo, Step,
    picker::{Cell, NAME_LENGTH, SERIES_LENGTH},
};
use crate::{
    frontend::services::AmiiboStatus,
    ui::{
        markup::{push_escaped, push_preview},
        prompts::Prompts,
    },
};
use std::fmt::Write;

impl Amiibo {
    pub(super) fn write(&self, out: &mut String) {
        let Some(visit) = &self.visit else {
            return;
        };
        let covered = visit.step.is_some();
        write!(
            out,
            "<div class=\"sheet amiibo-picker{}\"><h1>{}</h1><p class=\"subtitle\">",
            if covered { " covered" } else { "" },
            self.title()
        )
        .expect("String formatting");
        push_escaped(out, &visit.game);
        out.push_str("</p>");
        self.write_tabs(out);
        out.push_str("<div class=\"amiibo-body\"><div id=\"amiibo-grid\" class=\"amiibo-grid\">");
        self.write_grid(out);
        out.push_str("</div><div id=\"amiibo-side\" class=\"amiibo-side\"></div></div><p id=\"amiibo-hint\" class=\"modal-hint\"></p></div>");
        if let Some(step) = &visit.step {
            write_step(out, step);
        }
    }
    pub(super) fn write_hint(&self, out: &mut String) {
        if self
            .visit
            .as_ref()
            .is_some_and(|visit| visit.step.is_none())
        {
            self.prompts().write(out);
        }
    }
    fn write_tabs(&self, out: &mut String) {
        let picker = &self.visit.as_ref().expect("visit").picker;
        out.push_str("<div class=\"amiibo-tabs\">");
        if picker.grid() {
            out.push_str("<span class=\"amiibo-key\">L</span><div class=\"amiibo-strip\">");
            for at in picker.series_window() {
                let name = &picker.series_names[at];
                write!(
                    out,
                    "<span class=\"amiibo-tab{}\">",
                    if Some(name) == picker.series.as_ref() {
                        " active"
                    } else {
                        ""
                    }
                )
                .expect("String formatting");
                push_preview(out, name, SERIES_LENGTH);
                out.push_str("</span>");
            }
            out.push_str("</div><span class=\"amiibo-key\">R</span>");
        }
        out.push_str("</div>");
    }
    fn write_grid(&self, out: &mut String) {
        let visit = self.visit.as_ref().expect("visit");
        let picker = &visit.picker;
        if !picker.grid() {
            let (class, text) = match picker.document.status {
                AmiiboStatus::Loading => ("amiibo-loading", "Loading…"),
                AmiiboStatus::Failed => (
                    "amiibo-failed",
                    picker
                        .document
                        .catalogue_error
                        .as_deref()
                        .unwrap_or("Couldn't connect."),
                ),
                AmiiboStatus::Done => ("amiibo-empty", "No figures for this game."),
            };
            write!(out, "<p class=\"amiibo-state {class}\">").expect("String formatting");
            push_escaped(out, text);
            out.push_str("</p>");
            return;
        }
        out.push_str("<div class=\"amiibo-tiles\">");
        for (at, figure) in picker.shown().iter().enumerate() {
            if visit.step.is_some() {
                write!(
                    out,
                    "<div class=\"scenery amiibo-figure{}\">",
                    if at == picker.index() {
                        " selected"
                    } else {
                        ""
                    }
                )
                .expect("String formatting");
            } else {
                write!(
                    out,
                    "<div class=\"control amiibo-figure scroll-row\" data-nav-index=\"{at}\">"
                )
                .expect("String formatting");
            }
            out.push_str("<span class=\"scenery amiibo-anchor\"></span>");
            if let Some(picture) = figure
                .picture
                .as_ref()
                .and_then(|encoded| self.pictures.texture(encoded))
            {
                write!(out, "<span class=\"amiibo-picture amiibo-photo\" style=\"decorator: image({picture} contain);\"></span>").expect("String formatting");
            } else {
                out.push_str("<span class=\"amiibo-picture amiibo-placeholder\"></span>");
            }
            out.push_str("<span class=\"amiibo-name\">");
            push_preview(out, &figure.name, NAME_LENGTH);
            out.push_str("</span></div>");
        }
        out.push_str("</div>");
    }
    pub(super) fn write_side(&self, out: &mut String) {
        let visit = self.visit.as_ref().expect("visit");
        let picker = &visit.picker;
        let document = &picker.document;
        let cells = picker.cells();
        for (at, cell) in cells.iter().enumerate().skip(picker.shown().len()) {
            let (class, label, value) = match cell {
                Cell::ShowAll => (
                    if document.show_all {
                        "amiibo-show-all on"
                    } else {
                        "amiibo-show-all"
                    },
                    "Show all",
                    Some(document.show_all),
                ),
                Cell::RandomId => (
                    if document.random_id {
                        "amiibo-random-id on"
                    } else {
                        "amiibo-random-id"
                    },
                    "Random ID",
                    Some(document.random_id),
                ),
                Cell::File => (
                    if visit.keys {
                        "amiibo-file"
                    } else {
                        "amiibo-file disabled row-disabled"
                    },
                    "Load figure file",
                    None,
                ),
                Cell::Update => ("amiibo-update", "Update catalogue", None),
                Cell::Figure(_) => continue,
            };
            if visit.step.is_some() {
                write!(
                    out,
                    "<div class=\"scenery {class} amiibo-row{}\">",
                    if *cell == picker.focus {
                        " selected"
                    } else {
                        ""
                    }
                )
                .expect("String formatting");
            } else {
                write!(
                    out,
                    "<div class=\"control {class} amiibo-row\" data-nav-index=\"{at}\">"
                )
                .expect("String formatting");
            }
            write!(out, "<span class=\"content-name\">{label}</span>").expect("String formatting");
            if let Some(on) = value {
                write!(
                    out,
                    "<span class=\"value\">{}</span>",
                    if on { "On" } else { "Off" }
                )
                .expect("String formatting");
            }
            out.push_str("</div>");
        }
        if !visit.keys && picker.focus == Cell::File {
            out.push_str(
                "<p class=\"amiibo-help amiibo-key-file\">The Amiibo key file is missing.</p>",
            );
        }
        if let Some(error) = &document.error {
            out.push_str("<p class=\"amiibo-help amiibo-error\">");
            push_escaped(out, error);
            out.push_str("</p>");
        }
    }
}
fn write_step(out: &mut String, step: &Step) {
    let (class, title, button) = match step {
        Step::Erase { .. } => (
            "amiibo-settings-erase",
            "Erase this figure's game data?",
            "Erase",
        ),
        Step::Format { .. } => ("amiibo-settings-format", "Format this figure?", "Format"),
        Step::RestoreFailed { .. } => ("amiibo-settings-notice", "Couldn't restore figure.", "OK"),
    };
    write!(out, "<div class=\"mods-dim\"></div><div class=\"details-frame\"><div class=\"sheet mods-confirm amiibo-settings-dialog {class}\"><h1>{title}</h1><p class=\"amiibo-settings-figure\">").expect("String formatting");
    push_preview(out, step.figure(), 40);
    write!(out, "</p><div class=\"mods-confirm-actions\"><div class=\"control confirm-action\" data-nav-index=\"0\">{button}</div>").expect("String formatting");
    if !matches!(step, Step::RestoreFailed { .. }) {
        out.push_str("<div class=\"control confirm-cancel\" data-nav-index=\"1\">Cancel</div>");
    }
    out.push_str("</div><p class=\"modal-hint\">");
    Prompts {
        moves: true,
        accept: Some("Select"),
        back: Some(if matches!(step, Step::RestoreFailed { .. }) {
            "Close"
        } else {
            "Cancel"
        }),
        ..Default::default()
    }
    .write(out);
    out.push_str("</p></div></div>");
}
