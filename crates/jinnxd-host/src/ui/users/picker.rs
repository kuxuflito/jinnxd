//! Avatar source tabs, previews and controls. Services own the selection;
//! the screen owns the shown source, focus and grid scroll.
use super::super::{
    input::Action,
    markup::{number_controls, push_escaped},
    prompts::Prompts,
    saves::Pictures,
};
use crate::frontend::services::{AvatarSource, AvatarView, PickerOperation};
use std::fmt::Write;

/// Six avatars a row, two rows shown; the grid scrolls a row at a time.
const COLUMNS: usize = 6;
const GRID_ROWS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    Tile(usize),
    Style(usize),
    Swatch(usize),
    Shuffle,
    Use,
    Choose,
}

/// What a picker action asks for.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Outcome {
    /// B: leave without changes.
    Back,
    Operation(PickerOperation),
    /// Use: save the avatar of the shown source.
    Use(AvatarSource),
    /// Choose image: the storage browser.
    ChooseFile,
}

pub(super) struct Picker {
    view: AvatarView,
    /// The source the tabs show, switched with L / R.
    shown: AvatarSource,
    focus: usize,
    /// The first grid row in view.
    top: usize,
    pub(super) error: Option<String>,
}
impl Picker {
    pub(super) fn new(view: AvatarView) -> Self {
        let mut picker = Self {
            shown: view.source,
            view,
            focus: 0,
            top: 0,
            error: None,
        };
        picker.focus = picker.initial_focus();
        picker
    }
    /// The services' new view; focus stays on the same control.
    pub(super) fn update(&mut self, view: AvatarView) {
        self.view = view;
        self.top = self.top.min(self.max_top());
        self.focus = self.focus.min(self.count() - 1);
        self.error = None;
    }
    pub(super) fn prompts() -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            groups: Some("Source"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    fn grid_rows(&self) -> usize {
        self.view.switch.len().div_ceil(COLUMNS)
    }
    fn max_top(&self) -> usize {
        self.grid_rows().saturating_sub(GRID_ROWS)
    }
    /// The controls in rows, in document order.
    fn rows(&self) -> Vec<Vec<Control>> {
        let view = &self.view;
        let run = |control: fn(usize) -> Control, start: usize, count: usize| {
            (start..start + count).map(control).collect::<Vec<_>>()
        };
        let mut rows = Vec::new();
        match self.shown {
            AvatarSource::Switch => {
                // The backgrounds and Use sit above the grid, which scrolls below them.
                let count = view.switch.len();
                if count > 0 && !view.backgrounds.is_empty() {
                    rows.push(run(Control::Swatch, 0, view.backgrounds.len()));
                }
                rows.push(vec![Control::Use]);
                if count > 0 {
                    for row in self.top..self.grid_rows().min(self.top + GRID_ROWS) {
                        let start = row * COLUMNS;
                        rows.push(run(Control::Tile, start, COLUMNS.min(count - start)));
                    }
                }
            }
            AvatarSource::Generated => {
                if !view.styles.is_empty() {
                    rows.push(run(Control::Style, 0, view.styles.len()));
                }
                if !view.backgrounds.is_empty() {
                    rows.push(run(Control::Swatch, 0, view.backgrounds.len()));
                }
                rows.push(vec![Control::Shuffle, Control::Use]);
            }
            AvatarSource::ImageFile => {
                rows.push(vec![Control::Choose]);
                rows.push(vec![Control::Use]);
            }
        }
        rows
    }
    fn count(&self) -> usize {
        self.rows().iter().map(Vec::len).sum()
    }
    /// Focus on entering a source: the chosen avatar (scrolled into view) or
    /// style, else the first control.
    fn initial_focus(&mut self) -> usize {
        let view = &self.view;
        self.top = 0;
        if self.shown == AvatarSource::Switch && !view.switch.is_empty() {
            let chosen = view
                .switch_chosen
                .filter(|&index| index < view.switch.len())
                .unwrap_or(0);
            self.top = (chosen / COLUMNS).min(self.max_top());
            return self.view.backgrounds.len() + 1 + chosen - self.top * COLUMNS;
        }
        if self.shown == AvatarSource::Generated && view.style < view.styles.len() {
            view.style
        } else {
            0
        }
    }
    /// The preview shows a picture only for a view made for the shown
    /// source; Use needs one.
    fn preview_shown(&self) -> bool {
        let view = &self.view;
        view.source == self.shown
            && match self.shown {
                AvatarSource::Generated => view
                    .style_svgs
                    .get(view.style)
                    .is_some_and(|svg| !svg.is_empty()),
                AvatarSource::Switch => !view.switch.is_empty() && view.picture.is_some(),
                AvatarSource::ImageFile => view.picture.is_some(),
            }
    }
    pub(super) fn act(&mut self, action: Action) -> Option<Outcome> {
        match action {
            Action::Back => return Some(Outcome::Back),
            Action::PreviousGroup | Action::NextGroup => {
                const SOURCES: [AvatarSource; 3] = [
                    AvatarSource::Switch,
                    AvatarSource::Generated,
                    AvatarSource::ImageFile,
                ];
                let index = SOURCES.iter().position(|&s| s == self.shown).unwrap_or(0);
                let step = if action == Action::PreviousGroup {
                    2
                } else {
                    1
                };
                self.shown = SOURCES[(index + step) % 3];
                self.focus = self.initial_focus();
                return Some(Outcome::Operation(PickerOperation::Source(self.shown)));
            }
            _ => {}
        }
        let rows = self.rows();
        let (mut row, mut column) = (0, self.focus.min(self.count() - 1));
        while column >= rows[row].len() {
            column -= rows[row].len();
            row += 1;
        }
        let grid = |index: usize| {
            rows.get(index)
                .is_some_and(|row| matches!(row[0], Control::Tile(_)))
        };
        match action {
            Action::Left => column = column.saturating_sub(1),
            Action::Right => column = (column + 1).min(rows[row].len() - 1),
            // The grid's top shown row scrolls back up; from its first row Up leaves for Use.
            Action::Up if grid(row) && !(row > 0 && grid(row - 1)) && self.top > 0 => self.top -= 1,
            Action::Up if row > 0 => row -= 1,
            Action::Down
                if grid(row) && !grid(row + 1) && self.top + GRID_ROWS < self.grid_rows() =>
            {
                self.top += 1
            }
            Action::Down if row + 1 < rows.len() => row += 1,
            Action::Accept => return self.confirm(rows[row][column]),
            _ => return None,
        }
        let rows = self.rows();
        self.focus =
            rows[..row].iter().map(Vec::len).sum::<usize>() + column.min(rows[row].len() - 1);
        None
    }
    fn confirm(&self, control: Control) -> Option<Outcome> {
        Some(match control {
            Control::Tile(index) => Outcome::Operation(PickerOperation::PickSwitch(index)),
            Control::Style(index) => Outcome::Operation(PickerOperation::Style(index)),
            Control::Swatch(index) => Outcome::Operation(PickerOperation::Background(index)),
            Control::Shuffle => Outcome::Operation(PickerOperation::Shuffle),
            Control::Choose => Outcome::ChooseFile,
            Control::Use if self.preview_shown() => Outcome::Use(self.shown),
            Control::Use => return None,
        })
    }
    /// The services' picker this one shows.
    pub(super) fn id(&self) -> u64 {
        self.view.picker
    }
    pub(super) fn focus(&self) -> usize {
        self.focus
    }
    /// The pictures the picker shows: the visible tiles and the preview.
    pub(super) fn pictures(&self) -> Vec<&std::sync::Arc<[u8]>> {
        let mut shown: Vec<_> = self
            .rows()
            .into_iter()
            .flatten()
            .filter_map(|control| match control {
                Control::Tile(index) => self.view.switch.get(index),
                _ => None,
            })
            .collect();
        if self.preview_shown() && self.shown != AvatarSource::Generated {
            shown.extend(self.view.picture.as_ref());
        }
        shown
    }
    /// Writes the sheet with the user's name as subtitle and every
    /// control numbered in document order.
    pub(super) fn write(&self, out: &mut String, pictures: &Pictures) {
        let start = out.len();
        let view = &self.view;
        let source = match self.shown {
            AvatarSource::Switch => "source-switch",
            AvatarSource::Generated => "source-generated",
            AvatarSource::ImageFile => "source-file",
        };
        let coloured =
            self.shown != AvatarSource::ImageFile && view.background < view.backgrounds.len();
        let background = if coloured {
            format!(
                " style=\"background-color: {};\"",
                colour(view.backgrounds[view.background])
            )
        } else {
            String::new()
        };
        let shown = self.preview_shown();
        let disabled = if shown { "" } else { " disabled row-disabled" };
        let use_control = format!("<div class=\"control avatar-use{disabled}\">Use</div>");
        write!(
            out,
            "<div class=\"sheet avatar-picker {source}\"><h1>Avatar</h1><p class=\"subtitle\">"
        )
        .unwrap();
        push_escaped(out, &view.name);
        out.push_str("</p><div class=\"avatar-tabs\"><span class=\"avatar-key\">L</span>");
        for (tab, class, label) in [
            (AvatarSource::Switch, "tab-switch", "Switch avatars"),
            (AvatarSource::Generated, "tab-generated", "Generated"),
            (AvatarSource::ImageFile, "tab-file", "Image file"),
        ] {
            let active = if tab == self.shown { " active" } else { "" };
            write!(
                out,
                "<span class=\"avatar-tab {class}{active}\">{label}</span>"
            )
            .unwrap();
        }
        write!(out, "<span class=\"avatar-key\">R</span></div><div class=\"avatar-body\"><div class=\"avatar-preview\"{background}>").unwrap();
        let picture = view
            .picture
            .as_ref()
            .and_then(|picture| pictures.texture(picture));
        match (shown, self.shown) {
            (true, AvatarSource::Generated) => out.push_str(&view.style_svgs[view.style]),
            (true, _) if picture.is_some() => {
                out.push_str("<img class=\"avatar-preview-image\" src=\"");
                push_escaped(out, picture.unwrap_or_default());
                out.push_str("\" />");
            }
            _ => out.push_str("<span class=\"avatar-preview-placeholder\"></span>"),
        }
        out.push_str("</div><div class=\"avatar-side\">");
        match self.shown {
            AvatarSource::Switch if view.switch.is_empty() => {
                write!(out, "<p class=\"no-firmware\">Install firmware to use the Switch avatars.</p><div class=\"avatar-actions single\">{use_control}</div>").unwrap();
            }
            AvatarSource::Switch => {
                self.write_swatches(out);
                write!(
                    out,
                    "<div class=\"avatar-actions single\">{use_control}</div>"
                )
                .unwrap();
                self.write_grid(out, pictures);
            }
            AvatarSource::Generated => {
                self.write_styles(out, &background);
                self.write_swatches(out);
                write!(out, "<div class=\"avatar-actions\"><div class=\"control avatar-shuffle\">Shuffle</div>{use_control}</div>").unwrap();
            }
            AvatarSource::ImageFile => {
                write!(
                    out,
                    "<div class=\"control avatar-choose\">Choose image</div>{use_control}"
                )
                .unwrap();
                if view.source == AvatarSource::ImageFile && !view.file_name.is_empty() {
                    out.push_str("<p class=\"avatar-file\">");
                    push_escaped(out, &view.file_name);
                    out.push_str("</p>");
                }
            }
        }
        out.push_str("</div></div>");
        if let Some(error) = &self.error {
            out.push_str("<p class=\"operation-error avatar-error\">");
            push_escaped(out, error);
            out.push_str("</p>");
        }
        out.push_str("<p class=\"modal-hint\">D-pad / Arrows Move · A / Enter Select · L / R or PgUp / PgDn Source · B / Esc Back</p></div>");
        number_controls(out, start);
    }
    /// The background swatches, when the source has them.
    fn write_swatches(&self, out: &mut String) {
        let view = &self.view;
        if view.backgrounds.is_empty() {
            return;
        }
        out.push_str("<div class=\"avatar-block\"><p class=\"avatar-eyebrow\">Background</p><div class=\"avatar-swatches\">");
        for (index, &colour_value) in view.backgrounds.iter().enumerate() {
            let current = if index == view.background {
                " current"
            } else {
                ""
            };
            write!(
                out,
                "<div class=\"control avatar-swatch{current}\" style=\"background-color: {};\"></div>",
                colour(colour_value)
            )
            .unwrap();
        }
        out.push_str("</div></div>");
    }
    /// Generated: the style's name and one thumbnail per style.
    fn write_styles(&self, out: &mut String, background: &str) {
        let view = &self.view;
        out.push_str("<p class=\"avatar-eyebrow\">");
        match view.styles.get(view.style) {
            Some(style) => {
                out.push_str("Style: ");
                push_escaped(out, style);
            }
            None => out.push_str("Style"),
        }
        out.push_str("</p><div class=\"avatar-styles\">");
        for (index, svg) in view.style_svgs.iter().enumerate() {
            let current = if index == view.style { " current" } else { "" };
            write!(
                out,
                "<div class=\"control avatar-style{current}\"{background}>"
            )
            .unwrap();
            if svg.starts_with("<svg") {
                out.push_str(svg);
            } else {
                out.push_str("<span class=\"avatar-style-placeholder\"></span>");
            }
            out.push_str("</div>");
        }
        out.push_str("</div>");
    }
    /// The Switch avatars' grid: the rows in view.
    fn write_grid(&self, out: &mut String, pictures: &Pictures) {
        let view = &self.view;
        out.push_str("<div class=\"avatar-grid\">");
        for control in self.rows().into_iter().flatten() {
            let Control::Tile(index) = control else {
                continue;
            };
            let current = if Some(index) == view.switch_chosen {
                " current"
            } else {
                ""
            };
            write!(out, "<div class=\"control avatar-tile{current}\">").unwrap();
            match pictures.texture(&view.switch[index]) {
                Some(texture) => {
                    out.push_str("<img src=\"");
                    push_escaped(out, texture);
                    out.push_str("\" />");
                }
                None => out.push_str("<span class=\"avatar-tile-placeholder\"></span>"),
            }
            out.push_str("</div>");
        }
        out.push_str("</div>");
    }
}

fn colour(value: u32) -> String {
    format!("#{:06x}", value & 0xff_ffff)
}
