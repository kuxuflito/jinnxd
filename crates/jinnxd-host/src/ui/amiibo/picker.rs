use super::super::{input::Action, markup::preview};
use crate::frontend::services::{AmiiboCommand, AmiiboDocument, AmiiboFigure, AmiiboStatus};

const COLUMNS: usize = 4;
const LOWER_SIDE: usize = 3;
const FIRST_LOWER_SIDE: usize = 2;
const STRIP_WIDTH: usize = 860;
const TAB_CHARACTER: usize = 9;
const TAB_PADDING: usize = 32;
pub(super) const NAME_LENGTH: usize = 34;
pub(super) const SERIES_LENGTH: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Cell {
    Figure(String),
    ShowAll,
    RandomId,
    File,
    Update,
}
pub(super) enum Pick {
    Command(AmiiboCommand),
    Scan(String),
    Cancel,
}
pub(super) struct Picker {
    pub(super) document: AmiiboDocument,
    pub(super) series: Option<String>,
    pub(super) series_names: Vec<String>,
    pub(super) focus: Cell,
    settled: bool,
    anchor: Option<String>,
    pub(super) settings: bool,
}
impl Picker {
    pub(super) fn new(show_all: bool, settings: bool) -> Self {
        Self {
            document: AmiiboDocument {
                show_all,
                ..Default::default()
            },
            series: None,
            series_names: Vec::new(),
            focus: Cell::File,
            settled: false,
            anchor: None,
            settings,
        }
    }
    pub(super) fn shown(&self) -> Vec<&AmiiboFigure> {
        self.document
            .figures
            .iter()
            .filter(|figure| {
                self.document.status == AmiiboStatus::Done
                    && self.series.as_ref() == Some(&figure.series)
            })
            .collect()
    }
    pub(super) fn grid(&self) -> bool {
        self.document.status == AmiiboStatus::Done && self.series.is_some()
    }
    pub(super) fn cells(&self) -> Vec<Cell> {
        self.shown()
            .into_iter()
            .map(|figure| Cell::Figure(figure.id.clone()))
            .chain([Cell::ShowAll])
            .chain((!self.settings).then_some(Cell::RandomId))
            .chain([Cell::File])
            .chain(self.document.online.then_some(Cell::Update))
            .collect()
    }
    pub(super) fn index(&self) -> usize {
        self.cells()
            .iter()
            .position(|cell| *cell == self.focus)
            .unwrap_or(0)
    }
    fn default_focus(&self) -> Cell {
        let shown = self.shown();
        if let Some(figure) = shown
            .iter()
            .find(|figure| Some(&figure.id) == self.document.last_figure.as_ref())
            .or_else(|| shown.first())
        {
            Cell::Figure(figure.id.clone())
        } else if self.document.status == AmiiboStatus::Done {
            Cell::ShowAll
        } else {
            Cell::File
        }
    }
    fn sync(&mut self) {
        if !self.cells().contains(&self.focus) {
            self.focus = if self.focus == Cell::Update {
                Cell::File
            } else {
                self.default_focus()
            };
        }
        if let Cell::Figure(id) = &self.focus {
            self.anchor = Some(id.clone());
        }
    }
    pub(super) fn replace(&mut self, document: AmiiboDocument) {
        self.document = document;
        self.series_names.clear();
        for name in self
            .document
            .series
            .iter()
            .chain(self.document.figures.iter().map(|figure| &figure.series))
        {
            if !self.series_names.contains(name)
                && self
                    .document
                    .figures
                    .iter()
                    .any(|figure| figure.series == *name)
            {
                self.series_names.push(name.clone());
            }
        }
        if self.document.status != AmiiboStatus::Done || self.series_names.is_empty() {
            self.series = None;
        } else if self
            .series
            .as_ref()
            .is_none_or(|series| !self.series_names.contains(series))
        {
            self.series = self
                .document
                .figures
                .iter()
                .find(|figure| Some(&figure.id) == self.document.last_figure.as_ref())
                .map(|figure| figure.series.clone())
                .or_else(|| self.series_names.first().cloned());
        }
        if !self.settled {
            self.focus = self.default_focus();
            self.settled = self.grid();
        }
        self.sync();
    }
    pub(super) fn anchor(&self) -> usize {
        let shown = self.shown();
        shown
            .iter()
            .position(|figure| Some(&figure.id) == self.anchor.as_ref())
            .unwrap_or_else(|| {
                let default = self.default_focus();
                shown
                    .iter()
                    .position(|figure| default == Cell::Figure(figure.id.clone()))
                    .unwrap_or(0)
            })
    }
    pub(super) fn series_window(&self) -> std::ops::RangeInclusive<usize> {
        let at = self
            .series_names
            .iter()
            .position(|name| Some(name) == self.series.as_ref())
            .unwrap_or(0);
        let width = |at: usize| {
            preview(&self.series_names[at], SERIES_LENGTH)
                .encode_utf16()
                .count()
                * TAB_CHARACTER
                + TAB_PADDING
        };
        let (mut first, mut last) = (at, at);
        let mut used = width(at);
        loop {
            let before = (first, last);
            if last + 1 < self.series_names.len() && used + width(last + 1) <= STRIP_WIDTH {
                last += 1;
                used += width(last);
            }
            if first > 0 && used + width(first - 1) <= STRIP_WIDTH {
                first -= 1;
                used += width(first);
            }
            if before == (first, last) {
                return first..=last;
            }
        }
    }
    pub(super) fn act(&mut self, action: Action, keys: bool) -> Option<Pick> {
        if action == Action::Back {
            return Some(Pick::Cancel);
        }
        if matches!(action, Action::PreviousGroup | Action::NextGroup) {
            if !self.grid() {
                return None;
            }
            let at = self
                .series_names
                .iter()
                .position(|name| Some(name) == self.series.as_ref())
                .unwrap_or(0);
            let count = self.series_names.len();
            let next =
                (at + if action == Action::PreviousGroup {
                    count - 1
                } else {
                    1
                }) % count;
            self.series = Some(self.series_names[next].clone());
            self.settled = true;
            if matches!(self.focus, Cell::Figure(_)) {
                self.focus = self.default_focus();
            }
            self.sync();
            return self
                .series
                .clone()
                .map(|series| Pick::Command(AmiiboCommand::Series(series)));
        }
        if matches!(
            action,
            Action::Up | Action::Down | Action::Left | Action::Right
        ) {
            self.settled = true;
            self.focus = self.cells()[self.move_focus(action)].clone();
            self.sync();
            return None;
        }
        if action != Action::Accept {
            return None;
        }
        match &self.focus {
            Cell::Figure(id) => Some(Pick::Scan(id.clone())),
            Cell::ShowAll => Some(Pick::Command(AmiiboCommand::ShowAll(
                !self.document.show_all,
            ))),
            Cell::RandomId => Some(Pick::Command(AmiiboCommand::RandomId(
                !self.document.random_id,
            ))),
            Cell::File if keys => Some(Pick::Command(AmiiboCommand::File)),
            Cell::Update => Some(Pick::Command(AmiiboCommand::Update)),
            _ => None,
        }
    }
    fn move_focus(&self, action: Action) -> usize {
        let selected = self.index();
        let figures = self.shown().len();
        let sides = self.cells().len() - figures;
        let top = (self.anchor() / COLUMNS).saturating_sub(1);
        if selected < figures {
            let row = selected / COLUMNS;
            let column = selected % COLUMNS;
            let row_end = (figures - 1).min(row * COLUMNS + COLUMNS - 1);
            return match action {
                Action::Left => {
                    if column > 0 {
                        selected - 1
                    } else {
                        selected
                    }
                }
                Action::Up => {
                    if row > 0 {
                        selected - COLUMNS
                    } else {
                        selected
                    }
                }
                Action::Down => {
                    if row < (figures - 1) / COLUMNS {
                        (figures - 1).min(selected + COLUMNS)
                    } else {
                        selected
                    }
                }
                _ if selected < row_end => selected + 1,
                _ => {
                    figures
                        + if row == top {
                            0
                        } else {
                            LOWER_SIDE.min(sides - 1)
                        }
                }
            };
        }
        let at = selected - figures;
        match action {
            Action::Up => {
                if at > 0 {
                    selected - 1
                } else {
                    selected
                }
            }
            Action::Down => {
                if at + 1 < sides {
                    selected + 1
                } else {
                    selected
                }
            }
            Action::Left if figures > 0 => {
                let target = ((figures - 1) / COLUMNS).min(if at < FIRST_LOWER_SIDE {
                    top
                } else {
                    top + 1
                });
                (figures - 1).min(target * COLUMNS + self.anchor() % COLUMNS)
            }
            _ => selected,
        }
    }
}
