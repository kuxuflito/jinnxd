//! The boot's Amiibo visits, picker focus and cabinet steps.
mod markup;
mod picker;
#[cfg(test)]
mod tests;

use super::{
    Entry,
    input::Action,
    keyboard::{Keyboard, Labels, Typed},
    prompts::Prompts,
    saves::Pictures,
    view::{Group, Slot, View},
};
use crate::frontend::{
    applets::UiRequestId,
    editor::{EditorOptions, TextEditor},
    services::{AmiiboCommand, AmiiboEvent, Command, SendError, Services},
};
use jinnxd_services::{
    applet::provider::{AmiiboOperation, AmiiboSettingsAnswer, AmiiboSettingsRequest},
    nfc::NfcState,
};
use picker::{Cell, Pick, Picker};
use std::sync::Arc;
const PICTURE_BYTES: usize = 40 << 20;

enum Step {
    Erase { figure: String },
    Format { figure: String },
    RestoreFailed { figure: String },
}
impl Step {
    fn figure(&self) -> &str {
        match self {
            Self::Erase { figure } | Self::Format { figure } | Self::RestoreFailed { figure } => {
                figure
            }
        }
    }
}
struct Visit {
    number: u64,
    game: String,
    device: usize,
    keys: bool,
    picker: Picker,
    cabinet: Option<(UiRequestId, AmiiboSettingsRequest)>,
    step: Option<Step>,
    step_focus: usize,
    keyboard: Option<Keyboard>,
    figure: Option<String>,
}
pub(super) struct Amiibo {
    nfc: Option<Arc<NfcState>>,
    port: Option<Services>,
    visit: Option<Visit>,
    serial: u64,
    armed: bool,
    show_all: bool,
    answer: Option<(UiRequestId, AmiiboSettingsAnswer)>,
    pictures: Pictures,
    closing: Option<u64>,
}
impl Default for Amiibo {
    fn default() -> Self {
        Self {
            nfc: None,
            port: None,
            visit: None,
            serial: 0,
            armed: true,
            show_all: false,
            answer: None,
            pictures: Pictures::new("amiibo"),
            closing: None,
        }
    }
}
impl Amiibo {
    pub(super) fn connect(&mut self, nfc: Option<Arc<NfcState>>) {
        self.close();
        self.nfc = nfc;
        self.armed = true;
    }
    pub(super) fn shown(&self) -> bool {
        self.visit.is_some()
    }
    pub(super) fn title(&self) -> &'static str {
        if self
            .visit
            .as_ref()
            .is_some_and(|visit| visit.cabinet.is_some())
        {
            "Amiibo settings"
        } else {
            "Scan Amiibo"
        }
    }
    pub(super) fn grid(&self) -> bool {
        self.visit.as_ref().is_some_and(|visit| visit.picker.grid())
    }
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        self.visit.as_ref()?.keyboard.as_ref()
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        self.visit.as_mut()?.keyboard.as_mut()
    }
    pub(super) fn take_answer(&mut self) -> Option<(UiRequestId, AmiiboSettingsAnswer)> {
        self.answer.take()
    }
    pub(super) fn follow(
        &mut self,
        port: Option<Services>,
        game: Option<&Entry>,
        foreground: bool,
        cabinet: Option<(UiRequestId, AmiiboSettingsRequest)>,
    ) -> bool {
        self.port = port;
        self.retry_close();
        let listening = self.nfc.as_ref().and_then(|nfc| nfc.searching_for_amiibo());
        if listening.is_none() || cabinet.is_some() {
            self.armed = true;
        }
        let mut changed = false;
        if self.visit.as_ref().is_some_and(|visit| {
            game.is_none()
                || match &visit.cabinet {
                    Some((id, _)) => cabinet.as_ref().is_none_or(|(current, _)| current != id),
                    None => listening.is_none() || cabinet.is_some(),
                }
        }) {
            self.close();
            changed = true;
        }
        if self.visit.is_some() || self.closing.is_some() || !foreground {
            return changed;
        }
        let (Some(game), Some(nfc)) = (game, &self.nfc) else {
            return changed;
        };
        if cabinet.is_none() && (!self.armed || listening.is_none()) {
            return changed;
        }
        self.serial += 1;
        let subtitle = cabinet.as_ref().map_or_else(
            || game.name.clone(),
            |(_, request)| format!("{} · {}", game.name, mode_name(request.operation)),
        );
        self.visit = Some(Visit {
            number: self.serial,
            game: subtitle,
            device: listening.unwrap_or(0),
            keys: nfc.has_amiibo_keys(),
            picker: Picker::new(self.show_all, cabinet.is_some()),
            cabinet,
            step: None,
            step_focus: 0,
            keyboard: None,
            figure: None,
        });
        if self
            .visit
            .as_ref()
            .is_some_and(|visit| visit.cabinet.is_none())
        {
            self.armed = false;
        }
        self.send(AmiiboCommand::Open {
            title: game.application_id,
            show_all: self.show_all,
        });
        if self.port.is_none()
            && let Some(visit) = &mut self.visit
        {
            visit.picker.document.status = crate::frontend::services::AmiiboStatus::Failed;
            visit.picker.document.catalogue_error = Some("Couldn't connect.".into());
        }
        true
    }
    fn send(&mut self, operation: AmiiboCommand) {
        let (Some(port), Some(visit)) = (&self.port, &mut self.visit) else {
            return;
        };
        if port
            .try_send(Command::Amiibo {
                visit: visit.number,
                operation,
            })
            .is_err()
        {
            visit.picker.document.error = Some("Couldn't save changes.".into());
        }
    }
    pub(super) fn event(&mut self, event: AmiiboEvent) {
        match event {
            AmiiboEvent::View {
                visit: number,
                document,
            } if self
                .visit
                .as_ref()
                .is_some_and(|visit| visit.number == number) =>
            {
                let visit = self.visit.as_mut().expect("visit");
                let previous = visit.picker.series.clone();
                self.show_all = document.show_all;
                visit.picker.replace(document);
                if visit.picker.series != previous
                    && let Some(series) = visit.picker.series.clone()
                {
                    self.send(AmiiboCommand::Series(series));
                }
            }
            AmiiboEvent::File {
                visit: number,
                path,
            } if self
                .visit
                .as_ref()
                .is_some_and(|visit| visit.number == number) =>
            {
                self.scan("", Some(&path))
            }
            AmiiboEvent::Picture {
                visit: number,
                figure,
                encoded,
            } if self
                .visit
                .as_ref()
                .is_some_and(|visit| visit.number == number) =>
            {
                self.picture(figure, encoded);
            }
            _ => {}
        }
    }
    fn picture(&mut self, id: String, encoded: Arc<[u8]>) {
        let visit = self.visit.as_mut().expect("visit");
        let picker = &mut visit.picker;
        let mut used: usize = picker
            .document
            .figures
            .iter()
            .filter_map(|figure| figure.picture.as_ref())
            .map(|bytes| bytes.len())
            .sum();
        for figure in &mut picker.document.figures {
            if figure.id == id
                && let Some(previous) = figure.picture.take()
            {
                used -= previous.len();
            }
        }
        for figure in &mut picker.document.figures {
            if used + encoded.len() <= PICTURE_BYTES {
                break;
            }
            if Some(&figure.series) != picker.series.as_ref()
                && let Some(previous) = figure.picture.take()
            {
                used -= previous.len();
            }
        }
        if used + encoded.len() <= PICTURE_BYTES
            && let Some(figure) = picker
                .document
                .figures
                .iter_mut()
                .find(|figure| figure.id == id)
        {
            figure.picture = Some(encoded);
        }
    }
    pub(super) fn close(&mut self) {
        if let Some(visit) = self.visit.take() {
            if let Some((id, _)) = visit.cabinet {
                self.answer = Some((id, AmiiboSettingsAnswer::Cancelled));
            }
            self.closing = Some(visit.number);
            self.retry_close();
        }
    }
    fn retry_close(&mut self) {
        let (Some(port), Some(number)) = (&self.port, self.closing) else {
            return;
        };
        match port.try_send(Command::Amiibo {
            visit: number,
            operation: AmiiboCommand::Close,
        }) {
            Ok(()) | Err(SendError::Closed) => self.closing = None,
            Err(SendError::Full) => {}
            Err(SendError::Invalid) => {
                log::warn!(target: "Application", "Amiibo close request was refused");
                self.closing = None;
            }
        }
    }
    fn finish(&mut self, answer: AmiiboSettingsAnswer) {
        let cabinet = self.visit.as_mut().and_then(|visit| visit.cabinet.take());
        self.close();
        if let Some((id, _)) = cabinet {
            self.answer = Some((id, answer));
        }
    }
    pub(super) fn prompts(&self) -> Prompts {
        let Some(visit) = &self.visit else {
            return Prompts::default();
        };
        if let Some(keyboard) = &visit.keyboard {
            return keyboard.prompts();
        }
        if let Some(step) = &visit.step {
            return Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some(if matches!(step, Step::RestoreFailed { .. }) {
                    "Close"
                } else {
                    "Cancel"
                }),
                ..Default::default()
            };
        }
        Prompts {
            moves: true,
            accept: Some(if matches!(visit.picker.focus, Cell::Figure(_)) {
                "Scan"
            } else {
                "Select"
            }),
            groups: visit.picker.grid().then_some("or PgUp / PgDn Series"),
            back: Some(if visit.cabinet.is_some() {
                "Cancel"
            } else {
                "Back"
            }),
            ..Default::default()
        }
    }
    pub(super) fn act(&mut self, action: Action) {
        let Some(visit) = &mut self.visit else {
            return;
        };
        if let Some(keyboard) = &mut visit.keyboard {
            if let Some(typed) = keyboard.act(action) {
                let answer = match typed {
                    Typed::Submit(nickname) => AmiiboSettingsAnswer::Done {
                        figure: visit.figure.clone().expect("cabinet figure"),
                        nickname: Some(nickname),
                    },
                    Typed::Cancel => AmiiboSettingsAnswer::Cancelled,
                };
                self.finish(answer);
            }
            return;
        }
        if visit.step.is_some() {
            self.act_step(action);
            return;
        }
        match visit.picker.act(action, visit.keys) {
            Some(Pick::Command(command)) => self.send(command),
            Some(Pick::Scan(id)) => self.scan(&id, None),
            Some(Pick::Cancel) => self.close(),
            None => {}
        }
    }
    fn act_step(&mut self, action: Action) {
        let visit = self.visit.as_mut().expect("visit");
        let failed = matches!(visit.step, Some(Step::RestoreFailed { .. }));
        match action {
            Action::Up | Action::Left => visit.step_focus = visit.step_focus.saturating_sub(1),
            Action::Down | Action::Right => {
                visit.step_focus = (visit.step_focus + 1).min(usize::from(!failed))
            }
            Action::Accept | Action::Back => {
                let answer = if failed {
                    AmiiboSettingsAnswer::Failed
                } else if action == Action::Back || visit.step_focus == 1 {
                    AmiiboSettingsAnswer::Cancelled
                } else {
                    AmiiboSettingsAnswer::Done {
                        figure: visit.figure.clone().expect("cabinet figure"),
                        nickname: None,
                    }
                };
                self.finish(answer);
            }
            _ => {}
        }
    }
    fn scan(&mut self, id: &str, file: Option<&std::path::Path>) {
        let (Some(nfc), Some(visit)) = (&self.nfc, &mut self.visit) else {
            return;
        };
        let result = match &visit.cabinet {
            Some((_, request)) => nfc.scan_settings(request.target, id, file),
            None => match file {
                Some(path) => nfc.scan_amiibo_bin(path),
                None => nfc.scan_amiibo(visit.device, id, visit.picker.document.random_id),
            },
        };
        if let Err(error) = result {
            log::warn!(target: "Application", "Couldn't scan Amiibo: {error:?}");
            visit.picker.document.error = Some("Couldn't read file.".into());
            return;
        }
        let figure_name = visit
            .picker
            .document
            .figures
            .iter()
            .find(|figure| figure.id == id)
            .map(|figure| figure.name.clone())
            .unwrap_or_else(|| {
                file.and_then(|path| path.file_stem())
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
        let cabinet = visit.cabinet.as_ref().map(|(_, request)| request.clone());
        if !id.is_empty() {
            self.send(AmiiboCommand::LastFigure(id.to_owned()));
        }
        let Some(request) = cabinet else {
            self.close();
            return;
        };
        let Some(nfc) = &self.nfc else {
            return;
        };
        let metadata = nfc.settings_figure(request.target);
        let Ok((figure, nickname, backup)) = metadata else {
            self.finish(AmiiboSettingsAnswer::Cancelled);
            return;
        };
        let visit = self.visit.as_mut().expect("visit");
        visit.figure = Some(figure.clone());
        match request.operation {
            AmiiboOperation::NicknameAndOwner => {
                let initial = if request.nickname.is_empty() {
                    nickname
                } else {
                    request.nickname
                };
                let editor = TextEditor::new(
                    EditorOptions {
                        minimum: 1,
                        maximum: AmiiboSettingsRequest::MAX_NICKNAME_LENGTH,
                        maximum_bytes: AmiiboSettingsRequest::MAX_NICKNAME_BYTES,
                        utf8: true,
                        trimmed_minimum: true,
                        ..Default::default()
                    },
                    &AmiiboSettingsRequest::clamp_nickname(&initial),
                )
                .expect("nickname limits");
                let subtitle = if request.owner.is_empty() {
                    figure_name
                } else {
                    format!("{figure_name} · Owner: {}", request.owner)
                };
                visit.keyboard = Some(Keyboard::new(
                    editor,
                    Labels {
                        title: "Nickname".into(),
                        subtitle,
                        guide: String::new(),
                        submit: "Done".into(),
                    },
                ));
            }
            AmiiboOperation::Restore if backup => self.finish(AmiiboSettingsAnswer::Done {
                figure,
                nickname: None,
            }),
            operation => {
                visit.step = Some(match operation {
                    AmiiboOperation::EraseGameData => Step::Erase {
                        figure: figure_name,
                    },
                    AmiiboOperation::Format => Step::Format {
                        figure: figure_name,
                    },
                    _ => Step::RestoreFailed {
                        figure: figure_name,
                    },
                });
                visit.step_focus =
                    usize::from(!matches!(visit.step, Some(Step::RestoreFailed { .. })));
            }
        }
    }
    pub(super) fn hide(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        if !self.shown() && !self.pictures.is_empty() {
            view.slot(Slot::AmiiboSheet, |_| {})?;
            self.pictures.release_all(view)?;
        }
        Ok(())
    }
    pub(super) fn render(&mut self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        let pictures: Vec<_> = self
            .visit
            .as_ref()
            .expect("visit")
            .picker
            .shown()
            .into_iter()
            .filter_map(|figure| figure.picture.clone())
            .collect();
        self.pictures.show(view, &pictures)?;
        view.slot(Slot::AmiiboSheet, |out| self.write(out))?;
        view.slot(Slot::AmiiboSide, |out| self.write_side(out))?;
        view.slot(Slot::AmiiboHint, |out| self.write_hint(out))?;
        self.pictures.release_hidden(view)?;
        let visit = self.visit.as_ref().expect("visit");
        view.focus(
            Group::AmiiboControls,
            Some(if visit.step.is_some() {
                visit.step_focus
            } else {
                visit.picker.index()
            }),
        )?;
        view.focus(
            Group::AmiiboAnchors,
            visit.picker.grid().then(|| visit.picker.anchor()),
        )
    }
}
fn mode_name(operation: AmiiboOperation) -> &'static str {
    match operation {
        AmiiboOperation::NicknameAndOwner => "Owner and nickname",
        AmiiboOperation::EraseGameData => "Erase game data",
        AmiiboOperation::Restore => "Restore",
        _ => "Format",
    }
}
