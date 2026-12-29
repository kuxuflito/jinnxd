//! The Saves screens: a game's or a user's saves, the save actions over one
//! save, Restore with the save's backups, the import target, the
//! confirmations and the progress of a job. The services worker lists the
//! saves and runs the jobs; this model owns the layers and their focus, and
//! asks before every job that deletes or overwrites.
mod markup;
mod pictures;
#[cfg(test)]
mod tests;

pub(super) use pictures::Pictures;

use super::{
    dialog::{Choices, Done, Outcome},
    focus::{Ends, step},
    input::Action,
    prompts::Prompts,
    services::queue_failed,
};
use crate::frontend::services::{
    Command, Event, FileChoice, JobId, SavesCommand, SavesEvent, SavesListing, SavesPage, Services,
};
use jinnxd_diagnostics::saves::{BackupRecord, SaveKey, SaveRecord};
use jinnxd_services::application::UserId;
use std::path::PathBuf;

/// The games whose saves no job may write: the running game and the one
/// being started.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Playing {
    pub(super) running: Option<u64>,
    pub(super) starting: Option<u64>,
}
impl Playing {
    fn holds(self, title: u64) -> bool {
        self.running == Some(title) || self.starting == Some(title)
    }
}

/// Why a row is dimmed, shown under the rows while the row has the focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reason {
    StopTheGameFirst,
    NoBackups,
}
/// Whether a row acts. A dimmed row takes the focus and does nothing; its
/// reason is `None` on a page whose saves could not be read, where the error
/// says why.
type Availability = Result<(), Option<Reason>>;

fn stop_for(title: u64, playing: Playing) -> Availability {
    if playing.holds(title) {
        Err(Some(Reason::StopTheGameFirst))
    } else {
        Ok(())
    }
}

listed_enum! {
/// The save actions, in their order in the dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveAction {
    BackUp,
    Restore,
    Export,
    Import,
    Delete,
}
}
impl SaveAction {
    /// A row without a save (a deleted save that kept its backups) offers
    /// Restore only.
    fn shown(self, record: &SaveRecord) -> bool {
        self == Self::Restore || record.has_save
    }
    /// Every action that writes the save waits for its game to stop; Export
    /// copies a backup and needs one, as Restore does.
    fn availability(self, record: &SaveRecord, playing: Playing) -> Availability {
        let backups = if record.backups > 0 {
            Ok(())
        } else {
            Err(Some(Reason::NoBackups))
        };
        match self {
            Self::Export => backups,
            Self::Restore => stop_for(record.key.title, playing).and(backups),
            Self::BackUp | Self::Import | Self::Delete => stop_for(record.key.title, playing),
        }
    }
    fn first_shown(record: &SaveRecord) -> Self {
        Self::ALL
            .iter()
            .copied()
            .find(|action| action.shown(record))
            .expect("Restore is always shown")
    }
}

/// A row of the page, in navigation order: the saves, then a game's Import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageRow {
    Save(SaveKey),
    Import,
}
fn page_rows(listing: &SavesListing) -> Vec<PageRow> {
    let saves = listing.rows.iter().map(|row| PageRow::Save(row.record.key));
    let import = matches!(listing.page, SavesPage::Game(_)).then_some(PageRow::Import);
    saves.chain(import).collect()
}

/// The save actions over one save of the page.
struct Actions {
    save: SaveKey,
    focus: SaveAction,
}
/// The backups of the actions' save, newest first.
struct Restore {
    backups: Vec<BackupRecord>,
    /// The focused backup's file name; `None` when there are none.
    focus: Option<String>,
}
/// Where an import goes: the game's device save, or a user's save.
#[derive(Clone, Copy, Debug)]
struct Target {
    title: u64,
    device: bool,
}
/// An import waiting for its target, after the source was chosen.
struct Import {
    target: Target,
    source: PathBuf,
    focus: ImportFocus,
}
enum ImportFocus {
    /// A user, or Cancel (`None`) after them. Picking a user is the
    /// confirmation, so focus starts on Cancel.
    User(Option<UserId>),
    /// The device save's confirmation: Import or Cancel.
    Device(Choices),
}
/// What a confirmation asks before its job; a backup is named by its file name.
enum Question {
    DeleteSave,
    Restore(String),
    DeleteBackup(String),
}
/// What the storage browser is open for.
#[derive(Clone, Copy, Debug)]
enum Pick {
    Export(SaveKey),
    Import(Target),
}
/// A job the screen started. Its id is learnt from its first event.
struct Job {
    command: SavesCommand,
    id: Option<JobId>,
    /// The job's title and how far it is, from its progress.
    progress: Option<(String, Done)>,
}
impl Job {
    /// A delete runs quickly and shows its dialog only once it reports
    /// progress; any other job shows it from its first report.
    fn shown(&self) -> Option<(&str, Done)> {
        let (title, done) = self.progress.as_ref()?;
        let deletes = matches!(
            self.command,
            SavesCommand::Delete(_) | SavesCommand::DeleteBackup { .. }
        );
        let started = matches!(done, Done::Fraction(fraction) if *fraction > 0.0);
        (!deletes || started).then_some((title, *done))
    }
}

pub(super) struct SavesModel {
    port: Services,
    page: SavesPage,
    /// The library's name for a game's page, which titles it when it cannot
    /// be listed.
    game: Option<String>,
    /// `None` until the page is listed; the screen shows from then.
    listing: Option<SavesListing>,
    /// The page could not be listed: it shows the error and nothing acts.
    unreadable: bool,
    /// The page's focused row; `None` on a page without rows.
    focus: Option<PageRow>,
    actions: Option<Actions>,
    restore: Option<Restore>,
    import: Option<Import>,
    question: Option<(Question, Choices)>,
    pick: Option<Pick>,
    job: Option<Job>,
    listing_requested: bool,
    backups_requested: bool,
    /// The last request's failure, shown under the rows of the top layer.
    error: String,
}
impl SavesModel {
    /// Opens `page` and lists it. `game` is the library's name for a game's
    /// page.
    pub(super) fn open(port: Services, page: SavesPage, game: Option<String>) -> Self {
        let mut model = Self {
            port,
            page,
            game,
            listing: None,
            unreadable: false,
            focus: None,
            actions: None,
            restore: None,
            import: None,
            question: None,
            pick: None,
            job: None,
            listing_requested: false,
            backups_requested: false,
            error: String::new(),
        };
        model.list();
        model
    }
    /// The page is listed. While a pick is open the storage browser shows
    /// over it.
    pub(super) fn shown(&self) -> bool {
        self.listing.is_some()
    }
    /// The first listing is outstanding: the screen holds the input over the
    /// page that asked for it, which stays drawn, and only Back acts.
    pub(super) fn opening(&self) -> bool {
        self.listing.is_none()
    }
    /// Whether `event` answers this screen. Saves events are the screen's:
    /// each request gets its listing, its backups or its failure. The worker
    /// runs one command at a time, in order, and the screen starts a job only
    /// while it has the input, so the job events after a job command are
    /// that job's.
    pub(super) fn claims(&self, event: &Event) -> bool {
        let own = |id: JobId| {
            self.job
                .as_ref()
                .is_some_and(|job| job.id.is_none_or(|own| own == id))
        };
        match event {
            Event::Saves(
                SavesEvent::Listing(_) | SavesEvent::Backups { .. } | SavesEvent::Failed(_),
            ) => true,
            Event::FileChosen(_) => self.pick.is_some(),
            Event::Progress(progress) => own(progress.job),
            Event::JobFinished { job, .. } => own(*job),
            _ => false,
        }
    }
    pub(super) fn event(&mut self, event: Event) {
        match event {
            Event::Saves(SavesEvent::Listing(listing)) if listing.page == self.page => {
                self.listed(listing)
            }
            Event::Saves(SavesEvent::Backups { save, backups }) => self.backed_up(save, backups),
            Event::FileChosen(path) => self.chosen(path),
            Event::Progress(progress) => {
                if let Some(job) = &mut self.job {
                    job.id = Some(progress.job);
                    job.progress =
                        Some((progress.label, Done::of(progress.current, progress.total)));
                }
            }
            Event::JobFinished { result, .. } => self.finished(result),
            Event::Saves(SavesEvent::Failed(message)) => self.failed(message),
            _ => {}
        }
    }
    /// Each layer keeps its focused row; when that row is gone, the row now
    /// at its place takes the focus. A save gone from the page takes its
    /// actions with it.
    fn listed(&mut self, listing: SavesListing) {
        self.listing_requested = false;
        self.unreadable = false;
        let rows = page_rows(&listing);
        if self.focus.is_none_or(|focus| !rows.contains(&focus)) {
            let at = self
                .listing
                .as_ref()
                .zip(self.focus)
                .and_then(|(old, focus)| page_rows(old).iter().position(|row| *row == focus))
                .unwrap_or(0);
            self.focus = rows.get(at.min(rows.len().saturating_sub(1))).copied();
        }
        let record = |save| listing.rows.iter().find(|row| row.record.key == save);
        if let Some(actions) = &mut self.actions {
            match record(actions.save) {
                Some(row) if !actions.focus.shown(&row.record) => {
                    actions.focus = SaveAction::first_shown(&row.record)
                }
                Some(_) => {}
                None => {
                    self.actions = None;
                    self.restore = None;
                }
            }
        }
        if let Some(Import {
            focus: ImportFocus::User(focus @ Some(_)),
            ..
        }) = &mut self.import
            && !listing.users.iter().any(|user| Some(user.id) == *focus)
        {
            *focus = None;
        }
        self.listing = Some(listing);
    }
    /// Opens Restore with the backups, or refreshes it keeping its focus.
    fn backed_up(&mut self, save: SaveKey, backups: Vec<BackupRecord>) {
        self.backups_requested = false;
        if self
            .actions
            .as_ref()
            .is_none_or(|actions| actions.save != save)
        {
            return;
        }
        let focus = match self.restore.take() {
            None => backups.first().map(|backup| backup.name.clone()),
            Some(old) => match old.focus {
                Some(name) if backups.iter().any(|backup| backup.name == name) => Some(name),
                focus => {
                    let at = focus
                        .and_then(|name| old.backups.iter().position(|b| b.name == name))
                        .unwrap_or(0);
                    let at = at.min(backups.len().saturating_sub(1));
                    backups.get(at).map(|backup| backup.name.clone())
                }
            },
        };
        self.restore = Some(Restore { backups, focus });
    }
    fn chosen(&mut self, path: Option<PathBuf>) {
        let (Some(pick), Some(path)) = (self.pick.take(), path) else {
            return;
        };
        match pick {
            Pick::Export(save) => self.start(SavesCommand::Export { save, folder: path }),
            Pick::Import(target) => {
                let focus = if target.device {
                    ImportFocus::Device(Choices::new(2))
                } else {
                    ImportFocus::User(None)
                };
                self.import = Some(Import {
                    target,
                    source: path,
                    focus,
                });
            }
        }
    }
    /// A restore closes Restore, a delete closes the actions; the page (and
    /// Restore, while open) is listed again. Export changes no save.
    fn finished(&mut self, result: Result<String, String>) {
        let Some(job) = self.job.take() else {
            return;
        };
        let done = result.is_ok();
        self.error = result.err().unwrap_or_default();
        match job.command {
            SavesCommand::Restore { .. } if done => self.restore = None,
            SavesCommand::Delete(_) if done => {
                self.actions = None;
                self.restore = None;
            }
            _ => {}
        }
        if !matches!(job.command, SavesCommand::Export { .. }) {
            self.list();
        }
        if self.restore.is_some() {
            self.list_backups();
        }
    }
    /// The oldest outstanding request failed: the worker answers in order,
    /// and a listing is always sent before the backups it goes with. A page
    /// that could not be listed opens empty with the error.
    fn failed(&mut self, message: String) {
        self.error = message;
        if self.backups_requested && !self.listing_requested {
            self.backups_requested = false;
            return;
        }
        if !self.listing_requested {
            if self.job.as_ref().is_some_and(|job| job.id.is_none()) {
                self.job = None;
            }
            return;
        }
        self.listing_requested = false;
        if self.listing.is_none() {
            let title = match self.page {
                SavesPage::Game(title) => self.game.clone().unwrap_or(format!("{title:016x}")),
                SavesPage::User(user) => user.to_string(),
            };
            let listing = SavesListing {
                page: self.page,
                title,
                rows: Vec::new(),
                users: Vec::new(),
                imports_device: false,
            };
            self.focus = page_rows(&listing).first().copied();
            self.listing = Some(listing);
            self.unreadable = true;
        }
    }

    fn send(&mut self, command: Command) -> bool {
        match self.port.try_send(command) {
            Ok(()) => true,
            Err(error) => {
                self.error = queue_failed(error);
                false
            }
        }
    }
    fn list(&mut self) {
        let command = match self.page {
            SavesPage::Game(title) => SavesCommand::ListGame(title),
            SavesPage::User(user) => SavesCommand::ListUser(user),
        };
        self.listing_requested = self.send(Command::Saves(command));
    }
    fn list_backups(&mut self) {
        let Some(actions) = &self.actions else {
            return;
        };
        let command = SavesCommand::ListBackups(actions.save);
        self.backups_requested = self.send(Command::Saves(command));
    }
    fn start(&mut self, command: SavesCommand) {
        self.error.clear();
        if self.send(Command::Saves(command.clone())) {
            self.job = Some(Job {
                command,
                id: None,
                progress: None,
            });
        }
    }
    fn choose(&mut self, pick: Pick) {
        self.error.clear();
        let choice = match pick {
            Pick::Export(_) => FileChoice::SaveExport,
            Pick::Import(_) => FileChoice::SaveImport,
        };
        if self.send(Command::ChooseFile(choice)) {
            self.pick = Some(pick);
        }
    }

    fn record(&self, save: SaveKey) -> Option<&SaveRecord> {
        let rows = &self.listing.as_ref()?.rows;
        rows.iter()
            .map(|row| &row.record)
            .find(|record| record.key == save)
    }
    fn actions_record(&self) -> Option<&SaveRecord> {
        self.record(self.actions.as_ref()?.save)
    }
    /// The state of every backup row: restoring and deleting a backup both
    /// wait for the game to stop.
    fn backup_rows(&self, playing: Playing) -> Availability {
        self.actions
            .as_ref()
            .map_or(Ok(()), |actions| stop_for(actions.save.title, playing))
    }
    fn import_row(&self, playing: Playing) -> Availability {
        match self.page {
            _ if self.unreadable => Err(None),
            SavesPage::Game(title) => stop_for(title, playing),
            SavesPage::User(_) => Ok(()),
        }
    }
    /// The confirmation closes when what it asks about is gone or dimmed.
    fn question_holds(&self, playing: Playing) -> bool {
        let Some((question, _)) = &self.question else {
            return true;
        };
        let backup = |name: &String| {
            self.backup_rows(playing).is_ok()
                && self
                    .restore
                    .as_ref()
                    .is_some_and(|restore| restore.backups.iter().any(|b| b.name == *name))
        };
        match question {
            Question::DeleteSave => {
                self.restore.is_none()
                    && self.actions_record().is_some_and(|record| {
                        SaveAction::Delete.shown(record)
                            && SaveAction::Delete.availability(record, playing).is_ok()
                    })
            }
            Question::Restore(name) | Question::DeleteBackup(name) => backup(name),
        }
    }

    /// What the top layer accepts, as its hint lists it.
    pub(super) fn prompts(&self) -> Prompts {
        if self.opening() {
            return Prompts {
                back: Some("Back"),
                ..Default::default()
            };
        }
        if self.job.is_some() {
            return Prompts::default();
        }
        if self.question.is_some() || self.import.is_some() {
            return Choices::prompts();
        }
        Prompts {
            moves: true,
            accept: Some("Select"),
            x: self.restore.as_ref().map(|_| "Delete"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    /// Closes a confirmation whose save or backup is gone or dimmed, as the
    /// running game or a new listing may leave it.
    pub(super) fn follow(&mut self, playing: Playing) {
        if !self.question_holds(playing) {
            self.question = None;
        }
    }
    /// Applies one action to the top layer. True when the page closes.
    pub(super) fn act(&mut self, action: Action, playing: Playing) -> bool {
        if self.opening() {
            return action == Action::Back;
        }
        self.follow(playing);
        if self.job.is_some() || self.pick.is_some() {
            return false;
        }
        // An answer is outstanding: nothing may start another request. The
        // focus still moves, and Back still closes the top layer or the page:
        // an answer for a closed layer changes nothing.
        let waiting = self.listing_requested || self.backups_requested;
        if waiting && matches!(action, Action::Accept | Action::X) {
            return false;
        }
        if let Some((_, choices)) = &mut self.question {
            if let Some(outcome) = choices.act(action) {
                let (question, _) = self.question.take().expect("question");
                if outcome == Outcome::Choose(0) {
                    self.answer(question);
                }
            }
            return false;
        }
        if action == Action::Back {
            return self.back();
        }
        if self.import.is_some() {
            self.act_import(action);
        } else if self.restore.is_some() {
            self.act_restore(action, playing);
        } else if self.actions.is_some() {
            self.act_actions(action, playing);
        } else {
            self.act_page(action, playing);
        }
        false
    }
    /// Back closes the top layer, or the page.
    fn back(&mut self) -> bool {
        self.error.clear();
        if self.import.take().is_some() || self.restore.take().is_some() {
            return false;
        }
        match self.actions.take() {
            Some(actions) => {
                self.focus = Some(PageRow::Save(actions.save));
                false
            }
            None => true,
        }
    }
    fn answer(&mut self, question: Question) {
        let Some(actions) = &self.actions else {
            return;
        };
        let save = actions.save;
        self.start(match question {
            Question::DeleteSave => SavesCommand::Delete(save),
            Question::Restore(backup) => SavesCommand::Restore { save, backup },
            Question::DeleteBackup(backup) => SavesCommand::DeleteBackup { save, backup },
        });
    }
    fn act_page(&mut self, action: Action, playing: Playing) {
        let Some(listing) = &self.listing else {
            return;
        };
        let rows = page_rows(listing);
        let imports_device = listing.imports_device;
        match (action, self.focus) {
            (Action::Up | Action::Down, Some(focus)) => {
                let at = rows.iter().position(|row| *row == focus).unwrap_or(0);
                self.focus = Some(rows[step(at, rows.len(), delta(action), Ends::Clamp)]);
            }
            (Action::Accept, Some(PageRow::Save(save))) => {
                let Some(record) = self.record(save) else {
                    return;
                };
                let focus = SaveAction::first_shown(record);
                self.error.clear();
                self.actions = Some(Actions { save, focus });
            }
            (Action::Accept, Some(PageRow::Import)) => {
                if let SavesPage::Game(title) = self.page
                    && self.import_row(playing).is_ok()
                {
                    let device = imports_device;
                    self.choose(Pick::Import(Target { title, device }));
                }
            }
            _ => {}
        }
    }
    fn act_actions(&mut self, action: Action, playing: Playing) {
        let (Some(actions), Some(record)) = (&self.actions, self.actions_record()) else {
            return;
        };
        let (save, focus) = (actions.save, actions.focus);
        match action {
            Action::Up | Action::Down => {
                let shown: Vec<_> = SaveAction::ALL
                    .iter()
                    .copied()
                    .filter(|action| action.shown(record))
                    .collect();
                let at = shown.iter().position(|shown| *shown == focus).unwrap_or(0);
                let focus = shown[step(at, shown.len(), delta(action), Ends::Clamp)];
                if let Some(actions) = &mut self.actions {
                    actions.focus = focus;
                }
            }
            Action::Accept if focus.availability(record, playing).is_ok() => match focus {
                SaveAction::BackUp => self.start(SavesCommand::BackUp(save)),
                SaveAction::Restore => {
                    self.error.clear();
                    self.list_backups();
                }
                SaveAction::Export => self.choose(Pick::Export(save)),
                SaveAction::Import => {
                    let target = Target {
                        title: save.title,
                        device: save.user.is_none(),
                    };
                    self.choose(Pick::Import(target));
                }
                SaveAction::Delete => self.question = Some((Question::DeleteSave, Choices::new(2))),
            },
            _ => {}
        }
    }
    fn act_restore(&mut self, action: Action, playing: Playing) {
        let rows = self.backup_rows(playing);
        let Some(restore) = &mut self.restore else {
            return;
        };
        let Some(focus) = restore.focus.clone() else {
            return;
        };
        let question = match action {
            Action::Up | Action::Down => {
                let backups = &restore.backups;
                let at = backups.iter().position(|b| b.name == focus).unwrap_or(0);
                let at = step(at, backups.len(), delta(action), Ends::Clamp);
                restore.focus = Some(backups[at].name.clone());
                return;
            }
            Action::Accept => Question::Restore(focus),
            Action::X => Question::DeleteBackup(focus),
            _ => return,
        };
        if rows.is_ok() {
            self.question = Some((question, Choices::new(2)));
        }
    }
    fn act_import(&mut self, action: Action) {
        let Some(import) = &mut self.import else {
            return;
        };
        let users = self.listing.as_ref().map_or(&[][..], |l| &l.users[..]);
        let user = match &mut import.focus {
            ImportFocus::Device(choices) => match choices.act(action) {
                Some(Outcome::Choose(0)) => None,
                Some(_) => {
                    self.import = None;
                    return;
                }
                None => return,
            },
            ImportFocus::User(focus) => {
                // The users, then Cancel.
                let rows: Vec<_> = users
                    .iter()
                    .map(|user| Some(user.id))
                    .chain([None])
                    .collect();
                let at = rows
                    .iter()
                    .position(|row| row == focus)
                    .unwrap_or(rows.len() - 1);
                match action {
                    Action::Up | Action::Down => {
                        *focus = rows[step(at, rows.len(), delta(action), Ends::Clamp)];
                        return;
                    }
                    Action::Accept => match *focus {
                        Some(user) => Some(user),
                        None => {
                            self.import = None;
                            return;
                        }
                    },
                    _ => return,
                }
            }
        };
        let import = self.import.take().expect("import");
        let save = SaveKey {
            title: import.target.title,
            user,
        };
        self.start(SavesCommand::Import {
            save,
            source: import.source,
        });
    }
}

fn delta(action: Action) -> isize {
    if action == Action::Up { -1 } else { 1 }
}
