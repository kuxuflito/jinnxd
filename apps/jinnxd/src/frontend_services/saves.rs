//! The Saves screens' service: answers listings and runs save jobs on the
//! frontend services worker, one at a time like every other file job.
use super::{
    lease::{Resources, base_title},
    panels::id,
    store::Result,
    worker::Output,
};
use jinnxd_catalog::{ContentLoader, LaunchOptions};
use jinnxd_content::nacp::Nacp;
use jinnxd_diagnostics::saves::{Job, Replaced, SaveError, SaveKey, SaveManager, SaveRecord};
use jinnxd_host::{frontend::services::*, ui::Entry};
use jinnxd_services::application::{AccountStore, UserId};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

const LOG: &str = "Application";
/// Longest path and backup name a command may carry.
const MAX_PATH_BYTES: usize = 4096;
const MAX_BACKUP_NAME_BYTES: usize = 255;

/// What the Saves service borrows from the backend for one command.
pub(super) struct Context<'a> {
    pub resources: &'a Resources,
    pub accounts: &'a AccountStore,
    pub entries: &'a [Entry],
    pub loader: &'a mut ContentLoader,
    pub options: LaunchOptions,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    BackUp,
    Restore,
    Import,
    Export,
    Delete,
    DeleteBackup,
}
impl Task {
    fn label(self) -> &'static str {
        match self {
            Self::BackUp => "Backing up…",
            Self::Restore => "Restoring…",
            Self::Import => "Importing…",
            Self::Export => "Exporting…",
            Self::Delete | Self::DeleteBackup => "Deleting…",
        }
    }
    /// Export only copies a finished backup; every other job reads or writes
    /// the save, so its game may not run or start meanwhile.
    fn holds_the_game(self) -> bool {
        self != Self::Export
    }
    fn cancellable(self) -> bool {
        !matches!(self, Self::Delete | Self::DeleteBackup)
    }
}

/// A request's answer is never dropped for a later update: the Saves screen
/// waits for it.
fn answer(output: &Output, event: SavesEvent) -> Result<()> {
    output
        .try_emit(Event::Saves(event))
        .map_err(|_| "Busy. Try again.".into())
}

/// The command's paths and names fit the service port's limits.
pub(super) fn accepts(command: &SavesCommand) -> bool {
    match command {
        SavesCommand::Restore { backup, .. } | SavesCommand::DeleteBackup { backup, .. } => {
            backup.len() <= MAX_BACKUP_NAME_BYTES
        }
        SavesCommand::Export { folder: path, .. } | SavesCommand::Import { source: path, .. } => {
            path.as_os_str().len() <= MAX_PATH_BYTES
        }
        _ => true,
    }
}

pub(super) struct Saves {
    data: PathBuf,
    /// Opened on the first Saves command, so the frontend's start does not
    /// wait for the save repository's startup recovery.
    manager: Option<SaveManager>,
    /// Each game's icon by package path and title; `None` when it has none.
    icons: HashMap<(PathBuf, u64), Option<Arc<[u8]>>>,
}
impl Saves {
    pub fn new(data: PathBuf) -> Self {
        Self {
            data,
            manager: None,
            icons: HashMap::new(),
        }
    }

    pub fn command(
        &mut self,
        command: SavesCommand,
        mut context: Context<'_>,
        output: &Output,
    ) -> Result<()> {
        match command {
            SavesCommand::ListGame(title) => self.list_game(title, context, output),
            SavesCommand::ListUser(user) => self.list_user(user, context, output),
            SavesCommand::ListBackups(save) => {
                let backups = self.manager()?.backups(save);
                answer(output, SavesEvent::Backups { save, backups })
            }
            SavesCommand::BackUp(save) => {
                self.job(Task::BackUp, save, &context, output, |manager, job| {
                    manager.back_up(save, job).map(|path| path_text(&path))
                })
            }
            SavesCommand::Restore { save, backup } => {
                let control = control(&mut context, save.title);
                self.job(Task::Restore, save, &context, output, |manager, job| {
                    manager
                        .restore(save, &backup, control.as_ref(), job)
                        .map(automatic_backup)
                })
            }
            SavesCommand::Import { save, source } => {
                let control = control(&mut context, save.title);
                self.job(Task::Import, save, &context, output, |manager, job| {
                    manager
                        .import(save, &source, control.as_ref(), job)
                        .map(automatic_backup)
                })
            }
            SavesCommand::Export { save, folder } => {
                let game = game_name(context.entries, save.title);
                self.job(Task::Export, save, &context, output, |manager, job| {
                    manager
                        .export(save, &folder, &game, job)
                        .map(|path| path_text(&path))
                })
            }
            SavesCommand::Delete(save) => {
                self.job(Task::Delete, save, &context, output, |manager, _| {
                    manager.delete(save).map(|()| String::new())
                })
            }
            SavesCommand::DeleteBackup { save, backup } => {
                self.job(Task::DeleteBackup, save, &context, output, |manager, _| {
                    manager
                        .delete_backup(save, &backup)
                        .map(|()| backup.clone())
                })
            }
        }
    }

    fn manager(&mut self) -> Result<&mut SaveManager> {
        if self.manager.is_none() {
            self.manager = Some(SaveManager::open(&self.data).map_err(|error| {
                log::error!(target: LOG, "Couldn't open the saves: {error}");
                SaveError::ReadFailed.to_string()
            })?);
        }
        Ok(self.manager.as_mut().unwrap())
    }

    fn list_game(&mut self, title: u64, mut context: Context<'_>, output: &Output) -> Result<()> {
        let users = users(context.accounts);
        let order = users.iter().map(|user| user.id).collect::<Vec<_>>();
        let records = self
            .manager()?
            .list_game(title, &order)
            .map_err(|e| e.to_string())?;
        let declared = control(&mut context, title)
            .filter(|nacp| nacp.user_save_size() > 0 || nacp.device_save_size() > 0);
        // The NACP decides when it declares a save; else a game whose saves are
        // all device saves imports into the device save.
        let imports_device = match declared {
            Some(nacp) => nacp.user_save_size() <= 0,
            None => {
                let mut saves = records.iter().filter(|record| record.has_save).peekable();
                saves.peek().is_some() && saves.all(|record| record.key.user.is_none())
            }
        };
        let rows = records
            .into_iter()
            .map(|record| {
                let picture = record
                    .key
                    .user
                    .and_then(|owner| user(&users, owner)?.picture.clone());
                row(record, picture, &users, context.entries)
            })
            .collect();
        let listing = SavesListing {
            page: SavesPage::Game(title),
            title: game_name(context.entries, title),
            rows,
            users,
            imports_device,
        };
        answer(output, SavesEvent::Listing(listing))
    }

    fn list_user(
        &mut self,
        owner: UserId,
        mut context: Context<'_>,
        output: &Output,
    ) -> Result<()> {
        let records = self
            .manager()?
            .list_user(owner)
            .map_err(|e| e.to_string())?;
        let users = users(context.accounts);
        let rows = records
            .into_iter()
            .map(|record| {
                let picture = self.icon(&mut context, record.key.title);
                row(record, picture, &users, context.entries)
            })
            .collect();
        let listing = SavesListing {
            page: SavesPage::User(owner),
            title: owner_name(&users, owner),
            rows,
            users,
            imports_device: false,
        };
        answer(output, SavesEvent::Listing(listing))
    }

    /// The game's icon from its library entry, read once per package.
    fn icon(&mut self, context: &mut Context<'_>, title: u64) -> Option<Arc<[u8]>> {
        let entry = context
            .entries
            .iter()
            .find(|entry| entry.application_id == title)?;
        self.icons
            .entry((entry.path.clone(), title))
            .or_insert_with(|| {
                match context
                    .loader
                    .inspect_artwork(&entry.path, title, context.options)
                {
                    Ok(icon) => icon.map(Arc::from),
                    Err(error) => {
                        log::warn!(target: LOG, "Couldn't read the icon of {title:016x}: {error}");
                        None
                    }
                }
            })
            .clone()
    }

    /// Runs one save job with progress, a terminal result, and cancellation at
    /// shutdown (its progress offers no Cancel).
    /// The outcome, including the refusal of a job on a running game, goes to
    /// the job's `JobFinished`, so a failed job is not an error of the command.
    fn job(
        &mut self,
        task: Task,
        save: SaveKey,
        context: &Context<'_>,
        output: &Output,
        work: impl FnOnce(&mut SaveManager, &mut Job<'_>) -> std::result::Result<String, SaveError>,
    ) -> Result<()> {
        let game = base_title(save.title);
        let manager = self.manager()?;
        let job = id();
        let cancel = output.job(job, task.cancellable())?;
        if task.holds_the_game() && context.resources.ensure_idle(Some(game)).is_err() {
            output.finish(job, Err(SaveError::StopTheGameFirst.to_string()));
            return Ok(());
        }
        let progress = |current| {
            output.emit(Event::Progress(Progress {
                job,
                label: task.label().into(),
                current,
                total: Some(100),
                // Save tasks cannot be cancelled from the screen; the flag is
                // for shutdown.
                cancellable: false,
            }))
        };
        progress(0);
        let mut report = |percent: u8| progress(percent.into());
        let run = || work(manager, &mut Job::new(&cancel, &mut report));
        let result = if task.holds_the_game() {
            match context.resources.holding_saves(game, run) {
                Ok(result) => result,
                Err(_) => Err(SaveError::StopTheGameFirst),
            }
        } else {
            run()
        };
        output.finish(job, result.map_err(|error| error.to_string()));
        Ok(())
    }
}

fn row(
    record: SaveRecord,
    picture: Option<Arc<[u8]>>,
    users: &[SavesUser],
    entries: &[Entry],
) -> SaveRow {
    SaveRow {
        game: game_name(entries, record.key.title),
        owner: record.key.user.map(|owner| owner_name(users, owner)),
        picture,
        record,
    }
}

/// Every user in the account store's order, with the name and picture.
fn users(accounts: &AccountStore) -> Vec<SavesUser> {
    accounts
        .users()
        .into_iter()
        .map(|profile| SavesUser {
            id: profile.user_id,
            name: profile.name.unwrap_or_else(|| profile.user_id.to_string()),
            picture: profile
                .image
                .filter(|image| !image.is_empty())
                .map(Arc::from),
        })
        .collect()
}

fn user(users: &[SavesUser], id: UserId) -> Option<&SavesUser> {
    users.iter().find(|user| user.id == id)
}

/// The user's name, or the user ID for a user who is gone.
fn owner_name(users: &[SavesUser], id: UserId) -> String {
    user(users, id).map_or_else(|| id.to_string(), |user| user.name.clone())
}

/// The game's control properties from its library entry; `None` when it has
/// no entry or none can be read, and a created save gets placeholder sizes.
fn control(context: &mut Context<'_>, title: u64) -> Option<Nacp> {
    let entry = context
        .entries
        .iter()
        .find(|entry| entry.application_id == title)?;
    match context
        .loader
        .application_control(&entry.path, title, context.options)
    {
        Ok(control) => control,
        Err(error) => {
            log::warn!(target: LOG, "Couldn't read the control data of {title:016x}: {error}");
            None
        }
    }
}

fn game_name(entries: &[Entry], title: u64) -> String {
    entries
        .iter()
        .find(|entry| entry.application_id == title)
        .map_or_else(|| format!("{title:016x}"), |entry| entry.name.clone())
}

fn path_text(path: &Path) -> String {
    path.display().to_string()
}

/// A restore's or import's result: its automatic backup, if it made one.
fn automatic_backup(replaced: Replaced) -> String {
    replaced
        .automatic
        .as_deref()
        .map(path_text)
        .unwrap_or_default()
}
