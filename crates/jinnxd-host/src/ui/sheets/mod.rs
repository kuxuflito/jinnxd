//! The library's own sheets: the emulator's menu with its search keyboard, a
//! game's details, the launch prompts, Problems and the Precompile page. The
//! menu and the details are panels beside the library's row. One document
//! shows the open sheet, so going from one to the next swaps it in place. The
//! sheets keep the latest precompile snapshot, which the library draws too,
//! and the session's library query, which the menu edits.
mod markup;
mod menu;
pub(super) use markup::Shown;
pub(super) mod prep;
mod problems;
#[cfg(test)]
mod tests;

use super::{
    Entry, FrontendAction, Library,
    focus::{Ends, step},
    input::Action,
    keyboard::Keyboard,
    library::LibraryQuery,
    prompts::Prompts,
    services::ServiceModel,
};
use crate::{
    ShaderProgress,
    frontend::services::{
        Command, GpuIdentity, LocalServer, LocalServers, PrecompileCommand, PrecompileState,
        Preparation, SaveResolution, Screen, ShaderPart,
    },
};

/// The details' rows, in order; the first two share a line.
const PLAY: usize = 0;
const FAVORITE: usize = 1;
const SETTINGS: usize = 2;
const MODS: usize = 3;
const CONTENT: usize = 4;
const SAVES: usize = 5;
const PRECOMPILE: usize = 6;
const TOOLS: usize = 7;
const ROWS: usize = 8;
/// The rows of a game that a server also has.
const SYNC: usize = ROWS;
const SAVE_CONFLICT: usize = ROWS + 1;

fn detail_rows(entry: &Entry, library: &Library) -> usize {
    ROWS + usize::from(library.supports_sync(entry)) + usize::from(library.save_conflict(entry))
}

/// The row of the details that `action` moves to from `focus`.
fn detail_step(focus: usize, action: Action, rows: usize) -> usize {
    match action {
        Action::Left | Action::Right if focus <= FAVORITE => focus ^ 1,
        Action::Up if focus <= FAVORITE => rows - 1,
        Action::Down if focus <= FAVORITE => SETTINGS,
        Action::Up if focus == SETTINGS => PLAY,
        Action::Up => focus - 1,
        Action::Down => (focus + 1) % rows,
        _ => focus,
    }
}

/// The Stop precompiling prompt's actions.
const STOP_AND_PLAY: usize = 0;
const CANCEL: usize = 1;
/// The not-precompiled prompt's actions.
const PRECOMPILE_FIRST: usize = 0;

#[derive(Clone, Debug)]
pub(super) struct Details {
    /// The game as the library has it.
    entry: Entry,
    focus: usize,
    /// A favourite change is on its way: the sheet takes no input.
    saving: bool,
    error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PromptKind {
    /// A job runs: stop it and play, or cancel.
    StopPrecompiling,
    /// The game needs precompiling again or is partly precompiled.
    NotPrecompiled,
}

#[derive(Clone, Debug)]
pub(super) struct Prompt {
    kind: PromptKind,
    entry: Entry,
    focus: usize,
}

pub(super) enum Sheet {
    Details(Details),
    SaveConflict {
        details: Details,
        focus: usize,
    },
    Prompt(Prompt),
    /// The Precompile page: the jobs, the queue's toggle and Back.
    Precompile {
        focus: usize,
    },
    Menu {
        focus: usize,
    },
    /// Asks before jinnxd closes with a game running.
    Exit {
        focus: usize,
    },
    Servers {
        focus: usize,
    },
    ServerIdentity {
        server: LocalServer,
        focus: usize,
    },
    ServerAddress(Keyboard),
    ServerFingerprint {
        address: String,
        keyboard: Keyboard,
    },
    /// The menu's search keyboard.
    Search(Keyboard),
    /// The library's problems, `page` of their pages.
    Problems {
        focus: usize,
        page: usize,
    },
}

/// What the frontend does for a sheet's action.
#[derive(Debug)]
pub(super) enum Effect {
    Frontend(FrontendAction),
    /// Opens the game's Saves page over Details.
    Saves(Entry),
    Content(Entry, crate::frontend::services::GameContentPage),
    GameTools(Option<Entry>),
    /// The library's refresh: cancels a running scan, else scans.
    Refresh,
    /// Opens Game folders over the sheet.
    Folders,
    /// Opens the Users page over the sheet.
    Users,
    /// Opens Controllers over the sheet.
    Controllers,
}

/// The game is a Switch 2 game this computer cannot run.
pub(super) fn unsupported_nx2(entry: &Entry, nx2_supported: bool) -> bool {
    entry.target == jinnxd_content::GuestTarget::Nx2 && !nx2_supported
}

/// The frontend's state the sheets act on.
pub(super) struct Context<'a> {
    pub(super) services: Option<&'a mut ServiceModel>,
    /// The running game.
    pub(super) active: Option<&'a Entry>,
    /// A library scan runs: no precompile job may be asked for.
    pub(super) scanning: bool,
    pub(super) library: &'a Library,
    /// Whether this CPU supports the instruction set Switch 2 games require.
    pub(super) nx2_supported: bool,
}
impl Context<'_> {
    fn send(&mut self, command: Command) -> bool {
        self.services
            .as_mut()
            .is_some_and(|services| services.send(command))
    }
    fn is_active(&self, entry: &Entry) -> bool {
        self.active.is_some_and(|active| same_game(active, entry))
    }
}

#[derive(Default)]
pub(super) struct Sheets {
    preparation: Preparation,
    servers: LocalServers,
    sheet: Option<Sheet>,
    /// Which games the library shows; it lasts for the session.
    query: LibraryQuery,
    /// The game and job whose shader part the frontend runs.
    shader_part: Option<(u64, u64)>,
    /// The shader part's progress and end that have not reached the
    /// services yet.
    unsent_progress: Option<(u64, ShaderProgress)>,
    unsent: Option<(u64, Result<(), String>)>,
    /// The frontend's GPU, until the services have it.
    unsent_gpu: Option<GpuIdentity>,
}
impl Sheets {
    pub(super) fn preparation(&self) -> &Preparation {
        &self.preparation
    }
    /// A sheet shows over the library; a screen opened from it shows over
    /// the sheet.
    pub(super) fn over_library(&self) -> bool {
        self.sheet.is_some()
    }
    /// The library is no longer shown: its sheets close.
    pub(super) fn leave_library(&mut self) {
        self.sheet = None;
    }
    /// The open keyboard.
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        match &self.sheet {
            Some(
                Sheet::Search(keyboard)
                | Sheet::ServerAddress(keyboard)
                | Sheet::ServerFingerprint { keyboard, .. },
            ) => Some(keyboard),
            _ => None,
        }
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        match &mut self.sheet {
            Some(
                Sheet::Search(keyboard)
                | Sheet::ServerAddress(keyboard)
                | Sheet::ServerFingerprint { keyboard, .. },
            ) => Some(keyboard),
            _ => None,
        }
    }
    pub(super) fn menu_shown(&self) -> bool {
        matches!(self.sheet, Some(Sheet::Menu { .. }))
    }
    /// The menu or a game's details show beside the row.
    pub(super) fn panel_shown(&self) -> bool {
        self.menu_shown() || self.details_entry().is_some()
    }
    pub(super) fn details_entry(&self) -> Option<&Entry> {
        match &self.sheet {
            Some(Sheet::Details(details)) => Some(&details.entry),
            _ => None,
        }
    }
    pub(super) fn open_details(&mut self, entry: Entry) {
        self.sheet = Some(Sheet::Details(Details {
            entry,
            focus: PLAY,
            saving: false,
            error: None,
        }));
    }
    /// The library changed: the open details show the game as it is now.
    pub(super) fn library_changed(&mut self, library: &Library) {
        if let Some(Sheet::Details(details)) = &mut self.sheet
            && let Some(entry) = library
                .entries()
                .iter()
                .find(|entry| same_game(entry, &details.entry))
        {
            details.entry = entry.clone();
        }
    }
    /// A new snapshot. The Stop precompiling prompt closes when the job ended
    /// and none starts next; between two jobs it stays and shows the next.
    pub(super) fn preparation_changed(&mut self, preparation: Preparation) {
        self.preparation = preparation;
        let rows = prep::jobs(&self.preparation).len() + 2;
        match &mut self.sheet {
            Some(Sheet::Precompile { focus }) => *focus = (*focus).min(rows - 1),
            Some(Sheet::Prompt(Prompt {
                kind: PromptKind::StopPrecompiling,
                ..
            })) if self.preparation.running.is_none()
                && (self.preparation.paused || self.preparation.queue.is_empty()) =>
            {
                self.sheet = None
            }
            _ => {}
        }
    }
    /// The services' answer to a favorite change. The error of a game whose
    /// details are not open is the caller's to show.
    pub(super) fn favorite_set(
        &mut self,
        title: u64,
        result: Result<bool, String>,
    ) -> Result<(), String> {
        let Some(Sheet::Details(details)) = &mut self.sheet else {
            return result.map(drop);
        };
        if details.entry.application_id != title {
            return result.map(drop);
        }
        details.saving = false;
        match result {
            Ok(favorite) => details.entry.facts.favorite = favorite,
            Err(error) => details.error = Some(error),
        }
        Ok(())
    }

    /// The frontend started a job's shader part.
    pub(super) fn shaders_started(&mut self, part: &ShaderPart) {
        self.shader_part = Some((part.entry.application_id, part.job));
    }
    pub(super) fn preparing_shaders(&self) -> bool {
        self.shader_part.is_some()
    }
    /// The shader part's progress; one that a full queue holds back is sent
    /// with the next poll, unless a newer one replaces it.
    pub(super) fn shader_progress(
        &mut self,
        progress: ShaderProgress,
        services: Option<&mut ServiceModel>,
    ) {
        if let Some((_, job)) = self.shader_part {
            self.unsent_progress = Some((job, progress));
            self.retry(services);
        }
    }
    /// The shader part ended, or did not start; the services hear of it.
    pub(super) fn shaders_finished(
        &mut self,
        result: Result<(), String>,
        services: Option<&mut ServiceModel>,
    ) {
        if let Some((_, job)) = self.shader_part.take() {
            self.unsent = Some((job, result));
            self.retry(services);
        }
    }
    /// The frontend's device opened; the services hear of its GPU.
    pub(super) fn gpu_opened(&mut self, gpu: GpuIdentity, services: Option<&mut ServiceModel>) {
        self.unsent_gpu = Some(gpu);
        self.retry(services);
    }
    /// Sends what a full queue held back: the GPU, the progress, then the
    /// end.
    pub(super) fn retry(&mut self, services: Option<&mut ServiceModel>) {
        let Some(services) = services else {
            return;
        };
        if let Some(gpu) = self.unsent_gpu.take() {
            let command = Command::Precompile(PrecompileCommand::Gpu(gpu.clone()));
            if services.port.try_send(command).is_err() {
                self.unsent_gpu = Some(gpu);
                return;
            }
        }
        if let Some((job, progress)) = self.unsent_progress {
            let command = Command::Precompile(PrecompileCommand::ShaderProgress { job, progress });
            if services.port.try_send(command).is_err() {
                return;
            }
            self.unsent_progress = None;
        }
        if let Some((job, result)) = self.unsent.take() {
            let command = Command::Precompile(PrecompileCommand::ShadersFinished {
                job,
                result: result.clone(),
            });
            if services.port.try_send(command).is_err() {
                self.unsent = Some((job, result));
            }
        }
    }

    /// A launch the player asked for in the library: a running job asks to be
    /// stopped first, a game that is not fully precompiled offers to
    /// precompile first.
    pub(super) fn launch(&mut self, entry: Entry, context: &mut Context) -> Option<FrontendAction> {
        if unsupported_nx2(&entry, context.nx2_supported) {
            self.open_details(entry);
            return None;
        }
        if self.preparation.running.is_some() {
            self.prompt(PromptKind::StopPrecompiling, entry);
            return None;
        }
        let state = prep::game(&self.preparation, entry.application_id).map(|game| game.state);
        if matches!(
            state,
            Some(PrecompileState::Stale | PrecompileState::Partial)
        ) {
            self.prompt(PromptKind::NotPrecompiled, entry);
            return None;
        }
        Some(self.start(entry, context))
    }
    fn prompt(&mut self, kind: PromptKind, entry: Entry) {
        let focus = match kind {
            PromptKind::StopPrecompiling => CANCEL,
            PromptKind::NotPrecompiled => PRECOMPILE_FIRST,
        };
        self.sheet = Some(Sheet::Prompt(Prompt { kind, entry, focus }));
    }
    /// Every launch stops a queue that has work, which then waits for the
    /// player to start it again.
    fn start(&mut self, entry: Entry, context: &mut Context) -> FrontendAction {
        let preparation = &self.preparation;
        let work =
            preparation.running.is_some() || (!preparation.paused && !preparation.queue.is_empty());
        if work {
            context.send(Command::Precompile(PrecompileCommand::Pause));
        }
        FrontendAction::Launch(entry)
    }
    /// Stopping the running job also stops the shader part the frontend runs
    /// for it.
    fn stop_shaders(&self, title: Option<u64>) -> Option<Effect> {
        let running = self.preparation.running?;
        (self.shader_part.is_some_and(|(game, _)| game == running)
            && title.is_none_or(|title| title == running))
        .then_some(Effect::Frontend(FrontendAction::Stop))
    }

    pub(super) fn prompts(&self) -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            x: matches!(self.sheet, Some(Sheet::Precompile { .. })).then_some("Remove"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    pub(super) fn act(&mut self, action: Action, context: &mut Context) -> Option<Effect> {
        match self.sheet.take()? {
            Sheet::Details(details) => self.act_details(details, action, context),
            Sheet::SaveConflict { details, focus } => {
                self.act_save_conflict(details, focus, action, context);
                None
            }
            Sheet::Prompt(prompt) => self.act_prompt(prompt, action, context),
            Sheet::Precompile { focus } => self.act_precompile(focus, action, context),
            Sheet::Menu { focus } => self.act_menu(focus, action, context),
            Sheet::Exit { focus } => self.act_exit(focus, action),
            Sheet::Servers { focus } => {
                self.act_servers(focus, action);
                None
            }
            Sheet::ServerIdentity { server, focus } => {
                self.act_server_identity(server, focus, action, context);
                None
            }
            Sheet::ServerAddress(keyboard) => {
                self.act_server_address(keyboard, action);
                None
            }
            Sheet::ServerFingerprint { address, keyboard } => {
                self.act_server_fingerprint(address, keyboard, action, context);
                None
            }
            Sheet::Search(keyboard) => self.act_search(keyboard, action, context),
            Sheet::Problems { focus, page } => self.act_problems(focus, page, action, context),
        }
    }
    fn act_details(
        &mut self,
        mut details: Details,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        if details.saving {
            self.sheet = Some(Sheet::Details(details));
            return None;
        }
        match action {
            Action::Back | Action::Details => return None,
            Action::Menu => {
                self.open_menu();
                return None;
            }
            Action::Accept | Action::Favorite => {}
            _ => {
                let rows = detail_rows(&details.entry, context.library);
                details.focus = detail_step(details.focus, action, rows);
                self.sheet = Some(Sheet::Details(details));
                return None;
            }
        }
        let entry = details.entry.clone();
        let title = entry.application_id;
        let row = if action == Action::Favorite {
            FAVORITE
        } else {
            details.focus
        };
        let mut effect = None;
        let mut keep = true;
        match row {
            PLAY => {
                if context.library.needs_download(&entry.path) {
                    context.send(Command::DownloadRelease(entry.path));
                } else if context.is_active(&entry) {
                    keep = false;
                    effect = Some(Effect::Frontend(FrontendAction::Resume));
                } else if !unsupported_nx2(&entry, context.nx2_supported) {
                    keep = false;
                    effect = self.launch(entry, context).map(Effect::Frontend);
                }
            }
            FAVORITE => {
                details.error = None;
                details.saving = context.send(Command::SetFavorite {
                    title,
                    favorite: !entry.facts.favorite,
                });
            }
            SETTINGS => {
                keep = false;
                context.send(Command::Open(Screen::Settings { title: Some(entry) }));
            }
            PRECOMPILE
                if context.scanning
                    || title == 0
                    || unsupported_nx2(&entry, context.nx2_supported) => {}
            PRECOMPILE => {
                let state = prep::game(&self.preparation, title).map(|game| game.state);
                if matches!(
                    state,
                    Some(PrecompileState::Running | PrecompileState::Queued)
                ) {
                    context.send(Command::Precompile(PrecompileCommand::Remove(title)));
                    effect = self.stop_shaders(Some(title));
                } else {
                    let playing = context.active.is_some();
                    context.send(Command::Precompile(PrecompileCommand::Prepare {
                        title,
                        front: false,
                        playing,
                    }));
                }
            }
            CONTENT => {
                effect = Some(Effect::Content(
                    entry,
                    crate::frontend::services::GameContentPage::Updates,
                ));
            }
            MODS => {
                effect = Some(Effect::Content(
                    entry,
                    crate::frontend::services::GameContentPage::Mods,
                ));
            }
            TOOLS => effect = Some(Effect::GameTools(Some(entry))),
            SAVES => effect = Some(Effect::Saves(entry)),
            SYNC => {
                context.send(Command::SyncRelease(entry.path, entry.application_id));
            }
            SAVE_CONFLICT if context.library.save_conflict(&entry) => {
                self.sheet = Some(Sheet::SaveConflict { details, focus: 0 });
                return None;
            }
            _ => {}
        }
        if keep && self.sheet.is_none() {
            self.sheet = Some(Sheet::Details(details));
        }
        effect
    }
    fn act_save_conflict(
        &mut self,
        mut details: Details,
        focus: usize,
        action: Action,
        context: &mut Context,
    ) {
        let focus = match action {
            Action::Up => step(focus, 3, -1, Ends::Wrap),
            Action::Down => step(focus, 3, 1, Ends::Wrap),
            Action::Back | Action::Accept => {
                let resolution = match (action, focus) {
                    (Action::Accept, 0) => Some(SaveResolution::KeepLocal),
                    (Action::Accept, 1) => Some(SaveResolution::UseServer),
                    _ => None,
                };
                if let Some(resolution) = resolution
                    && context.library.save_conflict(&details.entry)
                {
                    context.send(Command::ResolveSave(
                        details.entry.path.clone(),
                        details.entry.application_id,
                        resolution,
                    ));
                }
                details.focus = SYNC;
                self.sheet = Some(Sheet::Details(details));
                return;
            }
            _ => focus,
        };
        self.sheet = Some(Sheet::SaveConflict { details, focus });
    }
    fn act_prompt(
        &mut self,
        mut prompt: Prompt,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        match action {
            Action::Back => None,
            Action::Up | Action::Down | Action::Left | Action::Right => {
                prompt.focus ^= 1;
                self.sheet = Some(Sheet::Prompt(prompt));
                None
            }
            Action::Accept => match (prompt.kind, prompt.focus) {
                (PromptKind::StopPrecompiling, STOP_AND_PLAY) => {
                    Some(Effect::Frontend(self.start(prompt.entry, context)))
                }
                (PromptKind::StopPrecompiling, _) => None,
                (PromptKind::NotPrecompiled, PRECOMPILE_FIRST) => {
                    let playing = context.active.is_some();
                    context.send(Command::Precompile(PrecompileCommand::Prepare {
                        title: prompt.entry.application_id,
                        front: true,
                        playing,
                    }));
                    None
                }
                (PromptKind::NotPrecompiled, _) => {
                    Some(Effect::Frontend(self.start(prompt.entry, context)))
                }
            },
            _ => {
                self.sheet = Some(Sheet::Prompt(prompt));
                None
            }
        }
    }
    fn act_precompile(
        &mut self,
        focus: usize,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        let jobs = prep::jobs(&self.preparation);
        let rows = jobs.len() + 2;
        let back = Sheet::Menu {
            focus: menu::PRECOMPILE,
        };
        let focus = match action {
            Action::Back => {
                self.sheet = Some(back);
                return None;
            }
            Action::Up => step(focus, rows, -1, Ends::Wrap),
            Action::Down => step(focus, rows, 1, Ends::Wrap),
            _ => focus,
        };
        self.sheet = Some(Sheet::Precompile { focus });
        match action {
            // The running job stops and keeps its progress.
            Action::X if focus < jobs.len() => {
                let title = jobs[focus];
                context.send(Command::Precompile(PrecompileCommand::Remove(title)));
                self.stop_shaders(Some(title))
            }
            Action::Accept if focus == jobs.len() => {
                let command = if self.preparation.paused {
                    PrecompileCommand::Resume
                } else {
                    PrecompileCommand::Pause
                };
                context.send(Command::Precompile(command));
                if self.preparation.paused {
                    None
                } else {
                    self.stop_shaders(None)
                }
            }
            Action::Accept if focus == jobs.len() + 1 => {
                self.sheet = Some(back);
                None
            }
            _ => None,
        }
    }
}

pub(super) fn same_game(a: &Entry, b: &Entry) -> bool {
    a.path == b.path && a.application_id == b.application_id
}
