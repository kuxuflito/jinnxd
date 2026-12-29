//! The service port and the Game tools action pages.
use super::{
    input::Action,
    prompts::Prompts,
    view::{Group, Slot, View},
};
use crate::{frontend::services::*, ui::Entry};
mod markup;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
enum Origin {
    Game(u64),
    Batch,
}
struct Visit {
    id: u64,
    origin: Origin,
    document: Option<GameToolsDocument>,
    pending: Option<u64>,
    selected: usize,
    anchor: Option<u64>,
    anchor_row: usize,
    confirmation: Option<usize>,
    stopping: bool,
}
enum Effect {
    None,
    Request(GameToolsCommand),
    Stop(JobId),
}
pub(super) struct ServiceModel {
    pub port: Services,
    next: u64,
    visit: Option<Visit>,
    notice: String,
}
impl ServiceModel {
    pub fn new(port: Services) -> Self {
        Self {
            port,
            next: 0,
            visit: None,
            notice: String::new(),
        }
    }
    pub fn send(&mut self, command: Command) -> bool {
        match self.port.try_send(command) {
            Ok(()) => true,
            Err(error) => {
                self.notice = queue_failed(error);
                false
            }
        }
    }
    pub(super) fn open_tools(&mut self, game: Option<Entry>) {
        self.close_tools();
        self.next += 1;
        let id = self.next;
        let origin = game
            .as_ref()
            .map_or(Origin::Batch, |game| Origin::Game(game.application_id));
        self.visit = Some(Visit {
            id,
            origin,
            document: None,
            pending: None,
            selected: 0,
            anchor: None,
            anchor_row: 0,
            confirmation: None,
            stopping: false,
        });
        self.notice.clear();
        self.request(game.map_or(GameToolsCommand::OpenBatch, GameToolsCommand::Open));
    }
    fn request(&mut self, operation: GameToolsCommand) -> bool {
        let Some(visit) = self.visit.as_ref() else {
            return false;
        };
        let id = visit.id;
        self.next += 1;
        let request = self.next;
        if self.send(Command::GameTools {
            visit: id,
            request,
            operation,
        }) {
            self.visit.as_mut().unwrap().pending = Some(request);
            true
        } else {
            false
        }
    }
    pub(super) fn close_tools(&mut self) {
        if let Some(visit) = self.visit.take() {
            self.next += 1;
            self.send(Command::GameTools {
                visit: visit.id,
                request: self.next,
                operation: GameToolsCommand::Close,
            });
        }
    }
    pub(super) fn opening(&self) -> bool {
        self.visit
            .as_ref()
            .is_some_and(|visit| visit.document.is_none())
    }
    pub(super) fn opening_over(&self, details: Option<&Entry>, tools: bool) -> bool {
        self.visit.as_ref().is_some_and(|visit| match visit.origin {
            Origin::Game(title) => details.is_some_and(|entry| entry.application_id == title),
            Origin::Batch => tools,
        })
    }
    pub fn visible(&self) -> bool {
        self.visit
            .as_ref()
            .is_some_and(|visit| visit.document.is_some())
            || !self.notice.is_empty()
    }
    pub(super) fn sheet_shown(&self) -> bool {
        self.visible()
    }
    pub(super) fn title(&self) -> &str {
        match self
            .visit
            .as_ref()
            .and_then(|visit| visit.document.as_ref())
        {
            Some(GameToolsDocument::Game(_)) => "Game tools",
            Some(GameToolsDocument::Batch(_)) => "Trim games",
            None => "Notice",
        }
    }
    pub fn event(&mut self, event: Event) {
        match event {
            Event::GameTools(event) => {
                let Some(visit) = self.visit.as_mut().filter(|visit| visit.id == event.visit)
                else {
                    return;
                };
                if let Some(request) = event.request {
                    if visit.pending != Some(request) {
                        return;
                    }
                    visit.pending = None;
                }
                match event.result {
                    Ok(document) => {
                        visit.replace(document);
                        self.notice.clear();
                    }
                    Err(error) => {
                        self.notice =
                            if visit.document.is_none() && matches!(visit.origin, Origin::Batch) {
                                String::new()
                            } else {
                                error
                            };
                        if visit.document.is_none() {
                            self.visit = None;
                        }
                    }
                }
            }
            Event::Error { message, .. } => {
                log::warn!(target: "Application", "Frontend operation failed: {message}");
                self.notice = message;
            }
            _ => {}
        }
    }
    pub fn prompts(&self) -> Prompts {
        let Some(visit) = &self.visit else {
            return Prompts {
                accept: Some("Close"),
                back: Some("Close"),
                ..Default::default()
            };
        };
        if visit.confirmation.is_some() {
            return Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Cancel"),
                ..Default::default()
            };
        }
        if visit.progress_shown() {
            let cancellable = match &visit.document {
                Some(GameToolsDocument::Batch(_)) => true,
                Some(GameToolsDocument::Game(view)) => view
                    .progress
                    .as_ref()
                    .is_some_and(|progress| progress.job.is_some()),
                None => false,
            };
            return Prompts {
                accept: cancellable.then_some("Select"),
                ..Default::default()
            };
        }
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    pub fn act(&mut self, action: Action) {
        let Some(visit) = &mut self.visit else {
            if matches!(action, Action::Accept | Action::Back) {
                self.notice.clear();
            }
            return;
        };
        match visit.act(action) {
            Effect::None => {}
            Effect::Request(operation) => {
                let close = matches!(operation, GameToolsCommand::Close);
                if self.request(operation) && close {
                    self.visit = None;
                    self.notice.clear();
                }
            }
            Effect::Stop(job) => {
                if self.send(Command::CancelJob(job)) {
                    self.visit.as_mut().unwrap().stopping = true;
                }
            }
        }
    }
    pub fn render(&self, view: &mut View, prompts: &Prompts) -> jinnxd_vulkan::Result<()> {
        view.slot(Slot::ServicesSheet, |out| markup::write(self, prompts, out))?;
        let focus = self.visit.as_ref().and_then(|visit| {
            visit.document.as_ref().map(|_| {
                visit.confirmation.unwrap_or_else(|| {
                    if visit.progress_shown() {
                        0
                    } else {
                        visit.selected
                    }
                })
            })
        });
        view.focus(Group::ServiceControls, focus)
    }
}
impl Visit {
    fn progress_shown(&self) -> bool {
        match &self.document {
            Some(GameToolsDocument::Game(view)) => view.progress.as_ref().is_some_and(|progress| {
                matches!(
                    progress.task,
                    GameToolsTask::Trim | GameToolsTask::Untrim | GameToolsTask::VerifyPackage
                ) || progress.fraction > 0.
            }),
            Some(GameToolsDocument::Batch(view)) => view.progress.is_some(),
            None => false,
        }
    }
    fn replace(&mut self, document: GameToolsDocument) {
        if let GameToolsDocument::Batch(view) = &document {
            if let Some(GameToolsDocument::Batch(old)) = &self.document {
                self.selected = if self.selected < old.games.len() {
                    let title = old.games[self.selected].title;
                    view.games
                        .iter()
                        .position(|row| row.title == title)
                        .unwrap_or(self.selected.min(view.games.len().saturating_sub(1)))
                } else {
                    view.games.len() + self.selected - old.games.len()
                };
            }
            self.anchor_row = self
                .anchor
                .and_then(|title| view.games.iter().position(|row| row.title == title))
                .unwrap_or(self.anchor_row.min(view.games.len().saturating_sub(1)));
            self.anchor = view.games.get(self.anchor_row).map(|row| row.title);
            if view.progress.is_some()
                || !view
                    .games
                    .iter()
                    .any(|game| game.on && game.reason.is_none())
            {
                self.confirmation = None;
            }
            if view.progress.is_none() {
                self.stopping = false;
            }
        } else if let GameToolsDocument::Game(view) = &document {
            self.selected = self.selected.min(game_rows(view) - 1);
            if view.progress.is_some() || !row(view, self.selected).enabled {
                self.confirmation = None;
            }
            if view.progress.is_none() {
                self.stopping = false;
            }
        }
        self.document = Some(document);
    }
    fn act(&mut self, action: Action) -> Effect {
        if self.pending.is_some() && matches!(action, Action::Accept | Action::Back) {
            return Effect::None;
        }
        if self.progress_shown() {
            if action == Action::Accept && !self.stopping {
                let job = match &self.document {
                    Some(GameToolsDocument::Batch(view)) => view
                        .progress
                        .as_ref()
                        .filter(|progress| !progress.stopping)
                        .map(|progress| progress.job),
                    Some(GameToolsDocument::Game(view)) => view
                        .progress
                        .as_ref()
                        .filter(|progress| !progress.stopping)
                        .and_then(|progress| progress.job),
                    None => None,
                };
                if let Some(job) = job {
                    return Effect::Stop(job);
                }
            }
            return Effect::None;
        }
        if let Some(focus) = &mut self.confirmation {
            match action {
                Action::Left | Action::Up => *focus = 0,
                Action::Right | Action::Down => *focus = 1,
                Action::Accept | Action::Back => {
                    let run = action == Action::Accept && *focus == 0;
                    self.confirmation = None;
                    if run {
                        return Effect::Request(match &self.document {
                            Some(GameToolsDocument::Game(view)) => {
                                GameToolsCommand::Run(task(view, self.selected))
                            }
                            _ => GameToolsCommand::StartBatch,
                        });
                    }
                }
                _ => {}
            }
            return Effect::None;
        }
        if action == Action::Back {
            return Effect::Request(GameToolsCommand::Close);
        }
        match &self.document {
            Some(GameToolsDocument::Game(view)) => {
                let count = game_rows(view);
                match action {
                    Action::Up => self.selected = self.selected.saturating_sub(1),
                    Action::Down => self.selected = (self.selected + 1).min(count - 1),
                    Action::Accept
                        if view.progress.is_none() && row(view, self.selected).enabled =>
                    {
                        let chosen = task(view, self.selected);
                        if markup::confirmation(view, chosen).is_none() {
                            return Effect::Request(GameToolsCommand::Run(chosen));
                        }
                        self.confirmation = Some(1);
                    }
                    _ => {}
                }
            }
            Some(GameToolsDocument::Batch(view)) => {
                let count = view.games.len();
                let list = self.selected < count;
                match action {
                    Action::Up => {
                        self.selected = if list {
                            self.selected.saturating_sub(1)
                        } else {
                            self.selected.saturating_sub(1).max(count)
                        }
                    }
                    Action::Down => {
                        self.selected =
                            (self.selected + 1).min(if list { count - 1 } else { count + 2 })
                    }
                    Action::Right if list => self.selected = count,
                    Action::Left if !list && count > 0 => {
                        self.selected = self.anchor_row.min(count - 1)
                    }
                    Action::Accept => {
                        if list {
                            let game = &view.games[self.selected];
                            if game.reason.is_none() {
                                return Effect::Request(GameToolsCommand::Set {
                                    title: game.title,
                                    on: !game.on,
                                });
                            }
                        } else if self.selected < count + 2 {
                            if view.games.iter().any(|game| game.reason.is_none()) {
                                return Effect::Request(GameToolsCommand::All(
                                    self.selected == count,
                                ));
                            }
                        } else if view
                            .games
                            .iter()
                            .any(|game| game.reason.is_none() && game.on)
                        {
                            self.confirmation = Some(1);
                        }
                    }
                    _ => {}
                }
                if self.selected < count {
                    self.anchor_row = self.selected;
                    self.anchor = Some(view.games[self.selected].title);
                }
            }
            None => {}
        }
        Effect::None
    }
}
/// The game page's first rows: one per cache.
const CACHE_TASKS: [GameToolsTask; 3] = [
    GameToolsTask::ClearCpu,
    GameToolsTask::ClearShaders,
    GameToolsTask::ClearDecompressed,
];
/// The rows after the caches: trimming for a game card image, verifying for
/// a NUP package.
fn file_tasks(view: &GameToolsView) -> &'static [GameToolsTask] {
    match view.file {
        GameFileKind::Cartridge => &[GameToolsTask::Trim, GameToolsTask::Untrim],
        GameFileKind::Nup => &[GameToolsTask::VerifyPackage],
        GameFileKind::Other => &[],
    }
}
/// The game page's tasks in row order.
fn game_tasks(view: &GameToolsView) -> impl Iterator<Item = GameToolsTask> {
    CACHE_TASKS
        .into_iter()
        .chain(file_tasks(view).iter().copied())
}
fn game_rows(view: &GameToolsView) -> usize {
    game_tasks(view).count()
}
fn row(view: &GameToolsView, index: usize) -> &GameToolsRow {
    match task(view, index) {
        GameToolsTask::ClearCpu => &view.clear_cpu,
        GameToolsTask::ClearShaders => &view.clear_shaders,
        GameToolsTask::ClearDecompressed => &view.clear_decompressed,
        GameToolsTask::Trim => &view.trim,
        GameToolsTask::Untrim => &view.untrim,
        GameToolsTask::VerifyPackage => &view.verify,
    }
}
/// The task of the game page's row `index`; the first for a row the page
/// no longer has.
fn task(view: &GameToolsView, index: usize) -> GameToolsTask {
    game_tasks(view)
        .nth(index)
        .unwrap_or(GameToolsTask::ClearCpu)
}
pub(super) fn queue_failed(error: SendError) -> String {
    format!("Service request could not be queued: {error:?}. Try again.")
}
