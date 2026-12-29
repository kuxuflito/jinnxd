//! Serialized game-file work and the measured page associated with a UI visit.
use super::{
    lease::{Resources, Target, ToolHold, base_title},
    panels::id,
    precompile::Precompile,
    store::Result,
    worker::Output,
};
use jinnxd_diagnostics::game_tools::{self as files, CachePart};
use jinnxd_host::{frontend::services::*, ui::Entry};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
};
const CLEAR_FAILED: &str = "Couldn't clear cache.";
const TRIM_FAILED: &str = "Couldn't trim file.";
const VERIFY_FAILED: &str = "Couldn't verify package.";
const STOP_FIRST: &str = "Stop the game first.";
mod jobs;
mod views;
use views::{Facts, Page};

struct Job {
    id: u64,
    task: GameToolsTask,
    batch: bool,
    files: Vec<Entry>,
    index: usize,
    fraction: f64,
    stop: Arc<AtomicBool>,
    hold: Option<ToolHold>,
    refresh: Vec<Entry>,
    completed: Vec<(Facts, jobs::FileResult)>,
}
impl Job {
    fn matches(&self, facts: &Facts) -> bool {
        self.files
            .iter()
            .skip(if self.batch { self.index } else { 0 })
            .any(|entry| {
                facts.target.as_ref().is_ok_and(|target| {
                    Target::new(entry.application_id, &entry.path)
                        .is_ok_and(|other| target.covers(&other))
                })
            })
    }
}
enum Report {
    Measured {
        visit: u64,
        request: u64,
        batch: bool,
        facts: Vec<Facts>,
        epoch: u64,
    },
    Progress {
        job: u64,
        index: usize,
        fraction: f64,
    },
    FileDone {
        job: u64,
        index: usize,
        result: jobs::FileResult,
        facts: Box<Facts>,
    },
    Finished {
        job: u64,
        facts: Vec<Facts>,
    },
}
struct Measurement {
    visit: u64,
    request: u64,
    batch: bool,
    entries: Vec<Entry>,
}
struct Measuring {
    worker: JoinHandle<()>,
    visit: u64,
    request: u64,
    game: Option<(String, GameFileKind)>,
}
pub(super) struct GameTools {
    games: PathBuf,
    resources: Arc<Resources>,
    visit: Option<u64>,
    page: Option<Page>,
    batch: Option<Page>,
    queue: VecDeque<Job>,
    running: Option<Job>,
    worker: Option<JoinHandle<()>>,
    measurement: Option<Measuring>,
    pending_measurement: Option<Measurement>,
    reports: Receiver<Report>,
    send: SyncSender<Report>,
    changed: Vec<PathBuf>,
    last_view: Option<GameToolsDocument>,
    epoch: u64,
    dirty: bool,
    lifecycle: Option<(bool, bool)>,
    opening: Option<Target>,
    opening_error: Option<String>,
}
impl GameTools {
    pub(super) fn new(games: PathBuf, resources: Arc<Resources>) -> Self {
        let (send, reports) = mpsc::sync_channel(32);
        Self {
            games,
            resources,
            visit: None,
            page: None,
            batch: None,
            queue: VecDeque::new(),
            running: None,
            worker: None,
            measurement: None,
            pending_measurement: None,
            reports,
            send,
            changed: Vec::new(),
            last_view: None,
            epoch: 0,
            dirty: true,
            lifecycle: None,
            opening: None,
            opening_error: None,
        }
    }
    fn jobs(&self) -> impl Iterator<Item = &Job> {
        self.running.iter().chain(self.queue.iter())
    }
    fn busy(&self, facts: &Facts, own_batch: bool) -> bool {
        self.jobs()
            .any(|job| !(own_batch && job.batch) && job.matches(facts))
    }
    fn batch_reason(&self, facts: &Facts) -> Option<GameToolsReason> {
        batch_reason(&self.resources, self.running.as_ref(), &self.queue, facts)
    }
    pub(super) fn command(
        &mut self,
        visit: u64,
        request: u64,
        operation: GameToolsCommand,
        entries: &[Entry],
        output: &Output,
    ) -> Result<()> {
        match operation {
            GameToolsCommand::Open(entry) => {
                self.close_visit();
                self.visit = Some(visit);
                self.opening = Target::new(entry.application_id, &entry.path).ok();
                self.pending_measurement = Some(Measurement {
                    visit,
                    request,
                    batch: false,
                    entries: vec![entry],
                });
                self.start_measurement(output);
                return Ok(());
            }
            GameToolsCommand::OpenBatch => {
                self.close_visit();
                self.visit = Some(visit);
                if self.jobs().any(|job| job.batch) && self.batch.is_some() {
                    self.page = self.batch.take();
                    self.publish(Some(request), output);
                } else {
                    let mut unique: Vec<Entry> = Vec::new();
                    for entry in entries.iter().filter(|entry| {
                        entry
                            .path
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("xci"))
                    }) {
                        let target = Target::new(entry.application_id, &entry.path);
                        if !unique.iter().any(|other| {
                            target.as_ref().is_ok_and(|target| {
                                Target::new(other.application_id, &other.path)
                                    .is_ok_and(|other| target.same_file(&other).unwrap_or(false))
                            })
                        }) {
                            unique.push(entry.clone());
                        }
                    }
                    self.pending_measurement = Some(Measurement {
                        visit,
                        request,
                        batch: true,
                        entries: unique,
                    });
                    self.start_measurement(output);
                }
                return Ok(());
            }
            GameToolsCommand::Close => {
                if self.visit == Some(visit) {
                    self.close_visit();
                }
                return Ok(());
            }
            _ if self.visit != Some(visit) => return Ok(()),
            GameToolsCommand::Run(task) => self.enqueue_single(task, output)?,
            GameToolsCommand::Set { title, on } => {
                self.require_batch_idle()?;
                let reasons = self.batch_reasons();
                if let Some(Page::Batch { rows, .. }) = &mut self.page
                    && let Some((index, row)) = rows
                        .iter_mut()
                        .enumerate()
                        .find(|(_, row)| row.title == title)
                    && reasons[index].is_none()
                {
                    row.on = on;
                }
            }
            GameToolsCommand::All(on) => {
                self.require_batch_idle()?;
                let reasons = self.batch_reasons();
                if let Some(Page::Batch { rows, .. }) = &mut self.page {
                    for (row, reason) in rows.iter_mut().zip(reasons) {
                        if reason.is_none() {
                            row.on = on;
                        }
                    }
                }
            }
            GameToolsCommand::StartBatch => self.enqueue_batch(output)?,
        }
        self.publish(Some(request), output);
        Ok(())
    }
    fn close_visit(&mut self) {
        if matches!(self.page, Some(Page::Batch { .. })) {
            self.batch = self.page.take();
        }
        self.page = None;
        self.visit = None;
        self.last_view = None;
        self.lifecycle = None;
        self.opening = None;
        self.opening_error = None;
        self.dirty = true;
        self.pending_measurement = None;
    }
    fn require_batch_idle(&self) -> Result<()> {
        if !matches!(self.page, Some(Page::Batch { .. })) || self.jobs().any(|job| job.batch) {
            Err("A tool is still working on this game.".into())
        } else {
            Ok(())
        }
    }
    fn batch_reasons(&self) -> Vec<Option<GameToolsReason>> {
        match &self.page {
            Some(Page::Batch { facts, .. }) => {
                facts.iter().map(|facts| self.batch_reason(facts)).collect()
            }
            _ => Vec::new(),
        }
    }
    fn enqueue_single(&mut self, task: GameToolsTask, output: &Output) -> Result<()> {
        let Some(Page::Game { facts, .. }) = &self.page else {
            return Err("Reopen Game tools and try again.".into());
        };
        let GameToolsDocument::Game(view) = self.page.as_ref().unwrap().document(self) else {
            unreachable!()
        };
        let row = match task {
            GameToolsTask::ClearCpu => view.clear_cpu,
            GameToolsTask::ClearShaders => view.clear_shaders,
            GameToolsTask::ClearDecompressed => view.clear_decompressed,
            GameToolsTask::Trim => view.trim,
            GameToolsTask::Untrim => view.untrim,
            GameToolsTask::VerifyPackage => view.verify,
        };
        if !row.enabled || view.progress.is_some() {
            return Err("This choice is not available.".into());
        }
        let target = facts.target.as_ref().map_err(Clone::clone)?.clone();
        let entry = facts.entry.clone();
        if let Some(Page::Game { notice, error, .. }) = &mut self.page {
            *notice = None;
            *error = None;
        }
        let hold = self.resources.hold_tools(vec![target]);
        let job = id();
        let stop = if task == GameToolsTask::VerifyPackage {
            output.register_stop(job)
        } else {
            Arc::new(AtomicBool::new(false))
        };
        self.queue.push_back(Job {
            id: job,
            task,
            batch: false,
            files: vec![entry],
            index: 0,
            fraction: 0.,
            stop,
            hold: Some(hold),
            refresh: Vec::new(),
            completed: Vec::new(),
        });
        Ok(())
    }
    fn enqueue_batch(&mut self, output: &Output) -> Result<()> {
        self.require_batch_idle()?;
        let reasons = self.batch_reasons();
        let Some(Page::Batch {
            facts,
            rows,
            result,
        }) = &mut self.page
        else {
            unreachable!()
        };
        let mut selected = Vec::new();
        let mut targets = Vec::new();
        for ((fact, row), reason) in facts.iter().zip(rows.iter()).zip(reasons) {
            if row.on && reason.is_none() {
                selected.push(fact.entry.clone());
                targets.push(fact.target.as_ref().map_err(Clone::clone)?.clone());
            }
        }
        if selected.is_empty() {
            return Err("No games selected.".into());
        }
        for row in rows {
            row.error = None;
        }
        *result = None;
        let job = id();
        self.queue.push_back(Job {
            id: job,
            task: GameToolsTask::Trim,
            batch: true,
            files: selected,
            index: 0,
            fraction: 0.,
            stop: output.register_stop(job),
            hold: Some(self.resources.hold_tools(targets)),
            refresh: facts.iter().map(|facts| facts.entry.clone()).collect(),
            completed: Vec::new(),
        });
        Ok(())
    }
    fn start_measurement(&mut self, output: &Output) {
        if self.measurement.is_some() {
            return;
        }
        let Some(measurement) = self.pending_measurement.take() else {
            return;
        };
        let send = self.send.clone();
        let games = self.games.clone();
        let epoch = self.epoch;
        let visit = measurement.visit;
        let request = measurement.request;
        let game = if measurement.batch {
            None
        } else {
            let entry = &measurement.entries[0];
            Some((entry.name.clone(), views::file_kind(&entry.path)))
        };
        match thread::Builder::new()
            .name("game-tools-measure".into())
            .spawn(move || {
                let facts = measurement
                    .entries
                    .into_iter()
                    .map(|entry| Facts::read(entry, &games, !measurement.batch))
                    .collect();
                drop(send.send(Report::Measured {
                    visit,
                    request,
                    batch: measurement.batch,
                    facts,
                    epoch,
                }));
            }) {
            Ok(worker) => {
                self.measurement = Some(Measuring {
                    worker,
                    visit,
                    request,
                    game,
                })
            }
            Err(error) => self.measurement_failed(visit, request, game, &error.to_string(), output),
        }
    }

    fn publish(&mut self, request: Option<u64>, output: &Output) {
        if request.is_none() && !self.dirty {
            return;
        }
        self.dirty = false;
        let (Some(visit), Some(page)) = (self.visit, &self.page) else {
            return;
        };
        let document = page.document(self);
        if request.is_none() && self.last_view.as_ref() == Some(&document) {
            return;
        }
        self.last_view = Some(document.clone());
        output.deliver(Event::GameTools(GameToolsEvent {
            visit,
            request,
            result: Ok(document),
        }));
    }
}

impl GameTools {
    /// Returns changed library files even when their UI visit has closed.
    pub(super) fn poll(
        &mut self,
        precompile: &mut Precompile,
        entries: &[Entry],
        output: &Output,
    ) -> Vec<PathBuf> {
        while let Ok(report) = self.reports.try_recv() {
            self.dirty = true;
            match report {
                Report::Measured {
                    visit,
                    request,
                    batch,
                    facts,
                    epoch,
                } => {
                    self.apply_measurement(visit, request, batch, facts, epoch, output);
                }
                Report::Progress {
                    job,
                    index,
                    fraction,
                } => {
                    if let Some(running) = &mut self.running
                        && running.id == job
                    {
                        running.index = index;
                        running.fraction = fraction;
                    }
                }
                Report::FileDone {
                    job,
                    index,
                    result,
                    facts,
                } => {
                    if self
                        .running
                        .as_ref()
                        .is_some_and(|running| running.id == job)
                    {
                        if result.changed() {
                            self.changed.push(facts.entry.path.clone());
                        }
                        if let Some(running) = &mut self.running {
                            running.index = index;
                            running.fraction = 1.;
                        }
                        self.epoch += 1;
                        let verify_only = self
                            .running
                            .as_ref()
                            .is_some_and(|job| job.task == GameToolsTask::VerifyPackage);
                        if self.running.as_ref().is_some_and(|job| job.batch) {
                            self.running
                                .as_mut()
                                .unwrap()
                                .completed
                                .push((*facts, result));
                        } else {
                            self.apply_file(*facts, result);
                        }
                        if !verify_only {
                            precompile.invalidate();
                        }
                    }
                }
                Report::Finished { job, facts } => {
                    if self
                        .running
                        .as_ref()
                        .is_some_and(|running| running.id == job)
                    {
                        let finished = self.running.take().unwrap();
                        let failed = self
                            .worker
                            .take()
                            .is_some_and(|worker| worker.join().is_err());
                        if failed {
                            log::error!(target: "Application", "Game tools worker failed.");
                            self.job_failed(finished, output);
                        } else if finished.batch {
                            self.apply_batch(finished, facts);
                        }
                        output.unregister_stop(job);
                    }
                }
            }
        }
        self.reap_workers(output);
        self.start_measurement(output);
        self.start_next(precompile, entries, output);
        self.refresh_rows();
        self.publish(None, output);
        std::mem::take(&mut self.changed)
    }
    fn apply_measurement(
        &mut self,
        visit: u64,
        request: u64,
        batch: bool,
        facts: Vec<Facts>,
        epoch: u64,
        output: &Output,
    ) {
        if self
            .measurement
            .as_ref()
            .is_some_and(|measuring| measuring.visit == visit && measuring.request == request)
        {
            let measuring = self.measurement.take().unwrap();
            if measuring.worker.join().is_err() {
                self.measurement_failed(
                    visit,
                    request,
                    measuring.game,
                    "Measurement worker failed.",
                    output,
                );
                self.start_measurement(output);
                return;
            }
        }
        if self.visit == Some(visit) && epoch != self.epoch {
            self.pending_measurement = Some(Measurement {
                visit,
                request,
                batch,
                entries: facts.into_iter().map(|facts| facts.entry).collect(),
            });
        } else if self.visit == Some(visit) {
            self.page = if batch {
                let rows = facts
                    .iter()
                    .map(|fact| TrimGame {
                        title: fact.entry.application_id,
                        name: fact.entry.name.clone(),
                        file_size: fact.trim.file_size,
                        bytes_freed: fact.trim.bytes_freed,
                        on: self.batch_reason(fact).is_none(),
                        reason: self.batch_reason(fact),
                        error: None,
                    })
                    .collect();
                Some(Page::Batch {
                    facts,
                    rows,
                    result: None,
                })
            } else {
                facts.into_iter().next().map(|facts| Page::Game {
                    facts,
                    notice: None,
                    error: self.opening_error.take(),
                })
            };
            self.opening = None;
            self.publish(Some(request), output);
        }
        self.start_measurement(output);
    }
    fn start_next(&mut self, precompile: &mut Precompile, entries: &[Entry], output: &Output) {
        if self.running.is_none()
            && let Some(mut job) = self.queue.pop_front()
        {
            self.dirty = true;
            let mut refusal = None;
            let mut record_error = None;
            if matches!(
                job.task,
                GameToolsTask::ClearCpu
                    | GameToolsTask::ClearShaders
                    | GameToolsTask::ClearDecompressed
            ) {
                let entry = &job.files[0];
                let title = base_title(entry.application_id);
                if Target::new(title, &entry.path)
                    .map_or(true, |target| self.resources.playing(&target))
                {
                    refusal = Some(STOP_FIRST.into());
                } else if precompile.working_on(title) {
                    refusal = Some("Precompile is working on this game.".into());
                } else if job.task != GameToolsTask::ClearDecompressed
                    && let Err(error) = precompile.cache_cleared(
                        title,
                        job.task == GameToolsTask::ClearCpu,
                        entries,
                    )
                {
                    log::warn!(target: "Application", "Couldn't update prepared record for {title:016x}: {error}");
                    record_error = Some(CLEAR_FAILED.into());
                }
            }
            match jobs::start(
                &mut job,
                self.games.clone(),
                self.resources.clone(),
                self.send.clone(),
                refusal,
                record_error,
            ) {
                Ok(worker) => {
                    self.worker = Some(worker);
                    self.running = Some(job);
                }
                Err(error) => {
                    log::warn!(target: "Application", "Couldn't start game tool: {error}");
                    self.job_failed(job, output);
                }
            }
        }
    }
    fn measurement_failed(
        &mut self,
        visit: u64,
        request: u64,
        game: Option<(String, GameFileKind)>,
        error: &str,
        output: &Output,
    ) {
        log::error!(target: "Application", "Couldn't measure game tools: {error}");
        if self.visit != Some(visit) {
            return;
        }
        self.opening = None;
        self.opening_error = None;
        if let Some((game, file)) = game {
            self.page = Some(Page::Failed { game, file });
            self.publish(Some(request), output);
        } else {
            self.close_visit();
            output.deliver(Event::GameTools(GameToolsEvent {
                visit,
                request: Some(request),
                result: Err("Couldn't read file.".into()),
            }));
        }
    }
    fn job_failed(&mut self, job: Job, output: &Output) {
        self.dirty = true;
        output.unregister_stop(job.id);
        if job.batch {
            return;
        }
        let failure = match job.task {
            GameToolsTask::ClearCpu
            | GameToolsTask::ClearShaders
            | GameToolsTask::ClearDecompressed => CLEAR_FAILED,
            GameToolsTask::VerifyPackage => VERIFY_FAILED,
            _ => TRIM_FAILED,
        };
        if let Some(Page::Game {
            facts,
            notice,
            error,
        }) = &mut self.page
            && job.matches(facts)
        {
            *notice = None;
            *error = Some(failure.into());
        }
        if self.opening.as_ref().is_some_and(|opening| {
            job.files.iter().any(|entry| {
                Target::new(entry.application_id, &entry.path)
                    .is_ok_and(|target| opening.covers(&target))
            })
        }) {
            self.opening_error = Some(failure.into());
        }
    }
    fn reap_workers(&mut self, output: &Output) {
        // Successful workers send their terminal report before returning. A
        // queued report remains authoritative even if its thread has joined.
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            let worker = self.worker.take().unwrap();
            if worker.join().is_err() {
                log::error!(target: "Application", "Game tools worker failed.");
                if let Some(job) = self.running.take() {
                    self.job_failed(job, output);
                }
            }
        }
        if self
            .measurement
            .as_ref()
            .is_some_and(|measuring| measuring.worker.is_finished())
        {
            let measuring = self.measurement.take().unwrap();
            if measuring.worker.join().is_err() {
                self.measurement_failed(
                    measuring.visit,
                    measuring.request,
                    measuring.game,
                    "Measurement worker failed.",
                    output,
                );
            }
        }
    }
    fn apply_file(&mut self, facts: Facts, result: jobs::FileResult) {
        if self.opening.as_ref().is_some_and(|opening| {
            facts
                .target
                .as_ref()
                .is_ok_and(|target| opening.covers(target))
        }) {
            self.opening_error = result.error().map(str::to_owned);
        }
        let page = self.page.as_mut();
        match page {
            Some(Page::Game {
                facts: shown,
                notice,
                error,
            }) if shown.target.as_ref().is_ok_and(|shown| {
                facts
                    .target
                    .as_ref()
                    .is_ok_and(|target| shown.covers(target))
            }) =>
            {
                *error = result.error().map(str::to_owned);
                *notice = result.notice().map(str::to_owned);
                *shown = facts;
            }
            Some(Page::Batch {
                facts: measured,
                rows,
                ..
            }) => {
                if let Some(index) = rows
                    .iter()
                    .position(|row| row.title == facts.entry.application_id)
                {
                    rows[index].file_size = facts.trim.file_size;
                    rows[index].bytes_freed = facts.trim.bytes_freed;
                    measured[index] = facts;
                }
            }
            _ => {}
        }
    }
    fn apply_batch(&mut self, job: Job, facts: Vec<Facts>) {
        let reasons = facts
            .iter()
            .map(|facts| self.batch_reason(facts))
            .collect::<Vec<_>>();
        let page = if matches!(self.page, Some(Page::Batch { .. })) {
            &mut self.page
        } else {
            &mut self.batch
        };
        let Some(Page::Batch {
            facts: measured,
            rows,
            result,
        }) = page
        else {
            return;
        };
        let mut summary = TrimGamesResult::default();
        for (finished, outcome) in job.completed {
            if let Some(row) = rows
                .iter_mut()
                .find(|row| row.title == finished.entry.application_id)
            {
                row.error = outcome.error().map(str::to_owned);
            }
            match outcome {
                jobs::FileResult::Done { .. } => summary.trimmed += 1,
                jobs::FileResult::Running => summary.skipped += 1,
                jobs::FileResult::Failed { .. } => summary.failed += 1,
            }
        }
        for ((row, fact), reason) in rows.iter_mut().zip(&facts).zip(reasons) {
            row.file_size = fact.trim.file_size;
            row.bytes_freed = fact.trim.bytes_freed;
            if reason.is_some() {
                row.on = false;
            }
            row.reason = reason;
        }
        *measured = facts;
        *result = Some(summary);
    }
    fn refresh_rows(&mut self) {
        let running = self.running.as_ref();
        let queue = &self.queue;
        let resources = &self.resources;
        if let Some(Page::Game { facts, .. }) = &self.page {
            let lifecycle = (facts.running(resources), self.busy(facts, false));
            if self.lifecycle != Some(lifecycle) {
                self.lifecycle = Some(lifecycle);
                self.dirty = true;
            }
        }
        for page in [&mut self.page, &mut self.batch].into_iter().flatten() {
            if let Page::Batch { facts, rows, .. } = page {
                for (row, fact) in rows.iter_mut().zip(facts) {
                    let reason = batch_reason(resources, running, queue, fact);
                    if row.reason != reason {
                        self.dirty = true;
                    }
                    row.reason = reason;
                }
            }
        }
    }
}
impl Drop for GameTools {
    fn drop(&mut self) {
        for job in self.jobs() {
            job.stop.store(true, Ordering::Release);
        }
        let (_, disconnected) = mpsc::sync_channel(1);
        drop(std::mem::replace(&mut self.reports, disconnected));
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            log::error!(target: "Application", "Game tools worker failed while closing.");
        }
        if let Some(measuring) = self.measurement.take()
            && measuring.worker.join().is_err()
        {
            log::error!(target: "Application", "Game tools measurement failed while closing.");
        }
    }
}

fn batch_reason(
    resources: &Resources,
    running: Option<&Job>,
    queue: &VecDeque<Job>,
    facts: &Facts,
) -> Option<GameToolsReason> {
    if facts.running(resources) {
        return Some(GameToolsReason::Running);
    }
    if running
        .into_iter()
        .chain(queue.iter())
        .any(|job| !job.batch && job.matches(facts))
    {
        return Some(GameToolsReason::Working);
    }
    if !facts.trim.can_trim {
        Some(if facts.trim.can_untrim {
            GameToolsReason::AlreadyTrimmed
        } else {
            GameToolsReason::CannotTrim
        })
    } else if facts.trim.read_only {
        Some(GameToolsReason::ReadOnly)
    } else {
        None
    }
}
