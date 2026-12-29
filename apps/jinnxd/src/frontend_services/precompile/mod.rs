//! Precompiling games ahead of play: the queue, each game's record and state,
//! and the running job. A job runs its CPU part here, on its own thread, then
//! asks the frontend to run its shader part, which needs the frontend's
//! device. The frontend shows the published [`Preparation`].
mod cpu;
mod queue;
mod record;
#[cfg(test)]
mod tests;

use super::{
    LaunchSnapshot,
    lease::Resources,
    store::{ConfigStore, Result},
    worker::Output,
};
use cpu::CpuPass;
use jinnxd_catalog::ApplicationStore;
use jinnxd_content::{GuestTarget, keys::KeySet};
use jinnxd_host::{
    frontend::services::{
        Event, PrecompileCommand, PrecompileGame, PrecompileParts, PrecompileState, Preparation,
        SettingsScope, ShaderPart,
    },
    ui::Entry,
};
use jinnxd_runtime::prepared_files;
use queue::{Outcome, Part, Queue};
use record::{GameFacts, Machine, PartResult, Status};
use std::{collections::BTreeMap, path::PathBuf};

const LOG: &str = "Application";
/// The failure of a job whose game left the library.
const GONE: &str = "The game is no longer in the library.";
/// The answer to a shader part's launch that its job no longer waits for.
const SHADERS_STOPPED: &str = "Shader preparation cancelled.";
/// A running part shows as done only once it has ended.
const ALMOST_DONE: f64 = 0.999;

/// Where the running job is.
enum Stage {
    Cpu(CpuPass),
    /// The frontend was asked to run the shader part (`sent`) and asked for
    /// its launch (`launched`); the job waits for its result. `job` is the
    /// token the frontend's answers carry.
    Shaders {
        job: u64,
        sent: bool,
        launched: bool,
    },
}

pub(super) struct Precompile {
    data: PathBuf,
    games: PathBuf,
    settings: ConfigStore,
    applications: ApplicationStore,
    machine: Machine,
    queue: Queue,
    statuses: BTreeMap<u64, Vec<(PathBuf, Status)>>,
    /// The catalog games' names and consoles, by title.
    listed: BTreeMap<u64, (String, GuestTarget)>,
    cache_roots: BTreeMap<(PathBuf, u64), (u64, PathBuf)>,
    stage: Option<Stage>,
    /// The last job's token.
    jobs: u64,
    /// The statuses need reading again: an input changed.
    stale: bool,
    /// A game or job held a launch lease at the last poll.
    leased: bool,
    /// The queue or a status changed since the last snapshot was sent.
    changed: bool,
    /// The last snapshot the frontend has, or `None` before the first.
    published: Option<Preparation>,
}
/// What the worker does with a launch request.
pub(in crate::frontend_services) enum Launch {
    Now,
    /// After the running job has ended.
    Held,
    /// A shader part's launch the job no longer waits for.
    Refused(&'static str),
}
impl Precompile {
    pub(super) fn new(settings: &ConfigStore) -> Self {
        let data = settings.data.clone();
        Self {
            games: data.join("games"),
            settings: settings.clone(),
            applications: ApplicationStore::new(data.join("games")),
            machine: Machine::current(),
            queue: Queue::load(&data),
            data,
            statuses: BTreeMap::new(),
            listed: BTreeMap::new(),
            cache_roots: BTreeMap::new(),
            stage: None,
            jobs: 0,
            stale: true,
            leased: false,
            changed: true,
            published: None,
        }
    }
    /// Something a status depends on changed: the games, their content,
    /// their mods or the settings. The statuses are read again at the next
    /// poll.
    pub(super) fn invalidate(&mut self) {
        self.stale = true;
    }

    pub(super) fn cache_roots(&mut self, roots: BTreeMap<(PathBuf, u64), (u64, PathBuf)>) {
        if self.cache_roots != roots {
            self.cache_roots = roots;
            self.invalidate();
        }
    }
    /// The console of the catalog game `title`; a game the catalog no longer
    /// lists counts as a Switch game.
    fn listed_target(&self, title: u64) -> GuestTarget {
        self.listed
            .get(&title)
            .map_or(GuestTarget::Nx1, |(_, target)| *target)
    }
    /// Reads every catalog game's record again.
    fn evaluate(&mut self, entries: &[Entry]) {
        self.stale = false;
        self.changed = true;
        self.listed = entries
            .iter()
            .map(|entry| (entry.application_id, (entry.name.clone(), entry.target)))
            .collect();
        self.statuses.clear();
        for entry in entries.iter().filter(|entry| entry.application_id != 0) {
            let status = self.status(entry);
            self.statuses
                .entry(entry.application_id)
                .or_default()
                .push((entry.path.clone(), status));
        }
    }

    fn reevaluate_title(&mut self, entries: &[Entry], title: u64) {
        let statuses = entries
            .iter()
            .filter(|entry| entry.application_id == title)
            .map(|entry| (entry.path.clone(), self.status(entry)))
            .collect::<Vec<_>>();
        if !statuses.is_empty() {
            self.statuses.insert(title, statuses);
            self.changed = true;
        }
    }

    fn first_status(&self, title: u64) -> Option<&Status> {
        self.statuses.get(&title)?.first().map(|(_, status)| status)
    }
    fn status(&self, entry: &Entry) -> Status {
        let facts = self.facts(entry);
        record::evaluate(&self.games, entry.application_id, &self.machine, &facts)
    }
    /// The game's facts, from the same sources its launch reads.
    fn facts(&self, entry: &Entry) -> GameFacts {
        let title = entry.application_id;
        let global = self.settings.effective();
        let mods_root = global
            .as_ref()
            .ok()
            .and_then(|config| config.paths.mods_directory.clone())
            .unwrap_or_else(|| self.data.join("mods"));
        let roots = [mods_root, self.data.join("sdcard/atmosphere")];
        let mods = self.applications.mod_entries(title).unwrap_or_default();
        let config = self
            .settings
            .effective_scope(SettingsScope::of_game(entry))
            .or(global);
        let call_flags = config
            .as_ref()
            .is_ok_and(|config| config.cpu.call_flag_elision);
        let shader_settings = config.as_ref().map_or_else(
            |_| String::new(),
            |config| {
                prepared_files::shader_settings(
                    config.graphics.gpu_path.native(),
                    config.graphics.max_anisotropy,
                )
            },
        );
        let program = config.as_ref().map_or(title, |config| {
            title | u64::from(config.launch.program_index)
        });
        let release_root =
            self.cache_roots
                .get(&(entry.path.clone(), title))
                .filter(|(program, _)| {
                    config.as_ref().is_ok_and(|config| {
                        crate::remote::uses_release_cache(config, &self.data, *program)
                    })
                });
        let default_root;
        let (program, cache_root) = match release_root {
            Some((program, root)) => (*program, root),
            None => {
                default_root = prepared_files::cache_root(&self.data, program);
                (program, &default_root)
            }
        };
        GameFacts {
            version: entry.display_version.clone(),
            mods: prepared_files::mods_fingerprint(&roots, &mods, title),
            call_flags,
            shader_settings,
            cpu_cache: prepared_files::cpu_cache_exists(cache_root),
            shader_store: prepared_files::prewarm_store_exists(cache_root, program),
            target: entry.target,
        }
    }
    /// `resources` tells whether a game plays: the queue stays stopped
    /// then.
    pub(super) fn command(
        &mut self,
        command: PrecompileCommand,
        entries: &[Entry],
        resources: &Resources,
    ) {
        self.changed = true;
        match command {
            PrecompileCommand::Prepare {
                title,
                front,
                playing,
            } => {
                let target = find(entries, title)
                    .map(|entry| entry.target)
                    .unwrap_or_else(|| self.listed_target(title));
                let parts = self
                    .first_status(title)
                    .map(|status| status.parts)
                    .filter(|parts| parts.any())
                    .unwrap_or(PrecompileParts::supported(target));
                if self.queue.request(title, parts, front, playing) {
                    self.stop_running(entries);
                }
            }
            PrecompileCommand::Remove(title) => {
                if self.queue.remove(title) {
                    self.stop_running(entries);
                }
            }
            PrecompileCommand::Pause => {
                if self.queue.pause() {
                    self.stop_running(entries);
                }
            }
            // A game holds a launch lease while it plays; a job's own lease
            // is held only while the job runs.
            PrecompileCommand::Resume if self.busy() || resources.ensure_idle(None).is_ok() => {
                self.queue.resume()
            }
            PrecompileCommand::Resume => {}
            // A job that has ended no longer hears from its shader part.
            PrecompileCommand::ShaderProgress { job, progress }
                if self.shader_job() == Some(job) && progress.total > 0 =>
            {
                let fraction = progress.done as f64 / progress.total as f64;
                self.queue
                    .progress(Part::Shaders, fraction.min(ALMOST_DONE));
            }
            PrecompileCommand::ShaderProgress { .. } => {}
            PrecompileCommand::ShadersFinished { job, result } => {
                if self.shader_job() == Some(job) {
                    self.end_part(false, result, entries);
                }
            }
            PrecompileCommand::Gpu(gpu) => {
                self.machine.gpu = Some(gpu);
                self.invalidate();
            }
        }
    }
    /// Whether a launch waits for the running job. A shader launch (its
    /// job's token) goes ahead once, for the job that waits for it; one from
    /// a job that was stopped or has ended is refused. Any other launch stops
    /// the queue and waits for the job.
    pub(super) fn launch(&mut self, shaders: Option<u64>) -> Launch {
        if let Some(token) = shaders {
            return match (&mut self.stage, self.queue.job()) {
                (
                    Some(Stage::Shaders {
                        job,
                        launched: launched @ false,
                        ..
                    }),
                    Some(running),
                ) if *job == token && !running.cancelled => {
                    *launched = true;
                    Launch::Now
                }
                _ => Launch::Refused(SHADERS_STOPPED),
            };
        }
        if self.queue.job().is_none() {
            return Launch::Now;
        }
        if self.queue.pause() {
            self.changed = true;
            self.stop_running(&[]);
        }
        // A shader part that had not started has ended.
        if self.queue.job().is_none() {
            Launch::Now
        } else {
            Launch::Held
        }
    }
    /// A part's cache is about to be cleared: its record goes first, so a
    /// clear cut short never leaves a record of a cache that is gone.
    pub(super) fn cache_cleared(&mut self, title: u64, cpu: bool, entries: &[Entry]) -> Result<()> {
        let result = record::remove_part(&self.games, title, cpu);
        self.reevaluate_title(entries, title);
        result
    }
    pub(super) fn working_on(&self, title: u64) -> bool {
        self.queue.job().is_some_and(|job| job.title == title)
    }
    /// Stops the queue for a close: the running job goes back to the front,
    /// its CPU pass is stopped and joined, and nothing counts as failed.
    pub(super) fn close(&mut self) {
        self.queue.pause();
        self.stage = None;
    }
    /// A job runs or is stopping.
    pub(super) fn busy(&self) -> bool {
        self.queue.job().is_some()
    }
    /// The token of the shader part the running job waits for.
    fn shader_job(&self) -> Option<u64> {
        match self.stage {
            Some(Stage::Shaders { job, .. }) => Some(job),
            _ => None,
        }
    }
    /// The stopped job ends: a CPU pass at its next check, a shader part the
    /// frontend has not launched at once (whatever the frontend does with
    /// the request is refused by its token). A launched shader part ends
    /// when the frontend reports it stopped.
    fn stop_running(&mut self, entries: &[Entry]) {
        match &mut self.stage {
            Some(Stage::Cpu(pass)) => pass.stop(),
            Some(Stage::Shaders {
                launched: false, ..
            }) => self.finish(Outcome::Cancelled, entries),
            _ => {}
        }
    }
    /// Takes the CPU pass's reports, asks for a pending shader part and
    /// starts the next job when no game holds a lease.
    pub(super) fn poll(
        &mut self,
        entries: &[Entry],
        resources: &Resources,
        keys: &KeySet,
        launch: &mut dyn FnMut(Entry) -> Result<LaunchSnapshot>,
        output: &Output,
    ) {
        // A game or job that ends may have written cache files.
        let leased = resources.ensure_idle(None).is_err();
        self.stale |= self.leased && !leased;
        self.leased = leased;
        // Statuses are read only once the frontend's GPU is known.
        if self.stale && self.machine.gpu.is_some() {
            self.evaluate(entries);
        }
        if let Some(Stage::Cpu(pass)) = &mut self.stage {
            let report = pass.poll();
            if let Some(progress) = report.progress {
                self.queue.progress(Part::Cpu, progress.min(ALMOST_DONE));
                self.changed = true;
            }
            if let Some(result) = report.finished {
                self.end_part(true, result, entries);
            }
        }
        if let Some(Stage::Shaders {
            job: token,
            sent: sent @ false,
            ..
        }) = &mut self.stage
            && let Some(job) = self.queue.job()
        {
            match find(entries, job.title) {
                // A full event buffer leaves it for the next poll.
                Some(entry) => {
                    let part = ShaderPart {
                        entry: entry.clone(),
                        job: *token,
                    };
                    *sent = output.try_emit(Event::PrepareShaders(part)).is_ok();
                    self.changed = true;
                }
                None => self.finish(Outcome::Failed(GONE.into()), entries),
            }
        }
        let tools_hold_next = self
            .queue
            .queued()
            .next()
            .and_then(|title| find(entries, title))
            .is_some_and(|entry| {
                super::lease::Target::new(entry.application_id, &entry.path)
                    .map_or(true, |target| resources.working(&target))
            });
        if self.stage.is_none() && !leased && !tools_hold_next {
            self.start_next(entries, keys, launch);
        }
        self.publish(output);
    }
    fn start_next(
        &mut self,
        entries: &[Entry],
        keys: &KeySet,
        launch: &mut dyn FnMut(Entry) -> Result<LaunchSnapshot>,
    ) {
        let Some(job) = self.queue.start_next() else {
            return;
        };
        self.changed = true;
        self.jobs += 1;
        let (title, parts) = (job.title, job.parts);
        let Some(entry) = find(entries, title).cloned() else {
            self.finish(Outcome::Failed(GONE.into()), entries);
            return;
        };
        if !parts.cpu {
            self.stage = Some(Stage::Shaders {
                job: self.jobs,
                sent: false,
                launched: false,
            });
            return;
        }
        match launch(entry).and_then(|snapshot| CpuPass::start(snapshot, keys.clone())) {
            Ok(pass) => self.stage = Some(Stage::Cpu(pass)),
            Err(message) => self.finish(Outcome::Failed(message), entries),
        }
    }
    /// A part ended: its record is written, and the job goes on to its
    /// shader part or ends.
    fn end_part(&mut self, cpu: bool, result: Result<()>, entries: &[Entry]) {
        let Some(job) = self.queue.job() else {
            return;
        };
        self.changed = true;
        let (title, cancelled, shaders) = (job.title, job.cancelled, job.parts.shaders);
        let outcome = match (result, cancelled) {
            (_, true) => Some(PartResult::Stopped),
            (Ok(()), false) => Some(PartResult::Complete),
            (Err(message), false) => {
                log::warn!(target: LOG, "Precompiling {title:016x} failed: {message}");
                self.finish(Outcome::Failed(message), entries);
                return;
            }
        };
        if let (Some(result), Some(entry)) = (outcome, find(entries, title))
            && let Err(error) = record::write_part(
                &self.games,
                title,
                &self.machine,
                &self.facts(entry),
                cpu,
                result,
            )
        {
            log::warn!(target: LOG, "Couldn't record precompiling {title:016x}: {error}");
        }
        if cpu && !cancelled && shaders {
            self.queue.progress(Part::Cpu, 1.0);
            self.stage = Some(Stage::Shaders {
                job: self.jobs,
                sent: false,
                launched: false,
            });
        } else {
            self.finish(Outcome::Succeeded, entries);
        }
    }
    fn finish(&mut self, outcome: Outcome, entries: &[Entry]) {
        self.stage = None;
        self.changed = true;
        if let Some((job, _)) = self.queue.finish(outcome) {
            self.reevaluate_title(entries, job.title);
        }
    }
    /// Sends the frontend the queue and every game's state when they changed.
    fn publish(&mut self, output: &Output) {
        if !self.changed {
            return;
        }
        let preparation = self.preparation();
        if self.published.as_ref() == Some(&preparation) {
            self.changed = false;
            return;
        }
        // A full event buffer leaves it for the next poll.
        if output
            .try_emit(Event::Preparation(preparation.clone()))
            .is_ok()
        {
            self.published = Some(preparation);
            self.changed = false;
        }
    }
    /// The running job, then the queue, then a failure, then the record.
    fn preparation(&self) -> Preparation {
        let running = self.queue.running();
        let queue: Vec<u64> = self.queue.queued().collect();
        let titles = self
            .statuses
            .keys()
            .copied()
            .chain(queue.iter().copied())
            .chain(running.map(|job| job.title));
        let mut games = BTreeMap::new();
        for title in titles {
            let status = self.first_status(title);
            let job = running.filter(|job| job.title == title);
            let state = if job.is_some() {
                PrecompileState::Running
            } else if queue.contains(&title) {
                PrecompileState::Queued
            } else if self.queue.failed(title) {
                PrecompileState::Failed
            } else {
                status.map_or(PrecompileState::None, |status| status.state)
            };
            let target = self.listed_target(title);
            games.insert(
                title,
                PrecompileGame {
                    name: self
                        .listed
                        .get(&title)
                        .map_or_else(String::new, |(name, _)| name.clone()),
                    target,
                    state,
                    reason: status.and_then(|status| status.reason),
                    reason_detail: status.and_then(|status| status.reason_detail.clone()),
                    parts: job.map_or_else(
                        || status.map_or(PrecompileParts::supported(target), |status| status.parts),
                        |job| job.parts,
                    ),
                    cpu: job.and_then(|job| job.cpu),
                    shaders: job.and_then(|job| job.shaders),
                },
            );
        }
        let mut library_states = BTreeMap::<_, BTreeMap<_, _>>::new();
        for (title, statuses) in self.statuses.iter().filter(|(_, rows)| rows.len() > 1) {
            for (path, status) in statuses {
                library_states
                    .entry(path.clone())
                    .or_default()
                    .insert(*title, status.state);
            }
        }
        Preparation {
            games,
            library_states,
            queue,
            running: running.map(|job| job.title),
            paused: self.queue.paused(),
        }
    }
}

fn find(entries: &[Entry], title: u64) -> Option<&Entry> {
    entries.iter().find(|entry| entry.application_id == title)
}
