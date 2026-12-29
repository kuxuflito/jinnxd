//! The precompile queue: the games to precompile in order, the running job,
//! whether the queue is stopped, and the games whose last job failed. It
//! survives a restart stopped; a game that was running then has failed.
use super::super::store::{durable_json, read_json};
use jinnxd_host::frontend::services::PrecompileParts;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

const LOG: &str = "Application";
const FILE: &str = "preparation-queue.json";
/// The failure kept for a job that was running when the frontend ended.
const STOPPED_UNEXPECTEDLY: &str = "Precompiling stopped unexpectedly.";

/// How a job ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Succeeded,
    Failed(String),
    /// Stopped by a pause or a removal: neither a failure nor a success.
    Cancelled,
}

/// Which part a progress update is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Cpu,
    Shaders,
}

#[derive(Clone, Debug)]
pub(super) struct Job {
    pub title: u64,
    pub parts: PrecompileParts,
    /// Each part's progress, from 0 to 1; only moves forward.
    pub cpu: Option<f64>,
    pub shaders: Option<f64>,
    /// Paused or removed: the job is stopping.
    pub cancelled: bool,
}

#[derive(Serialize, Deserialize)]
struct Queued {
    id: u64,
    cpu: bool,
    shaders: bool,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Stored {
    queue: Vec<Queued>,
    running: Option<u64>,
    failures: BTreeMap<u64, String>,
}

pub(super) struct Queue {
    path: PathBuf,
    queued: Vec<(u64, PrecompileParts)>,
    paused: bool,
    failures: BTreeMap<u64, String>,
    job: Option<Job>,
}
impl Queue {
    /// The queue saved in `data`, stopped.
    pub(super) fn load(data: &std::path::Path) -> Self {
        let path = data.join(FILE);
        let stored = match read_json(&path).and_then(|value| {
            value
                .map(serde_json::from_value::<Stored>)
                .transpose()
                .map_err(|error| error.to_string())
        }) {
            Ok(stored) => stored.unwrap_or_default(),
            Err(error) => {
                log::warn!(target: LOG, "Couldn't read the precompile queue: {error}");
                Stored::default()
            }
        };
        let mut queue = Self {
            path,
            queued: Vec::new(),
            paused: true,
            failures: stored.failures,
            job: None,
        };
        for entry in stored.queue {
            let parts = PrecompileParts {
                cpu: entry.cpu,
                shaders: entry.shaders,
            };
            queue.enqueue(entry.id, parts, false);
        }
        if let Some(crashed) = stored.running {
            queue.failures.insert(crashed, STOPPED_UNEXPECTEDLY.into());
            queue.persist();
        }
        queue
    }
    pub(super) fn queued(&self) -> impl Iterator<Item = u64> + '_ {
        self.queued.iter().map(|(title, _)| *title)
    }
    pub(super) fn paused(&self) -> bool {
        self.paused
    }
    pub(super) fn failed(&self, title: u64) -> bool {
        self.failures.contains_key(&title)
    }
    pub(super) fn job(&self) -> Option<&Job> {
        self.job.as_ref()
    }
    /// The job that runs and is not stopping.
    pub(super) fn running(&self) -> Option<&Job> {
        self.job.as_ref().filter(|job| !job.cancelled)
    }
    fn is_running(&self, title: u64) -> bool {
        self.running().is_some_and(|job| job.title == title)
    }
    /// Adds a game, merging its parts when it is queued; `front` moves it
    /// first and starts the queue. A running game is not queued again.
    fn enqueue(&mut self, title: u64, parts: PrecompileParts, front: bool) {
        if let Some(index) = self.queued.iter().position(|(id, _)| *id == title) {
            let (_, queued) = self.queued.remove(index);
            let merged = PrecompileParts {
                cpu: queued.cpu || parts.cpu,
                shaders: queued.shaders || parts.shaders,
            };
            self.queued
                .insert(if front { 0 } else { index }, (title, merged));
        } else if !self.is_running(title) {
            if front {
                self.queued.insert(0, (title, parts));
            } else {
                self.queued.push((title, parts));
            }
        }
        if front {
            self.paused = false;
        }
    }
    /// A player's Precompile: queues the game and starts the queue. While a
    /// game is playing it only queues, and the queue stops. True when the
    /// running job must stop.
    pub(super) fn request(
        &mut self,
        title: u64,
        parts: PrecompileParts,
        front: bool,
        playing: bool,
    ) -> bool {
        let stop = playing && self.pause_job();
        self.enqueue(title, parts, front && !playing);
        if !playing {
            self.paused = false;
        }
        self.persist();
        stop
    }
    /// Takes a game off the queue. True when it runs and must stop.
    pub(super) fn remove(&mut self, title: u64) -> bool {
        self.queued.retain(|(id, _)| *id != title);
        let stop = self.is_running(title);
        if let Some(job) = self.job.as_mut().filter(|_| stop) {
            job.cancelled = true;
        }
        self.persist();
        stop
    }
    /// Stops the queue; the running job goes back to the front. True when it
    /// must stop.
    pub(super) fn pause(&mut self) -> bool {
        let stop = self.pause_job();
        self.persist();
        stop
    }
    fn pause_job(&mut self) -> bool {
        self.paused = true;
        let Some(job) = self.job.as_mut().filter(|job| !job.cancelled) else {
            return false;
        };
        job.cancelled = true;
        let (title, parts) = (job.title, job.parts);
        if !self.queued.iter().any(|(id, _)| *id == title) {
            self.queued.insert(0, (title, parts));
        }
        true
    }
    pub(super) fn resume(&mut self) {
        self.paused = false;
        self.persist();
    }
    /// Takes the next game off the queue as the running job, when the queue
    /// runs and no job does.
    pub(super) fn start_next(&mut self) -> Option<&Job> {
        if self.paused || self.job.is_some() || self.queued.is_empty() {
            return None;
        }
        let (title, parts) = self.queued.remove(0);
        self.job = Some(Job {
            title,
            parts,
            cpu: None,
            shaders: None,
            cancelled: false,
        });
        self.persist();
        self.job.as_ref()
    }
    /// A part's progress; the shown fraction never moves back.
    pub(super) fn progress(&mut self, part: Part, fraction: f64) {
        let Some(job) = self.job.as_mut() else {
            return;
        };
        let value = match part {
            Part::Cpu => &mut job.cpu,
            Part::Shaders => &mut job.shaders,
        };
        *value = Some(value.unwrap_or(0.0).max(fraction.clamp(0.0, 1.0)));
    }
    /// Ends the running job; a cancelled job ends as cancelled whatever it
    /// reported.
    pub(super) fn finish(&mut self, outcome: Outcome) -> Option<(Job, Outcome)> {
        let job = self.job.take()?;
        let outcome = if job.cancelled {
            Outcome::Cancelled
        } else {
            outcome
        };
        match &outcome {
            Outcome::Succeeded => {
                self.failures.remove(&job.title);
            }
            Outcome::Failed(message) => {
                self.failures.insert(job.title, message.clone());
            }
            Outcome::Cancelled => {}
        }
        self.persist();
        Some((job, outcome))
    }
    fn persist(&self) {
        let stored = Stored {
            queue: self
                .queued
                .iter()
                .map(|&(id, parts)| Queued {
                    id,
                    cpu: parts.cpu,
                    shaders: parts.shaders,
                })
                .collect(),
            running: self.running().map(|job| job.title),
            failures: self.failures.clone(),
        };
        if let Err(error) = durable_json(&self.path, &stored) {
            log::warn!(target: LOG, "Couldn't save the precompile queue: {error}");
        }
    }
}
