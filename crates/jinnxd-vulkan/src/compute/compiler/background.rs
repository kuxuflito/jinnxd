//! Programs created before a draw asks for them, on threads of the caller's: the compiler's own
//! workers never run them, so a demand always finds those free. A draw that uses such a program
//! joins its creation or takes the created program, and only then does the program enter the
//! program table and the disk cache.
use super::{
    AdmissionMode, Cached, ComputeCompiler, Entry, FORMAT_REVISION, Finished, InlineProgram, Job,
    Key, LiftThread, NativeWorker, NextWork, Outcome, Priority, ProgramCompileTicket,
    ProgramSource, Result, Retention, Shared, State, TranslationSave, TranslationStore, WorkSource,
    Worker, cancel_entry, run,
};
use crate::{
    Error,
    compute::{LinkedProgram, PrewarmRecord, StoredProgram, translated::HeldTranslation},
    graphics::ProgramMetadata,
};
use std::sync::{Arc, Mutex, MutexGuard};

/// A program admitted before a draw asks for it, whose native creation may not have run. Dropped
/// before a draw asked for it, it ends that creation.
pub struct BackgroundProgram {
    source: ProgramSource,
    admission: BackgroundAdmission,
    linked: Arc<LinkedProgram>,
    /// What the disk cache saves once a draw uses the program; none when it saves nothing. A lock
    /// because the thread that stores the translation replaces it while a draw may take the
    /// program.
    save: Mutex<Option<HeldTranslation>>,
}
/// The place of a background program in the compiler, which only this program's owner runs:
/// left behind, it would stay queued for as long as the compiler lives.
struct BackgroundAdmission {
    shared: Arc<Shared>,
    ticket: ProgramCompileTicket,
}
impl Drop for BackgroundAdmission {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let job = &self.ticket.0;
        let Some(index) = position_of(&state.entries, job) else {
            return;
        };
        let entry = &mut state.entries[index];
        entry.background_programs -= 1;
        if entry.background_programs == 0 {
            withdraw(&self.shared, state, index, job);
        }
    }
}
impl BackgroundProgram {
    pub fn source(&self) -> &ProgramSource {
        &self.source
    }
    /// What the program reads of a draw, for the check that it serves one.
    pub fn metadata(&self) -> &ProgramMetadata {
        self.linked.metadata()
    }
    /// The bytes of the guest input and of a translation held in memory: most of what the
    /// program takes besides the driver's shaders.
    pub fn held_bytes(&self) -> usize {
        self.source.input_bytes().unwrap_or(0)
            + self.save().as_ref().map_or(0, HeldTranslation::held_bytes)
    }
    /// The stored program that holds the translation, once one does.
    pub fn stored(&self) -> Option<StoredProgram> {
        match &*self.save() {
            Some(HeldTranslation::Stored(stored)) => Some(stored.clone()),
            _ => None,
        }
    }
    /// Keeps `stored`, which holds the translation, in its place.
    pub fn keep_stored(&self, stored: StoredProgram) {
        if let Some(held) = &mut *self.save() {
            *held = HeldTranslation::Stored(stored);
        }
    }
    fn save(&self) -> MutexGuard<'_, Option<HeldTranslation>> {
        self.save.lock().unwrap_or_else(|error| error.into_inner())
    }
}

impl ComputeCompiler {
    /// Whether the program table holds a program made from the code of `source`, whose stages
    /// are captured in full, with the modules that replace stages of `source`.
    pub fn holds_code(&self, source: &ProgramSource) -> bool {
        let key = Key {
            cache: self.program_cache(source),
            source: WorkSource::Program(source.clone()),
            revision: FORMAT_REVISION,
        };
        self.shared.state.lock().unwrap().cache.holds_code(&key)
    }
    /// Translates `source` on the calling thread, with a record for the prewarm store when the
    /// disk cache is persistent.
    pub fn translate_background(
        &self,
        source: &ProgramSource,
    ) -> Result<(InlineProgram, Option<PrewarmRecord>)> {
        let source = source.clone().with_resource_query_journals();
        let mut worker = self.native_worker();
        worker.set_cache(self.program_cache(&source).map(|cache| cache.0));
        let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            worker.translate_program(&source, TranslationStore::Prewarm)
        }))
        .unwrap_or(Err(Error::CompilePanicked))?;
        let (Some(translated), _, record) = translated else {
            return Err(Error::Message(
                "a trusted program has no translation".into(),
            ));
        };
        let inline = InlineProgram {
            source: source.canonical_translation(&translated),
            translated: Arc::new(translated),
        };
        Ok((inline, record))
    }
    /// Admits a translation for [`Self::create_background`] to create. The program keeps
    /// `stored`, which holds the translation, in its place.
    pub fn admit_background(
        &self,
        inline: InlineProgram,
        stored: Option<StoredProgram>,
    ) -> Result<BackgroundProgram> {
        let admitted = self
            .admit_inline(
                &inline,
                Priority::Background,
                Retention::Dropped,
                AdmissionMode::InlineOnWorkers,
            )
            .map_err(|rejected| {
                Error::Message(format!(
                    "a background program was rejected: {:?}",
                    rejected.reason
                ))
            })?;
        let admission = BackgroundAdmission {
            shared: self.shared.clone(),
            ticket: admitted.ticket,
        };
        let linked = admission.ticket.planned_program().ok_or_else(|| {
            Error::Message("a background program cannot be planned for the device".into())
        })?;
        let saves = self.saves_program(&inline);
        let InlineProgram { source, translated } = inline;
        Ok(BackgroundProgram {
            source,
            admission,
            linked,
            save: Mutex::new(saves.then(|| {
                stored.map_or(HeldTranslation::Whole(translated), HeldTranslation::Stored)
            })),
        })
    }
    /// Creates the admitted `program` on the calling thread, except for what a worker took over
    /// once a draw demanded it. A draw that asks for the program meanwhile calls `lift`, which
    /// lifts the calling thread.
    pub fn create_background(&self, program: &BackgroundProgram, lift: &LiftThread) {
        let mut worker = Worker::Native(self.native_worker());
        while let Some(work) = take_queued(&self.shared, &program.admission.ticket.0, lift) {
            run(&self.shared, &mut worker, self.limits, work);
        }
    }
    /// Ends the creation of `program`, which no draw can ask for: one that waits never runs, and
    /// one that runs ends with the driver compile in progress. Leaves a program that a draw asked
    /// for.
    pub fn withdraw_background(&self, program: &BackgroundProgram) {
        let state = self.shared.state.lock().unwrap();
        let job = &program.admission.ticket.0;
        if let Some(index) = position_of(&state.entries, job) {
            withdraw(&self.shared, state, index, job);
        }
    }
    /// Gives a draw `program`: a creation that waits goes to the workers ahead of other work, one
    /// that runs is joined, and a created program enters the program table. Saves its
    /// translation. None when the program could not be created.
    pub fn demand_background(&self, program: &BackgroundProgram) -> Option<ProgramCompileTicket> {
        let (source, ticket) = (&program.source, &program.admission.ticket);
        let save = program.save().clone().map(|translated| TranslationSave {
            source: source.clone(),
            translated,
        });
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return None;
        }
        if let Some(entry) = entry_of(&mut state.entries, &ticket.0) {
            entry.retention = Retention::Table;
            entry.save = save;
            entry.demand(&self.shared);
            return Some(ticket.clone());
        }
        drop(state);
        let outcome = ticket.0.status.lock().unwrap().clone();
        let Outcome::Ready(artifact) = &outcome else {
            return None;
        };
        let artifact = artifact.clone();
        let key = Arc::new(Key {
            cache: self.program_cache(source),
            source: WorkSource::Program(source.clone()),
            revision: FORMAT_REVISION,
        });
        let finished = Finished::new(&key, &key.source, outcome);
        let cached = Cached {
            key: finished.retained_key,
            artifact,
            bytes: finished.retained_bytes,
        };
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return None;
        }
        let evicted = state.retain(cached, self.limits);
        if let Some(save) = save {
            state.saves.push_back(save);
            self.shared.available.notify_one();
        }
        drop(state);
        drop(evicted);
        Some(ticket.clone())
    }
    fn native_worker(&self) -> NativeWorker {
        NativeWorker::new(
            self.device.as_ref().expect("native compiler").clone(),
            self.shared.large_compiles.clone(),
        )
    }
}
fn position_of(entries: &[Entry], job: &Arc<Job>) -> Option<usize> {
    entries.iter().position(|entry| entry.job.matches(job))
}
fn entry_of<'a>(entries: &'a mut [Entry], job: &Arc<Job>) -> Option<&'a mut Entry> {
    position_of(entries, job).map(|index| &mut entries[index])
}
/// Ends the entry at `index`, whose job is `job`, unless other work than background programs
/// asked for it.
fn withdraw(shared: &Shared, state: MutexGuard<'_, State>, index: usize, job: &Arc<Job>) {
    let priority = state.entries[index].priority.clone();
    if priority.get() == Priority::Background {
        cancel_entry(shared, state, index, job);
        priority.withdraw(&shared.large_compiles);
    }
}
/// The queued work of `job`, for the calling thread, which `lift` lifts; `None` once the job runs
/// elsewhere or ended.
fn take_queued(shared: &Shared, job: &Arc<Job>, lift: &LiftThread) -> Option<NextWork> {
    let mut state = shared.state.lock().unwrap();
    if state.closed {
        return None;
    }
    entry_of(&mut state.entries, job)
        .filter(|entry| entry.queued())
        .map(|entry| {
            if entry.priority.demanded() {
                lift();
            } else {
                entry.lift = Some(lift.clone());
            }
            entry.start()
        })
}
