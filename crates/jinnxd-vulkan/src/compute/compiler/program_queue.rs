//! Render-thread program admission.
use super::*;
use std::collections::VecDeque;

// Natively admitted parts stay counted until the render thread's next
// admission pass sees them complete. Twice the worker count keeps a queued
// part for each worker between passes; small pools still admit eight parts.
const ADMITTED_PARTS_PER_WORKER: usize = 2;
const MIN_ADMITTED_PARTS: usize = 8;
const COMPILE_WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(1);

enum Start<'a> {
    Queued(Option<&'a crate::gal::ProgramShared>),
    Immediate,
}

enum Disposition {
    Awaiting,
    InProgress,
    Done,
}
struct PreparingPart {
    key: Arc<Key>,
    sources: super::super::program_plan::ProgramPartSources,
    creation: crate::gal::ProgramCreation,
    translated: Option<Arc<TranslatedProgram>>,
}
pub(crate) struct ProgramQueue {
    shared: Arc<Shared>,
    device: Arc<Device>,
    limits: CompileLimits,
    spin: jinnxd_common::precise_sleep::SpinWait,
    incoming: Arc<Mutex<VecDeque<Arc<ProgramCompilation>>>>,
    awaiting: VecDeque<Arc<ProgramCompilation>>,
    in_progress: Vec<Arc<ProgramCompilation>>,
    max_in_progress: usize,
}
impl ProgramQueue {
    pub(crate) fn new(
        compiler: &ComputeCompiler,
        commands: crate::gal::ProgramCommandSender,
    ) -> Result<Self> {
        let spin = jinnxd_common::precise_sleep::SpinWait::default();
        let mut state = compiler.shared.state.lock().unwrap();
        if state.render_queue.is_some() {
            return Err(Error::Unsupported(
                "compiler already has a render program queue",
            ));
        }
        let incoming = Arc::new(Mutex::new(VecDeque::new()));
        state.render_queue = Some(RenderQueue {
            incoming: incoming.clone(),
            commands,
        });
        Ok(Self {
            shared: compiler.shared.clone(),
            device: compiler.device.as_ref().expect("native compiler").clone(),
            limits: compiler.limits,
            spin,
            incoming,
            awaiting: VecDeque::new(),
            in_progress: Vec::new(),
            max_in_progress: (compiler.limits.workers * ADMITTED_PARTS_PER_WORKER)
                .max(MIN_ADMITTED_PARTS),
        })
    }
    pub(crate) fn create(&mut self, request: ProgramRequest) -> crate::gal::Result<()> {
        if let ProgramRequestKind::Ready(request) = request.0 {
            self.start(&request, Start::Immediate)?;
        }
        self.process()
    }
    pub(crate) fn process(&mut self) -> crate::gal::Result<()> {
        self.process_waiting(None)
    }
    fn process_waiting(
        &mut self,
        target: Option<&crate::gal::ProgramShared>,
    ) -> crate::gal::Result<()> {
        self.in_progress.retain(|task| !task.is_complete());
        let count = self.awaiting.len();
        for _ in 0..count {
            let request = self.awaiting.pop_front().expect("awaiting count");
            match self.start(&request, Start::Queued(target))? {
                Disposition::Awaiting => self.awaiting.push_back(request),
                Disposition::InProgress => self.in_progress.push(request),
                Disposition::Done => {}
            }
        }
        while self.in_progress.len() < self.max_in_progress {
            let request = self.incoming.lock().unwrap().pop_front();
            let Some(request) = request else {
                break;
            };
            match self.start(&request, Start::Queued(target))? {
                Disposition::Awaiting => self.awaiting.push_back(request),
                Disposition::InProgress => self.in_progress.push(request),
                Disposition::Done => {}
            }
        }
        Ok(())
    }
    fn start(
        &self,
        request: &Arc<ProgramCompilation>,
        start: Start<'_>,
    ) -> crate::gal::Result<Disposition> {
        let Some(source_state) = request.sources.get() else {
            return Ok(Disposition::Awaiting);
        };
        if matches!(source_state, SourceState::Retired) || request.is_complete() {
            return Ok(Disposition::Done);
        }
        let bypass_cap = match start {
            Start::Immediate => true,
            Start::Queued(target) => {
                target.is_some_and(|target| Arc::ptr_eq(request, target.compilation()))
            }
        };
        if !bypass_cap
            && (matches!(source_state, SourceState::Faulted)
                || self.in_progress.len() >= self.max_in_progress)
        {
            return Ok(Disposition::Awaiting);
        }
        if !request.native_admitted() && !self.prepare_native(request)? {
            return Ok(Disposition::Done);
        }
        Ok(if request.is_complete() {
            Disposition::Done
        } else {
            Disposition::InProgress
        })
    }
    /// Transfer pure source data and the canonical entry's unique creation
    /// owner. Preparing retains that entry while layouts are made without locks.
    fn take_sources(
        &self,
        request: &Arc<ProgramCompilation>,
    ) -> crate::gal::Result<Option<PreparingPart>> {
        let mut state = self.shared.state.lock().unwrap();
        let Some(index) = state.entries.iter().position(|entry| {
            entry
                .parts
                .iter()
                .any(|part| Arc::ptr_eq(&part.compilation, request))
        }) else {
            // Close/cancel can remove the entry after our readiness snapshot.
            // Its extracted creation owner still publishes the discarded handle.
            return Ok(None);
        };
        let key = state.entries[index].key.clone();
        if state.closed || state.entries[index].job.cancelled() {
            if !state.entries[index].active() {
                if let Some(job) = state.entries[index].job.receiver() {
                    Finished::new(&key, &key.source, Outcome::Cancelled).retire(
                        &self.shared,
                        state,
                        index,
                        &job,
                        None,
                        self.limits,
                    );
                } else {
                    retire_render_entry(&self.shared, state, index);
                }
            }
            return Ok(None);
        }
        let mut publication = request.sources.publication.lock().unwrap();
        let generated = publication
            .generated
            .as_mut()
            .expect("unadmitted role sources");
        let ready = match &mut generated.result {
            Ok(ready) => ready,
            Err(error) => {
                let error = error.clone();
                let generated = publication.generated.take().expect("faulted source");
                drop(publication);
                let job = state.entries[index].job.receiver();
                let creations: Vec<_> = state.entries[index]
                    .parts
                    .iter_mut()
                    .map(|part| {
                        let PartPhase::Awaiting(creation) =
                            std::mem::replace(&mut part.phase, PartPhase::Finished)
                        else {
                            unreachable!("source fault before native admission")
                        };
                        creation
                    })
                    .collect();
                Finished::new(&key, &generated.source, Outcome::Failed(error.clone())).publish(
                    &self.shared,
                    state,
                    index,
                    job.as_deref(),
                    None,
                    self.limits,
                    true,
                );
                for creation in creations {
                    creation.complete(Err(error.clone()));
                }
                return Err(error);
            }
        };
        let sources = ready.plan.take_role(request.role);
        let translated = if request.role == ProgramRole::Main {
            ready.translated.take()
        } else {
            None
        };
        if ready.plan.is_consumed() {
            publication.generated.take();
        }
        drop(publication);
        let part = state.entries[index]
            .parts
            .iter_mut()
            .find(|part| Arc::ptr_eq(&part.compilation, request))
            .expect("source role");
        let PartPhase::Awaiting(creation) =
            std::mem::replace(&mut part.phase, PartPhase::Preparing)
        else {
            unreachable!("unique source owner")
        };
        drop(state);
        Ok(Some(PreparingPart {
            key,
            sources,
            creation,
            translated,
        }))
    }
    fn prepare_native(&self, request: &Arc<ProgramCompilation>) -> crate::gal::Result<bool> {
        let Some(PreparingPart {
            key,
            sources,
            creation,
            translated,
        }) = self.take_sources(request)?
        else {
            return Ok(false);
        };
        let worker = NativeWorker::new(self.device.clone(), self.shared.large_compiles.clone());
        let native = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            worker.prepare_part(sources)
        }))
        .unwrap_or(Err(Error::CompilePanicked))
        .map_err(Arc::new);
        let mut state = self.shared.state.lock().unwrap();
        let index = state
            .entries
            .iter()
            .position(|entry| {
                entry
                    .parts
                    .iter()
                    .any(|part| Arc::ptr_eq(&part.compilation, request))
            })
            .expect("preparing role entry");
        let cancelled = state.closed || state.entries[index].job.cancelled();
        if cancelled || native.is_err() {
            let part = state.entries[index]
                .parts
                .iter_mut()
                .find(|part| Arc::ptr_eq(&part.compilation, request))
                .expect("preparing role");
            part.phase = PartPhase::Finished;
            let retire = !state.entries[index].active();
            let outcome = match &native {
                Err(error) if !cancelled => Outcome::Failed(error.clone()),
                _ => Outcome::Cancelled,
            };
            if let Some(job) = state.entries[index].job.receiver() {
                Finished::new(&key, &key.source, outcome).publish(
                    &self.shared,
                    state,
                    index,
                    Some(&job),
                    None,
                    self.limits,
                    retire,
                );
            } else if retire {
                retire_render_entry(&self.shared, state, index);
            } else {
                state.entries[index].job = JobOwner::Cancelled;
                drop(state);
            }
            drop(creation);
            if !cancelled {
                return Err(native.err().expect("layout failure"));
            }
            return Ok(false);
        }
        request.admit_native();
        let part = state.entries[index]
            .parts
            .iter_mut()
            .find(|part| Arc::ptr_eq(&part.compilation, request))
            .expect("prepared role");
        part.phase = PartPhase::Queued(NativePart {
            native: native.expect("prepared layout"),
            translated,
            creation,
        });
        self.shared.available.notify_one();
        Ok(true)
    }
    pub(crate) fn wait(&mut self, target: &crate::gal::ProgramShared) -> crate::gal::Result<()> {
        if target.is_created() {
            return Ok(());
        }
        let _wait = crate::ShaderWait::start();
        let mut spin = self.spin;
        while !target.is_created() {
            self.process_waiting(Some(target))?;
            if !target.is_created() {
                if target.native_admitted() {
                    target.wait_created_for(COMPILE_WAIT_SLICE);
                } else if target.is_deferred() && target.source_state().is_none() {
                    target.wait_sources_for(COMPILE_WAIT_SLICE);
                } else {
                    spin.spin_once();
                }
            }
        }
        Ok(())
    }
}
impl Drop for ProgramQueue {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap();
        state.render_queue = None;
        let mut retired = Vec::new();
        let mut parts = Vec::new();
        let mut index = 0;
        while index < state.entries.len() {
            let entry = &state.entries[index];
            if !entry.render {
                index += 1;
                continue;
            }
            if let Some(job) = entry.job.receiver() {
                job.publication.retire();
                let mut status = job.status.lock().unwrap();
                if matches!(*status, Outcome::Pending) {
                    *status = Outcome::Cancelled;
                    job.done.notify_all();
                }
            }
            let entry = &mut state.entries[index];
            entry.discard_unstarted(&mut parts);
            if entry.active() {
                index += 1;
                continue;
            }
            let entry = state.entries.remove(index);
            state.input_bytes -= entry.bytes;
            retired.push(entry);
        }
        let closed = state.closed;
        drop(state);
        if closed {
            self.shared.available.notify_all();
        }
        drop((retired, parts));
    }
}
