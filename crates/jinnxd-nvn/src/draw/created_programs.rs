//! Programs made ready between their creation and their first draw. Threads of their own
//! translate and compile each new program content (`jinnxd_gpu::CreatedProgramCompiler`), kept
//! off the processors a frame needs (`BackgroundThreads`). A draw takes what they made of its
//! content so far and never waits for work that has not started.
use super::programs::{COMPUTE_ORDER, GRAPHICS_ORDER, MESH_ORDER, VERTEX, guest_stage};
use super::{COMPUTE, MESH, TASK};
use crate::program::{self, ContentStage, compute_bank::ComputeBank};
use crate::release::family::STAGES;
use jinnxd_common::processor_placement::background::{BackgroundThread, BackgroundThreads};
use jinnxd_gpu::{
    CreatedProgram, CreatedProgramCompiler,
    shader_prewarm::{StaticProgram, StaticStage},
};
use jinnxd_mods::ProgramReplacements;
use jinnxd_shader::{ComputeState, MeshState, ShaderIsa, TransformFeedback};
use jinnxd_vulkan::compute::{LiftThread, PrewarmRecord, ReplacementOutcomes, StageReplacements};
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::JoinHandle,
};

/// The most bytes that programs held ready take until a draw uses them. The 7,044 programs Ocarina
/// of Time creates up to Hyrule Field hold about 200 MB, so this only bounds a game that creates
/// several times as many. The disk cache keeps a program let go, for its draw to read.
const MAX_HELD_BYTES: usize = 512 << 20;

/// The program contents that no draw has used, by content id. Guest threads add and bind them,
/// the threads of [`Workers`] make them ready and the executor takes them, each under the lock
/// for a few map operations.
#[derive(Default)]
pub(crate) struct CreatedPrograms {
    queue: Mutex<Queue>,
    /// Signalled when a waiting worker may have work, or must end.
    work: Condvar,
    /// Signalled when a translation ends.
    translated: Condvar,
}

#[derive(Default)]
struct Queue {
    programs: FxHashMap<u32, Program>,
    /// Contents in creation order, made ready from the newest: a game draws the area it loaded
    /// last. An id whose program is not [`State::Waiting`] is skipped.
    created: Vec<u32>,
    /// Contents that a command buffer binds, made ready ahead of `created` in the order they
    /// were bound.
    bound: VecDeque<u32>,
    /// The programs held ready, with the bytes each holds, in the order they are let go: those no
    /// command buffer binds first, each kind from the oldest.
    held: BTreeMap<HeldKey, usize>,
    held_bytes: usize,
    /// The workers between taking a content and ending with it.
    busy: Vec<BusyWorker>,
    closed: bool,
}
struct BusyWorker {
    thread: BackgroundThread,
    /// What it creates, which the queue may have let go meanwhile.
    program: Option<Arc<CreatedProgram>>,
}
/// Whether a command buffer binds a program, and its content id.
type HeldKey = (bool, u32);
struct Program {
    /// Whether a command buffer binds the program, which a draw then likely follows.
    bound: bool,
    state: State,
}
enum State {
    /// No worker started on the content.
    Waiting(Arc<[u8]>),
    Translating(BackgroundThread),
    /// Its native creation may still run.
    Translated(Arc<CreatedProgram>),
}

impl CreatedPrograms {
    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().expect("created programs lock poisoned")
    }
    /// Adds the new program content `id`.
    pub(crate) fn add(&self, id: u32, content: Arc<[u8]>) {
        let mut queue = self.queue();
        let program = Program {
            bound: false,
            state: State::Waiting(content),
        };
        queue.programs.insert(id, program);
        queue.created.push(id);
        drop(queue);
        self.work.notify_one();
    }
    /// Moves content `id`, which a command buffer binds for the first time, ahead of those none
    /// binds.
    #[cold]
    #[inline(never)]
    pub(crate) fn bind(&self, id: u32) {
        let mut queue = self.queue();
        let Some(program) = queue.programs.get_mut(&id).filter(|program| !program.bound) else {
            return;
        };
        program.bound = true;
        let waiting = matches!(program.state, State::Waiting(_));
        let let_go = queue
            .release((false, id))
            .map(|bytes| queue.hold((true, id), bytes));
        if waiting {
            queue.bound.push_back(id);
        }
        drop(queue);
        drop(let_go);
        self.work.notify_one();
    }
    /// Takes what was made of content `id` for its first draw. None when no worker started on
    /// it, so the draw translates it at once, and when it cannot be made ready without a draw.
    /// A translation that runs is waited for, being ahead of one the draw would start; its
    /// worker then runs as the frame's own threads do.
    pub(super) fn take(&self, id: u32, threads: &BackgroundThreads) -> Option<Arc<CreatedProgram>> {
        let mut queue = self.queue();
        if let State::Translating(worker) = queue.programs.get(&id)?.state {
            threads.lift(worker);
            let _wait = jinnxd_vulkan::ShaderWait::start();
            queue = self
                .translated
                .wait_while(queue, |queue| {
                    let program = queue.programs.get(&id);
                    matches!(program, Some(program) if matches!(program.state, State::Translating(_)))
                })
                .expect("created programs lock poisoned");
        }
        match queue.remove(id)?.state {
            State::Translated(program) => Some(program),
            State::Waiting(_) | State::Translating(_) => None,
        }
    }
    /// Lets go what was made of content `id`, which a draw used without taking it.
    fn drawn(&self, id: u32) {
        let removed = self.queue().remove(id);
        // The program drops without the lock.
        drop(removed);
    }
    /// The next content for `worker`, once there is one; none once the queue closed.
    fn next(&self, worker: BackgroundThread) -> Option<Work<'_>> {
        let mut queue = self.queue();
        loop {
            if queue.closed {
                return None;
            }
            if let Some((id, content)) = queue.start(worker) {
                queue.busy.push(BusyWorker {
                    thread: worker,
                    program: None,
                });
                return Some(Work {
                    programs: self,
                    id,
                    content,
                    worker,
                });
            }
            queue = self
                .work
                .wait(queue)
                .expect("created programs lock poisoned");
        }
    }
    /// Ends the workers, each with what it does, and lets go the programs held for draws.
    pub(crate) fn close(&self) {
        let mut queue = self.queue();
        queue.closed = true;
        let programs = std::mem::take(&mut queue.programs);
        queue.held.clear();
        queue.held_bytes = 0;
        drop(queue);
        self.work.notify_all();
        // The programs drop without the lock.
        drop(programs);
    }
    /// Makes every worker that has a content run as the frame's own threads do. Returns what
    /// they create.
    fn lift_busy(&self, threads: &BackgroundThreads) -> Vec<Arc<CreatedProgram>> {
        // Under the lock no worker leaves its content, so each thread runs.
        let queue = self.queue();
        for worker in &queue.busy {
            threads.lift(worker.thread);
        }
        queue
            .busy
            .iter()
            .filter_map(|worker| worker.program.clone())
            .collect()
    }
}

impl Queue {
    fn position_of(&self, worker: BackgroundThread) -> Option<usize> {
        self.busy.iter().position(|busy| busy.thread == worker)
    }
    fn is_waiting(&self, id: u32) -> bool {
        matches!(
            self.programs.get(&id),
            Some(Program {
                state: State::Waiting(_),
                ..
            })
        )
    }
    /// Gives `worker` the content to make ready next.
    fn start(&mut self, worker: BackgroundThread) -> Option<(u32, Arc<[u8]>)> {
        let id = loop {
            if let Some(id) = self.bound.pop_front() {
                if self.is_waiting(id) {
                    break id;
                }
                continue;
            }
            let id = self.created.pop()?;
            if self.is_waiting(id) {
                break id;
            }
        };
        let program = self.programs.get_mut(&id)?;
        let started = std::mem::replace(&mut program.state, State::Translating(worker));
        let State::Waiting(content) = started else {
            unreachable!("a started content was waiting");
        };
        Some((id, content))
    }
    /// Counts the program of `key`, which holds `bytes`, and lets the first ones go while all hold
    /// more than the most. Returns those, to drop without the lock.
    #[must_use]
    fn hold(&mut self, key: HeldKey, bytes: usize) -> Vec<Program> {
        self.held.insert(key, bytes);
        self.held_bytes += bytes;
        let mut let_go = Vec::new();
        while self.held_bytes > MAX_HELD_BYTES
            && let Some(((_, first), bytes)) = self.held.pop_first()
        {
            self.held_bytes -= bytes;
            let_go.extend(self.programs.remove(&first));
        }
        let_go
    }
    /// Stops counting the program of `key` and returns its bytes.
    fn release(&mut self, key: HeldKey) -> Option<usize> {
        let bytes = self.held.remove(&key)?;
        self.held_bytes -= bytes;
        Some(bytes)
    }
    fn remove(&mut self, id: u32) -> Option<Program> {
        let program = self.programs.remove(&id)?;
        self.release((program.bound, id));
        Some(program)
    }
}

/// A content a worker makes ready. Dropped before its translation is published, by a panic too,
/// it leaves the content to the draw, which may wait for it.
struct Work<'a> {
    programs: &'a CreatedPrograms,
    id: u32,
    content: Arc<[u8]>,
    worker: BackgroundThread,
}
impl Work<'_> {
    /// Gives draws the translated `program`. Returns whether one can use it: none does once the
    /// queue closed or a draw used the content without it.
    fn publish(&self, program: &Arc<CreatedProgram>) -> bool {
        let bytes = program.held_bytes();
        let mut queue = self.programs.queue();
        let Some(entry) = queue.programs.get_mut(&self.id) else {
            return false;
        };
        entry.state = State::Translated(program.clone());
        let bound = entry.bound;
        if let Some(position) = queue.position_of(self.worker) {
            queue.busy[position].program = Some(program.clone());
        }
        let let_go = queue.hold((bound, self.id), bytes);
        drop(queue);
        self.programs.translated.notify_all();
        drop(let_go);
        true
    }
    /// Counts the bytes `program` holds again, once the store holds its translation.
    fn stored(&self, program: &CreatedProgram) {
        let bytes = program.held_bytes();
        let mut queue = self.programs.queue();
        let Some(entry) = queue.programs.get(&self.id) else {
            return;
        };
        let key = (entry.bound, self.id);
        let let_go = queue.release(key).map(|_| queue.hold(key, bytes));
        drop(queue);
        drop(let_go);
    }
}
impl Drop for Work<'_> {
    fn drop(&mut self) {
        let mut queue = self.programs.queue();
        let ended = queue
            .position_of(self.worker)
            .map(|position| queue.busy.swap_remove(position));
        if let Some(Program {
            state: State::Translating(_),
            ..
        }) = queue.programs.get(&self.id)
        {
            queue.programs.remove(&self.id);
        }
        drop(queue);
        drop(ended);
        self.programs.translated.notify_all();
    }
}

/// How the threads of [`Workers`] make a content ready, as a draw of it would.
#[derive(Clone)]
pub(super) struct Preparation {
    pub(super) compiler: CreatedProgramCompiler,
    pub(super) isa: ShaderIsa,
    pub(super) replacements: ProgramReplacements,
    pub(super) outcomes: Arc<ReplacementOutcomes>,
}
impl Preparation {
    fn translate(&self, content: &[u8]) -> Option<(Arc<CreatedProgram>, Option<PrewarmRecord>)> {
        let program = static_program(content, self.isa)?;
        let stages = program::content_stages(content);
        let guest = stage_order(&stages)?.iter().filter_map(|&nvn| {
            let hash = Sha256::digest(stages[nvn]?.bytes).into();
            Some(guest_stage(&self.replacements, nvn, hash))
        });
        let replacements = StageReplacements::new(guest, self.outcomes.clone());
        self.compiler
            .translate(&program, captured_feedback(content, &stages), replacements)
            .map(|(program, record)| (Arc::new(program), record))
    }
}

/// The threads that make created programs ready, until dropped.
pub(super) struct Workers {
    programs: Arc<CreatedPrograms>,
    threads: Arc<BackgroundThreads>,
    compiler: CreatedProgramCompiler,
    handles: Vec<JoinHandle<()>>,
}
impl Workers {
    pub(super) fn start(programs: Arc<CreatedPrograms>, preparation: &Preparation) -> Self {
        let threads = Arc::new(BackgroundThreads::of_system());
        let handles: Vec<_> = (0..threads.count())
            .filter_map(|_| {
                let (programs, threads) = (programs.clone(), threads.clone());
                let preparation = preparation.clone();
                std::thread::Builder::new()
                    .name("Nvn.Programs".into())
                    .spawn(move || run(&programs, &threads, &preparation))
                    .inspect_err(|error| {
                        log::warn!(target: "Nvn", "a program preparation thread did not start: {error}");
                    })
                    .ok()
            })
            .collect();
        log::info!(target: "Nvn", "{} threads prepare the programs the game creates, on their own processors {:?}", handles.len(), threads.spare_processors());
        Self {
            programs,
            threads,
            compiler: preparation.compiler.clone(),
            handles,
        }
    }
    /// What the workers made of content `id` for its first draw ([`CreatedPrograms::take`]).
    pub(super) fn take(&self, id: u32) -> Option<Arc<CreatedProgram>> {
        self.programs.take(id, &self.threads)
    }
    /// Lets go what the workers made of the contents `ids`, which a draw used.
    pub(super) fn drawn(&self, ids: impl IntoIterator<Item = u32>) {
        for id in ids {
            self.programs.drawn(id);
        }
    }
}
impl Drop for Workers {
    /// Waits for the translation and its store write, or the driver compile, that each worker is
    /// in, which nothing can end early. The workers run as the frame's threads do meanwhile, and
    /// no other compile of theirs starts.
    fn drop(&mut self) {
        self.programs.close();
        for program in self.programs.lift_busy(&self.threads) {
            self.compiler.withdraw(&program);
        }
        for handle in self.handles.drain(..) {
            if handle.join().is_err() {
                log::error!(target: "Nvn", "a program preparation thread panicked");
            }
        }
    }
}

fn run(programs: &CreatedPrograms, threads: &Arc<BackgroundThreads>, preparation: &Preparation) {
    loop {
        // A draw may have lifted the thread for the content before.
        let worker = threads.enter();
        let Some(work) = programs.next(worker) else {
            return;
        };
        let Some((program, record)) = preparation.translate(&work.content) else {
            continue;
        };
        if work.publish(&program) {
            let threads = threads.clone();
            let lift: LiftThread = Arc::new(move || threads.lift(worker));
            preparation.compiler.compile(&program, &lift);
        }
        if let Some(record) = record {
            preparation.compiler.store(&program, record);
            work.stored(&program);
        }
    }
}

/// The stages a draw or dispatch of a content links, in order; none for a content that is only
/// drawn together with others.
fn stage_order(stages: &[Option<ContentStage<'_>>; STAGES]) -> Option<&'static [usize]> {
    if stages[COMPUTE].is_some() {
        Some(&COMPUTE_ORDER)
    } else if stages[MESH].is_some() {
        Some(&MESH_ORDER)
    } else if stages[VERTEX].is_some() {
        Some(&GRAPHICS_ORDER)
    } else {
        None
    }
}

/// What the program of `content`, with `stages`, captures as transform feedback.
fn captured_feedback(
    content: &[u8],
    stages: &[Option<ContentStage<'_>>; STAGES],
) -> Option<TransformFeedback> {
    let (stage, layout) = program::capture_layout(content)?;
    let capturing = program::capturing_stage(|stage| stages[stage as usize].is_some())?;
    layout.ok().filter(|_| stage == capturing as usize)
}

/// The program of `content` alone; none for one that is only drawn together with others.
fn static_program(content: &[u8], isa: ShaderIsa) -> Option<StaticProgram> {
    let parameters = program::Parameters::of(content);
    let stages = program::content_stages(content);
    let order = stage_order(&stages)?;
    let stage = |nvn: usize, header: u32| {
        let stage = stages[nvn]?;
        let (code, constants) = stage
            .bytes
            .split_at_checked(stage.bytes.len().checked_sub(stage.constants_size)?)?;
        Some(StaticStage {
            stage: super::programs::translator_stage(nvn),
            code: code.get(header as usize..)?.into(),
            cb1: constants.into(),
        })
    };
    if let Some(compute) = stages[COMPUTE] {
        return Some(StaticProgram::Compute {
            isa,
            stage: stage(COMPUTE, 0)?,
            state: ComputeState {
                local_size: compute.local_size,
                local_memory_bytes: parameters.local_memory,
                shared_memory_bytes: parameters.shared_memory,
            },
            packed_buffer_bytes: match parameters.compute {
                ComputeBank::Packed(bank) => Some((bank.uniforms, bank.textures)),
                ComputeBank::Fixed => None,
            },
        });
    }
    let vertex_a = match parameters.vertex_a.filter(|_| order.contains(&VERTEX)) {
        Some(header) => Some(stage(VERTEX, header)?),
        None => None,
    };
    let mesh = stages[MESH].map(|_| MeshState {
        shader_a: parameters.mesh_a,
        shader_b: parameters.mesh_b,
        init_shader: stages[TASK].map_or(0, |_| parameters.task_init),
    });
    Some(StaticProgram::Graphics {
        isa,
        vertex_a,
        stages: order
            .iter()
            .filter(|&&nvn| stages[nvn].is_some())
            .map(|&nvn| {
                stage(
                    nvn,
                    if nvn == VERTEX {
                        parameters.vertex_b
                    } else {
                        0
                    },
                )
            })
            .collect::<Option<_>>()?,
        tessellation: parameters.tessellation,
        mesh,
        primitive_header: program::primitive_header(content).map(Box::new),
    })
}
