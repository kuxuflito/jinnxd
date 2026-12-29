//! What a submission reaches: the recording a submitted handle names and, in call order, every
//! recording its calls reach, flattened into a linear list of execution chunks. The reach
//! preparation thread copies the ordinary commands of reused command places and control
//! dispatchers, between the commands decoded at submission, into contiguous command buffers, so
//! submissions append those chunks without walking their callees.
use super::{
    Callee, Content, MAX_CALL_DEPTH, Position, PrepareTarget, Recording, Span, named,
    recordings::{Reader, RecordingSnapshots},
};
use crate::queue::MemoryUsage;
use jinnxd_cpu::guest::HostCallFailed;
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The most recordings or chunks a prepared reach holds; a target whose calls exceed this is
/// walked directly at each submission.
const PREPARED_LIMIT: usize = 4096;
/// The most flattened `u64` command words a single prepared reach allocates (4 MiB).
const FLAT_WORD_LIMIT: usize = 512 * 1024;
/// The most flattened inline payload bytes a single prepared reach allocates (8 MiB).
const FLAT_DATA_LIMIT: usize = 8 * 1024 * 1024;
/// The recordings or flat buffers a plan finds by a linear search before it indexes them.
const INDEX_THRESHOLD: usize = 8;

/// Why a submission's recordings could not be reached.
pub(crate) enum Unreached {
    /// A handle names nothing; the failure is logged.
    Failed,
    /// A called command place has ended.
    Ended,
    /// Calls nest deeper than `MAX_CALL_DEPTH`.
    TooDeep,
    /// The recordings or execution chunks reached exceed the submission's limit.
    TooMany,
}
impl From<HostCallFailed> for Unreached {
    fn from(_: HostCallFailed) -> Self {
        Self::Failed
    }
}

/// The records of contiguous ordinary commands, copied from the recordings a prepared reach
/// calls in call order: their words, and the data they copied.
pub(crate) struct FlatBuffer {
    pub(crate) words: Vec<u64>,
    pub(crate) data: Vec<u8>,
}

/// One flat step in a submitted batch, in exact execution order.
#[derive(Clone, Copy)]
pub(crate) enum ExecChunk {
    /// Ordinary commands from `span` of `plan.recordings[recording]`.
    Slice { recording: u32, span: Span },
    /// Pre-flattened contiguous ordinary commands in `plan.flats[flat]`.
    Flat(u32),
    /// Deferred bind at word `command` of `plan.recordings[recording]`, with array bytes
    /// `data_start..data_end` in the batch's `deferred` buffer.
    Deferred {
        recording: u32,
        command: u32,
        data_start: u32,
        data_end: u32,
    },
    /// Fence at index in the batch's `fences`.
    Fence(u32),
    /// Event release at index in the batch's `releases`.
    Release(u32),
    /// Dependency wait at index in the batch's `waits`.
    Wait(u32),
    /// A command decoded at submission that adds no host work, such as a wait already met or a
    /// fence after the queue failed.
    Skip,
}

/// A submission-decoded command recorded during `reach` and patched into `chunks[chunk_index]` by
/// `sync::decode`.
#[derive(Clone, Copy)]
pub(crate) struct PendingAtSubmit {
    pub(crate) chunk_index: u32,
    pub(crate) recording: u32,
    pub(crate) command: u32,
}

/// A submission's flattened execution plan: ordered `ExecChunk`s backed by deduplicated retained
/// recordings and flat buffers, recycled with its `Batch` between submissions.
pub(crate) struct ExecutionPlan {
    pub(crate) chunks: Vec<ExecChunk>,
    pub(crate) recordings: Vec<Arc<Recording>>,
    recording_index: FxHashMap<usize, u32>,
    pub(crate) flats: Vec<Arc<FlatBuffer>>,
    flat_index: FxHashMap<usize, u32>,
    pub(crate) at_submit: Vec<PendingAtSubmit>,
    pub(crate) fences: usize,
    recordings_reached: usize,
}
impl ExecutionPlan {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(capacity),
            recordings: Vec::new(),
            recording_index: FxHashMap::default(),
            flats: Vec::new(),
            flat_index: FxHashMap::default(),
            at_submit: Vec::new(),
            fences: 0,
            recordings_reached: 0,
        }
    }
    pub(crate) fn clear(&mut self) {
        self.chunks.clear();
        self.recordings.clear();
        if !self.recording_index.is_empty() {
            self.recording_index.clear();
        }
        self.flats.clear();
        if !self.flat_index.is_empty() {
            self.flat_index.clear();
        }
        self.at_submit.clear();
        self.fences = 0;
        self.recordings_reached = 0;
    }
    /// Empties the plan and releases excess capacity after a failed submission.
    #[cold]
    pub(crate) fn clear_to(&mut self, capacity: usize) {
        self.clear();
        self.chunks.shrink_to(capacity);
        self.recordings.shrink_to(capacity);
        self.recording_index.shrink_to_fit();
        self.flats.shrink_to(capacity);
        self.flat_index.shrink_to_fit();
        self.at_submit.shrink_to(capacity);
    }
    /// Retains `recording` at most once per batch and returns its index in `self.recordings`.
    fn intern_recording(&mut self, recording: &Arc<Recording>) -> u32 {
        intern_arc(&mut self.recordings, &mut self.recording_index, recording)
    }
    /// Retains `flat` at most once per batch and returns its index in `self.flats`.
    fn intern_flat(&mut self, flat: &Arc<FlatBuffer>) -> u32 {
        intern_arc(&mut self.flats, &mut self.flat_index, flat)
    }
}

/// Deduplicates `Arc<T>` by allocation address, using a linear scan for tiny batches and
/// switching to `index` once more than `INDEX_THRESHOLD` distinct entries are retained.
fn intern_arc<T>(items: &mut Vec<Arc<T>>, index: &mut FxHashMap<usize, u32>, item: &Arc<T>) -> u32 {
    let key = Arc::as_ptr(item) as usize;
    if index.is_empty() {
        if let Some(position) = items
            .iter()
            .position(|existing| Arc::as_ptr(existing) as usize == key)
        {
            return position as u32;
        }
        let position = items.len() as u32;
        items.push(item.clone());
        if items.len() > INDEX_THRESHOLD {
            index.reserve(items.len() * 2);
            for (i, existing) in items.iter().enumerate() {
                index.insert(Arc::as_ptr(existing) as usize, i as u32);
            }
        }
        return position;
    }
    *index.entry(key).or_insert_with(|| {
        let position = items.len() as u32;
        items.push(item.clone());
        position
    })
}

/// One step of a prepared call tree, in exact execution order.
enum PreparedChunk {
    /// Contiguous flattened ordinary commands covering one or more spans or callees.
    Flat(Arc<FlatBuffer>),
    /// Unflattened span of ordinary commands when the flat byte/word budget was exceeded.
    Slice { recording: u32, span: Span },
    /// A command decoded at submission (`Deferred`, `FenceSync`, `WaitSync`, `SignalEvent`,
    /// `WaitEvent`), at word `command` of `PreparedReach::recordings[recording]`.
    AtSubmit { recording: u32, command: u32 },
}

/// Pre-flattened execution chunks covering a command place or control dispatcher and every callee
/// it reaches at `version`.
///
/// Any change or end of a command place reached by this target invalidates all transitive callers
/// (both command places and control dispatchers), advancing `reach_version` and dropping this
/// entry from `RecordingSnapshots`.
pub(super) struct PreparedReach {
    pub(super) target: PrepareTarget,
    pub(super) version: u64,
    /// Unique recordings referenced by unflattened `Slice` or `AtSubmit` chunks.
    recordings: Vec<Arc<Recording>>,
    /// Flat execution sequence for the root recording and all its callees.
    chunks: Vec<PreparedChunk>,
    fences: usize,
    reached_recordings: usize,
    /// Deepest call nesting below the root (0 when the root calls nothing; >= 1 otherwise).
    depth: usize,
}

enum PrepareAbort {
    Stopped,
    Failed,
}

/// Flattens a root recording and its callees into `PreparedChunk`s, coalescing ordinary runs
/// between `AtSubmit` boundaries into contiguous `FlatBuffer`s while sharing isolated already-flat
/// callees by `Arc` without copying.
struct PrepareBuilder {
    recordings: Vec<Arc<Recording>>,
    recording_index: FxHashMap<usize, u32>,
    chunks: Vec<PreparedChunk>,
    /// An already-flat callee held pending so it is shared without copying if nothing merges
    /// into it, or merged into `flat_words`/`flat_data` if adjacent ordinary commands follow.
    pending_flat: Option<Arc<FlatBuffer>>,
    flat_words: Vec<u64>,
    flat_data: Vec<u8>,
    total_flat_words: usize,
    total_flat_data: usize,
    fences: usize,
    reached_recordings: usize,
    max_depth: usize,
}
impl PrepareBuilder {
    fn new() -> Self {
        Self {
            recordings: Vec::new(),
            recording_index: FxHashMap::default(),
            chunks: Vec::new(),
            pending_flat: None,
            flat_words: Vec::new(),
            flat_data: Vec::new(),
            total_flat_words: 0,
            total_flat_data: 0,
            fences: 0,
            reached_recordings: 0,
            max_depth: 0,
        }
    }
    fn intern_recording(&mut self, recording: &Arc<Recording>) -> u32 {
        intern_arc(&mut self.recordings, &mut self.recording_index, recording)
    }
    fn push_chunk(&mut self, chunk: PreparedChunk) -> Result<(), PrepareAbort> {
        if self.chunks.len() >= PREPARED_LIMIT {
            return Err(PrepareAbort::Failed);
        }
        self.chunks.push(chunk);
        Ok(())
    }
    fn flush_flat(&mut self) -> Result<(), PrepareAbort> {
        if let Some(flat) = self.pending_flat.take() {
            debug_assert!(self.flat_words.is_empty());
            self.push_chunk(PreparedChunk::Flat(flat))?;
        } else if !self.flat_words.is_empty() {
            let mut words = std::mem::take(&mut self.flat_words);
            let mut data = std::mem::take(&mut self.flat_data);
            words.shrink_to_fit();
            data.shrink_to_fit();
            self.push_chunk(PreparedChunk::Flat(Arc::new(FlatBuffer { words, data })))?;
        }
        Ok(())
    }
    /// Whether `words` more flattened words and `data` more bytes fit the reach's budget.
    fn fits(&self, words: usize, data: usize) -> bool {
        self.total_flat_words + words <= FLAT_WORD_LIMIT
            && self.total_flat_data + data <= FLAT_DATA_LIMIT
    }
    /// Copies `words` and `data` to the flat buffer being built.
    fn extend_flat(&mut self, words: &[u64], data: &[u8]) {
        self.flat_words.extend_from_slice(words);
        self.flat_data.extend_from_slice(data);
        self.total_flat_words += words.len();
        self.total_flat_data += data.len();
    }
    /// Copies the pending flat callee and then `words` and `data` to the flat buffer being built
    /// when all of them fit the budget; otherwise pushes the pending callee as its own chunk.
    /// Returns whether they were copied.
    fn merge_pending(&mut self, words: &[u64], data: &[u8]) -> Result<bool, PrepareAbort> {
        let Some(pending) = self.pending_flat.take() else {
            return Ok(false);
        };
        if self.fits(
            pending.words.len() + words.len(),
            pending.data.len() + data.len(),
        ) {
            self.extend_flat(&pending.words, &pending.data);
            self.extend_flat(words, data);
            return Ok(true);
        }
        self.push_chunk(PreparedChunk::Flat(pending))?;
        Ok(false)
    }
    /// Copies `words` and `data` to the flat buffer being built when they fit the budget;
    /// returns whether they were copied.
    fn append_flat(&mut self, words: &[u64], data: &[u8]) -> bool {
        let fits = self.fits(words.len(), data.len());
        if fits {
            self.extend_flat(words, data);
        }
        fits
    }
    fn push_span(&mut self, recording: &Arc<Recording>, span: Span) -> Result<(), PrepareAbort> {
        let words = &recording.storage.words[span.start as usize..span.end as usize];
        let data = &recording.storage.data[span.data as usize..span.data_end as usize];
        if words.is_empty() || self.merge_pending(words, data)? || self.append_flat(words, data) {
            return Ok(());
        }
        self.flush_flat()?;
        let recording = self.intern_recording(recording);
        self.push_chunk(PreparedChunk::Slice { recording, span })
    }
    fn push_flat(&mut self, flat: &Arc<FlatBuffer>) -> Result<(), PrepareAbort> {
        if flat.words.is_empty() {
            return Ok(());
        }
        if self.flat_words.is_empty() {
            // Nothing is being copied: the callee is shared unless it merges with a pending one.
            if !self.merge_pending(&flat.words, &flat.data)? {
                self.pending_flat = Some(flat.clone());
            }
            return Ok(());
        }
        if self.append_flat(&flat.words, &flat.data) {
            return Ok(());
        }
        self.flush_flat()?;
        self.pending_flat = Some(flat.clone());
        Ok(())
    }
    fn visit(
        &mut self,
        reader: &Reader<'_>,
        recording: &Arc<Recording>,
        prepared: Option<&Arc<PreparedReach>>,
        depth: usize,
        stop: &mut impl FnMut() -> bool,
    ) -> Result<(), PrepareAbort> {
        if let Some(prepared) = prepared {
            if depth + prepared.depth > MAX_CALL_DEPTH {
                return Err(PrepareAbort::Failed);
            }
            if self.reached_recordings + prepared.reached_recordings > PREPARED_LIMIT {
                return Err(PrepareAbort::Failed);
            }
            self.reached_recordings += prepared.reached_recordings;
            self.max_depth = self.max_depth.max(depth + prepared.depth);
            self.fences += prepared.fences;
            for chunk in &prepared.chunks {
                match chunk {
                    PreparedChunk::Flat(flat) => self.push_flat(flat)?,
                    PreparedChunk::Slice { recording, span } => {
                        self.push_span(&prepared.recordings[*recording as usize], *span)?;
                    }
                    PreparedChunk::AtSubmit { recording, command } => {
                        self.flush_flat()?;
                        let interned =
                            self.intern_recording(&prepared.recordings[*recording as usize]);
                        self.push_chunk(PreparedChunk::AtSubmit {
                            recording: interned,
                            command: *command,
                        })?;
                    }
                }
            }
            return Ok(());
        }
        if depth > MAX_CALL_DEPTH {
            return Err(PrepareAbort::Failed);
        }
        if self.reached_recordings >= PREPARED_LIMIT {
            return Err(PrepareAbort::Failed);
        }
        self.reached_recordings += 1;
        self.max_depth = self.max_depth.max(depth);
        self.fences += recording.fences;
        let mut callee_cursor = 0usize;
        for position in &recording.storage.plan {
            match *position {
                Position::Commands(span) => self.push_span(recording, span)?,
                Position::AtSubmit(command) => {
                    self.flush_flat()?;
                    let interned = self.intern_recording(recording);
                    self.push_chunk(PreparedChunk::AtSubmit {
                        recording: interned,
                        command,
                    })?;
                }
                Position::Call => {
                    if depth == 0 && stop() {
                        return Err(PrepareAbort::Stopped);
                    }
                    let (callee_rec, callee_prep) =
                        resolve(reader, &recording.storage.callees[callee_cursor])
                            .map_err(|_| PrepareAbort::Failed)?;
                    callee_cursor += 1;
                    self.visit(reader, callee_rec, callee_prep, depth + 1, stop)?;
                }
            }
        }
        Ok(())
    }
}

/// Appends the execution chunks of the recording `handle` names and, in call order, every
/// recording its calls reach to `plan`, bounded by `limit` recordings and chunks; returns the
/// memory the handle's own recording used.
pub(crate) fn reach(
    reader: &Reader<'_>,
    handle: u64,
    plan: &mut ExecutionPlan,
    limit: usize,
) -> Result<MemoryUsage, Unreached> {
    let (id, handle) = named(&reader.admitted, handle)?;
    match &handle.content {
        Content::Empty => {}
        Content::CommandPlace(place) => {
            let content = reader
                .admitted
                .place_content(*place)
                .ok_or(Unreached::Ended)?;
            let prepared = reader.prepared(*place, content);
            if prepared.is_none() {
                reader.used_unprepared(PrepareTarget::Command(*place), content);
            }
            reach_content(reader, content.recording(), prepared, 0, plan, limit)?;
        }
        Content::Recording(content) => {
            let generation = handle.generation();
            let prepared = reader.prepared_control(id, generation, content);
            if prepared.is_none() {
                reader.used_unprepared(PrepareTarget::Control { id, generation }, content);
            }
            reach_content(reader, content.recording(), prepared, 0, plan, limit)?;
        }
    }
    Ok(handle.memory_used)
}

/// Prepares the reach of `target` (a command place or control dispatcher), unless it calls
/// nothing, is prepared already, ended, was submitted once only, failed at its reach version, or
/// `stop` asks to stop between its calls; returns whether it stopped. A reach that a submission
/// could not walk is not prepared: the submission walks it and fails the same way.
#[must_use]
pub(crate) fn prepare(
    snapshots: &RecordingSnapshots,
    target: PrepareTarget,
    mut stop: impl FnMut() -> bool,
) -> bool {
    let reader = snapshots.read();
    let content = match target {
        PrepareTarget::Command(place) => reader.admitted.place_content(place),
        PrepareTarget::Control { id, generation } => {
            reader.admitted.control_content(id, generation)
        }
    };
    let Some(content) = content else {
        return false;
    };
    content.clear_queued();
    let version = content.reach_version();
    let already_prepared = match target {
        PrepareTarget::Command(place) => reader.prepared(place, content).is_some(),
        PrepareTarget::Control { id, generation } => {
            reader.prepared_control(id, generation, content).is_some()
        }
    };
    if content.recording().storage.callees.is_empty()
        || already_prepared
        || !content.reused_at(version)
        || content.failed_at(version)
    {
        return false;
    }
    let mut builder = PrepareBuilder::new();
    let result = builder
        .visit(&reader, content.recording(), None, 0, &mut stop)
        .and_then(|()| builder.flush_flat());
    match result {
        Ok(()) => {}
        Err(PrepareAbort::Stopped) => return true,
        Err(PrepareAbort::Failed) => {
            content.fail_at(version);
            return false;
        }
    }
    drop(reader);
    builder.chunks.shrink_to_fit();
    builder.recordings.shrink_to_fit();
    snapshots.publish_prepared(Arc::new(PreparedReach {
        target,
        version,
        recordings: builder.recordings,
        chunks: builder.chunks,
        fences: builder.fences,
        reached_recordings: builder.reached_recordings,
        depth: builder.max_depth,
    }));
    false
}

/// Emits `recording` at call depth `depth` and what its calls reach into `plan`, borrowing
/// recordings during traversal and retaining each unique `Arc<Recording>` or `Arc<FlatBuffer>`
/// at most once in `plan`.
fn reach_content(
    reader: &Reader<'_>,
    recording: &Arc<Recording>,
    prepared: Option<&Arc<PreparedReach>>,
    depth: usize,
    plan: &mut ExecutionPlan,
    limit: usize,
) -> Result<(), Unreached> {
    if let Some(prepared) = prepared {
        if depth + prepared.depth > MAX_CALL_DEPTH {
            return Err(Unreached::TooDeep);
        }
        if plan.recordings_reached + prepared.reached_recordings > limit
            || plan.chunks.len() + prepared.chunks.len() > limit
        {
            return Err(Unreached::TooMany);
        }
        plan.recordings_reached += prepared.reached_recordings;
        plan.fences += prepared.fences;
        for chunk in &prepared.chunks {
            match chunk {
                PreparedChunk::Flat(flat) => {
                    let interned = plan.intern_flat(flat);
                    plan.chunks.push(ExecChunk::Flat(interned));
                }
                PreparedChunk::Slice { recording, span } => {
                    let interned = plan.intern_recording(&prepared.recordings[*recording as usize]);
                    plan.chunks.push(ExecChunk::Slice {
                        recording: interned,
                        span: *span,
                    });
                }
                PreparedChunk::AtSubmit { recording, command } => {
                    let interned = plan.intern_recording(&prepared.recordings[*recording as usize]);
                    let chunk_index = plan.chunks.len() as u32;
                    plan.chunks.push(ExecChunk::Skip);
                    plan.at_submit.push(PendingAtSubmit {
                        chunk_index,
                        recording: interned,
                        command: *command,
                    });
                }
            }
        }
        return Ok(());
    }
    if depth > MAX_CALL_DEPTH {
        return Err(Unreached::TooDeep);
    }
    if plan.recordings_reached >= limit {
        return Err(Unreached::TooMany);
    }
    plan.recordings_reached += 1;
    plan.fences += recording.fences;
    let mut interned: Option<u32> = None;
    let mut callee_cursor = 0usize;
    for position in &recording.storage.plan {
        match *position {
            Position::Commands(span) => {
                if plan.chunks.len() >= limit {
                    return Err(Unreached::TooMany);
                }
                let recording = *interned.get_or_insert_with(|| plan.intern_recording(recording));
                plan.chunks.push(ExecChunk::Slice { recording, span });
            }
            Position::AtSubmit(command) => {
                if plan.chunks.len() >= limit {
                    return Err(Unreached::TooMany);
                }
                let recording = *interned.get_or_insert_with(|| plan.intern_recording(recording));
                let chunk_index = plan.chunks.len() as u32;
                plan.chunks.push(ExecChunk::Skip);
                plan.at_submit.push(PendingAtSubmit {
                    chunk_index,
                    recording,
                    command,
                });
            }
            Position::Call => {
                let (callee_rec, callee_prep) =
                    resolve(reader, &recording.storage.callees[callee_cursor])?;
                callee_cursor += 1;
                reach_content(reader, callee_rec, callee_prep, depth + 1, plan, limit)?;
            }
        }
    }
    Ok(())
}

/// Borrows the content `callee` runs and, for a call, the reach prepared for that content at its
/// place, read together so that the reach belongs to the content.
fn resolve<'r>(
    reader: &'r Reader<'_>,
    callee: &'r Callee,
) -> Result<(&'r Arc<Recording>, Option<&'r Arc<PreparedReach>>), Unreached> {
    match callee {
        Callee::Place(place) => {
            let content = reader
                .admitted
                .place_content(*place)
                .ok_or(Unreached::Ended)?;
            let prepared = reader.prepared(*place, content);
            if prepared.is_none() {
                reader.used_unprepared(PrepareTarget::Command(*place), content);
            }
            Ok((content.recording(), prepared))
        }
        Callee::Content(content) => Ok((content, None)),
    }
}
