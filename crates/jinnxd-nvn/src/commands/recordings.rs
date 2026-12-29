//! Finished recordings: the control places handles name, the command places whose contents they
//! run, and an index of the memory both were charged; snapshots publish them to readers.
use super::{Callee, ChargedRanges, Recording, reach::PreparedReach};
use crate::objects::{
    Arena,
    recording::{PairAdmission, SnapshotAdmission, SnapshotPair, Snapshots},
};
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    },
};

/// The most places that wait for the executor to prepare their reach in the shared list, and the
/// most in the executor's own queue. A place queued beyond them is walked at each submission
/// until it is queued again.
const PENDING_LIMIT: usize = 4096;
/// The high word of control memory in the index, above pool storage in the low word and the
/// spans of command memory added without a pool.
const CONTROL_MEMORY_SPAN: u64 = u64::MAX;

/// The index address of control memory at guest address `address`.
pub(super) fn control_memory_address(address: u64) -> u128 {
    u128::from(CONTROL_MEMORY_SPAN) << u64::BITS | u128::from(address)
}

fn is_control(address: u128) -> bool {
    address >> u64::BITS == u128::from(CONTROL_MEMORY_SPAN)
}

/// The command or control memory a finished recording was charged.
pub(super) struct Charged {
    /// The ranges by address, merged where they overlap.
    pub(super) ranges: ChargedRanges,
    /// The start of the recording's first charge in the memory: the place it is written at.
    pub(super) place: u128,
}

/// What a handle names, as readers see it.
pub(super) struct Handle {
    /// The generation of the place's latest recording.
    generation: u32,
    /// The generation of the place's first recording: the oldest handle that names the place.
    first_generation: u32,
    pub(super) content: Content,
    /// The command and control memory charged to this handle.
    pub(super) memory_used: crate::queue::MemoryUsage,
}
impl Handle {
    pub(super) fn generation(&self) -> u32 {
        self.generation
    }
    /// Whether a handle of `generation` names the place. Generations wrap, so a place must take
    /// fewer than 2^32 recordings of the whole driver.
    fn named_by(&self, generation: u32) -> bool {
        generation.wrapping_sub(self.first_generation)
            <= self.generation.wrapping_sub(self.first_generation)
    }
}

pub(super) enum Content {
    /// An empty recording that wrote no command words and called nothing.
    Empty,
    /// The latest recording at the control place, which wrote no command words and calls others.
    Recording(Box<PlaceContent>),
    /// The command place the control records point at.
    CommandPlace(Place),
}

/// A command place's id and the generation that tells it from a later place given its id.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    id: u32,
    generation: u32,
}

/// A command place or control-only dispatcher recording whose reach the reach preparation thread
/// flattens into chunks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrepareTarget {
    Command(Place),
    Control { id: u32, generation: u32 },
}

/// A caller of a command place whose prepared reach must be invalidated when that place changes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Caller {
    Command(u32),
    Control(u32),
}

/// The contents ended or replaced under the driver's object mutex, kept or dropped by the caller
/// once it has released the mutex, so that freeing their storage holds up no other thread.
type Released<'a> = &'a mut Vec<Arc<Recording>>;

/// Places to visit as callers of a changed command place.
type Callers = smallvec::SmallVec<[Caller; 8]>;

/// Reach preparation queue states for [`PlaceContent::queue_state`].
const QUEUE_NEVER: u8 = 0;
const QUEUE_IDLE: u8 = 1;
const QUEUE_PENDING: u8 = 2;

/// A command place's or control dispatcher's content as readers see it.
pub(super) struct PlaceContent {
    recording: Arc<Recording>,
    /// Generation cached from `recording.generation` so call checks avoid dereferencing `recording`.
    generation: u32,
    /// Whether `recording.storage.callees` is non-empty; leaf recordings never prepare a reach.
    has_callees: bool,
    /// Changes whenever the content changes or a place its calls reach changes content or ends;
    /// a prepared reach serves only the version it was prepared at.
    reach_version: AtomicU64,
    /// The reach version last observed without a prepared reach during submission or callee
    /// resolution. A place is queued for preparation only when reached at least twice at the same
    /// `reach_version`, so a list recorded again every frame is not prepared.
    last_seen_version: AtomicU64,
    /// The reach version at which preparing the content's reach failed, or 0. A failed reach is
    /// prepared again only once its version changes.
    failed_version: AtomicU64,
    /// Preparation queue state (`QUEUE_NEVER` -> `QUEUE_PENDING` <-> `QUEUE_IDLE`), coalescing
    /// repeated uses into one preparation pass while recording whether a prepare was ever queued.
    queue_state: AtomicU8,
}
impl PlaceContent {
    fn new(recording: Arc<Recording>, reach_version: u64) -> Self {
        let generation = recording.generation;
        let has_callees = !recording.storage.callees.is_empty();
        Self {
            recording,
            generation,
            has_callees,
            reach_version: AtomicU64::new(reach_version),
            last_seen_version: AtomicU64::new(0),
            failed_version: AtomicU64::new(0),
            queue_state: AtomicU8::new(QUEUE_NEVER),
        }
    }
    pub(super) fn recording(&self) -> &Arc<Recording> {
        &self.recording
    }
    pub(super) fn reach_version(&self) -> u64 {
        self.reach_version.load(Ordering::Acquire)
    }
    /// Whether the content was reached at least twice at `version` without a prepared reach.
    pub(super) fn reused_at(&self, version: u64) -> bool {
        self.last_seen_version.load(Ordering::Relaxed) == version
    }
    /// Whether preparing the reach failed at reach version `version`.
    pub(super) fn failed_at(&self, version: u64) -> bool {
        self.failed_version.load(Ordering::Relaxed) == version
    }
    /// Notes that preparing the reach failed at reach version `version`.
    pub(super) fn fail_at(&self, version: u64) {
        self.failed_version.store(version, Ordering::Relaxed);
    }
    /// Marks this place queued for reach preparation; returns `true` when it was not queued yet.
    fn try_mark_queued(&self) -> bool {
        self.queue_state.swap(QUEUE_PENDING, Ordering::SeqCst) != QUEUE_PENDING
    }
    /// Clears the queued flag when the preparation thread starts working on this place, or when
    /// the queue did not take it.
    pub(super) fn clear_queued(&self) {
        self.queue_state.store(QUEUE_IDLE, Ordering::Release);
    }
    /// Whether this content was ever queued for reach preparation.
    fn was_queued(&self) -> bool {
        self.queue_state.load(Ordering::SeqCst) != QUEUE_NEVER
    }
}

/// The published control places, by handle id, and command places' contents, by place id, read
/// under one admission; the reaches prepared for command places and control dispatchers; and the
/// targets waiting for the reach preparation thread to prepare their reach.
#[derive(Default)]
pub(crate) struct RecordingSnapshots {
    places: SnapshotPair<Handle, PlaceContent>,
    /// Published by the reach preparer and emptied under the driver's object mutex whenever the
    /// command place's reach version changes. Its retirement lock orders the two: the preparer
    /// publishes only while the version it prepared at is current.
    prepared: Snapshots<Arc<PreparedReach>>,
    /// Prepared reaches for control-only dispatcher recordings, by control place id.
    prepared_controls: Snapshots<Arc<PreparedReach>>,
    /// Queued by submissions and drained by the reach preparation thread.
    pending: Mutex<VecDeque<PrepareTarget>>,
    pending_ready: Condvar,
    /// Whether preparation stopped for teardown. Set under the `pending` mutex, so a waiting
    /// preparer sees it, and read without it, so the preparer polls it between targets without
    /// taking the mutex submissions queue under.
    stopped: AtomicBool,
}
impl RecordingSnapshots {
    pub(crate) fn admit(&self) -> Admitted<'_> {
        Admitted(self.places.admit())
    }
    /// A reader of the published places and the reaches prepared for them, until dropped.
    pub(crate) fn read(&self) -> Reader<'_> {
        Reader {
            snapshots: self,
            admitted: self.admit(),
            prepared: self.prepared.admit(),
            prepared_controls: self.prepared_controls.admit(),
        }
    }
    /// Waits for pending targets to prepare and moves them into `targets`; returns `false` once
    /// preparation has been stopped.
    pub(crate) fn wait_pending(&self, targets: &mut VecDeque<PrepareTarget>) -> bool {
        let mut pending = self.pending.lock().expect("pending reaches poisoned");
        while pending.is_empty() && !self.preparation_stopped() {
            pending = self
                .pending_ready
                .wait(pending)
                .expect("pending reaches poisoned");
        }
        if self.preparation_stopped() {
            return false;
        }
        let taken = PENDING_LIMIT
            .saturating_sub(targets.len())
            .min(pending.len());
        targets.extend(pending.drain(..taken));
        true
    }
    /// Whether preparation has been stopped for teardown.
    pub(crate) fn preparation_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
    /// Stops the reach preparation thread and wakes it if parked.
    pub(crate) fn stop_preparing(&self) {
        let mut pending = self.pending.lock().expect("pending reaches poisoned");
        self.stopped.store(true, Ordering::Release);
        pending.clear();
        self.pending_ready.notify_all();
    }
    /// Publishes `prepared` unless its target's reach version has changed since it was prepared.
    pub(super) fn publish_prepared(&self, prepared: Arc<PreparedReach>) {
        match prepared.target {
            PrepareTarget::Command(place) => {
                self.prepared.publish_when(place.id, prepared, |prepared| {
                    self.admit()
                        .place_content(place)
                        .is_some_and(|content| content.reach_version() == prepared.version)
                });
            }
            PrepareTarget::Control { id, generation } => {
                self.prepared_controls
                    .publish_when(id, prepared, |prepared| {
                        self.admit()
                            .control_content(id, generation)
                            .is_some_and(|content| content.reach_version() == prepared.version)
                    });
            }
        }
    }
    /// Drops the reach prepared for command place `id`, whose reach version changed.
    fn unprepare(&self, id: u32) {
        self.prepared.publish(id, None);
    }
    /// Drops the reach prepared for control place `id`, whose content or reach version changed.
    fn unprepare_control(&self, id: u32) {
        self.prepared_controls.publish(id, None);
    }
    /// Queues `target` for its reach to be prepared and wakes the preparer when the queue was
    /// empty. Returns `false` when the queue is full or preparation stopped.
    fn queue(&self, target: PrepareTarget) -> bool {
        let mut pending = self.pending.lock().expect("pending reaches poisoned");
        if self.preparation_stopped() || pending.len() >= PENDING_LIMIT {
            return false;
        }
        pending.push_back(target);
        if pending.len() == 1 {
            self.pending_ready.notify_one();
        }
        true
    }
}

/// A reader of the published handles and contents, until dropped. Publications retire what
/// they replace while a reader is admitted, so admissions are held only for a read.
pub(crate) struct Admitted<'a>(PairAdmission<'a, Handle, PlaceContent>);
impl Admitted<'_> {
    /// What a handle of control place `id` and `generation` names, unless the place ended.
    pub(super) fn named(&self, id: u32, generation: u32) -> Option<&Handle> {
        self.0
            .first(id)
            .filter(|handle| handle.named_by(generation))
    }
    /// The content of command place `place`, unless the place ended.
    pub(super) fn content(&self, place: Place) -> Option<&Arc<Recording>> {
        self.place_content(place).map(|content| &content.recording)
    }
    pub(super) fn place_content(&self, place: Place) -> Option<&PlaceContent> {
        self.0
            .second(place.id)
            .filter(|content| content.generation == place.generation)
    }
    pub(super) fn control_content(&self, id: u32, generation: u32) -> Option<&PlaceContent> {
        match self.0.first(id) {
            Some(Handle {
                generation: current,
                content: Content::Recording(content),
                ..
            }) if *current == generation => Some(content),
            _ => None,
        }
    }
}

/// A reader of the published places and of the reaches prepared for them, until dropped.
pub(crate) struct Reader<'a> {
    snapshots: &'a RecordingSnapshots,
    pub(super) admitted: Admitted<'a>,
    prepared: SnapshotAdmission<'a, Arc<PreparedReach>>,
    prepared_controls: SnapshotAdmission<'a, Arc<PreparedReach>>,
}
impl Reader<'_> {
    /// Notes a use of `target`'s content `content` (top-level submission or nested call) that
    /// found no prepared reach, and queues the target for preparation once it is reused at the
    /// same reach version.
    pub(super) fn used_unprepared(&self, target: PrepareTarget, content: &PlaceContent) {
        if !content.has_callees {
            return;
        }
        let version = content.reach_version();
        let previous = content.last_seen_version.swap(version, Ordering::Relaxed);
        if previous == version && content.try_mark_queued() && !self.snapshots.queue(target) {
            // A later use queues the target again.
            content.clear_queued();
        }
    }
    /// The reach prepared for `place` at the reach version of `content`, the place's content.
    pub(super) fn prepared(
        &self,
        place: Place,
        content: &PlaceContent,
    ) -> Option<&Arc<PreparedReach>> {
        if !content.has_callees {
            return None;
        }
        let version = content.reach_version();
        self.prepared.get(place.id).filter(|prepared| {
            prepared.target == PrepareTarget::Command(place) && prepared.version == version
        })
    }
    /// The reach prepared for control dispatcher `(id, generation)` at the reach version of
    /// `content`.
    pub(super) fn prepared_control(
        &self,
        id: u32,
        generation: u32,
        content: &PlaceContent,
    ) -> Option<&Arc<PreparedReach>> {
        if !content.has_callees {
            return None;
        }
        let version = content.reach_version();
        self.prepared_controls.get(id).filter(|prepared| {
            prepared.target == PrepareTarget::Control { id, generation }
                && prepared.version == version
        })
    }
}

struct ControlPlace {
    charged: Charged,
    generation: u32,
    first_generation: u32,
}

struct CommandPlace {
    charged: Charged,
    generation: u32,
    /// The control places that point at it and the published contents that call it.
    pointers: u32,
    /// The command places and control dispatchers whose contents call it, once per call.
    callers: smallvec::SmallVec<[Caller; 2]>,
}

/// The console's driver keeps no list of recordings: a handle is the address of a recording's
/// control records, which point at the command words it wrote. Here a handle names a control
/// place, the start of a recording's control memory, and a control place points at a command
/// place, the start of the command memory a recording wrote words to, which holds the latest
/// recording written from there. Calling a handle runs what its command place holds then, so the
/// handles of every control place pointing at one command place run the latest recording written
/// there. A recording that wrote no command words, empty or only calling others, is kept at its
/// control place; empty recordings share one content.
///
/// A recording charged control memory from the start of a control place re-points that place,
/// whose earlier handles name it as well; one charged command memory from the start of a command
/// place replaces its content. A recording charged control or command memory over a place from
/// another start ends that place, as does finalizing the memory pool holding a command place or
/// finalizing a control place's current handle; finalizing an earlier handle ends nothing.
/// Handles of an ended control place, or of one pointing at an ended command place, name nothing,
/// and calls and submissions through them fail. Adding memory again ends nothing. A command place
/// that no control place points at and no published content calls is freed; queued submissions
/// hold the contents they run.
///
/// `CallCommands` keeps what the console copies, the callee's spans: the callee's command place,
/// or the places a callee without words calls. Submitting reads the content at each place then,
/// as the console's GPU reads the words when the caller runs, and fails at a place that ended.
/// `CopyCommands` keeps the content when it is recorded, as the console copies the words then.
///
/// Where this differs from the console: a handle runs its command place's latest recording whole,
/// where the console replays its own span length of the new words; a recording whose words lie
/// in several spans is placed by its first start only; the ranges are the host's charges, at or
/// under the console's record sizes. A called place's content runs with its own calls as they are
/// at the submit, where the console's caller holds the callee's records as they were when the call
/// was recorded, its nested calls fixed then and only the words read later; a copied content's
/// calls are likewise read at the submit. Two command places whose contents call each other keep
/// both contents until either range is written again, bounded by command memory; their walk at
/// the submit ends at the call depth bound.
///
/// What is held is bounded by the game's command memory that no later recording has reused, and
/// by the distinct control starts in the control memory the game has used: a control place in
/// memory the game no longer charges never ends, and is a small record that, without words,
/// holds its calls' places, not their contents. Mario Kart World uses about 35,000 control blocks
/// in a 300 s race and charges 97% of them only once, keeping one live control place each.
/// Command memory added without a pool is a state the console never reaches, as its driver reads
/// the pool unconditionally; here it lies in a span of its own for each initialization of a
/// command buffer, above every pool address.
#[derive(Default)]
pub(crate) struct FinishedRecordings {
    controls: Arena<ControlPlace>,
    commands: Arena<CommandPlace>,
    /// The generation the next handle carries.
    generation: u32,
    /// The generation the next command place carries.
    command_generation: u32,
    /// Last high word assigned to a buffer's pool-less command memory.
    poolless_spans: u64,
    /// Every live place's ranges as end and id, by start; control ranges lie in their own high
    /// word. Live ranges never overlap, as charging a range ends the places it overlaps.
    by_start: ByStart,
    /// The last reach version given out.
    reach_version: u64,
}

impl FinishedRecordings {
    /// Assigns a range disjoint from every pool, from control memory and from other buffers,
    /// including finalized buffers whose recordings remain live, and whether it is the driver's
    /// first. Backed addresses occupy only the low word.
    pub(super) fn allocate_poolless_span(&mut self) -> Option<(u128, bool)> {
        let first = self.poolless_spans == 0;
        self.poolless_spans = self
            .poolless_spans
            .checked_add(1)
            .filter(|&span| span < CONTROL_MEMORY_SPAN)?;
        Some((u128::from(self.poolless_spans) << u64::BITS, first))
    }

    /// Places `recording`, charged `control` and, when it wrote command words, `command`, and
    /// returns its control place's id and its handle's generation; no recording is an empty one.
    /// The contents it replaces or ends go to `released`.
    pub(super) fn insert(
        &mut self,
        control: Charged,
        command: Option<Charged>,
        recording: Option<Arc<Recording>>,
        memory_used: crate::queue::MemoryUsage,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) -> (u32, u32) {
        let content = match (command, recording) {
            (Some(command), Some(recording)) => {
                self.pin(&recording.storage.callees);
                Content::CommandPlace(
                    self.write_command_place(command, recording, snapshots, released),
                )
            }
            (None, Some(recording)) => {
                self.pin(&recording.storage.callees);
                let version = self.next_reach_version();
                Content::Recording(Box::new(PlaceContent::new(recording, version)))
            }
            (None, None) => Content::Empty,
            (Some(_), None) => unreachable!("charged command memory has a finished recording"),
        };
        self.point_control_place(control, content, memory_used, snapshots, released)
    }

    /// Ends control place `id` when `generation` is its current handle's; an earlier handle of
    /// the place or a handle whose place already ended ends nothing. The contents it ends go to
    /// `released`.
    pub(super) fn finalize(
        &mut self,
        id: u32,
        generation: u32,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) {
        if self
            .controls
            .get(id)
            .is_some_and(|place| place.generation == generation)
        {
            self.end_control(id, snapshots, released);
        }
    }

    /// Ends the command places charged in `storage`, the storage of a memory pool being
    /// finalized. Their index entries in the storage are one span of the index. Their contents
    /// go to `released`.
    pub(crate) fn release_storage(
        &mut self,
        storage: &Range<u128>,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) {
        let ended: Vec<(u128, u32)> = overlapping(&self.by_start, storage)
            .map(|(start, _, id)| (start, id))
            .collect();
        for &(start, _) in &ended {
            self.by_start.remove(&start);
        }
        for (_, id) in ended {
            self.end_command(id, snapshots, released);
        }
    }

    /// Makes `recording` the content of the command place at `charged`'s start, ending the
    /// command places it overlaps from other starts, and counts the pointer of the control place
    /// the recording is placed at.
    fn write_command_place(
        &mut self,
        charged: Charged,
        recording: Arc<Recording>,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) -> Place {
        let place = self.place_at(charged.place);
        self.end_overlapping(&charged.ranges, place, snapshots, released);
        // Ending the overlapped places releases the places their contents call, which can free
        // this one; ending inserts nothing, so its id names no other place.
        let written = place.and_then(|id| Some((id, self.commands.get(id)?.generation)));
        let Self {
            commands,
            by_start,
            command_generation,
            ..
        } = self;
        let (place, is_new) = match written {
            Some((id, generation)) => {
                let written = commands.get_mut(id).expect("the place is live");
                reindex(by_start, &written.charged.ranges, &charged.ranges, id);
                written.charged = charged;
                written.pointers += 1;
                (Place { id, generation }, false)
            }
            None => {
                let generation = next_generation(command_generation);
                let id = commands.insert(CommandPlace {
                    charged,
                    generation,
                    pointers: 1,
                    callers: smallvec::SmallVec::new(),
                });
                let written = commands.get(id).expect("the place was just inserted");
                index(by_start, &written.charged.ranges, id);
                (Place { id, generation }, true)
            }
        };
        // The pointer is counted before the replaced content releases the places it calls, which
        // can be this one, and before the control place's overlaps end, so neither frees it.
        let recording = with_generation(recording, place.generation);
        self.replace_content(place.id, Some(recording), is_new, snapshots, released);
        place
    }

    /// Points the control place at `charged`'s start at `content`, whose command place counts
    /// the pointer already, ending the control places it overlaps from other starts, and returns
    /// its id and the handle's generation.
    fn point_control_place(
        &mut self,
        charged: Charged,
        content: Content,
        memory_used: crate::queue::MemoryUsage,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) -> (u32, u32) {
        let place = self.place_at(charged.place);
        self.end_overlapping(&charged.ranges, place, snapshots, released);
        let generation = next_generation(&mut self.generation);
        let Self {
            controls, by_start, ..
        } = self;
        let (id, first_generation, is_new) =
            match place.and_then(|id| Some((id, controls.get_mut(id)?))) {
                Some((id, repointed)) => {
                    reindex(by_start, &repointed.charged.ranges, &charged.ranges, id);
                    repointed.charged = charged;
                    repointed.generation = generation;
                    (id, repointed.first_generation, false)
                }
                None => {
                    let id = controls.insert(ControlPlace {
                        charged,
                        generation,
                        first_generation: generation,
                    });
                    let pointing = controls.get(id).expect("the place was just inserted");
                    index(by_start, &pointing.charged.ranges, id);
                    (id, generation, true)
                }
            };
        let handle = Handle {
            generation,
            first_generation,
            content,
            memory_used,
        };
        self.replace_handle(id, Some(handle), is_new, snapshots, released);
        (id, generation)
    }

    /// Publishes `content` at command place `id`, releases the places the content it replaces
    /// calls, and invalidates the reaches prepared over the place.
    fn replace_content(
        &mut self,
        id: u32,
        content: Option<Arc<Recording>>,
        is_new: bool,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) {
        let old = (!is_new)
            .then(|| {
                snapshots
                    .admit()
                    .0
                    .second(id)
                    .map(|content| content.recording.clone())
            })
            .flatten();
        if let Some(recording) = &content
            && !recording.storage.callees.is_empty()
        {
            link_callers(
                &mut self.commands,
                Caller::Command(id),
                &recording.storage.callees,
            );
        }
        let published =
            content.map(|recording| PlaceContent::new(recording, self.next_reach_version()));
        let replaced = snapshots.places.publish_second(id, published);
        let needs_unprepare = match &replaced {
            Some(old_content) => old_content.was_queued() || !snapshots.prepared.is_null_at(id),
            None => !is_new || !snapshots.prepared.is_null_at(id),
        };
        if needs_unprepare {
            snapshots.unprepare(id);
        }
        let mut freed = smallvec::SmallVec::<[u32; 4]>::new();
        if let Some(old) = &old
            && !old.storage.callees.is_empty()
        {
            unlink_and_unpin(
                &mut self.commands,
                Caller::Command(id),
                &old.storage.callees,
                &mut freed,
            );
        }
        drop(old);
        if let Some(place) = self.commands.get(id) {
            self.invalidate(Callers::from_slice(&place.callers), snapshots);
        }
        for freed_id in freed {
            self.end_command(freed_id, snapshots, released);
        }
        if let Some(replaced) = replaced {
            released.push(replaced.recording);
        }
    }

    /// Gives the places in `unvisited` and, transitively, their callers a new reach version, so
    /// that no reach prepared over a place they reach serves a submission, and drops their
    /// prepared reaches.
    fn invalidate(&mut self, mut unvisited: Callers, snapshots: &RecordingSnapshots) {
        if unvisited.is_empty() {
            return;
        }
        let version = self.next_reach_version();
        let mut invalidated = Callers::new();
        let admitted = snapshots.admit();
        while let Some(caller) = unvisited.pop() {
            match caller {
                Caller::Command(id) => {
                    let Some(content) = admitted.0.second(id) else {
                        continue;
                    };
                    // A place given this version was visited already: calls can form cycles.
                    if content.reach_version.swap(version, Ordering::SeqCst) == version {
                        continue;
                    }
                    if content.was_queued() || !snapshots.prepared.is_null_at(id) {
                        invalidated.push(caller);
                    }
                    if let Some(called) = self.commands.get(id) {
                        unvisited.extend_from_slice(&called.callers);
                    }
                }
                Caller::Control(id) => {
                    let Some(Handle {
                        content: Content::Recording(content),
                        ..
                    }) = admitted.0.first(id)
                    else {
                        continue;
                    };
                    if content.reach_version.swap(version, Ordering::SeqCst) == version {
                        continue;
                    }
                    if content.was_queued() || !snapshots.prepared_controls.is_null_at(id) {
                        invalidated.push(caller);
                    }
                }
            }
        }
        drop(admitted);
        for caller in invalidated {
            match caller {
                Caller::Command(id) => snapshots.unprepare(id),
                Caller::Control(id) => snapshots.unprepare_control(id),
            }
        }
    }

    fn next_reach_version(&mut self) -> u64 {
        self.reach_version += 1;
        self.reach_version
    }

    /// Publishes `handle` at control place `id` and releases what the handle it replaces names.
    fn replace_handle(
        &mut self,
        id: u32,
        handle: Option<Handle>,
        is_new: bool,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) {
        enum OldHandle {
            CommandPlace(Place),
            Recording(Arc<Recording>),
        }
        let old = (!is_new)
            .then(|| {
                snapshots
                    .admit()
                    .0
                    .first(id)
                    .and_then(|handle| match &handle.content {
                        Content::Empty => None,
                        Content::CommandPlace(place) => Some(OldHandle::CommandPlace(*place)),
                        Content::Recording(content) => {
                            Some(OldHandle::Recording(content.recording.clone()))
                        }
                    })
            })
            .flatten();
        if let Some(Handle {
            content: Content::Recording(content),
            ..
        }) = &handle
            && !content.recording.storage.callees.is_empty()
        {
            link_callers(
                &mut self.commands,
                Caller::Control(id),
                &content.recording.storage.callees,
            );
        }
        let replaced = snapshots.places.publish_first(id, handle);
        let needs_unprepare = match &replaced {
            Some(Handle {
                content: Content::Recording(old_content),
                ..
            }) => old_content.was_queued() || !snapshots.prepared_controls.is_null_at(id),
            Some(_) => !snapshots.prepared_controls.is_null_at(id),
            None => !is_new || !snapshots.prepared_controls.is_null_at(id),
        };
        if needs_unprepare {
            snapshots.unprepare_control(id);
        }
        match old {
            Some(OldHandle::CommandPlace(place)) => self.release(place, snapshots, released),
            Some(OldHandle::Recording(recording)) => {
                if !recording.storage.callees.is_empty() {
                    let mut freed = smallvec::SmallVec::<[u32; 4]>::new();
                    unlink_and_unpin(
                        &mut self.commands,
                        Caller::Control(id),
                        &recording.storage.callees,
                        &mut freed,
                    );
                    drop(recording);
                    for freed_id in freed {
                        self.end_command(freed_id, snapshots, released);
                    }
                }
            }
            None => {}
        }
        if let Some(Handle {
            content: Content::Recording(content),
            ..
        }) = replaced
        {
            released.push(content.recording);
        }
    }

    /// Counts the command places `callees` call, and those of the contents they copy, as
    /// pointers of the places.
    fn pin(&mut self, callees: &[Callee]) {
        if callees.is_empty() {
            return;
        }
        count_calls(&mut self.commands, callees, &mut |_, called| {
            called.pointers += 1;
        });
    }

    /// The live command place `place`.
    fn live_command(&mut self, place: Place) -> Option<&mut CommandPlace> {
        self.commands
            .get_mut(place.id)
            .filter(|called| called.generation == place.generation)
    }

    /// The live place, control or command by the address space of `start`, written at `start`.
    fn place_at(&self, start: u128) -> Option<u32> {
        let (_, _, id) = overlapping(&self.by_start, &(start..start.saturating_add(1))).next()?;
        let place = match is_control(start) {
            true => self.controls.get(id).map(|place| place.charged.place),
            false => self.commands.get(id).map(|place| place.charged.place),
        };
        (place == Some(start)).then_some(id)
    }

    /// Ends the places `ranges` overlap, other than `kept`.
    fn end_overlapping(
        &mut self,
        ranges: &ChargedRanges,
        kept: Option<u32>,
        snapshots: &RecordingSnapshots,
        released: Released<'_>,
    ) {
        for range in ranges {
            while let Some(id) = self.first_overlapping(range, kept) {
                match is_control(range.start) {
                    true => self.end_control(id, snapshots, released),
                    false => self.end_command(id, snapshots, released),
                }
            }
        }
    }

    /// The place of the first indexed range overlapping `range`, other than `kept`.
    fn first_overlapping(&self, range: &Range<u128>, kept: Option<u32>) -> Option<u32> {
        overlapping(&self.by_start, range)
            .map(|(.., id)| id)
            .find(|&id| Some(id) != kept)
    }

    /// Ends control place `id` and releases what it names.
    fn end_control(&mut self, id: u32, snapshots: &RecordingSnapshots, released: Released<'_>) {
        let Some(ended) = self.controls.remove(id) else {
            return;
        };
        unindex(&mut self.by_start, &ended.charged.ranges);
        self.replace_handle(id, None, false, snapshots, released);
    }

    /// Ends command place `id`; the control places pointing at it name nothing, and calls of it
    /// fail when submitted.
    fn end_command(&mut self, id: u32, snapshots: &RecordingSnapshots, released: Released<'_>) {
        let Some(ended) = self.commands.remove(id) else {
            return;
        };
        unindex(&mut self.by_start, &ended.charged.ranges);
        self.replace_content(id, None, false, snapshots, released);
        self.invalidate(Callers::from_slice(&ended.callers), snapshots);
    }

    /// Drops a pointer at `place`, freeing the place at its last pointer. A place that already
    /// ended, whose id may name a later place, is left alone.
    fn release(&mut self, place: Place, snapshots: &RecordingSnapshots, released: Released<'_>) {
        let Some(pointed) = self.live_command(place) else {
            return;
        };
        pointed.pointers -= 1;
        if pointed.pointers == 0 {
            self.end_command(place.id, snapshots, released);
        }
    }
}

/// Applies `count` to each live command place `callees` call, and to those of the contents they
/// copy.
fn count_calls(
    commands: &mut Arena<CommandPlace>,
    callees: &[Callee],
    count: &mut impl FnMut(u32, &mut CommandPlace),
) {
    for callee in callees {
        match callee {
            Callee::Place(place) => {
                if let Some(called) = commands.get_mut(place.id)
                    && called.generation == place.generation
                {
                    count(place.id, called);
                }
            }
            Callee::Content(copied) => count_calls(commands, &copied.storage.callees, count),
        }
    }
}

/// Counts `caller` as a caller of each live command place `callees` call.
fn link_callers(commands: &mut Arena<CommandPlace>, caller: Caller, callees: &[Callee]) {
    count_calls(commands, callees, &mut |_, called| {
        called.callers.push(caller);
    });
}

/// Removes `caller` from each live callee's caller list and releases its pointer in one pass,
/// recording any callee whose pointer count reaches zero in `freed`.
fn unlink_and_unpin(
    commands: &mut Arena<CommandPlace>,
    caller: Caller,
    callees: &[Callee],
    freed: &mut smallvec::SmallVec<[u32; 4]>,
) {
    count_calls(commands, callees, &mut |id, called| {
        if let Some(index) = called.callers.iter().position(|&entry| entry == caller) {
            called.callers.swap_remove(index);
        }
        called.pointers -= 1;
        if called.pointers == 0 {
            freed.push(id);
        }
    });
}

fn next_generation(generation: &mut u32) -> u32 {
    let next = *generation;
    *generation = next.wrapping_add(1);
    next
}

/// Adds place `id`'s `ranges` to the index.
fn index(by_start: &mut ByStart, ranges: &ChargedRanges, id: u32) {
    for range in ranges {
        by_start.insert(range.start, (range.end, id));
    }
}

/// Removes `ranges` from the index.
fn unindex(by_start: &mut ByStart, ranges: &ChargedRanges) {
    for range in ranges {
        by_start.remove(&range.start);
    }
}

/// Replaces place `id`'s `old` ranges by `new` in the index; ranges from the same starts keep
/// their entries, with the new ends.
fn reindex(by_start: &mut ByStart, old: &ChargedRanges, new: &ChargedRanges, id: u32) {
    let same_starts = old
        .iter()
        .map(|range| range.start)
        .eq(new.iter().map(|range| range.start));
    if !same_starts {
        unindex(by_start, old);
        index(by_start, new, id);
        return;
    }
    for range in new {
        by_start
            .get_mut(&range.start)
            .expect("the place is indexed")
            .0 = range.end;
    }
}

/// Live places' ranges: each range's end and place id, by its start. Inserting or removing a
/// range allocates or frees a tree node now and then, where a sorted list would move every later
/// range under the driver's object mutex.
type ByStart = std::collections::BTreeMap<u128, (u128, u32)>;

/// The indexed ranges that overlap `range`, as (start, end, id), by start.
fn overlapping<'a>(
    by_start: &'a ByStart,
    range: &Range<u128>,
) -> impl Iterator<Item = (u128, u128, u32)> + 'a {
    let before = by_start
        .range(..range.start)
        .next_back()
        .filter(|&(_, &(end, _))| end > range.start);
    before
        .into_iter()
        .chain(by_start.range(range.clone()))
        .map(|(&start, &(end, id))| (start, end, id))
}

/// `recording` carrying its command place's generation.
fn with_generation(mut recording: Arc<Recording>, generation: u32) -> Arc<Recording> {
    Arc::get_mut(&mut recording)
        .expect("a finished recording is held only by its buffer")
        .generation = generation;
    recording
}
