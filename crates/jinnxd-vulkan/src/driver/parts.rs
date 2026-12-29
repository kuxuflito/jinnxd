//! The driver's own submission. A part is an upload and a main primary command buffer,
//! submitted together by the submit thread (`Nvn.Submit`). Each epoch the executor hands over
//! ends a part, and the recorder thread may end parts inside an epoch. Each part signals the
//! driver's timeline semaphore with a value that names its epoch above `PLACE_BITS` and its
//! place among the epoch's parts below; the part that ends an epoch signals the epoch's end
//! value, all ones below. Values rise in submission order, and a semaphore signal
//! follows every command submitted before it to the queue, so the value the timeline holds
//! names the last completed part and every epoch completed before it.
use crate::{
    Device, Error, Result,
    device::QueueTarget,
    graphics::{BufferMemoryClass, NativeBuffer},
};
use ash::vk;
use jinnxd_common::host_time::HostInstant;
use std::{
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence},
        mpsc::{Receiver, SyncSender},
    },
    thread::JoinHandle,
};

/// Parts the recorder thread may hand to the submit thread before it waits for room.
const PART_CAPACITY: usize = 64;
/// The command buffers of a part: its upload and its main command buffer.
pub(super) const PART_COMMANDS: usize = 2;
/// The command buffers the submit thread submits at most in one batch of consecutive parts.
const MAX_BATCH_COMMANDS: usize = 32;
/// How long one wait for an epoch lasts before it checks for a failed submission again.
const WAIT_SLICE_NANOS: u64 = 100_000_000;
/// The bits of a timeline value below its epoch: the part's place in the epoch.
const PLACE_BITS: u32 = 16;
/// The bytes of a word the GPU writes for the driver.
const WORD_BYTES: u64 = size_of::<u32>() as u64;
/// Where `Parts::progress` holds the number of the newest event release that ran, after the
/// progress word.
const RELEASE_NUMBER: u64 = WORD_BYTES;
/// The place of the part that ends an epoch.
const EPOCH_END: u64 = (1 << PLACE_BITS) - 1;
/// The parts an epoch may end before its last; the recorder stops ending parts inside an epoch
/// there.
pub(super) const PLACES: u32 = EPOCH_END as u32 - 1;
/// How many epochs may be in flight: the submit thread submits a part of an epoch once the
/// epoch this many before it completed. A frame ends a few epochs (flushes, fences, the
/// present) and presentation lets two or three frames run ahead of the GPU, so a game does not
/// reach it.
const EPOCHS_IN_FLIGHT: u64 = 1 << 10;
/// The farthest a pending signal of the timeline gets from its value, 2^26, while every epoch
/// in flight submitted a part.
const TIMELINE_VALUE_SPAN: u64 = EPOCHS_IN_FLIGHT << PLACE_BITS;
/// The least `maxTimelineSemaphoreValueDifference` Vulkan allows a device.
const VULKAN_MINIMUM_VALUE_DIFFERENCE: u64 = (1 << 31) - 1;
const _: () = assert!(TIMELINE_VALUE_SPAN <= VULKAN_MINIMUM_VALUE_DIFFERENCE);

/// The timeline value of the part that ends epoch `epoch`.
pub(super) fn epoch_end(epoch: u64) -> u64 {
    epoch << PLACE_BITS | EPOCH_END
}
/// The timeline value of the part at `place` among epoch `epoch`'s parts, before its last.
pub(super) fn part_value(epoch: u64, place: u32) -> u64 {
    epoch << PLACE_BITS | u64::from(place)
}
/// The epoch of the part with timeline value `value`.
pub(super) fn epoch_of(value: u64) -> u64 {
    value >> PLACE_BITS
}
/// The newest epoch whose every part completed when the timeline holds `value`.
fn completed_epoch(value: u64) -> u64 {
    if value & EPOCH_END == EPOCH_END {
        value >> PLACE_BITS
    } else {
        (value >> PLACE_BITS).saturating_sub(1)
    }
}

/// A single-read snapshot of GPU progress for repeated part-completion checks.
#[derive(Clone, Copy)]
pub(super) struct ProgressSnapshot {
    completed_end: u64,
    word: u32,
}
impl ProgressSnapshot {
    /// Whether the part with timeline value `value` has run on the GPU as of this snapshot.
    #[inline]
    pub(super) fn part_ran(self, value: u64) -> bool {
        value <= self.completed_end || self.word.wrapping_sub(value as u32).cast_signed() >= 0
    }
}

/// How far a part got.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PartState {
    Unsubmitted,
    /// `Parts::wait_through` may wait for it.
    Submitted,
    Completed,
}

/// Why the submit thread submits nothing more.
enum End {
    Failed(vk::Result),
    /// The game stopped. The epochs through `handled` were handled before.
    Stopped {
        handled: u64,
    },
}

/// The driver's timeline and how far the parts on it got. The submit thread publishes the
/// epochs it handled and the values it submitted; the threads that read the timeline publish
/// the epochs they saw complete.
pub struct Parts {
    device: Arc<Device>,
    timeline: vk::Semaphore,
    /// The newest epoch handed over to the recorder queue.
    handed: AtomicU64,
    /// The timeline value of the newest non-empty part handed to the submit thread.
    handed_part: AtomicU64,
    /// The newest epoch the submit thread handled: submitted, or found empty.
    handled: AtomicU64,
    /// Wakes the threads waiting for `handled` to reach an epoch.
    handled_wait: HandledWait,
    /// The timeline value of the newest part the submit thread submitted.
    submitted: AtomicU64,
    /// The newest epoch seen complete.
    completed: AtomicU64,
    /// The newest epoch whose last part the submit thread found empty and did not submit, so the
    /// timeline never holds its end; zero for none.
    skipped_end: AtomicU64,
    /// The value of the newest part submitted when `skipped_end` was found empty: the timeline
    /// holds every submitted part of the epochs through `skipped_end` once it reaches it.
    skipped_end_completion: AtomicU64,
    /// How long the submit thread's last `vkQueueSubmit` took, in nanoseconds; zero before the
    /// first.
    submit_nanos: AtomicU64,
    /// The epoch whose handling wakes the executor; zero for none.
    wake_at: AtomicU64,
    wake: Box<dyn Fn() + Send + Sync>,
    /// Set by the submit thread before the first part or bind it does not submit.
    end: OnceLock<End>,
    /// The game is stopping: the submit thread submits nothing more once it sees this set.
    stopping: Arc<AtomicBool>,
    /// The GPU's progress through the parts: every part's last command, after the barrier that
    /// ends its work, writes the low half of the part's timeline value into this host-mapped
    /// word, so it names the newest part whose commands ran. Only the GPU writes it. That a part
    /// ran does not end its submission's pending state, which `completed` follows. The word after
    /// it holds the number of the newest event release that ran (`Parts::release_number`).
    progress: Arc<NativeBuffer>,
}
impl Parts {
    fn new(
        device: Arc<Device>,
        wake: Box<dyn Fn() + Send + Sync>,
        stopping: Arc<AtomicBool>,
    ) -> Result<Self> {
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: The driver binds only on a device with timeline semaphores (`device_support`
        // in `jinnxd-nvn`); `Drop` destroys the semaphore after every part that signals it
        // completed.
        let timeline = unsafe {
            device.raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )?
        };
        let words = RELEASE_NUMBER + WORD_BYTES;
        let progress =
            NativeBuffer::allocate(device.clone(), words, BufferMemoryClass::HostMapped)?;
        progress
            .staging_buffer()
            .write(&[0; 2 * size_of::<u32>()])?;
        Ok(Self {
            progress,
            device,
            timeline,
            handed: AtomicU64::new(0),
            handed_part: AtomicU64::new(0),
            handled: AtomicU64::new(0),
            handled_wait: HandledWait::default(),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            skipped_end: AtomicU64::new(0),
            skipped_end_completion: AtomicU64::new(0),
            submit_nanos: AtomicU64::new(0),
            wake_at: AtomicU64::new(0),
            wake,
            end: OnceLock::new(),
            stopping,
        })
    }
    /// Waits until epoch `epoch` completed on the GPU, and publishes it.
    ///
    /// Empty epochs without pending sparse/segment waits are skipped by the submit thread instead
    /// of issuing a 0-buffer `vkQueueSubmit`, so this waits for `handled` to reach `epoch` and
    /// then waits for the newest submitted timeline value up through `epoch`.
    ///
    /// # Errors
    /// Returns the device error of the wait, or of a failed submission, after which the epoch
    /// never completes, and `Stopped` for an epoch the game's stop left out.
    pub fn wait(&self, epoch: u64) -> Result<()> {
        if self.completed.load(Ordering::Acquire) >= epoch {
            return Ok(());
        }
        self.wait_handled(epoch)?;
        let through = self.submitted_through(epoch);
        if through != 0 {
            self.wait_through(through)?;
        }
        self.completed.fetch_max(epoch, Ordering::AcqRel);
        Ok(())
    }
    /// The timeline value the submitted parts of epochs through `epoch` signal: the end of
    /// `epoch` once its last part was submitted, the last submitted part's value otherwise.
    pub fn submitted_through(&self, epoch: u64) -> u64 {
        let submitted = epoch_end(epoch).min(self.submitted.load(Ordering::Acquire));
        // A waiter can observe the semaphore before the submit thread publishes its value.
        if self.completed.load(Ordering::Acquire) >= epoch && epoch != 0 {
            self.completion(epoch).max(submitted)
        } else {
            submitted
        }
    }
    /// How far the part with timeline value `value` got.
    pub fn state(&self, value: u64) -> PartState {
        // A waiter can observe the semaphore before the submit thread publishes its value.
        if value <= epoch_end(self.completed.load(Ordering::Acquire)) {
            PartState::Completed
        } else if value <= self.submitted.load(Ordering::Acquire) {
            PartState::Submitted
        } else {
            PartState::Unsubmitted
        }
    }
    /// The timeline value that holds every part of epoch `epoch` the submit thread submitted:
    /// its end, or, for an epoch through the newest whose empty end was not submitted, the
    /// newest part submitted then when that is earlier.
    fn completion(&self, epoch: u64) -> u64 {
        let skipped = self.skipped_end.load(Ordering::Acquire);
        let end = epoch_end(epoch);
        if (1..=skipped).contains(&epoch) {
            end.min(self.skipped_end_completion.load(Ordering::Acquire))
        } else {
            end
        }
    }
    /// Publishes the epochs that complete when the timeline holds `value`.
    fn publish_completed(&self, value: u64) {
        let skipped = self.skipped_end.load(Ordering::Acquire);
        let epoch = match value >= self.skipped_end_completion.load(Ordering::Acquire) {
            true => skipped.max(completed_epoch(value)),
            false => completed_epoch(value),
        };
        self.completed.fetch_max(epoch, Ordering::AcqRel);
    }
    /// Records that the submit thread did not submit the empty end of epoch `epoch`: the epoch
    /// completes with the newest part submitted before it.
    fn skip_end(&self, epoch: u64) {
        let submitted = self.submitted.load(Ordering::Relaxed);
        self.skipped_end_completion
            .store(submitted, Ordering::Release);
        self.skipped_end.store(epoch, Ordering::Release);
    }
    /// Waits until the timeline reaches `value`: a value `submitted_through` returned, which
    /// names no part the submit thread has not submitted, so a thread the recorder or the
    /// executor waits for may call it; or, on the recorder thread, the value of a part it handed
    /// to the submit thread.
    ///
    /// # Errors
    /// Returns the device error of the wait, or of a failed submission.
    pub fn wait_through(&self, value: u64) -> Result<()> {
        self.wait_value(value)?;
        self.publish_completed(value);
        Ok(())
    }
    /// The timeline value of the end of epoch `epoch`. A holder of every command of the epoch
    /// keeps it, as `holds_epoch` can count a value short of it as less once a later epoch's end
    /// is skipped too.
    #[must_use]
    pub fn end_of(epoch: u64) -> u64 {
        epoch_end(epoch)
    }
    /// Whether the timeline at `value` holds every command of epoch `epoch`: `value` reaches the
    /// epoch's end, or the submit thread skipped the epoch's empty end and `value` reaches the
    /// newest part submitted before it. A value `submitted_through` returned holds the epoch
    /// once every part of the epoch was submitted or completed.
    pub fn holds_epoch(&self, value: u64, epoch: u64) -> bool {
        value >= self.completion(epoch)
    }
    /// Waits until the timeline reaches `value`.
    fn wait_value(&self, value: u64) -> Result<()> {
        let semaphores = [self.timeline];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        loop {
            if value > self.submitted.load(Ordering::Acquire) {
                self.failed()?;
            }
            // SAFETY: The semaphore lives as long as `self`.
            match unsafe { self.device.raw.wait_semaphores(&info, WAIT_SLICE_NANOS) } {
                Ok(()) => return Ok(()),
                Err(vk::Result::TIMEOUT) => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    /// Waits until every part submitted completed. A failed submission signals nothing after
    /// it, so its error ends the wait without failing it.
    pub(super) fn wait_submitted(&self) -> Result<()> {
        match self.wait_value(self.submitted.load(Ordering::Acquire)) {
            Err(Error::Vulkan(_)) if matches!(self.end.get(), Some(End::Failed(_))) => Ok(()),
            result => result,
        }
    }
    /// Waits until the epoch `EPOCHS_IN_FLIGHT` before epoch `epoch` completed, or every part
    /// submitted when that epoch's last part recorded nothing and signals nothing.
    fn wait_for_room(&self, epoch: u64) -> Result<()> {
        let Some(oldest) = epoch.checked_sub(EPOCHS_IN_FLIGHT) else {
            return Ok(());
        };
        if self.completed() >= oldest || completed_epoch(self.reached()?) >= oldest {
            return Ok(());
        }
        let submitted = self.submitted.load(Ordering::Acquire);
        self.wait_value(epoch_end(oldest).min(submitted))
    }
    /// The value the timeline holds now, the last completed part's; publishes the epoch it
    /// completes.
    pub(super) fn reached(&self) -> Result<u64> {
        // SAFETY: The semaphore lives as long as `self`.
        let value = unsafe { self.device.raw.get_semaphore_counter_value(self.timeline)? };
        self.publish_completed(value);
        Ok(value)
    }
    /// The buffer of the progress word, which each part's last command writes.
    pub(super) fn progress_word(&self) -> vk::Buffer {
        self.progress.staging_buffer().handle
    }
    /// The buffer and byte offset of the release number, which each event release writes.
    pub(super) fn release_number_word(&self) -> (vk::Buffer, u64) {
        (self.progress.staging_buffer().handle, RELEASE_NUMBER)
    }
    /// The number of the newest event release whose commands ran, zero before the first
    /// (`DriverRecorder::release_event`). A thread that read an event's word before finds the
    /// number of the release that wrote it, or a later one: the GPU writes the number first.
    pub fn release_number(&self) -> u32 {
        // Orders the read of the event's word before that of the number.
        fence(Ordering::Acquire);
        let number = (self.progress.staging_buffer())
            .mapped_bytes(RELEASE_NUMBER, WORD_BYTES)
            .expect("the release number is mapped from its creation")
            .read_u32(0);
        // Orders the read of the number before those of what the GPU did until it.
        fence(Ordering::Acquire);
        number
    }
    /// A command of the part with timeline value `value` ran, so the part was submitted. The
    /// submit thread publishes that only once `vkQueueSubmit` returned.
    pub fn began(&self, value: u64) {
        self.submitted.fetch_max(value, Ordering::AcqRel);
    }
    /// Whether the commands of the part with timeline value `value`, or of a later part, ran.
    /// Parts in flight span fewer than 2^31 values, so the low halves compare by their wrapping
    /// difference.
    pub(super) fn ran(&self, value: u64) -> bool {
        let word = (self.progress.staging_buffer().mapped_bytes(0, 4))
            .expect("the progress word is mapped from its creation")
            .read_u32(0);
        word.wrapping_sub(value as u32).cast_signed() >= 0
    }
    /// Snapshots completed epochs and the GPU progress word once for repeated part checks.
    pub(super) fn progress_snapshot(&self) -> ProgressSnapshot {
        let completed_end = epoch_end(self.completed());
        let word = (self.progress.staging_buffer().mapped_bytes(0, 4))
            .expect("the progress word is mapped from its creation")
            .read_u32(0);
        ProgressSnapshot {
            completed_end,
            word,
        }
    }
    /// Whether the commands of the part with timeline value `value` ran on the GPU, covering
    /// epochs older than the 32-bit progress word window through `completed`.
    fn part_ran(&self, value: u64) -> bool {
        value <= epoch_end(self.completed()) || self.ran(value)
    }
    /// Publishes the completion of the next epoch once the progress word shows its last
    /// submitted part ran, reading the timeline then and only then; returns the timeline value
    /// known reached.
    pub(super) fn refresh_completed(&self) -> Result<u64> {
        let completed = self.completed();
        let known = epoch_end(completed);
        if known < self.submitted.load(Ordering::Acquire)
            && self.ran(self.completion(completed + 1))
        {
            return Ok(known.max(self.reached()?));
        }
        Ok(known)
    }
    /// Whether the GPU ran every part of the epochs through `epoch` and any mid-epoch parts
    /// handed to the submit thread since: it completed or handled `epoch`, and the newest part
    /// handed or submitted ran. For decisions that only need the GPU to have run out of work;
    /// freeing or reusing what the parts used waits for `completed`.
    pub fn ran_through(&self, epoch: u64) -> bool {
        let latest = self
            .handed_part
            .load(Ordering::Acquire)
            .max(self.submitted.load(Ordering::Acquire));
        let ran = latest == 0 || self.part_ran(latest);
        (self.completed() >= epoch || self.handled.load(Ordering::Acquire) >= epoch) && ran
    }
    /// Records that the recorder handed a non-empty part with timeline value `value` to the
    /// submit thread.
    pub(super) fn mark_part_handed(&self, value: u64) {
        self.handed_part.fetch_max(value, Ordering::Release);
    }
    /// Records that the recorder handed `epoch` over to its command queue.
    pub(super) fn mark_handed(&self, epoch: u64) {
        self.handed.fetch_max(epoch, Ordering::SeqCst);
    }
    /// The newest epoch handed over to the recorder queue; zero before the first.
    pub fn handed(&self) -> u64 {
        self.handed.load(Ordering::SeqCst)
    }
    /// The newest epoch the submit thread handled; zero before the first.
    pub fn newest_handled(&self) -> u64 {
        self.handled.load(Ordering::SeqCst)
    }
    /// Waits until the submit thread handled every epoch handed over so far, when one of them
    /// follows epoch `seen`, or until it submits nothing more because the game is stopping.
    /// Returns whether one does. Not on a thread the recorder waits for.
    ///
    /// # Errors
    /// Returns the error of a failed submission.
    pub fn wait_handled_after(&self, seen: u64) -> Result<bool> {
        let handed = self.handed();
        if handed <= seen {
            return Ok(false);
        }
        match self.wait_handled(handed) {
            Ok(()) | Err(Error::Stopped) => Ok(true),
            Err(error) => Err(error),
        }
    }
    /// Waits until the submit thread handled epoch `epoch`, which was handed over.
    ///
    /// # Errors
    /// Returns the error of a failed submission, and `Stopped` for an epoch the game's stop left
    /// out.
    fn wait_handled(&self, epoch: u64) -> Result<()> {
        self.handled_wait
            .wait_while(|| self.newest_handled() < epoch && self.failed().is_ok());
        match self.end.get() {
            Some(End::Stopped { handled }) if epoch <= *handled => Ok(()),
            _ => self.failed(),
        }
    }
    /// Waits until an already-handed epoch has been processed by `Nvn.Submit` and all its
    /// submitted GPU work has completed. Returns `Ok(false)` if `epoch` has not been handed
    /// over yet, or the game's stop left it out: a guest thread that reads what the epoch would
    /// have written goes on with the bytes before it, as its game ends.
    pub fn wait_handed_epoch(&self, epoch: u64) -> Result<bool> {
        if self.completed.load(Ordering::Acquire) >= epoch {
            return Ok(true);
        }
        if self.handed.load(Ordering::SeqCst) < epoch {
            return Ok(false);
        }
        match self.wait_handled(epoch) {
            Err(Error::Stopped) => return Ok(false),
            handled => handled?,
        }
        let through = self.submitted_through(epoch);
        if through != 0 {
            self.wait_through(through)?;
        }
        Ok(true)
    }
    /// The newest epoch seen complete.
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }
    /// How long the last submission took, in nanoseconds; zero before the first.
    pub(super) fn submit_nanos(&self) -> u64 {
        self.submit_nanos.load(Ordering::Relaxed)
    }
    /// Whether the submit thread handled epoch `epoch`, so work the renderer submits now
    /// follows its part on the queue. When it has not, the executor is woken once it has.
    pub fn handled_or_wake(&self, epoch: u64) -> bool {
        if self.handled.load(Ordering::Acquire) >= epoch {
            return true;
        }
        self.wake_at.store(epoch, Ordering::SeqCst);
        if self.handled.load(Ordering::SeqCst) >= epoch {
            self.wake_at.store(0, Ordering::Relaxed);
            return true;
        }
        false
    }
    /// The error of the first failed submission, or [`Error::Stopped`] once the submit thread
    /// stopped for the game's end.
    pub(super) fn failed(&self) -> Result<()> {
        match self.end.get() {
            None => Ok(()),
            Some(End::Failed(error)) => Err((*error).into()),
            Some(End::Stopped { .. }) => Err(Error::Stopped),
        }
    }
    /// Whether the submit thread stopped for the game's end with work left. Waits for that work
    /// end with [`Error::Stopped`], which is no failure of the game.
    pub fn stopped(&self) -> bool {
        matches!(self.end.get(), Some(End::Stopped { .. }))
    }
    /// Records that the submit thread handled epoch `epoch`, and wakes the executor when it
    /// waits for it.
    fn handled(&self, epoch: u64) {
        self.handled.store(epoch, Ordering::SeqCst);
        self.handled_wait.notify_waiters();
        let waited = self.wake_at.load(Ordering::SeqCst);
        if waited != 0 && waited <= epoch && self.wake_at.swap(0, Ordering::AcqRel) != 0 {
            (self.wake)();
        }
    }
}
impl Drop for Parts {
    fn drop(&mut self) {
        crate::resources::complete_before_drop(|| self.wait_submitted());
        // SAFETY: Every part that signals the semaphore completed, and no wait holds it: the
        // waiting threads hold `self`.
        unsafe { self.device.raw.destroy_semaphore(self.timeline, None) };
    }
}

/// Where threads wait for the submit thread to handle an epoch: `changed` is notified when
/// `Parts::handled` rises and when the submit thread ends or fails, which sets `closed`.
#[derive(Default)]
struct HandledWait {
    closed: Mutex<bool>,
    changed: Condvar,
    /// The threads in [`Self::wait_while`], so a rise of `Parts::handled` with none skips the
    /// lock and the wake.
    waiters: AtomicUsize,
}
impl HandledWait {
    fn lock(&self) -> std::sync::MutexGuard<'_, bool> {
        self.closed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// Waits while `waiting` holds and the submit thread runs. A waiter counts itself before its
    /// first check, and the submit thread stores `Parts::handled` before it reads the count,
    /// both sequentially consistent: either the check sees the new value, or the submit thread
    /// sees the waiter and takes the lock, which the waiter holds until it sleeps.
    fn wait_while(&self, mut waiting: impl FnMut() -> bool) {
        let mut closed = self.lock();
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while !*closed && waiting() {
            closed = self
                .changed
                .wait(closed)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
    /// Wakes the waiters after `Parts::handled` rose.
    fn notify_waiters(&self) {
        if self.waiters.load(Ordering::SeqCst) != 0 {
            drop(self.lock());
            self.changed.notify_all();
        }
    }
}

/// What the recorder thread hands the submit thread at the end of a part or an epoch.
pub(super) struct PartRecord {
    /// The part's timeline value, an epoch's end value for an epoch's end.
    pub(super) value: u64,
    /// The part's command buffers, upload first; none for an epoch that recorded nothing.
    pub(super) commands: [vk::CommandBuffer; PART_COMMANDS],
    pub(super) count: usize,
    /// Whether the value is signalled even when the part recorded nothing, for a completion.
    pub(super) signal: bool,
    /// The part's texture work, which bounds the batch it joins.
    pub(super) texture_work: super::cut::TextureWork,
}

enum Submission {
    Part(PartRecord),
    Sparse(Box<super::sparse::SparseChange>),
}

/// The submit thread and the recorder thread's end of its queue.
pub(super) struct Submitter {
    pub(super) parts: Arc<Parts>,
    sender: Option<SyncSender<Submission>>,
    thread: Option<JoinHandle<()>>,
}
impl Submitter {
    pub(super) fn new(
        device: Arc<Device>,
        queue: QueueTarget,
        wake: Box<dyn Fn() + Send + Sync>,
        stopping: Arc<AtomicBool>,
    ) -> Result<Self> {
        let queue = queue.until_stopping(stopping.clone());
        let parts = Arc::new(Parts::new(device, wake, stopping)?);
        let (sender, receiver) = std::sync::mpsc::sync_channel(PART_CAPACITY);
        let shared = parts.clone();
        let thread = std::thread::Builder::new()
            .name("Nvn.Submit".into())
            .spawn(move || submit_parts(&shared, &queue, &receiver))
            .map_err(Error::Worker)?;
        Ok(Self {
            parts,
            sender: Some(sender),
            thread: Some(thread),
        })
    }
    /// Hands `record` to the submit thread, waiting while it holds `PART_CAPACITY` parts.
    pub(super) fn send(&self, record: PartRecord) {
        self.enqueue(Submission::Part(record));
    }
    pub(super) fn sparse(&self, change: Box<super::sparse::SparseChange>) {
        self.enqueue(Submission::Sparse(change));
    }
    fn enqueue(&self, work: Submission) {
        let sender = self.sender.as_ref().expect("the submitter is open");
        if sender.send(work).is_err() {
            log::error!(target: "Gpu", "The host driver's submit thread ended early");
        }
    }
    /// Submits the parts handed over and ends the submit thread.
    pub(super) fn close(&mut self) {
        drop(self.sender.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!(target: "Gpu", "The host driver's submit thread panicked");
        }
    }
}
impl Drop for Submitter {
    fn drop(&mut self) {
        self.close();
    }
}

/// The submit thread: submits queued parts in order, batching consecutive ready parts into a
/// single queue submission so bursts of small epochs do not pay one kernel ioctl each.
fn submit_parts(parts: &Parts, queue: &QueueTarget, receiver: &Receiver<Submission>) {
    let mut tiles = None;
    let mut waited = [0; 2];
    let mut pending: Option<Submission> = None;
    let mut commands = Vec::with_capacity(MAX_BATCH_COMMANDS);
    loop {
        let work = match pending.take() {
            Some(work) => work,
            None => match receiver.recv() {
                Ok(work) => work,
                Err(_) => break,
            },
        };
        if parts.stopping.load(Ordering::Acquire) && parts.failed().is_ok() {
            stop(parts);
        }
        let first = match work {
            Submission::Part(record) => record,
            Submission::Sparse(change) => {
                if parts.failed().is_ok() {
                    let value = parts.submitted.load(Ordering::Relaxed);
                    let after = (value != 0).then_some(crate::device::TimelineWait {
                        semaphore: parts.timeline,
                        value,
                    });
                    let submitted = super::sparse::submit_change(queue, &mut tiles, *change, after);
                    match submitted {
                        Ok(()) => {}
                        Err(Error::Stopped) => stop(parts),
                        Err(error) => {
                            log::error!(target: "Gpu", "The host driver's sparse mapping failed: {error}");
                            fail_from_error(parts, error);
                        }
                    }
                }
                continue;
            }
        };
        commands.clear();
        commands.extend_from_slice(&first.commands[..first.count]);
        let mut last_value = first.value;
        let mut any_signal = first.signal;
        let mut last_handled_epoch =
            (first.value & EPOCH_END == EPOCH_END).then_some(first.value >> PLACE_BITS);
        let mut texture_work = first.texture_work;
        while !texture_work.reached_bound() && commands.len() + PART_COMMANDS <= MAX_BATCH_COMMANDS
        {
            match receiver.try_recv() {
                Ok(Submission::Part(next)) => {
                    let joined = texture_work.joined(next.texture_work);
                    if !joined.within_bound() {
                        pending = Some(Submission::Part(next));
                        break;
                    }
                    texture_work = joined;
                    commands.extend_from_slice(&next.commands[..next.count]);
                    last_value = next.value;
                    any_signal |= next.signal;
                    if next.value & EPOCH_END == EPOCH_END {
                        last_handled_epoch = Some(next.value >> PLACE_BITS);
                    }
                }
                Ok(other) => {
                    pending = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }
        let mut skipped = true;
        if (!commands.is_empty() || any_signal) && parts.failed().is_ok() {
            let mut waits = [queue.binding_wait(), queue.segment_binding_wait()];
            for (wait, &value) in waits.iter_mut().zip(waited.iter()) {
                *wait = wait.filter(|wait| wait.value > value);
            }
            // An empty batch with no unwaited sparse or segment binds orders nothing new on the
            // GPU; skipping its 0-buffer `vkQueueSubmit` avoids a kernel CS round-trip while
            // `Parts::wait` and `Parts::wait_handed_epoch` wait for the newest prior submission.
            if !commands.is_empty() || waits.iter().any(Option::is_some) {
                skipped = false;
                if let Some(tiles) = &mut tiles
                    && let Err(error) = tiles.retire_buffers()
                {
                    fail_from_error(parts, error);
                } else {
                    submit_batch(parts, queue, &commands, last_value, waits, &mut waited);
                }
            }
        }
        if let Some(epoch) = last_handled_epoch {
            if skipped && parts.failed().is_ok() {
                parts.skip_end(epoch);
            }
            parts.handled(epoch);
        }
    }
    // A segment bind can wait for the parts' timeline, which outlives it only until it ran.
    if let Some(binds) = queue.segment_binding_wait()
        && let Err(error) = wait_for_binds(&parts.device, binds)
    {
        log::error!(target: "Gpu", "The host driver's segment binds did not complete: {error}");
    }
    wake_handled_waiters(parts);
}
/// Waits until the binds that signal `binds` ran.
fn wait_for_binds(device: &Device, binds: crate::device::TimelineWait) -> Result<()> {
    let semaphores = [binds.semaphore];
    let values = [binds.value];
    let info = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    // SAFETY: The queue owns the segment timeline and outlives its submit thread.
    unsafe { device.raw.wait_semaphores(&info, u64::MAX) }.map_err(Into::into)
}
/// Wakes the threads waiting for an epoch to be handled at shutdown or submission failure.
fn wake_handled_waiters(parts: &Parts) {
    *parts.handled_wait.lock() = true;
    parts.handled_wait.changed.notify_all();
}
/// Submits a batch of command buffers with final timeline value `value`, and publishes its value
/// and how long the submission took, or the failure. The batch waits for the sparse and segment
/// binds queued since the last batch that waited for them and recorded commands; `waited` holds
/// those values. Later batches follow that batch's commands through its parts' end barriers, so
/// they follow the binds without a wait of their own.
fn submit_batch(
    parts: &Parts,
    queue: &QueueTarget,
    commands: &[vk::CommandBuffer],
    value: u64,
    waits: [Option<crate::device::TimelineWait>; 2],
    waited: &mut [u64; 2],
) {
    if let Err(error) = parts.wait_for_room(value >> PLACE_BITS) {
        // No submission failed before this one, so the wait meets only device errors.
        fail_from_error(parts, error);
        return;
    }
    let signal = crate::device::TimelineWait {
        semaphore: parts.timeline,
        value,
    };
    let start = HostInstant::now();
    match queue.submit_commands(commands, &waits, Some(signal)) {
        Ok(()) => {
            if !commands.is_empty() {
                let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let prev = parts.submit_nanos.load(Ordering::Relaxed);
                let smoothed = if prev == 0 {
                    nanos
                } else {
                    prev.saturating_mul(3).saturating_add(nanos) / 4
                };
                parts.submit_nanos.store(smoothed, Ordering::Relaxed);
            }
            parts.submitted.store(value, Ordering::Release);
            // A batch without commands orders nothing after it.
            if !commands.is_empty() {
                for (value, wait) in waited.iter_mut().zip(waits) {
                    *value = wait.map_or(*value, |wait| wait.value);
                }
            }
        }
        Err(Error::Stopped) => stop(parts),
        Err(error) => fail_from_error(parts, error),
    }
}
fn fail_from_error(parts: &Parts, error: Error) {
    fail(
        parts,
        match error {
            Error::Vulkan(result) => result,
            _ => vk::Result::ERROR_UNKNOWN,
        },
    );
}
/// Publishes the submit thread's failure; it submits nothing after it.
fn fail(parts: &Parts, error: vk::Result) {
    log::error!(target: "Gpu", "The host driver's submission failed: {error}");
    end(parts, End::Failed(error));
}
/// Ends the submissions because the game is stopping.
fn stop(parts: &Parts) {
    log::debug!(target: "Gpu", "The host driver submits nothing more: the game is stopping");
    let handled = parts.newest_handled();
    end(parts, End::Stopped { handled });
}
/// Publishes why the submit thread submits nothing more, and ends the waits for what it does not
/// submit.
fn end(parts: &Parts, end: End) {
    // Only this thread ends its submissions, and it meets no second end after one.
    parts.end.get_or_init(|| end);
    wake_handled_waiters(parts);
}
