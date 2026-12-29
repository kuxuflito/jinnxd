//! The command queue from the executor to the recorder thread: a byte ring of packets the
//! executor writes and the recorder thread runs in order. A packet is a recorder call: the
//! function that runs it and the call's arguments (indices, native handles, values, and objects
//! the call moves to the recorder thread), then the plain-data slices it takes, each packet only
//! as long as its arguments.
//!
//! The ring, its two positions, the sleep flags and the failure slot are the one state the
//! executor and the recorder thread share. The executor publishes what it wrote every
//! `PUBLISH_BYTES` and at every hand-over, with one store, so the recorder thread works on a
//! part while the executor still translates it; between publications the executor only writes.
//!
//! The recorder thread runs the published packets in one loop and waits only on an empty ring.
//! It spins there for `SPIN`, about what a park and an unpark with rescheduling cost, and then
//! parks: whatever the gap until the next publication, the wait costs at most twice the
//! cheaper of spinning through it and sleeping through it. An idle game costs one spin of
//! `SPIN` per stop of the executor. The executor wakes the thread only when it finds it parked,
//! which costs one load per publication and no lock. A thread that keeps up with the executor
//! would park again after each publication, so a parked one is left asleep until `WAKE_BYTES`
//! wait for it, about forty draws, or the executor publishes them itself: at every hand-over and
//! before it waits for an earlier epoch. A wait without access to the recorder, to copy GPU
//! writes back, leaves a parked thread asleep until the executor goes on. On the ring itself
//! the executor waits only for room.
use super::Recorder;
use crate::{Error, Result};
use jinnxd_common::host_time::HostInstant;
use std::{
    cell::UnsafeCell,
    mem::{MaybeUninit, align_of, size_of},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::Thread,
    time::Duration,
};

/// The ring's bytes.
const RING_BYTES: usize = 1 << 22;
/// The bytes written or consumed between ring position publications.
const PUBLISH_BYTES: u64 = 4096;
/// The published bytes that wake a parked recorder thread while the executor goes on writing.
const WAKE_BYTES: u64 = 4 * PUBLISH_BYTES;
/// How long the recorder thread spins on an empty ring before it parks: about the cost of a
/// park and an unpark, the futex calls of both threads and the rescheduling of this one.
const SPIN: Duration = Duration::from_micros(15);
/// Spins between two reads of the clock on an empty ring.
const SPINS_PER_CLOCK_READ: u32 = 64;
/// How long the executor sleeps on a full ring before it looks again; the recorder thread
/// wakes it sooner when it sees it waiting.
const ROOM_WAIT: Duration = Duration::from_micros(200);
/// Packets, arguments and slices start at multiples of this.
const ALIGN: usize = 8;
/// The largest arguments of one call.
const MAX_ARGUMENTS: usize = 128;
/// The largest packet: a call and its slices fill at most half the ring.
const MAX_PACKET: usize = RING_BYTES / 2;

/// Runs the call whose arguments start at `arguments` on the recorder thread.
///
/// # Safety
/// `arguments` holds the arguments and slices the executor wrote for this function, read once.
type Run = unsafe fn(arguments: *const u8, recorder: &mut Recorder);
/// A packet's header: the function that runs it and the packet's bytes.
#[repr(C)]
struct Header {
    run: Run,
    bytes: u32,
}
const HEADER_BYTES: usize = size_of::<Header>();
const _: () = assert!(HEADER_BYTES == 2 * ALIGN && align_of::<Header>() == ALIGN);
/// The slice counts of a call that takes slices, after its arguments.
type Counts = [u32; 2];
const COUNTS_BYTES: usize = size_of::<Counts>();

/// The largest single slice that fits beside any recorder call's arguments.
pub(super) const MAX_SLICE_BYTES: usize = MAX_PACKET - HEADER_BYTES - MAX_ARGUMENTS - COUNTS_BYTES;

/// The bytes `bytes` take in the ring.
const fn padded(bytes: usize) -> usize {
    bytes.next_multiple_of(ALIGN)
}
/// The function of a skip packet, which only fills the ring's end.
unsafe fn skip(_: *const u8, _: &mut Recorder) {}
/// The function of an infallible call without slices. After a failure it drops the arguments unrun.
unsafe fn run_infallible<F>(arguments: *const u8, recorder: &mut Recorder)
where
    F: FnOnce(&mut Recorder),
{
    // SAFETY: The executor wrote an `F` here, read once.
    let call = unsafe { arguments.cast::<F>().read() };
    if recorder.failed {
        return;
    }
    call(recorder);
}
/// The function of a call without slices. After a failure it drops the arguments unrun.
unsafe fn run_call<F>(arguments: *const u8, recorder: &mut Recorder)
where
    F: FnOnce(&mut Recorder) -> Result<()>,
{
    // SAFETY: The executor wrote an `F` here, read once.
    let call = unsafe { arguments.cast::<F>().read() };
    if recorder.failed {
        return;
    }
    if let Err(error) = call(recorder) {
        recorder.record_failure(error);
    }
}
/// The function of a call that runs after a failure too.
unsafe fn run_always<F>(arguments: *const u8, recorder: &mut Recorder)
where
    F: FnOnce(&mut Recorder) -> Result<()>,
{
    // SAFETY: As in `run_call`.
    let call = unsafe { arguments.cast::<F>().read() };
    if let Err(error) = call(recorder) {
        recorder.record_failure(error);
    }
}
/// The function of a call with slices of `A` and `B`.
unsafe fn run_with<F, A: Copy, B: Copy>(arguments: *const u8, recorder: &mut Recorder)
where
    F: FnOnce(&mut Recorder, &[A], &[B]) -> Result<()>,
{
    // SAFETY: The executor wrote an `F`, the counts and the slices at these offsets, as `send_with`
    // lays them out; the bytes stay until the call returns.
    unsafe {
        let call = arguments.cast::<F>().read();
        if recorder.failed {
            return;
        }
        let counts = arguments
            .add(padded(size_of::<F>()))
            .cast::<Counts>()
            .read();
        let first = arguments.add(padded(size_of::<F>()) + COUNTS_BYTES);
        let second = first.add(padded(counts[0] as usize * size_of::<A>()));
        if let Err(error) = call(
            recorder,
            std::slice::from_raw_parts(first.cast(), counts[0] as usize),
            std::slice::from_raw_parts(second.cast(), counts[1] as usize),
        ) {
            recorder.record_failure(error);
        }
    }
}

/// The ring's unit, aligned for every packet.
#[repr(align(8))]
struct Block {
    _bytes: [u8; ALIGN],
}
const _: () = assert!(align_of::<Block>() == ALIGN);

/// Keeps a position on its own cache line.
#[repr(align(64))]
#[derive(Default)]
struct Line<T>(T);

/// The state the two threads share.
struct Shared {
    ring: Box<[UnsafeCell<MaybeUninit<Block>>]>,
    /// The end of the published packets, written by the executor.
    head: Line<AtomicU64>,
    /// The end of the packets the recorder thread executed, written by it.
    tail: Line<AtomicU64>,
    /// The recorder thread parks, or is about to.
    asleep: AtomicBool,
    /// The recorder thread, which the executor unparks; set before it first parks.
    recorder: OnceLock<Thread>,
    /// The executor waits, or is about to, on `room`.
    waiting: AtomicBool,
    room_lock: Mutex<()>,
    room: Condvar,
    /// The recorder thread failed: a command returned an error, or the thread ended. A failed
    /// thread goes on reading packets, dropping them unrun, until the exit packet.
    failed: AtomicBool,
    /// The recorder thread ended and reads no more packets.
    ended: AtomicBool,
    /// The first error, until the executor takes it.
    failure: Mutex<Option<Error>>,
}
// SAFETY: The executor writes only ring bytes from its `written` position, at or past `head`, up
// to `tail + RING_BYTES`; the recorder thread reads only bytes from `tail` up to `head`; and each
// publishes its end with a release store the other reads with an acquire load. Every packet is
// read exactly once, and everything a packet holds is `Send + 'static`.
unsafe impl Sync for Shared {}

impl Shared {
    fn base(&self) -> *mut u8 {
        self.ring.as_ptr() as *mut u8
    }
    fn fail(&self, error: Error) {
        let mut failure = self.failure.lock().unwrap();
        if failure.is_none() && !self.failed.load(Ordering::Relaxed) {
            *failure = Some(error);
        }
        self.failed.store(true, Ordering::Release);
    }
}

/// A new queue's two ends.
pub(super) fn queue() -> (Sender, Receiver) {
    let ring = (0..RING_BYTES / ALIGN)
        .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
        .collect();
    let shared = Arc::new(Shared {
        ring,
        head: Line::default(),
        tail: Line::default(),
        asleep: AtomicBool::new(false),
        recorder: OnceLock::new(),
        waiting: AtomicBool::new(false),
        room_lock: Mutex::new(()),
        room: Condvar::new(),
        failed: AtomicBool::new(false),
        ended: AtomicBool::new(false),
        failure: Mutex::new(None),
    });
    (
        Sender {
            shared: shared.clone(),
            written: 0,
            published: 0,
            wake_withheld: false,
            room_until: RING_BYTES as u64,
        },
        Receiver {
            shared,
            read: 0,
            published_tail: 0,
            head: 0,
        },
    )
}

/// The executor's end.
pub(super) struct Sender {
    shared: Arc<Shared>,
    /// The end of the packets written.
    written: u64,
    /// The end of the packets published.
    published: u64,
    /// Packets were published to a parked recorder thread without waking it.
    wake_withheld: bool,
    /// The position up to which the ring last had room.
    room_until: u64,
}
impl Sender {
    /// Sends `call`, which cannot fail, to run on the recorder thread in order. A failed recorder
    /// thread drops it unrun.
    #[inline]
    pub(super) fn send_infallible<F>(&mut self, call: F)
    where
        F: FnOnce(&mut Recorder) + Send + 'static,
    {
        self.write(run_infallible::<F>, call, None::<(&[u8], &[u8])>);
    }
    /// Sends `call`, which the recorder thread runs in order. A failed recorder thread drops it
    /// unrun.
    #[inline]
    pub(super) fn send<F>(&mut self, call: F)
    where
        F: FnOnce(&mut Recorder) -> Result<()> + Send + 'static,
    {
        self.write(run_call::<F>, call, None::<(&[u8], &[u8])>);
    }
    /// Sends `call`, which the recorder thread runs in order, after a failure too.
    pub(super) fn send_always<F>(&mut self, call: F)
    where
        F: FnOnce(&mut Recorder) -> Result<()> + Send + 'static,
    {
        self.write(run_always::<F>, call, None::<(&[u8], &[u8])>);
    }
    /// Sends `call` with copies of the slices `first` and `second`, which it receives.
    #[inline]
    pub(super) fn send_with<F, A, B>(&mut self, first: &[A], second: &[B], call: F)
    where
        F: FnOnce(&mut Recorder, &[A], &[B]) -> Result<()> + Send + 'static,
        A: Copy + Send + 'static,
        B: Copy + Send + 'static,
    {
        self.write(run_with::<F, A, B>, call, Some((first, second)));
    }
    /// Writes a packet: the header, `arguments`, and the slices with their counts.
    #[inline]
    fn write<F, A: Copy, B: Copy>(&mut self, run: Run, arguments: F, slices: Option<(&[A], &[B])>) {
        const {
            assert!(size_of::<F>() <= MAX_ARGUMENTS && align_of::<F>() <= ALIGN);
            assert!(align_of::<A>() <= ALIGN && align_of::<B>() <= ALIGN);
        }
        let arguments_bytes = padded(size_of::<F>());
        let slices_bytes = slices.map_or(0, |(first, second)| {
            COUNTS_BYTES + padded(size_of_val(first)) + padded(size_of_val(second))
        });
        let bytes = HEADER_BYTES + arguments_bytes + slices_bytes;
        assert!(
            bytes <= MAX_PACKET,
            "a recorder packet larger than half the ring"
        );
        let Some(at) = self.reserve(bytes) else {
            return;
        };
        // SAFETY: `reserve` gave the executor bytes `at..at + bytes`, inside the ring and aligned
        // for the header, the arguments, the counts and both slices' element types.
        unsafe {
            let packet = self.shared.base().add(at);
            packet.cast::<Header>().write(Header {
                run,
                bytes: bytes as u32,
            });
            let after = packet.add(HEADER_BYTES);
            after.cast::<F>().write(arguments);
            if let Some((first, second)) = slices {
                let counts = after.add(arguments_bytes);
                counts
                    .cast::<Counts>()
                    .write([first.len() as u32, second.len() as u32]);
                let first_at = counts.add(COUNTS_BYTES);
                std::ptr::copy_nonoverlapping(
                    first.as_ptr().cast::<u8>(),
                    first_at,
                    size_of_val(first),
                );
                std::ptr::copy_nonoverlapping(
                    second.as_ptr().cast::<u8>(),
                    first_at.add(padded(size_of_val(first))),
                    size_of_val(second),
                );
            }
        }
        self.written += bytes as u64;
        if self.written - self.published >= PUBLISH_BYTES {
            self.publish_progress();
        }
    }
    /// The ring offset where `bytes` contiguous bytes are free, after skipping the ring's end
    /// where it is too near; waits for room on a full ring. None once the recorder thread ended,
    /// which reads no more packets.
    fn reserve(&mut self, bytes: usize) -> Option<usize> {
        let at = self.written as usize % RING_BYTES;
        let left = RING_BYTES - at;
        let skipped = if left < bytes { left } else { 0 };
        let needed = (skipped + bytes) as u64;
        if self.written + needed > self.room_until {
            self.wait_for_room(needed)?;
        }
        if skipped == 0 {
            return Some(at);
        }
        if skipped >= HEADER_BYTES {
            // SAFETY: The executor owns the bytes from `at` to the ring's end, a header's at
            // least. Shorter ends hold no header; the recorder thread skips them by their size.
            unsafe {
                self.shared.base().add(at).cast::<Header>().write(Header {
                    run: skip,
                    bytes: skipped as u32,
                });
            }
        }
        self.written += skipped as u64;
        Some(0)
    }
    #[cold]
    fn wait_for_room(&mut self, needed: u64) -> Option<()> {
        self.publish();
        let shared = &*self.shared;
        loop {
            self.room_until = shared.tail.0.load(Ordering::Acquire) + RING_BYTES as u64;
            if self.written + needed <= self.room_until {
                return Some(());
            }
            if shared.ended.load(Ordering::Acquire) {
                return None;
            }
            let guard = shared.room_lock.lock().unwrap();
            shared.waiting.store(true, Ordering::SeqCst);
            let tail = shared.tail.0.load(Ordering::SeqCst);
            if self.written + needed > tail + RING_BYTES as u64 {
                drop(shared.room.wait_timeout(guard, ROOM_WAIT).unwrap());
            }
            shared.waiting.store(false, Ordering::Relaxed);
        }
    }
    /// Makes the packets written so far visible to the recorder thread and wakes it if it
    /// parked.
    #[inline]
    pub(super) fn publish(&mut self) {
        if self.published == self.written && !self.wake_withheld {
            return;
        }
        self.wake_withheld = false;
        if self.store_head() {
            self.wake();
        }
    }
    /// Makes the packets written so far visible while the executor goes on writing, and wakes a
    /// parked recorder thread once `WAKE_BYTES` wait for it.
    fn publish_progress(&mut self) {
        if !self.store_head() {
            self.wake_withheld = false;
            return;
        }
        // A parked thread has returned the bytes of every packet it ran.
        let waiting = self.written - self.shared.tail.0.load(Ordering::Relaxed);
        self.wake_withheld = waiting < WAKE_BYTES;
        if !self.wake_withheld {
            self.wake();
        }
    }
    /// Publishes the packets written; whether the recorder thread is parked or about to park.
    #[inline]
    fn store_head(&mut self) -> bool {
        self.published = self.written;
        let shared = &*self.shared;
        // Sequentially consistent with the recorder thread's `asleep` store and `head` load:
        // either it sees this head before sleeping or this load sees it asleep.
        shared.head.0.store(self.written, Ordering::SeqCst);
        shared.asleep.load(Ordering::SeqCst)
    }
    #[cold]
    fn wake(&self) {
        // A parked thread set `recorder` before it set `asleep`, which this thread's load saw.
        if let Some(recorder) = self.shared.recorder.get() {
            recorder.unpark();
        }
    }
    /// Whether the recorder thread ended and reads no more packets.
    pub(super) fn ended(&self) -> bool {
        self.shared.ended.load(Ordering::Acquire)
    }
    /// The error the recorder thread failed with, once.
    pub(super) fn failure(&self) -> Result<()> {
        if !self.shared.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        Err(self
            .shared
            .failure
            .lock()
            .unwrap()
            .take()
            .unwrap_or(Error::Unsupported(
                "recording after the recorder thread failed",
            )))
    }
}

/// The recorder thread's end.
pub(super) struct Receiver {
    shared: Arc<Shared>,
    /// The end of the packets read.
    read: u64,
    /// The end of the packets last published to `shared.tail`.
    published_tail: u64,
    /// The end of the published packets, as last loaded.
    head: u64,
}
impl Receiver {
    /// Runs the packets' calls on `recorder` in order until the executor ends the thread,
    /// waiting on an empty ring, and periodically returns the bytes of run packets to the
    /// executor. The first error goes to the executor, after which the calls only drop their
    /// arguments.
    pub(super) fn run(&mut self, recorder: &mut Recorder) {
        self.shared.recorder.get_or_init(std::thread::current);
        let base = self.shared.base();
        loop {
            if self.read == self.head {
                // The exit packet is the last the executor sends.
                if recorder.exit {
                    return;
                }
                self.head = self.shared.head.0.load(Ordering::Acquire);
                if self.read == self.head {
                    self.wait(recorder);
                    continue;
                }
            }
            let at = self.read as usize % RING_BYTES;
            if RING_BYTES - at < HEADER_BYTES {
                self.read += (RING_BYTES - at) as u64;
                continue;
            }
            // SAFETY: The executor published bytes `read..head`, which begin with a packet.
            let header = unsafe { base.add(at).cast::<Header>().read() };
            // SAFETY: The header's function belongs to the arguments after it, which stay in
            // place until `read` passes them below.
            unsafe { (header.run)(base.add(at + HEADER_BYTES), recorder) };
            if recorder.failed
                && let Some(error) = recorder.failure.take()
            {
                self.fail(recorder, error);
            }
            self.read += u64::from(header.bytes);
            if self.read - self.published_tail >= PUBLISH_BYTES {
                self.done();
            }
        }
    }
    /// Returns the bytes of the packets run to the executor, waking it if it waits for room.
    fn done(&mut self) {
        if self.published_tail == self.read {
            return;
        }
        self.published_tail = self.read;
        let shared = &*self.shared;
        // Sequentially consistent with the executor's `waiting` store and `tail` load: either it
        // sees this tail before waiting or this load sees it waiting.
        shared.tail.0.store(self.read, Ordering::SeqCst);
        if shared.waiting.load(Ordering::SeqCst) {
            let _guard = shared.room_lock.lock().unwrap();
            shared.room.notify_one();
        }
    }
    /// Waits until the executor publishes past `read`: the ring being empty is a cut point; then
    /// spins for `SPIN` and parks. The time waited does not count as the part's recording.
    #[cold]
    fn wait(&mut self, recorder: &mut Recorder) {
        self.done();
        if let Err(error) = recorder.ring_empty() {
            self.fail(recorder, error);
        }
        let start = HostInstant::now();
        self.wait_for_head(recorder, start);
        recorder.cuts.waited(start.elapsed());
    }
    fn wait_for_head(&mut self, recorder: &mut Recorder, start: HostInstant) {
        let shared = &*self.shared;
        let mut spins = 0u32;
        let mut checked_idle = false;
        loop {
            self.head = shared.head.0.load(Ordering::Acquire);
            if self.head != self.read {
                return;
            }
            spins += 1;
            if !spins.is_multiple_of(SPINS_PER_CLOCK_READ) || start.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            if !checked_idle {
                checked_idle = true;
                if let Err(error) = recorder.cut_if_gpu_idle() {
                    self.fail(recorder, error);
                }
                self.head = shared.head.0.load(Ordering::Acquire);
                if self.head != self.read {
                    return;
                }
            }
            // Sequentially consistent with the executor's `head` store and `asleep` load: either
            // this load sees its head or it sees this thread asleep and unparks it.
            shared.asleep.store(true, Ordering::SeqCst);
            self.head = shared.head.0.load(Ordering::SeqCst);
            if self.head == self.read {
                // A wake before the park leaves its token, which the park consumes; a park that
                // returns without a publication loads the head again.
                std::thread::park();
            }
            shared.asleep.store(false, Ordering::Relaxed);
        }
    }
    /// Records that a call failed: the first error goes to the executor.
    fn fail(&self, recorder: &mut Recorder, error: Error) {
        recorder.failed = true;
        self.shared.fail(error);
    }
}
impl Drop for Receiver {
    /// The thread's end, by exit or panic: the executor stops waiting on the ring.
    fn drop(&mut self) {
        self.shared.failed.store(true, Ordering::Release);
        self.shared.ended.store(true, Ordering::Release);
        let _guard = self.shared.room_lock.lock().unwrap();
        self.shared.room.notify_one();
    }
}
