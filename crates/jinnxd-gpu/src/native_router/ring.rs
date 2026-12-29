//! The ring that carries the front's records to the back thread: the
//! front's side (`Link`) encodes them, the back's side (`Reader`) decodes and
//! applies them in order.
//!
//! A record is a header word and its payload words. The header holds the
//! kind in bits 0-7, an engine or other small field in bits 8-31 and a
//! 32-bit value in bits 32-63. A record never wraps: one that does not fit
//! before the end of the ring follows a padding word that sends the reader
//! to the start.
//!
//! Besides the records the back applies to its engines, the front sends
//! control entries (`Control`): a dispatch pass, a channel to open, a frame
//! to present and a request for the back's registers. Channel contexts and
//! display frames are not plain data; they travel in a side queue in the
//! order of their entries. The end of the front's loop and its retirement
//! are flags on the front's position word, which need no room in the ring.
use super::Back;
use super::record::Record;
use crate::channel::{FifoSemaphore, HostDriverWake};
use crate::semaphore::{Reduction, ReleaseOperation, SemaphoreRelease, Signedness, Width};
use crate::{
    ChannelContext, ChannelError, ChannelId, CommandWords, DisplayFrame, Engine, KnownMacro,
    MacroArgument, MacroSymbol, RegisterState,
};
use jinnxd_common::{
    host_time::HostInstant,
    statistics::{FifoThread, PerformanceStatistics},
};
use jinnxd_memory::MemoryRange;
use std::{
    cell::UnsafeCell,
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::Duration,
};

/// How long a ring waiter spins before parking: about the cost of a park and unpark, without
/// yielding into the kernel on every idle wakeup.
const WAIT_SPIN: Duration = Duration::from_micros(15);
/// Spins between two reads of the host clock while waiting on the ring.
const SPINS_PER_CLOCK_READ: u32 = 64;

/// Ring words: 1 MiB, far above the largest record.
const CAPACITY: usize = 1 << 17;
/// The most data words one record holds: the most one packet carries.
pub(super) const MAX_DATA_WORDS: usize = 0x1fff;
/// The largest record: a header and `MAX_DATA_WORDS` data words, two to a
/// ring word.
const MAX_RECORD: usize = 1 + MAX_DATA_WORDS.div_ceil(2);
const _: () = assert!(MAX_RECORD <= CAPACITY / 2 && CAPACITY.is_power_of_two());
/// The back publishes its position at least this often, so that a front
/// waiting for room resumes before the back has read everything.
const CONSUMED_PUBLISH_WORDS: u64 = CAPACITY as u64 / 8;

/// A position word holds a count of ring words above these flags.
const COUNT_UNIT: u64 = 1 << 4;
/// In the published word: the back is about to sleep, or sleeps, until the
/// front publishes. In the consumed word: the front waits for the back.
const SLEEPING: u64 = 1;
/// In the published word: the front sends nothing more. In the consumed
/// word: the back applies nothing more.
const ENDED: u64 = 2;
/// In the published word: the front's loop ended after the words published
/// before.
const STOPPED: u64 = 4;
/// In the published word: the front retired.
const RETIRED: u64 = 8;

fn count(word: u64) -> u64 {
    word >> 4
}

/// Record kinds in the header's low byte.
mod kind {
    pub(super) const PADDING: u8 = 0;
    pub(super) const ENTER_CHANNEL: u8 = 1;
    pub(super) const CLOSE_CHANNEL: u8 = 2;
    pub(super) const BUFFER_BEGIN: u8 = 3;
    pub(super) const BUFFER_PARK: u8 = 4;
    pub(super) const BUFFER_END: u8 = 5;
    pub(super) const WRITE: u8 = 6;
    pub(super) const INLINE_DATA: u8 = 7;
    pub(super) const UNIFORM_DATA: u8 = 8;
    pub(super) const MACRO_ARGUMENT: u8 = 9;
    pub(super) const MACRO_HLE: u8 = 10;
    pub(super) const MACRO_END: u8 = 11;
    pub(super) const SYNCPOINT_INCREMENT: u8 = 12;
    pub(super) const WAIT_ENDED: u8 = 13;
    pub(super) const SEMAPHORE: u8 = 14;
    pub(super) const PASS: u8 = 15;
    pub(super) const OPEN_CHANNEL: u8 = 16;
    pub(super) const PRESENT: u8 = 17;
    pub(super) const SHARE_REGISTERS: u8 = 18;
    pub(super) const FETCH_SYNC: u8 = 19;
    pub(super) const DMA_SYNC: u8 = 20;
    pub(super) const READ_COMPUTE_REGISTER: u8 = 21;
    pub(super) const STORE_SYMBOL: u8 = 22;
    pub(super) const SYMBOLIC_WRITE: u8 = 23;
    pub(super) const READ_DATA_RAM: u8 = 24;
    pub(super) const ACQUIRE_SYNC: u8 = 25;
}

/// A symbol as a header value and one payload word: the value says which
/// kind, the payload holds the command word's address or the data RAM
/// word's index.
fn symbol_words(symbol: MacroSymbol) -> (u32, u64) {
    match symbol {
        MacroSymbol::Command(address) => (0, address),
        MacroSymbol::DataRam(word) => (1, u64::from(word)),
    }
}
fn symbol_from_words(value: u32, payload: u64) -> MacroSymbol {
    match value {
        0 => MacroSymbol::Command(payload),
        _ => MacroSymbol::DataRam(payload as u16),
    }
}

/// The header field of a Switch 2 FIFO semaphore release; a Switch 1
/// operation has field 0.
mod release_field {
    pub(super) const RELEASE: u32 = 1;
    pub(super) const EIGHT_BYTES: u32 = 1 << 1;
    pub(super) const TIMESTAMP: u32 = 1 << 2;
    pub(super) const WAIT_FOR_IDLE: u32 = 1 << 3;
    pub(super) const REDUCE: u32 = 1 << 4;
    pub(super) const SIGNED: u32 = 1 << 5;
    pub(super) const REDUCTION_SHIFT: u32 = 6;
}
fn release_field(release: SemaphoreRelease, wait_for_idle: bool) -> u32 {
    use release_field::*;
    let mut field = RELEASE;
    if release.width == Width::Eight {
        field |= EIGHT_BYTES;
    }
    if release.timestamp {
        field |= TIMESTAMP;
    }
    if wait_for_idle {
        field |= WAIT_FOR_IDLE;
    }
    if let ReleaseOperation::Reduce(reduction, signedness) = release.operation {
        field |= REDUCE | (reduction as u32) << REDUCTION_SHIFT;
        if signedness == Signedness::Signed {
            field |= SIGNED;
        }
    }
    field
}
fn release_record(field: u32, address: u64, payload: u64) -> FifoSemaphore {
    use release_field::*;
    let operation = if field & REDUCE == 0 {
        ReleaseOperation::Write
    } else {
        ReleaseOperation::Reduce(
            Reduction::ALL[(field >> REDUCTION_SHIFT) as usize],
            if field & SIGNED == 0 {
                Signedness::Unsigned
            } else {
                Signedness::Signed
            },
        )
    };
    FifoSemaphore::Release {
        release: SemaphoreRelease {
            address,
            payload,
            width: if field & EIGHT_BYTES == 0 {
                Width::Four
            } else {
                Width::Eight
            },
            operation,
            timestamp: field & TIMESTAMP != 0,
        },
        wait_for_idle: field & WAIT_FOR_IDLE != 0,
    }
}

/// A header word: kind, a field of up to 24 bits and a 32-bit value.
#[inline(always)]
fn header(kind: u8, field: u32, value: u32) -> u64 {
    debug_assert!(field < 1 << 24);
    u64::from(kind) | u64::from(field) << 8 | u64::from(value) << 32
}

/// What the front tells the back besides its engine records.
#[derive(Clone, Copy)]
pub(super) enum Control {
    /// A dispatch pass begins: the back advances the shader cache queue and
    /// starts the renderer's frame.
    Pass,
    /// Channel `id`, whose context is next in the side queue, is opened.
    OpenChannel(ChannelId),
    /// The frame next in the side queue is presented.
    Present,
    /// The back copies the current channel's 3D and 2D registers for the
    /// front's mirror.
    ShareRegisters,
    /// The back reads the current channel's compute register at this byte
    /// offset for a compute macro, which the mirror does not follow.
    ReadComputeRegister(u32),
    /// The back reads the value of a symbolic data RAM word from its home
    /// in the current channel's macro value buffer.
    ReadDataRam(u16),
}

/// One decoded entry of the ring.
enum Entry<'a> {
    Record(Record<'a>),
    Control(Control),
}

/// A value that is not plain data, sent beside its ring entry.
enum Owned {
    Context(ChannelContext),
    Frame(DisplayFrame),
}

/// The back's 3D and 2D registers as the front's mirror takes them, and
/// the compute register or data RAM word a macro read.
pub(super) struct SharedRegisters {
    pub(super) threed: RegisterState,
    pub(super) twod: RegisterState,
    pub(super) compute: u32,
}

/// Keeps a word written by one side off the cache lines of the other.
#[repr(align(128))]
struct Padded<T>(T);

/// SAFETY invariant: the ring word at position `p` (`p mod CAPACITY`)
/// belongs to the front until its `fetch_add` on `published` covers `p`, then
/// to the back, which only reads it, until its `fetch_add` on `consumed`
/// covers `p`. The front writes position `p` only while `p` is below the
/// consumed count it loaded plus `CAPACITY`, so it never writes a word the
/// back reads. Each side makes references only to the words it owns: the
/// front exclusive ones to the words it encodes, the back shared ones to
/// words published to it and not yet consumed. The front also makes shared
/// references to the words it wrote within one ring length before its write
/// position, while it writes none: the back only reads those, and no later
/// record wrote over them. Each `Link` and `Reader` is the only one of its
/// side.
struct Shared {
    words: Box<[UnsafeCell<u64>]>,
    /// Words the front published, above `SLEEPING` and `ENDED`.
    published: Padded<AtomicU64>,
    /// Words the back applied, above `SLEEPING` and `ENDED`.
    consumed: Padded<AtomicU64>,
    /// Host syncs the front requested for the work the back applied so
    /// far, counted, and the count of those the back answered.
    sync_requests: Padded<AtomicU64>,
    requests_answered: Padded<AtomicU64>,
    /// The threads that sleep on the ring, set before their first sleep.
    front: OnceLock<Thread>,
    back: OnceLock<Thread>,
    /// The values of `OpenChannel` and `Present` entries, in their order.
    owned: Mutex<VecDeque<Owned>>,
    /// Written by the back for each `ShareRegisters` and
    /// `ReadComputeRegister` entry.
    registers: Mutex<SharedRegisters>,
}
// SAFETY: see the invariant at `Shared`. Each ring word has one writer at a
// time, ownership moves through the release and acquire pairs on the two
// position words, and the owned values are `Send`.
unsafe impl Sync for Shared {}

impl Shared {
    /// The ring words from `start`.
    ///
    /// SAFETY: the caller owns words `start..start + length` (see `Shared`)
    /// and makes no other reference to them while this one lives.
    #[allow(
        clippy::mut_from_ref,
        reason = "the ring's single-writer protocol gives the caller exclusive words"
    )]
    unsafe fn words_mut(&self, start: usize, length: usize) -> &mut [u64] {
        debug_assert!(start + length <= CAPACITY);
        // SAFETY: `UnsafeCell<u64>` has the layout of `u64`, the range lies
        // in the ring, and the function contract makes it exclusive.
        unsafe {
            std::slice::from_raw_parts_mut(
                UnsafeCell::raw_get(self.words.as_ptr().add(start)),
                length,
            )
        }
    }
    /// The ring words `start..start + length`.
    ///
    /// SAFETY: the caller is the back and the words are published to it and
    /// not yet consumed, or the caller is the front and the words lie within
    /// one ring length before its write position (see `Shared`).
    unsafe fn published_words(&self, start: usize, length: usize) -> &[u64] {
        debug_assert!(start + length <= CAPACITY);
        // SAFETY: as for `words_mut`; the front writes none of these words
        // while either side holds this reference, and the back only reads
        // them.
        unsafe {
            std::slice::from_raw_parts(UnsafeCell::raw_get(self.words.as_ptr().add(start)), length)
        }
    }
    #[cold]
    fn wake(thread: &OnceLock<Thread>) {
        if let Some(thread) = thread.get() {
            thread.unpark();
        }
    }
    /// Sets `flag` in `position`, the word of the side calling, and wakes
    /// the other side.
    fn signal(&self, position: &AtomicU64, flag: u64, other: &OnceLock<Thread>) {
        position.fetch_or(flag, Ordering::AcqRel);
        Self::wake(other);
    }
}

/// Waits until `ready` holds for the word at `position`, spinning first and
/// then sleeping with `SLEEPING` set in it; the other side wakes the
/// thread when it changes the word. Returns the word that made it ready.
fn wait_on(position: &AtomicU64, sleeper: &OnceLock<Thread>, ready: impl Fn(u64) -> bool) -> u64 {
    wait_on_parking(position, sleeper, ready, None).expect("an untimed wait ends ready")
}

/// `wait_on` until `deadline`; none once the deadline passed first.
fn wait_on_until(
    position: &AtomicU64,
    sleeper: &OnceLock<Thread>,
    ready: impl Fn(u64) -> bool,
    deadline: HostInstant,
) -> Option<u64> {
    wait_on_parking(position, sleeper, ready, Some(deadline))
}

/// `wait_on` with an optional `deadline`; none once the deadline passes before `ready` holds.
#[inline(always)]
fn wait_on_parking(
    position: &AtomicU64,
    sleeper: &OnceLock<Thread>,
    ready: impl Fn(u64) -> bool,
    deadline: Option<HostInstant>,
) -> Option<u64> {
    let mut word = position.load(Ordering::Acquire);
    if ready(word) {
        return Some(word);
    }
    jinnxd_common::blocked_time::while_blocked(|| {
        let now = HostInstant::now();
        let spin_until = match deadline {
            Some(limit) if limit <= now => return None,
            Some(limit) => (now + WAIT_SPIN).min(limit),
            None => now + WAIT_SPIN,
        };
        let mut spins = SPINS_PER_CLOCK_READ;
        loop {
            std::hint::spin_loop();
            word = position.load(Ordering::Acquire);
            if ready(word) {
                return Some(word);
            }
            spins -= 1;
            if spins == 0 {
                if HostInstant::now() >= spin_until {
                    break;
                }
                spins = SPINS_PER_CLOCK_READ;
            }
        }
        sleeper.get_or_init(thread::current);
        loop {
            word = position.fetch_or(SLEEPING, Ordering::AcqRel);
            if !ready(word) {
                match deadline {
                    Some(limit) => {
                        let left = limit.duration_since(HostInstant::now());
                        if left.is_zero() {
                            position.fetch_and(!SLEEPING, Ordering::Relaxed);
                            return None;
                        }
                        thread::park_timeout(left);
                    }
                    None => thread::park(),
                }
                word = position.load(Ordering::Acquire);
            }
            if ready(word) {
                position.fetch_and(!SLEEPING, Ordering::Relaxed);
                return Some(word);
            }
        }
    })
}

/// A ring and its two sides; the back also runs the host driver's executor on `host_driver`'s
/// wakes.
pub(super) fn ring(
    threed: RegisterState,
    twod: RegisterState,
    host_driver: Arc<HostDriverWake>,
) -> (Link, Reader) {
    let shared = Arc::new(Shared {
        words: std::iter::repeat_with(|| UnsafeCell::new(0))
            .take(CAPACITY)
            .collect(),
        published: Padded(AtomicU64::new(0)),
        consumed: Padded(AtomicU64::new(0)),
        sync_requests: Padded(AtomicU64::new(0)),
        requests_answered: Padded(AtomicU64::new(0)),
        front: OnceLock::new(),
        back: OnceLock::new(),
        owned: Mutex::new(VecDeque::new()),
        registers: Mutex::new(SharedRegisters {
            threed,
            twod,
            compute: 0,
        }),
    });
    let link = Link {
        shared: shared.clone(),
        write: 0,
        published: 0,
        consumed: 0,
        memory_clean: None,
    };
    let reader = Reader {
        shared,
        read: 0,
        available: 0,
        consumed: 0,
        requests_answered: 0,
        host_driver,
    };
    (link, reader)
}

/// The front's side of the ring: records go into it, and the front waits on
/// the back only when it needs the back's state or room in the ring.
pub(super) struct Link {
    shared: Arc<Shared>,
    /// Words written.
    write: u64,
    /// Words published to the back.
    published: u64,
    /// The back's consumed count as last loaded.
    consumed: u64,
    /// After the latest memory sync, which the back applied: the ring
    /// position up to which no record after it may write guest memory.
    memory_clean: Option<u64>,
}

impl Link {
    /// Hands `record` to the back, waiting for room first when the ring is
    /// full.
    #[inline(always)]
    pub(super) fn push(&mut self, record: Record<'_>) -> Result<(), ChannelError> {
        if self.encode(record) {
            return Ok(());
        }
        self.push_after_room(record)
    }
    /// Hands a register write to the back, as `push` does.
    #[inline(always)]
    pub(super) fn push_write(
        &mut self,
        engine: Engine,
        offset: u32,
        value: u32,
    ) -> Result<(), ChannelError> {
        if self.encode_write(engine, offset, value) {
            return Ok(());
        }
        self.push_after_room(Record::Write {
            engine,
            offset,
            value,
        })
    }
    #[cold]
    #[inline(never)]
    fn push_after_room(&mut self, record: Record<'_>) -> Result<(), ChannelError> {
        self.encode_after_room(|link| link.encode(record))
    }
    /// Waits for room, then runs `encode`, which the room guarantees to
    /// succeed.
    #[cold]
    fn encode_after_room(
        &mut self,
        encode: impl FnOnce(&mut Self) -> bool,
    ) -> Result<(), ChannelError> {
        self.wait_for_room()?;
        let encoded = encode(self);
        assert!(
            encoded,
            "a ring with room for the largest record holds every entry"
        );
        Ok(())
    }
    /// Waits until the ring has room for the largest record and the
    /// padding before it.
    #[cold]
    fn wait_for_room(&mut self) -> Result<(), ChannelError> {
        let target = (self.write + 2 * MAX_RECORD as u64).saturating_sub(CAPACITY as u64);
        self.wait_for_back(target)
    }
    /// Hands a control entry to the back.
    #[cold]
    fn push_control(&mut self, control: Control) -> Result<(), ChannelError> {
        if self.encode_control(control) {
            return Ok(());
        }
        self.encode_after_room(|link| link.encode_control(control))
    }
    /// Starts a dispatch pass on the back.
    pub(super) fn begin_pass(&mut self) -> Result<(), ChannelError> {
        self.push_control(Control::Pass)
    }
    /// Opens channel `id` on the back with `context`.
    #[cold]
    pub(super) fn open_channel(
        &mut self,
        id: ChannelId,
        context: ChannelContext,
    ) -> Result<(), ChannelError> {
        self.send_owned(Owned::Context(context));
        self.push_control(Control::OpenChannel(id))
    }
    /// Lets the back present `frame` after every record before it.
    pub(super) fn present(&mut self, frame: DisplayFrame) -> Result<(), ChannelError> {
        self.send_owned(Owned::Frame(frame));
        self.push_control(Control::Present)?;
        self.publish()
    }
    fn send_owned(&self, value: Owned) {
        self.shared
            .owned
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push_back(value);
    }
    /// Tells the back that the front's loop ended, after every record
    /// before it.
    pub(super) fn stop(&mut self) {
        self.publish_flag(STOPPED);
    }
    /// Tells the back that the front retired.
    pub(super) fn retire(&mut self) {
        self.publish_flag(RETIRED);
    }
    /// Publishes every record, then sets `flag` in the published word. A
    /// back that failed discards the records and waits for the flag, so the
    /// flag needs no room in the ring.
    fn publish_flag(&mut self, flag: u64) {
        // `Closed` only says that the back failed, which the back reports;
        // the publish happens either way.
        let (Ok(()) | Err(_)) = self.publish();
        self.shared
            .signal(&self.shared.published.0, flag, &self.shared.back);
    }
    /// Ends the ring for the back: the entries already published are its
    /// last ones.
    pub(super) fn close(&mut self) {
        self.shared
            .signal(&self.shared.published.0, ENDED, &self.shared.back);
    }
    /// Publishes the records written so far to the back; fails once the back
    /// applies nothing more.
    #[inline]
    pub(super) fn publish(&mut self) -> Result<(), ChannelError> {
        if self.write != self.published {
            // Acquire as well, so that a sleeping back's thread, set before
            // it set `SLEEPING`, is visible to the wake.
            let word = self
                .shared
                .published
                .0
                .fetch_add((self.write - self.published) * COUNT_UNIT, Ordering::AcqRel);
            self.published = self.write;
            if word & SLEEPING != 0 {
                Shared::wake(&self.shared.back);
            }
        }
        if self.shared.consumed.0.load(Ordering::Relaxed) & ENDED != 0 {
            return Err(ChannelError::Closed);
        }
        Ok(())
    }
    /// The ring position after the last record written.
    pub(super) fn written(&self) -> u64 {
        self.write
    }
    /// The ring position before which the back has consumed, and applied,
    /// every record, as it last published it.
    pub(super) fn consumed(&mut self) -> u64 {
        self.consumed = count(self.shared.consumed.0.load(Ordering::Acquire));
        self.consumed
    }
    /// Publishes every record and waits until the back applied them; fails
    /// once the back applies nothing more.
    pub(super) fn drain(&mut self) -> Result<(), ChannelError> {
        self.wait_for_back(self.write)
    }
    /// Has the back publish the work it applied so far with a host sync,
    /// as `Record::FetchSync` does, between the records it is at, and waits
    /// until it did. The records not yet applied are not waited for: this
    /// suits a read that needs only the work behind a value the back
    /// already wrote.
    pub(super) fn sync_applied(&mut self) -> Result<(), ChannelError> {
        self.publish()?;
        let shared = &*self.shared;
        let request = shared.sync_requests.0.fetch_add(1, Ordering::AcqRel) + 1;
        // As in `publish`: an update of the word the back sleeps on either
        // comes before the back's sleep, which then sees the request, or
        // sees the back sleeping.
        if shared.published.0.fetch_or(0, Ordering::AcqRel) & SLEEPING != 0 {
            Shared::wake(&shared.back);
        }
        let word = wait_on(&shared.consumed.0, &shared.front, |word| {
            shared.requests_answered.0.load(Ordering::Acquire) >= request || word & ENDED != 0
        });
        if word & ENDED != 0 {
            return Err(ChannelError::Closed);
        }
        Ok(())
    }
    /// Has the back issue and publish the work of every record before
    /// (`Record::DmaSync`) and waits until it did, so that a tracked access
    /// of guest memory waits for that work on the host GPU and sees what it
    /// wrote. `read` is the range a read covers, `None` for a write.
    pub(super) fn sync_memory(&mut self, read: Option<MemoryRange>) -> Result<(), ChannelError> {
        self.push(Record::DmaSync { read })?;
        self.memory_clean = None;
        self.drain()?;
        self.memory_clean = Some(self.write);
        Ok(())
    }
    /// Lets a tracked read of guest memory see the writes of every record
    /// before, as [`Self::sync_memory`] does. When no record since the
    /// latest memory sync may write guest memory and no counter report may
    /// write the read range, the read needs neither a sync nor a wait: a
    /// read sync submits only the reports in its own range, so a report
    /// registered before it may still wait in an open recording.
    /// `stores_only(offset)` tells whether a 3D write to `offset` only
    /// stores its value; `report_pending()` whether a registered report
    /// may write the read range.
    pub(super) fn sync_memory_for_read(
        &mut self,
        read: MemoryRange,
        stores_only: impl Fn(u32) -> bool,
        report_pending: impl FnOnce() -> bool,
    ) -> Result<(), ChannelError> {
        match self.memory_clean {
            Some(clean) if !self.may_write_memory(clean, stores_only) && !report_pending() => {
                self.memory_clean = Some(self.write);
                Ok(())
            }
            _ => self.sync_memory(Some(read)),
        }
    }
    /// Whether a record the front wrote from ring position `from` on may
    /// write guest memory; true as well when the front wrote over some of
    /// them.
    #[cold]
    #[inline(never)]
    fn may_write_memory(&self, from: u64, stores_only: impl Fn(u32) -> bool) -> bool {
        if self.write - from > CAPACITY as u64 {
            return true;
        }
        let mut position = from;
        while position < self.write {
            let start = position as usize % CAPACITY;
            let end = (self.write - position) as usize + start;
            // SAFETY: the caller is the front, and the words lie within one
            // ring length before its write position (see `Shared`).
            let words = unsafe {
                self.shared
                    .published_words(start, end.min(CAPACITY) - start)
            };
            if words[0] as u8 == kind::PADDING {
                position += (CAPACITY - start) as u64;
                continue;
            }
            let (entry, length) = decode(words);
            let writes = match entry {
                Entry::Record(record) => record.may_write_memory(&stores_only),
                Entry::Control(control) => {
                    matches!(control, Control::Present)
                }
            };
            if writes {
                return true;
            }
            position += length as u64;
        }
        false
    }
    /// The back's registers after it applied every record before.
    #[cold]
    #[inline(never)]
    pub(super) fn share_registers(
        &mut self,
    ) -> Result<MutexGuard<'_, SharedRegisters>, ChannelError> {
        self.push_control(Control::ShareRegisters)?;
        self.drain()?;
        Ok(self
            .shared
            .registers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
    /// The back's compute register at `offset` after it applied every
    /// record before.
    #[cold]
    #[inline(never)]
    pub(super) fn read_compute_register(&mut self, offset: u32) -> Result<u32, ChannelError> {
        self.push_control(Control::ReadComputeRegister(offset))?;
        self.drain()?;
        Ok(self
            .shared
            .registers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .compute)
    }
    /// The value of the current channel's symbolic data RAM word `word`,
    /// once the back applied every record before and the GPU wrote its home.
    #[cold]
    #[inline(never)]
    pub(super) fn read_data_ram(&mut self, word: u16) -> Result<u32, ChannelError> {
        self.push_control(Control::ReadDataRam(word))?;
        self.drain()?;
        Ok(self
            .shared
            .registers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .compute)
    }
    /// Publishes every record and waits until the back consumed, and
    /// applied, the records before ring position `target`; fails once the
    /// back applies nothing more.
    pub(super) fn wait_for_back(&mut self, target: u64) -> Result<(), ChannelError> {
        self.publish()?;
        if self.consumed >= target {
            return Ok(());
        }
        let shared = &*self.shared;
        let word = wait_on(&shared.consumed.0, &shared.front, |word| {
            count(word) >= target || word & ENDED != 0
        });
        self.consumed = count(word);
        if word & ENDED != 0 {
            return Err(ChannelError::Closed);
        }
        Ok(())
    }

    /// Encodes `record`; false when it does not fit until the back reads.
    /// Inlined, so that each caller's record kind selects its encoding at
    /// compile time.
    #[inline(always)]
    fn encode(&mut self, record: Record<'_>) -> bool {
        match record {
            Record::EnterChannel(ChannelId(id)) => {
                self.put(header(kind::ENTER_CHANNEL, 0, 0), &[id])
            }
            Record::CloseChannel(ChannelId(id)) => {
                self.put(header(kind::CLOSE_CHANNEL, 0, 0), &[id])
            }
            Record::BufferBegin => self.put(header(kind::BUFFER_BEGIN, 0, 0), &[]),
            Record::BufferPark => self.put(header(kind::BUFFER_PARK, 0, 0), &[]),
            Record::BufferEnd => self.put(header(kind::BUFFER_END, 0, 0), &[]),
            Record::Write {
                engine,
                offset,
                value,
            } => self.encode_write(engine, offset, value),
            Record::InlineData { engine, words } => self.put_words(
                header(kind::INLINE_DATA, engine as u32, words.len() as u32),
                words,
            ),
            Record::UniformData(words) => {
                self.put_words(header(kind::UNIFORM_DATA, 0, words.len() as u32), words)
            }
            Record::MacroArgument(MacroArgument { address, value, .. }) => {
                self.put(header(kind::MACRO_ARGUMENT, 0, value), &[address])
            }
            Record::MacroHle {
                target,
                index,
                kind,
                argument,
            } => self.put(
                header(
                    kind::MACRO_HLE,
                    target as u32 | u32::from(index) << 8 | u32::from(kind.code()) << 16,
                    argument,
                ),
                &[],
            ),
            Record::MacroEnd { target, index } => self.put(
                header(kind::MACRO_END, target as u32 | u32::from(index) << 8, 0),
                &[],
            ),
            Record::SyncpointIncrement(id) => {
                self.put(header(kind::SYNCPOINT_INCREMENT, 0, id), &[])
            }
            Record::WaitEnded(None) => self.put(header(kind::WAIT_ENDED, 0, 0), &[]),
            Record::WaitEnded(Some(address)) => {
                self.put(header(kind::WAIT_ENDED, 1, 0), &[address])
            }
            Record::FetchSync => self.put(header(kind::FETCH_SYNC, 0, 0), &[]),
            Record::AcquireSync => self.put(header(kind::ACQUIRE_SYNC, 0, 0), &[]),
            Record::DmaSync { read: None } => self.put(header(kind::DMA_SYNC, 0, 0), &[]),
            Record::DmaSync { read: Some(range) } => {
                self.put(header(kind::DMA_SYNC, 1, 0), &[range.address, range.size])
            }
            Record::StoreSymbol { word, symbol } => {
                let (value, payload) = symbol_words(symbol);
                self.put(
                    header(kind::STORE_SYMBOL, u32::from(word), value),
                    &[payload],
                )
            }
            Record::SymbolicWrite {
                engine,
                offset,
                symbol,
            } => {
                let (value, payload) = symbol_words(symbol);
                self.put(
                    header(kind::SYMBOLIC_WRITE, engine as u32 | offset << 8, value),
                    &[payload],
                )
            }
            Record::Semaphore(FifoSemaphore::Legacy {
                address,
                payload,
                operation,
            }) => self.put(
                header(kind::SEMAPHORE, 0, payload),
                &[address, u64::from(operation)],
            ),
            Record::Semaphore(FifoSemaphore::Release {
                release,
                wait_for_idle,
            }) => self.put(
                header(kind::SEMAPHORE, release_field(release, wait_for_idle), 0),
                &[release.address, release.payload],
            ),
        }
    }
    fn encode_control(&mut self, control: Control) -> bool {
        match control {
            Control::Pass => self.put(header(kind::PASS, 0, 0), &[]),
            Control::OpenChannel(ChannelId(id)) => {
                self.put(header(kind::OPEN_CHANNEL, 0, 0), &[id])
            }
            Control::Present => self.put(header(kind::PRESENT, 0, 0), &[]),
            Control::ShareRegisters => self.put(header(kind::SHARE_REGISTERS, 0, 0), &[]),
            Control::ReadComputeRegister(offset) => {
                self.put(header(kind::READ_COMPUTE_REGISTER, 0, offset), &[])
            }
            Control::ReadDataRam(word) => {
                self.put(header(kind::READ_DATA_RAM, 0, u32::from(word)), &[])
            }
        }
    }
    /// Whether `length` more words fit, loading the back's position when
    /// the last one loaded leaves too little room.
    #[inline(always)]
    fn has_room(&mut self, length: u64) -> bool {
        if self.write + length - self.consumed <= CAPACITY as u64 {
            return true;
        }
        self.consumed = count(self.shared.consumed.0.load(Ordering::Acquire));
        self.write + length - self.consumed <= CAPACITY as u64
    }
    /// Encodes a register write, a record of one word, which never needs
    /// padding; false when the ring is full.
    #[inline(always)]
    fn encode_write(&mut self, engine: Engine, offset: u32, value: u32) -> bool {
        if !self.has_room(1) {
            return false;
        }
        let start = self.write as usize % CAPACITY;
        // SAFETY: the word at the write position is unpublished and, with
        // room checked against the back's position, not read by the back.
        let word = unsafe { self.shared.words_mut(start, 1) };
        word[0] = header(kind::WRITE, engine as u32 | (offset / 4) << 8, value);
        self.write += 1;
        true
    }
    /// Reserves `length` contiguous words, padding to the start of the ring
    /// when they do not fit before its end; `None` when the ring is too full.
    #[inline(always)]
    fn reserve(&mut self, length: usize) -> Option<&mut [u64]> {
        let mut start = self.write as usize % CAPACITY;
        let mut padding = 0;
        if start + length > CAPACITY {
            padding = CAPACITY - start;
            start = 0;
        }
        if !self.has_room((padding + length) as u64) {
            return None;
        }
        if padding != 0 {
            // SAFETY: as in `encode_write`, for the padding word.
            let word = unsafe { self.shared.words_mut(self.write as usize % CAPACITY, 1) };
            word[0] = header(kind::PADDING, 0, 0);
        }
        self.write += (padding + length) as u64;
        // SAFETY: as in `encode_write`, for the reserved words; the borrow of
        // `self` keeps them exclusive.
        Some(unsafe { self.shared.words_mut(start, length) })
    }
    #[inline(always)]
    fn put(&mut self, header: u64, payload: &[u64]) -> bool {
        let Some(slots) = self.reserve(1 + payload.len()) else {
            return false;
        };
        slots[0] = header;
        slots[1..].copy_from_slice(payload);
        true
    }
    /// A header followed by `words`, two to a ring word.
    #[inline]
    fn put_words(&mut self, header: u64, words: CommandWords<'_>) -> bool {
        let Some(slots) = self.reserve(1 + words.len().div_ceil(2)) else {
            return false;
        };
        slots[0] = header;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut slots[1..]);
        words.read_into(&mut bytes[..words.len() * 4]);
        true
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.close();
    }
}

/// How the back's application of records ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Ending {
    /// The front's loop ended.
    Stopped,
    /// The front retired.
    Retired,
    /// The front closed the ring without retiring.
    Closed,
}

/// What ends the back's wait besides records, sync requests and the end of the ring.
#[derive(Clone, Copy)]
enum Wakes {
    RecordsOnly,
    /// The host driver's work, which the back runs.
    RecordsAndHostDriver,
}

/// What ended the back's wait for records.
enum Woken {
    /// Records, a sync request or the host driver's work arrived.
    Records,
    /// The front ended the ring.
    Ended(Ending),
    /// The host driver's deadline passed first.
    Deadline,
}

/// The back's side of the ring: it applies the front's records in order.
pub(super) struct Reader {
    shared: Arc<Shared>,
    /// Words read.
    read: u64,
    /// The front's published count as last loaded.
    available: u64,
    /// Words read when the back last published its position.
    consumed: u64,
    /// The count of sync requests the back answered.
    requests_answered: u64,
    host_driver: Arc<HostDriverWake>,
}

impl Reader {
    /// Applies records to `back` until the front stops, retires or closes
    /// the ring. Register writes, most of the records, run in runs on one
    /// borrow of the channel's classes. The time spent waiting for records
    /// is recorded in `statistics` as `GPU.Back`'s idle time.
    pub(super) fn apply(
        &mut self,
        back: &mut Back,
        statistics: &PerformanceStatistics,
    ) -> Result<Ending, ChannelError> {
        let host_driver = self.host_driver.clone();
        host_driver.register_back();
        loop {
            self.answer_sync_requests(|| back.sync_applied())?;
            if self.next_is_write() {
                self.apply_writes(back)?;
            }
            self.publish_periodically();
            match self.pop() {
                Some(Entry::Record(record)) => back.apply(record)?,
                Some(Entry::Control(control)) => match control {
                    Control::Pass => back.begin_pass()?,
                    Control::OpenChannel(id) => {
                        let Owned::Context(context) = self.take_owned() else {
                            unreachable!("a channel's context comes with its opening");
                        };
                        back.open_channel(id, &context)?;
                    }
                    Control::Present => {
                        let Owned::Frame(frame) = self.take_owned() else {
                            unreachable!("a frame comes with its presentation");
                        };
                        back.present(frame, statistics)?;
                    }
                    Control::ShareRegisters => back.share_registers(
                        &mut self
                            .shared
                            .registers
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()),
                    ),
                    Control::ReadComputeRegister(offset) => {
                        let value = back.compute_register(offset)?;
                        self.shared
                            .registers
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .compute = value;
                    }
                    Control::ReadDataRam(word) => {
                        let value = back.data_ram_value(word)?;
                        self.shared
                            .registers
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .compute = value;
                    }
                },
                // The host driver's work runs once no record waits; its
                // order against the records does not matter (`host_driver_work`).
                None if host_driver.take() => back.run_host_driver(statistics)?,
                None => {
                    // A wait the front has already satisfied costs no clock
                    // read and counts as busy.
                    let idle = count(self.shared.published.0.load(Ordering::Acquire)) == self.read;
                    if idle {
                        statistics.record_fifo_end(FifoThread::Back);
                    }
                    let woken = self.wait_for_records(
                        STOPPED | RETIRED | ENDED,
                        back.host_driver_deadline,
                        Wakes::RecordsAndHostDriver,
                    );
                    if idle {
                        statistics.record_fifo_start(FifoThread::Back);
                    }
                    match woken {
                        Woken::Records => {}
                        Woken::Ended(ending) => return Ok(ending),
                        Woken::Deadline => back.run_host_driver(statistics)?,
                    }
                }
            }
        }
    }
    /// Applies the run of register writes at the read position, in chunks
    /// of at most an eighth of the ring between which the back publishes its
    /// position.
    #[inline(always)]
    fn apply_writes(&mut self, back: &mut Back) -> Result<(), ChannelError> {
        let mut classes = back.classes();
        loop {
            let words = published(&self.shared, self.read, self.available);
            let chunk = &words[..words.len().min(CONSUMED_PUBLISH_WORDS as usize)];
            let run = chunk
                .iter()
                .take_while(|&&word| word as u8 == kind::WRITE)
                .count();
            for &word in &chunk[..run] {
                let (engine, offset, value) = write_fields(word);
                classes.write(engine, offset, value)?;
            }
            let whole = run == chunk.len();
            self.read += run as u64;
            self.publish_periodically();
            // The run goes on past the chunk only when the chunk was all
            // writes and more words are published.
            if !whole || self.read == self.available {
                return Ok(());
            }
        }
    }
    /// Runs `sync` for the front's open sync requests, all at once, and
    /// tells the front. Only the requests counted before `sync` runs are
    /// answered: a later one may follow a value written after it.
    #[inline(always)]
    fn answer_sync_requests(
        &mut self,
        sync: impl FnOnce() -> Result<(), ChannelError>,
    ) -> Result<(), ChannelError> {
        let requests = self.shared.sync_requests.0.load(Ordering::Acquire);
        if requests != self.requests_answered {
            sync()?;
            self.answered(requests);
        }
        Ok(())
    }
    /// Tells the front that the sync requests up to count `requests` are
    /// answered.
    fn answered(&mut self, requests: u64) {
        self.requests_answered = requests;
        let shared = &*self.shared;
        shared
            .requests_answered
            .0
            .store(requests, Ordering::Release);
        // As in `publish`: an update of the word the front sleeps on either
        // comes before the front's sleep, which then sees the answer, or
        // sees the front sleeping.
        if shared.consumed.0.fetch_or(0, Ordering::AcqRel) & SLEEPING != 0 {
            Shared::wake(&shared.front);
        }
    }
    /// Publishes the back's position once it read an eighth of the ring
    /// since it last did.
    #[inline(always)]
    fn publish_periodically(&mut self) {
        if self.read - self.consumed >= CONSUMED_PUBLISH_WORDS {
            self.publish();
        }
    }
    /// Reads records without applying them until the front stops, retires
    /// or closes the ring.
    pub(super) fn discard_until_stop(&mut self) -> Ending {
        self.discard(STOPPED | RETIRED | ENDED)
    }
    /// Reads records without applying them until the front retires or
    /// closes the ring.
    pub(super) fn discard_until_retirement(&mut self) -> Ending {
        self.discard(RETIRED | ENDED)
    }
    fn discard(&mut self, ends: u64) -> Ending {
        loop {
            // Nothing applied needs a sync any more.
            let requests = self.shared.sync_requests.0.load(Ordering::Acquire);
            if requests != self.requests_answered {
                self.answered(requests);
            }
            match self.pop() {
                Some(Entry::Control(Control::OpenChannel(_) | Control::Present)) => {
                    drop(self.take_owned());
                }
                Some(_) => {}
                None => {
                    if let Woken::Ended(ending) =
                        self.wait_for_records(ends, None, Wakes::RecordsOnly)
                    {
                        return ending;
                    }
                }
            }
        }
    }
    /// Ends the ring for the front: its next publish or wait fails.
    pub(super) fn fail(&mut self) {
        self.shared
            .signal(&self.shared.consumed.0, ENDED, &self.shared.front);
    }
    fn take_owned(&mut self) -> Owned {
        self.shared
            .owned
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop_front()
            .expect("the front queues an owned value before its entry")
    }
    /// Returns the words read to the front.
    fn publish(&mut self) {
        // Acquire as well, as in `Link::publish`.
        let word = self
            .shared
            .consumed
            .0
            .fetch_add((self.read - self.consumed) * COUNT_UNIT, Ordering::AcqRel);
        self.consumed = self.read;
        if word & SLEEPING != 0 {
            Shared::wake(&self.shared.front);
        }
    }
    /// Waits until the front publishes more words, requests a sync or sets
    /// one of the flags in `ends`. Returns how the front ended once every
    /// published word is read, every sync request answered and one of
    /// those flags is set: the flags follow the words published before
    /// them.
    #[cold]
    #[inline(never)]
    fn wait_for_records(
        &mut self,
        ends: u64,
        deadline: Option<HostInstant>,
        wakes: Wakes,
    ) -> Woken {
        if self.read != self.consumed {
            self.publish();
        }
        let read = self.read;
        let answered = self.requests_answered;
        let shared = &*self.shared;
        let host_driver = &*self.host_driver;
        let requested = || {
            shared.sync_requests.0.load(Ordering::Acquire) != answered
                || matches!(wakes, Wakes::RecordsAndHostDriver) && host_driver.pending()
        };
        let ready = |word| count(word) != read || word & ends != 0 || requested();
        let word = match deadline {
            None => wait_on(&shared.published.0, &shared.back, ready),
            Some(deadline) => {
                match wait_on_until(&shared.published.0, &shared.back, ready, deadline) {
                    Some(word) => word,
                    None => return Woken::Deadline,
                }
            }
        };
        self.available = count(word);
        if self.available != read || requested() {
            return Woken::Records;
        }
        Woken::Ended(if word & RETIRED != 0 {
            Ending::Retired
        } else if word & ENDED != 0 {
            Ending::Closed
        } else {
            Ending::Stopped
        })
    }
    /// The published words from the read position, up to the end of the
    /// ring.
    #[inline(always)]
    fn words(&self) -> &[u64] {
        published(&self.shared, self.read, self.available)
    }
    /// The next entry, or `None` when the back has read every published
    /// word.
    #[inline]
    fn pop(&mut self) -> Option<Entry<'_>> {
        if self.read == self.available {
            return None;
        }
        if self.words()[0] as u8 == kind::PADDING {
            self.read += (CAPACITY - self.read as usize % CAPACITY) as u64;
        }
        let start = self.read;
        let (entry, length) = decode(published(&self.shared, start, self.available));
        self.read = start + length as u64;
        Some(entry)
    }
    /// Whether the next record is a register write.
    #[inline(always)]
    fn next_is_write(&self) -> bool {
        self.read != self.available && self.words()[0] as u8 == kind::WRITE
    }
}

/// The entry that starts `words`, which holds the whole entry, and its
/// length in ring words.
#[inline]
fn decode(words: &[u64]) -> (Entry<'_>, usize) {
    let word = words[0];
    let field = (word >> 8) as u32 & 0xff_ffff;
    let value = (word >> 32) as u32;
    let engine = |code: u32| Engine::ALL[(code & 0xff) as usize];
    let payload = &words[1..];
    let record = |record| Entry::Record(record);
    let control = |control| Entry::Control(control);
    let (entry, length) = match word as u8 {
        kind::ENTER_CHANNEL => (record(Record::EnterChannel(ChannelId(payload[0]))), 2),
        kind::CLOSE_CHANNEL => (record(Record::CloseChannel(ChannelId(payload[0]))), 2),
        kind::BUFFER_BEGIN => (record(Record::BufferBegin), 1),
        kind::BUFFER_PARK => (record(Record::BufferPark), 1),
        kind::BUFFER_END => (record(Record::BufferEnd), 1),
        kind::WRITE => {
            let (engine, offset, value) = write_fields(word);
            (
                record(Record::Write {
                    engine,
                    offset,
                    value,
                }),
                1,
            )
        }
        kind::INLINE_DATA => {
            let (words, length) = data(payload, value);
            (
                record(Record::InlineData {
                    engine: engine(field),
                    words,
                }),
                length,
            )
        }
        kind::UNIFORM_DATA => {
            let (words, length) = data(payload, value);
            (record(Record::UniformData(words)), length)
        }
        kind::MACRO_ARGUMENT => (
            record(Record::MacroArgument(MacroArgument {
                address: payload[0],
                value,
                unread: false,
            })),
            2,
        ),
        kind::MACRO_HLE => (
            record(Record::MacroHle {
                target: engine(field),
                index: (field >> 8) as u8,
                kind: KnownMacro::from_code((field >> 16) as u8),
                argument: value,
            }),
            1,
        ),
        kind::MACRO_END => (
            record(Record::MacroEnd {
                target: engine(field),
                index: (field >> 8) as u8,
            }),
            1,
        ),
        kind::SYNCPOINT_INCREMENT => (record(Record::SyncpointIncrement(value)), 1),
        kind::WAIT_ENDED if field == 0 => (record(Record::WaitEnded(None)), 1),
        kind::WAIT_ENDED => (record(Record::WaitEnded(Some(payload[0]))), 2),
        kind::FETCH_SYNC => (record(Record::FetchSync), 1),
        kind::ACQUIRE_SYNC => (record(Record::AcquireSync), 1),
        kind::DMA_SYNC if field == 0 => (record(Record::DmaSync { read: None }), 1),
        kind::DMA_SYNC => (
            record(Record::DmaSync {
                read: Some(MemoryRange::new(payload[0], payload[1])),
            }),
            3,
        ),
        kind::STORE_SYMBOL => (
            record(Record::StoreSymbol {
                word: field as u16,
                symbol: symbol_from_words(value, payload[0]),
            }),
            2,
        ),
        kind::SYMBOLIC_WRITE => (
            record(Record::SymbolicWrite {
                engine: engine(field),
                offset: field >> 8,
                symbol: symbol_from_words(value, payload[0]),
            }),
            2,
        ),
        kind::SEMAPHORE if field == 0 => (
            record(Record::Semaphore(FifoSemaphore::Legacy {
                address: payload[0],
                payload: value,
                operation: payload[1] as u32,
            })),
            3,
        ),
        kind::SEMAPHORE => (
            record(Record::Semaphore(release_record(
                field, payload[0], payload[1],
            ))),
            3,
        ),
        kind::PASS => (control(Control::Pass), 1),
        kind::OPEN_CHANNEL => (control(Control::OpenChannel(ChannelId(payload[0]))), 2),
        kind::PRESENT => (control(Control::Present), 1),
        kind::SHARE_REGISTERS => (control(Control::ShareRegisters), 1),
        kind::READ_COMPUTE_REGISTER => (control(Control::ReadComputeRegister(value)), 1),
        kind::READ_DATA_RAM => (control(Control::ReadDataRam(value as u16)), 1),
        other => unreachable!("record kind {other} is never written"),
    };
    (entry, length)
}

/// The published words of `shared` from the back's read position `read`
/// to its loaded published count `available`, up to the end of the ring.
#[inline(always)]
fn published(shared: &Shared, read: u64, available: u64) -> &[u64] {
    let start = read as usize % CAPACITY;
    let length = ((available - read) as usize).min(CAPACITY - start);
    // SAFETY: the words at and above the back's read position and below the
    // published count it loaded are published to it and not consumed.
    unsafe { shared.published_words(start, length) }
}

/// The engine, byte offset and value of a register write's header word.
#[inline(always)]
fn write_fields(word: u64) -> (Engine, u32, u32) {
    let field = (word >> 8) as u32 & 0xff_ffff;
    (
        Engine::ALL[(field & 0xff) as usize],
        (field >> 8) * 4,
        (word >> 32) as u32,
    )
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.fail();
    }
}

/// `count` data words at the start of `payload`, and the record's length in
/// ring words.
#[inline]
fn data(payload: &[u64], count: u32) -> (CommandWords<'_>, usize) {
    let count = count as usize;
    let length = count.div_ceil(2);
    let words: &[u32] = bytemuck::cast_slice(&payload[..length]);
    (CommandWords::from(&words[..count]), 1 + length)
}

#[cfg(test)]
#[path = "../../tests/unit/native_router_ring.rs"]
mod tests;
