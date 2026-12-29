use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering},
};

pub(super) struct Bitmap {
    pub words: Box<[AtomicU64]>,
    pub dirty: AtomicBool,
    pub summary: OnceLock<Arc<AtomicBool>>,
    /// Where the group posts its key when a handle reports a write while it is not posted.
    notice: OnceLock<(Arc<DirtyNotices>, u64)>,
    /// Whether the group's key waits in its notices since the owner last took them.
    posted: AtomicBool,
}
impl Bitmap {
    pub fn new(bits: usize) -> Arc<Self> {
        Arc::new(Self {
            words: (0..bits.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            dirty: AtomicBool::new(true),
            summary: OnceLock::new(),
            notice: OnceLock::new(),
            posted: AtomicBool::new(false),
        })
    }
    pub(super) fn attach_summary(&self, summary: Arc<AtomicBool>) {
        if self.dirty.load(Ordering::Acquire) {
            summary.store(true, Ordering::Release);
        }
        let attached = self.summary.get_or_init(|| summary.clone());
        debug_assert!(Arc::ptr_eq(attached, &summary), "one summary per bitmap");
    }
    pub(super) fn attach_notice(&self, notices: Arc<DirtyNotices>, key: u64) {
        let attached = self.notice.get_or_init(|| (notices, key));
        debug_assert_eq!(attached.1, key, "one notice per bitmap");
        if self.dirty.load(Ordering::Acquire) {
            self.post();
        }
    }
    /// Posts the group's key unless it waits already.
    pub(super) fn post(&self) {
        if let Some((notices, key)) = self.notice.get()
            && !self.posted.swap(true, Ordering::AcqRel)
        {
            notices.post(*key);
        }
    }
    /// Lets the next write post the group's key again; the owner calls it as it takes the key.
    pub(super) fn rearm_notice(&self) {
        self.posted.store(false, Ordering::Release);
    }
    /// Reports a write of the group to its summary and notices.
    pub(super) fn signal(&self) {
        self.dirty.store(true, Ordering::Release);
        if let Some(summary) = self.summary.get() {
            summary.store(true, Ordering::Release);
        }
        self.post();
    }
}

/// The keys of tracked groups with writes reported since their owner last took them: each
/// group posts once until the owner takes its key, so a pass without new writes costs one load.
/// It is shared because guest threads post from their write faults while the owner's thread
/// takes the keys.
#[derive(Default)]
pub struct DirtyNotices {
    any: AtomicBool,
    keys: Mutex<Vec<u64>>,
}
impl DirtyNotices {
    fn post(&self, key: u64) {
        self.keys.lock().unwrap().push(key);
        self.any.store(true, Ordering::Release);
    }
    /// Moves the posted keys into `keys`, which it clears first; false when none was posted.
    /// The owner rearms each taken group before it reads the group's writes, so that a write
    /// after that read posts again.
    pub fn take(&self, keys: &mut Vec<u64>) -> bool {
        keys.clear();
        if !self.any.load(Ordering::Acquire) {
            return false;
        }
        self.any.store(false, Ordering::Release);
        std::mem::swap(&mut *self.keys.lock().unwrap(), keys);
        true
    }
}

struct Bit {
    bitmap: Arc<Bitmap>,
    index: usize,
}
impl Bit {
    fn load(&self, order: Ordering) -> bool {
        self.bitmap.words[self.index / 64].load(order) & (1 << (self.index % 64)) != 0
    }
    /// Sets the bit and returns whether it was set.
    fn raise(&self, order: Ordering) -> bool {
        let mask = 1 << (self.index % 64);
        self.bitmap.words[self.index / 64].fetch_or(mask, order) & mask != 0
    }
    fn store(&self, value: bool, order: Ordering) {
        let mask = 1 << (self.index % 64);
        if value {
            self.raise(order);
        } else {
            self.bitmap.words[self.index / 64].fetch_and(!mask, order);
        }
    }
}

/// The initial binding lives inside its region. Only inheritance allocates a
/// replacement; published replacements remain owned through concurrent reads.
pub(super) struct DirtyFlag {
    initial: Bit,
    current: AtomicPtr<Bit>,
    #[expect(
        clippy::vec_box,
        reason = "published pointers target stable Box allocations across vector growth"
    )]
    inherited: Mutex<Vec<Box<Bit>>>,
}
impl DirtyFlag {
    pub fn new(bitmap: Arc<Bitmap>, index: usize, value: bool) -> Self {
        let initial = Bit { bitmap, index };
        initial.store(value, Ordering::Relaxed);
        Self {
            initial,
            current: AtomicPtr::new(std::ptr::null_mut()),
            inherited: Mutex::new(Vec::new()),
        }
    }
    fn bit(&self) -> &Bit {
        let current = self.current.load(Ordering::Acquire);
        if current.is_null() {
            &self.initial
        } else {
            // SAFETY: every published inherited binding stays owned until this
            // flag drops; callers retain its region throughout the read.
            unsafe { &*current }
        }
    }
    pub fn load(&self, order: Ordering) -> bool {
        self.bit().load(order)
    }
    pub fn store(&self, value: bool, order: Ordering) {
        self.bit().store(value, order);
    }
    /// Sets the flag and returns whether it was set, in one step: an owner that clears the flag
    /// meanwhile either makes this return false or leaves the flag clear.
    pub(super) fn raise(&self, order: Ordering) -> bool {
        self.bit().raise(order)
    }
    pub fn signal_parent(&self) {
        self.bit().bitmap.signal();
    }
    pub fn bind(&self, bitmap: Arc<Bitmap>, index: usize) {
        let mut inherited = self.inherited.lock().unwrap();
        let previous = self.bit();
        let mut next = Box::new(Bit { bitmap, index });
        next.store(previous.load(Ordering::Acquire), Ordering::Release);
        let pointer = &mut *next as *mut Bit;
        inherited.push(next);
        self.current.store(pointer, Ordering::Release);
        if previous.load(Ordering::Acquire) {
            self.store(true, Ordering::Release);
        }
    }
}
