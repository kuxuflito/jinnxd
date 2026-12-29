use std::sync::{
    Arc,
    atomic::{AtomicI32, AtomicU64, Ordering},
};

// Precise callbacks only touch these atomics. They cannot acquire pool or
// process locks while a borrowed device access holds process policy.
pub(crate) struct PoolSequence {
    context: Arc<AtomicI32>,
    // Pool sequence and modified offset change together on a precise write.
    state: AtomicU64,
    modified: AtomicI32,
}
impl PoolSequence {
    pub(crate) fn new(context: Arc<AtomicI32>) -> Self {
        Self {
            context,
            state: AtomicU64::new(0),
            modified: AtomicI32::new(0),
        }
    }
    pub(crate) fn context(&self) -> i32 {
        self.context.load(Ordering::Acquire)
    }
    pub(crate) fn modified(&self) -> i32 {
        self.modified.load(Ordering::Acquire)
    }
    fn unpack(value: u64) -> (i32, i32) {
        (value as u32 as i32, (value >> 32) as u32 as i32)
    }
    fn pack(sequence: i32, offset: i32) -> u64 {
        u64::from(sequence as u32) | (u64::from(offset as u32) << 32)
    }
    pub(crate) fn sequence(&self) -> i32 {
        Self::unpack(self.state.load(Ordering::Acquire)).0
    }
    pub(crate) fn assign(&self, sequence: i32) {
        self.state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                Some(Self::pack(sequence, Self::unpack(old).1))
            })
            .unwrap();
    }
    pub(crate) fn publish_modified(&self) {
        let (sequence, offset) = Self::unpack(self.state.load(Ordering::Acquire));
        self.modified
            .store(sequence.wrapping_add(offset), Ordering::Release);
    }
    pub(crate) fn precise_write(&self) {
        let context = self.context.load(Ordering::Acquire);
        let _ = self
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                let (sequence, offset) = Self::unpack(old);
                if sequence != context {
                    return None;
                }
                let offset =
                    if self.modified.load(Ordering::Acquire) == sequence.wrapping_add(offset) {
                        offset.wrapping_add(1)
                    } else {
                        offset
                    };
                Some(Self::pack(sequence.wrapping_sub(1), offset))
            });
    }
}
