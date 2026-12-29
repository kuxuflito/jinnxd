/// The descriptor fields used by FIFO submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub address: u64,
    pub word_count: u32,
    pub wait: bool,
    /// The submit caller snapshots with memory flushing before enqueueing.
    /// Otherwise the dispatch caller fetches later, under its flush policy.
    pub snapshot_now: bool,
}

pub(crate) fn decode_entry(word: u64, before_wait: &mut bool) -> Entry {
    let low = word as u32;
    let high = (word >> 32) as u32;
    let wait = high >> 31 != 0;
    if wait {
        *before_wait = false;
    }
    Entry {
        address: u64::from(low & !3) | (u64::from(high & 0xff) << 32),
        word_count: (high >> 10) & 0x1fffff,
        wait,
        snapshot_now: *before_wait,
    }
}
