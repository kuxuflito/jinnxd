//! GPU writes that reach guest memory through the import after a chunk took over its pages.
//!
//! A chunk that arrives copies the import in command order, so it holds the bytes of every GPU
//! write recorded before it. Guest memory holds them only once those writes have run. A page
//! they write that is read before then gives older bytes: an upload would put them over the
//! GPU's in the chunk, and a snapshot would take the GPU's bytes, landing later, for a CPU write.
use crate::pools::waiting::{holds_byte_of, merge};
use jinnxd_gpu::HostDriverError;
use jinnxd_memory::{PAGE_BITS, PAGE_SIZE};
use jinnxd_vulkan::driver::{DriverRecorder, Parts};
use std::{ops::Range, sync::Arc};

/// The GPU writes through the import that had not finished when a chunk arrived.
pub(super) struct ImportWrites {
    /// The epoch of the arrival's copy, which follows every write. The arrival ends it, so it
    /// is handed over before anything reads the chunk's pages.
    epoch: u64,
    /// The guest ranges they write, sorted and merged.
    spans: Vec<Range<u64>>,
}

impl ImportWrites {
    /// The writes over `spans`, recorded through `epoch`; none when `spans` is empty.
    pub(super) fn new(epoch: u64, mut spans: Vec<Range<u64>>) -> Option<Arc<Self>> {
        if spans.is_empty() {
            return None;
        }
        merge(&mut spans);
        Some(Arc::new(Self { epoch, spans }))
    }

    /// Whether a write covers a byte of page `page` of the chunk at `guest_start`.
    pub(super) fn touch(&self, guest_start: u64, page: usize) -> bool {
        let start = guest_start + ((page as u64) << PAGE_BITS);
        holds_byte_of(&self.spans, &(start..start + PAGE_SIZE))
    }

    /// Whether guest memory is known to hold the writes.
    fn finished(&self, parts: &Parts) -> bool {
        parts.completed() >= self.epoch
    }

    /// Waits until guest memory holds the writes, or the game's stop left them out.
    pub(super) fn wait(&self, parts: &Parts) -> Result<(), HostDriverError> {
        match parts.wait(self.epoch) {
            Ok(()) | Err(jinnxd_vulkan::Error::Stopped) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }
}

/// Makes guest memory hold the GPU's bytes of `pages` of the chunk at `guest_start` before the
/// pages are read for an upload: waits for `import_writes` when they cover one, and forgets
/// them once they finished.
pub(super) fn finish_before_upload(
    import_writes: &mut Option<Arc<ImportWrites>>,
    guest_start: u64,
    pages: &[usize],
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let Some(writes) = import_writes else {
        return Ok(());
    };
    if !writes.finished(recorder.parts()) {
        if !pages.iter().any(|&page| writes.touch(guest_start, page)) {
            return Ok(());
        }
        // The recorder thread works on the open epoch during the wait.
        recorder.publish();
        writes.wait(recorder.parts())?;
    }
    *import_writes = None;
    Ok(())
}
