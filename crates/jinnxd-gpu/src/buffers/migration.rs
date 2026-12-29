//! Data copied to a new buffer or backing, with the sync number at which
//! the copy completes.
//! Until then flushes read the source, which the migration keeps alive.
use super::{
    Buffer, BufferCacheError, BufferFlushAction, modified_range_list::BufferModifiedRangeList,
};
use std::sync::{Arc, Mutex, RwLock, Weak};

/// A retained backing range and its flush and disposal actions.
#[derive(Clone)]
pub(crate) struct BufferMigrationSpan {
    address: u64,
    size: u64,
    dispose: Arc<dyn Fn() + Send + Sync>,
    source_range_action: BufferFlushAction,
    source: Option<Arc<BufferMigration>>,
}

impl BufferMigrationSpan {
    pub(crate) fn new(
        buffer: &Buffer,
        dispose: Arc<dyn Fn() + Send + Sync>,
        source_range_action: BufferFlushAction,
        source: Option<Arc<BufferMigration>>,
    ) -> Self {
        Self {
            address: buffer.address(),
            size: buffer.size(),
            dispose,
            source_range_action,
            source,
        }
    }

    fn overlaps(&self, offset: u64, size: u64) -> bool {
        let end = offset + size;
        !(end <= self.address || offset >= self.address + self.size)
    }

    /// The source's flush of the range, clamped to the source buffer.
    fn range_action_with_migration(
        &self,
        offset: u64,
        size: u64,
        sync_number: u64,
    ) -> Result<(), BufferCacheError> {
        let end = (offset + size).min(self.address + self.size);
        let offset = offset.max(self.address);
        let size = end - offset;
        match &self.source {
            Some(source) => source.range_action_with_migration(
                offset,
                size,
                sync_number,
                &self.source_range_action,
            ),
            None => (self.source_range_action)(offset, size, sync_number),
        }
    }
}

/// Backing ranges retained until a copy completes at `sync_number`.
pub(crate) struct BufferMigration {
    /// Ordered by address; replaced whole when a span is added.
    spans: Mutex<Arc<[BufferMigrationSpan]>>,
    destination: Weak<BufferModifiedRangeList>,
    sync_number: u64,
    /// Set by disposal before it releases the retained backings. Flushes
    /// traversing the spans hold it shared, so disposal waits for them; a
    /// flush that finds it set reads the destination, which holds the copy
    /// once the migration's sync completed.
    disposed: RwLock<bool>,
}

impl BufferMigration {
    pub(crate) fn new(
        spans: Vec<BufferMigrationSpan>,
        destination: Weak<BufferModifiedRangeList>,
        sync_number: u64,
    ) -> Self {
        Self {
            spans: Mutex::new(spans.into()),
            destination,
            sync_number,
            disposed: RwLock::new(false),
        }
    }

    pub(crate) fn sync_number(&self) -> u64 {
        self.sync_number
    }

    pub(crate) fn add_span_to_end(&self, span: BufferMigrationSpan) {
        let mut spans = self.spans.lock().unwrap();
        let mut extended = spans.to_vec();
        extended.push(span);
        *spans = extended.into();
    }

    /// Uses `action` for syncs at or after the migration and after its
    /// disposal; earlier syncs flush each span from its retained backing.
    pub(crate) fn range_action_with_migration(
        &self,
        offset: u64,
        size: u64,
        sync_number: u64,
        action: &BufferFlushAction,
    ) -> Result<(), BufferCacheError> {
        if sync_number.wrapping_sub(self.sync_number) as i64 >= 0 {
            return action(offset, size, sync_number);
        }
        // A flush passes the sync of the data it reads, which can precede a
        // migration already disposed; a nested migration also keeps its
        // disposed source.
        let disposed = self.disposed.read().unwrap();
        if *disposed {
            drop(disposed);
            return action(offset, size, sync_number);
        }
        let spans = self.spans.lock().unwrap().clone();
        let mut previous = offset;
        let end = offset + size;
        for span in spans.iter().filter(|span| span.overlaps(offset, size)) {
            if span.address > previous {
                // A gap no span covers flushes from the destination.
                action(previous, span.address - previous, sync_number)?;
            }
            span.range_action_with_migration(offset, size, sync_number)?;
            previous = span.address + span.size;
        }
        if end > previous {
            action(previous, end - previous, sync_number)?;
        }
        Ok(())
    }

    /// Detaches a completed migration from its destination and releases
    /// the retained backings after active flushes finish.
    pub(crate) fn dispose(&self) {
        *self.disposed.write().unwrap() = true;
        if let Some(destination) = self.destination.upgrade() {
            destination.remove_migration(self);
        }
        // Spans added until the detachment are released with the others.
        let spans = self.spans.lock().unwrap().clone();
        for span in spans.iter() {
            (span.dispose)();
        }
    }
}
