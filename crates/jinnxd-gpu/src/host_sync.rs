use crate::{BufferCacheError, ThreedError, buffers::Buffer};
use jinnxd_vulkan::{
    GpuQueue,
    gal::{GalProducer, SyncSubmission},
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
};

/// Host-sync modifiers, independent of guest syncpoint identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSyncFlags(u8);
impl HostSyncFlags {
    pub const NONE: Self = Self(0);
    pub const SYNCPOINT: Self = Self(1);
    pub const STRICT: Self = Self(2);
    pub const FORCE: Self = Self(4);
    /// The recording that holds the work before the sync stays open, with
    /// later work ordered after it, until something waits for the sync or
    /// the host GPU has nothing else of its queue to run
    /// (`SyncSubmission::DeferredInOrder`). `STRICT` takes precedence.
    pub(crate) const ORDERED: Self = Self(8);
    /// The recording that holds the work before the sync is submitted at
    /// the sync only if it holds the query copy of a counter report
    /// (`SyncSubmission::DeferredUnlessReports`). `STRICT` and `ORDERED`
    /// take precedence.
    const REPORTS: Self = Self(16);
    pub const STRICT_SYNCPOINT: Self = Self(3);
    pub(crate) const ORDERED_SYNCPOINT: Self = Self(9);
    /// The sync after a signal held behind counter reports: it publishes
    /// the work before the signal and has the reports' query copies submitted.
    pub(crate) const HELD_SIGNAL: Self = Self(Self::FORCE.0 | Self::REPORTS.0);

    /// When the renderer submits the recording that holds the work before
    /// a sync with these flags.
    fn submission(self) -> SyncSubmission {
        if self.contains(Self::STRICT) {
            SyncSubmission::Immediate
        } else if self.contains(Self::ORDERED) {
            SyncSubmission::DeferredInOrder
        } else if self.contains(Self::REPORTS) {
            SyncSubmission::DeferredUnlessReports
        } else {
            SyncSubmission::Deferred
        }
    }

    pub(crate) fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}
impl std::ops::BitOr for HostSyncFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Work run around each host sync the GPU thread creates. A true post-action
/// result removes the handler; pre-actions can remove handlers registered for
/// every sync. Pre-actions reach the GPU thread's buffer caches through
/// `context`; both phases publish through its producer.
///
/// # Safety
/// A handler must permit transfer with the executor's whole owner graph and
/// later method calls on its destination thread. Query-capable aliases must
/// remain in that graph; retained shared aliases must not expose owner-only
/// operations. Its fields and destructor must also permit destruction on any
/// thread, including a shared buffer projection's final-reference release.
/// Handler methods run only through the exclusive GPU owner's registry.
pub(crate) unsafe trait SyncActionHandler {
    fn sync_pre_action(
        &self,
        syncpoint: bool,
        context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError>;
    fn sync_action(
        self: Arc<Self>,
        syncpoint: bool,
        context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError>;
}

/// Resources available to host-sync actions on the GPU thread: buffer caches
/// for backing changes, texture caches for scale blacklisting, and the
/// renderer's producer.
pub(crate) trait SyncContext {
    fn buffer_backing_changed(&mut self, buffer: &Buffer) -> Result<(), BufferCacheError>;
    /// The texture cache of the process whose textures `context` serves.
    fn texture_cache(
        &mut self,
        context: &crate::image::TextureContext,
    ) -> Option<&mut crate::TextureCache>;
    fn gal(&mut self) -> &mut GalProducer;
}

/// A failed sync action of a texture or buffer handler.
#[derive(Debug)]
pub(crate) enum SyncActionError {
    Texture(crate::TextureCacheError),
    Buffer(crate::BufferCacheError),
}
impl std::fmt::Display for SyncActionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Texture(error) => error.fmt(f),
            Self::Buffer(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for SyncActionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Texture(error) => Some(error),
            Self::Buffer(error) => Some(error),
        }
    }
}
impl From<crate::TextureCacheError> for SyncActionError {
    fn from(error: crate::TextureCacheError) -> Self {
        Self::Texture(error)
    }
}
impl From<crate::BufferCacheError> for SyncActionError {
    fn from(error: crate::BufferCacheError) -> Self {
        Self::Buffer(error)
    }
}

struct SyncList<T> {
    entries: Vec<T>,
    spare: Vec<T>,
}
impl<T> Default for SyncList<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            spare: Vec::new(),
        }
    }
}
impl<T> SyncList<T> {
    fn take(&mut self) -> Vec<T> {
        std::mem::replace(&mut self.entries, std::mem::take(&mut self.spare))
    }

    fn restore(&mut self, mut entries: Vec<T>) {
        entries.append(&mut self.entries);
        self.spare = std::mem::replace(&mut self.entries, entries);
    }
}
#[derive(Clone, Copy)]
enum SyncActionKind {
    Ordinary,
    Syncpoint,
}
#[derive(Default)]
struct SyncActions {
    actions: SyncList<Arc<dyn SyncActionHandler>>,
    syncpoint_actions: SyncList<Arc<dyn SyncActionHandler>>,
}
impl SyncActions {
    fn list(&mut self, kind: SyncActionKind) -> &mut SyncList<Arc<dyn SyncActionHandler>> {
        match kind {
            SyncActionKind::Ordinary => &mut self.actions,
            SyncActionKind::Syncpoint => &mut self.syncpoint_actions,
        }
    }
}

/// The sync counters and migrations that flush threads may reach.
#[derive(Default)]
pub(crate) struct SyncState {
    sync_number: AtomicU64,
    /// Whether the channel whose records the back applies runs on the
    /// compute queue; the ranges its work modifies record its queue. Only
    /// the back reads and writes it, but the state is shared with flush
    /// threads.
    compute_channel: AtomicBool,
    modified_sequence: AtomicI64,
    pending_sync: std::sync::atomic::AtomicBool,
    buffer_migrations: Mutex<SyncList<Arc<crate::buffers::BufferMigration>>>,
}

/// The GPU owner's interleaved buffer and texture sync actions.
///
/// The registry is not Sync. Its private action borrows finish before a
/// handler or destructor runs, so registrations from actions append safely.
/// Only the exclusive executor operation can run a sync; shared resource
/// callbacks retain SyncState, which cannot reach this owner view.
#[derive(Default)]
pub(crate) struct SyncRegistry {
    shared: Arc<SyncState>,
    actions: std::cell::UnsafeCell<SyncActions>,
}
impl SyncRegistry {
    pub(crate) fn shared(&self) -> &Arc<SyncState> {
        &self.shared
    }
    fn actions<R>(&self, access: impl FnOnce(&mut SyncActions) -> R) -> R {
        // SAFETY: this owner-only helper never lends actions to a handler
        // or destructor; each private caller ends the borrow before callbacks.
        access(unsafe { &mut *self.actions.get() })
    }
}
impl SyncState {
    /// The back entered a channel of `queue`.
    pub(crate) fn enter_channel_queue(&self, queue: GpuQueue) {
        self.compute_channel
            .store(queue == GpuQueue::Compute, Ordering::Relaxed);
    }
    /// The queue of the channel whose records the back applies.
    pub(crate) fn channel_queue(&self) -> GpuQueue {
        if self.compute_channel.load(Ordering::Relaxed) {
            GpuQueue::Compute
        } else {
            GpuQueue::Graphics
        }
    }
    /// The number of the next host sync to be created.
    pub(crate) fn sync_number(&self) -> u64 {
        self.sync_number.load(Ordering::Acquire)
    }

    pub(crate) fn next_modified_sequence(&self) -> i64 {
        self.modified_sequence.fetch_add(1, Ordering::AcqRel)
    }

    /// Retains a buffer migration until the renderer completes its sync.
    pub(crate) fn register_buffer_migration(
        &self,
        migration: Arc<crate::buffers::BufferMigration>,
    ) {
        self.buffer_migrations
            .lock()
            .unwrap()
            .entries
            .push(migration);
        self.pending_sync.store(true, Ordering::Release);
    }

    /// Disposes migrations whose copy completed by `current_sync`.
    fn dispose_buffer_migrations(&self, current_sync: u64) {
        let mut migrations = self.buffer_migrations.lock().unwrap().take();
        migrations.retain(|migration| {
            let complete = current_sync.wrapping_sub(migration.sync_number()) as i64 >= 0;
            if complete {
                migration.dispose();
            }
            !complete
        });
        self.buffer_migrations.lock().unwrap().restore(migrations);
    }

    fn has_buffer_migrations(&self) -> bool {
        !self.buffer_migrations.lock().unwrap().entries.is_empty()
    }
}
impl SyncRegistry {
    pub(crate) fn register_sync_action(
        &self,
        action: Arc<dyn SyncActionHandler>,
        syncpoint_only: bool,
    ) {
        self.actions(|actions| {
            if syncpoint_only {
                actions.syncpoint_actions.entries.push(action);
            } else {
                actions.actions.entries.push(action);
            }
        });
        if !syncpoint_only {
            self.shared.pending_sync.store(true, Ordering::Release);
        }
    }

    /// Whether the flags or pending actions require a host sync.
    fn needed(&self, flags: HostSyncFlags) -> bool {
        flags.contains(HostSyncFlags::FORCE)
            || self.shared.pending_sync.load(Ordering::Acquire)
            || flags.contains(HostSyncFlags::SYNCPOINT)
                && self.actions(|actions| !actions.syncpoint_actions.entries.is_empty())
    }

    /// Runs the pre-actions of the sync about to be created.
    fn pre_actions(
        &self,
        syncpoint: bool,
        context: &mut dyn SyncContext,
    ) -> Result<(), SyncActionError> {
        self.run_actions(SyncActionKind::Ordinary, |action| {
            action.sync_pre_action(syncpoint, context)
        })?;
        self.run_actions(SyncActionKind::Syncpoint, |action| {
            action.sync_pre_action(syncpoint, context).map(|_| false)
        })
    }

    /// Runs the handlers of `kind` in order, removing those whose action
    /// returns true. Handlers registered meanwhile run in the same pass.
    /// Errors propagate to the executor.
    fn run_actions(
        &self,
        kind: SyncActionKind,
        mut run: impl FnMut(&Arc<dyn SyncActionHandler>) -> Result<bool, SyncActionError>,
    ) -> Result<(), SyncActionError> {
        let mut entries = self.actions(|actions| actions.list(kind).take());
        let mut start = 0;
        loop {
            let mut result = Ok(());
            for completed in entries.extract_if(start.., |action| {
                result.is_ok()
                    && run(action).unwrap_or_else(|error| {
                        result = Err(error);
                        false
                    })
            }) {
                drop(completed);
            }
            result?;
            let complete = self.actions(|actions| {
                let list = actions.list(kind);
                if list.entries.is_empty() {
                    list.restore(std::mem::take(&mut entries));
                    true
                } else {
                    start = entries.len();
                    entries.append(&mut list.entries);
                    false
                }
            });
            if complete {
                return Ok(());
            }
        }
    }

    /// Records that the renderer was asked to create sync `sync_number()`.
    pub(crate) fn advance(&self) {
        self.shared.sync_number.fetch_add(1, Ordering::AcqRel);
    }

    /// Runs the actions of the sync just created and clears the pending flag.
    fn post_actions(
        &self,
        syncpoint: bool,
        context: &mut dyn SyncContext,
    ) -> Result<(), SyncActionError> {
        self.run_actions(SyncActionKind::Ordinary, |action| {
            action.clone().sync_action(syncpoint, context)
        })?;
        self.run_actions(SyncActionKind::Syncpoint, |action| {
            action.clone().sync_action(syncpoint, context)
        })?;
        self.shared.pending_sync.store(false, Ordering::Release);
        Ok(())
    }
    /// Disposes buffer migrations whose copy the renderer completed.
    fn dispose_completed_migrations(
        &self,
        renderer: &jinnxd_vulkan::gal::ThreadedRenderer,
    ) -> Result<(), ThreedError> {
        if self.shared.has_buffer_migrations() {
            let current = renderer.get_current_sync().map_err(ThreedError::backend)?;
            self.shared.dispose_buffer_migrations(current);
        }
        Ok(())
    }

    /// Releases pending handlers and retained backing after process caches retire.
    pub(crate) fn dispose(&self) {
        let pending = self.actions(std::mem::take);
        let migrations = self.shared.buffer_migrations.lock().unwrap().take();
        for migration in &migrations {
            migration.dispose();
        }
        drop(pending);
    }
}

/// Disposes completed buffer migrations. When the flags or the
/// registered actions need one, the pre-actions run (applying buffer backing
/// changes in `context`'s caches), the renderer creates the sync and the
/// post-actions run. Returns the number of the created sync.
pub(crate) fn create_host_sync_if_needed(
    registry: &SyncRegistry,
    context: &mut dyn SyncContext,
    flags: HostSyncFlags,
) -> Result<Option<u64>, ThreedError> {
    registry.dispose_completed_migrations(context.gal())?;
    if !registry.needed(flags) {
        return Ok(None);
    }
    let syncpoint = flags.contains(HostSyncFlags::SYNCPOINT);
    registry
        .pre_actions(syncpoint, context)
        .map_err(ThreedError::backend)?;
    let marker = registry.shared.sync_number();
    context
        .gal()
        .create_sync(marker, flags.submission())
        .map_err(ThreedError::backend)?;
    registry.advance();
    registry
        .post_actions(syncpoint, context)
        .map_err(ThreedError::backend)?;
    Ok(Some(marker))
}

#[cfg(test)]
mod tests;
