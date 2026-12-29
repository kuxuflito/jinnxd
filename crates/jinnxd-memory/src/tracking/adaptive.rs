use super::{owner::RegionQuery, region::RegionHandle};
use crate::GuestMemoryError;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};

const QUICK_REWRITE_MS: u64 = 50;
const QUICK_REWRITES: u8 = 3;
const IDLE_MS: u64 = 1000;
const MAX_IDLE_MS: u64 = 16000;
const CHECKS_FOR_INFREQUENT: i32 = 3;
const VOLATILE_THRESHOLD: u8 = 5;

/// Milliseconds of the coarse monotonic clock.
fn tick_count() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid output, and the coarse monotonic clock
        // exists on every supported kernel.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_COARSE, &mut time) };
        time.tv_sec as u64 * 1000 + time.tv_nsec as u64 / 1_000_000
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: `GetTickCount64` has no preconditions.
        unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() }
    }
}

/// A region's volatility and adaptive tracking policy. The counts and flags
/// change on the threads that write, reprotect or unmap the region; the
/// memory copy is the tracker owner's.
pub(super) struct Adaptive {
    /// Whether the region uses the adaptive policy at all.
    enabled: bool,
    /// The region changes too often to protect; the owner compares its copy
    /// instead.
    pub(super) volatile: AtomicBool,
    protected_at: AtomicU64,
    quick_rewrites: AtomicU8,
    /// Bumped whenever the owner's copy may no longer match the bytes it
    /// last uploaded; an owner copy of another version is stale.
    pub(super) version: AtomicU64,
    /// Set on another thread to make the owner drop its copy at its next
    /// check.
    discarded: AtomicBool,
    /// Checks since the last change, lowered by each reprotection that finds
    /// no change.
    checks: AtomicI32,
    /// Consecutive frequent changes; at the threshold the region turns
    /// volatile.
    frequent: AtomicU8,
}

/// The owner's copy of the region and its bookkeeping: the policy version it
/// was taken at, its last change, the idle time before demotion, and whether
/// it was demoted.
pub(super) struct Shadow {
    bytes: Vec<u8>,
    version: u64,
    last_change: u64,
    idle_ms: u64,
    demoted: bool,
}

/// What a check of a volatile region against the owner's copy found.
enum Check {
    Unchanged,
    /// Changed or not comparable; the copy is taken again.
    Changed,
    /// The region is unmapped or its memory cannot be read.
    Unreadable,
}

impl Adaptive {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            volatile: AtomicBool::new(false),
            protected_at: AtomicU64::new(0),
            quick_rewrites: AtomicU8::new(0),
            version: AtomicU64::new(0),
            discarded: AtomicBool::new(false),
            checks: AtomicI32::new(0),
            frequent: AtomicU8::new(0),
        }
    }

    // A pre-action write does not contribute to quick-rewrite promotion.
    pub(super) fn note_rewrite(&self) {
        if !self.enabled || self.volatile.load(Ordering::Acquire) {
            return;
        }
        let protected = self.protected_at.load(Ordering::Acquire);
        if protected == 0 || tick_count().saturating_sub(protected) > QUICK_REWRITE_MS {
            self.quick_rewrites.store(0, Ordering::Release);
        } else if self.quick_rewrites.fetch_add(1, Ordering::AcqRel) + 1 >= QUICK_REWRITES {
            self.volatile.store(true, Ordering::Release);
        }
    }

    pub(super) fn protected(&self) {
        if self.enabled {
            self.protected_at.store(tick_count(), Ordering::Release);
        }
    }

    /// Counts a dirty-or-volatile check.
    pub(super) fn checked(&self) {
        let checks = self.checks.load(Ordering::Relaxed);
        self.checks
            .store(checks.saturating_add(1), Ordering::Relaxed);
    }

    /// The check count rule on reprotection: frequent consecutive changes
    /// make the region volatile.
    pub(super) fn reprotected_consecutive(
        &self,
        changed: bool,
        consecutive: bool,
        pending_action: bool,
    ) {
        let checks = self.checks.load(Ordering::Relaxed);
        if !changed {
            self.checks
                .store(checks.saturating_sub(1), Ordering::Relaxed);
            return;
        }
        if consecutive || (checks > 0 && checks < CHECKS_FOR_INFREQUENT) {
            let frequent = self.frequent.load(Ordering::Relaxed).saturating_add(1);
            self.frequent.store(frequent, Ordering::Relaxed);
            if frequent >= VOLATILE_THRESHOLD && !pending_action {
                self.volatile.store(true, Ordering::Release);
                return;
            }
        } else {
            self.frequent.store(0, Ordering::Relaxed);
        }
        self.checks.store(0, Ordering::Relaxed);
    }

    /// Ends volatility and tells the owner to drop its copy.
    pub(super) fn clear(&self) {
        self.reset();
        self.discarded.store(true, Ordering::Release);
        self.frequent.store(0, Ordering::Relaxed);
    }

    pub(super) fn reset(&self) {
        self.volatile.store(false, Ordering::Release);
        self.protected_at.store(0, Ordering::Release);
        self.quick_rewrites.store(0, Ordering::Release);
        self.version.fetch_add(1, Ordering::AcqRel);
    }
}

impl Shadow {
    pub(super) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            version: 0,
            last_change: 0,
            idle_ms: IDLE_MS,
            demoted: false,
        }
    }

    fn promoted(&mut self, now: u64) {
        if self.demoted {
            self.idle_ms = (self.idle_ms * 2).min(MAX_IDLE_MS);
            self.demoted = false;
        }
        self.last_change = now;
    }
}

impl RegionQuery {
    /// Whether a volatile region is unchanged since the owner's copy, so its
    /// synchronization can be skipped. Borrows the synchronizing owner's
    /// comparison state exclusively.
    pub fn try_skip_unchanged(&mut self) -> Result<bool, GuestMemoryError> {
        self.handle.skip_unchanged(&*self.memory, &mut self.shadow)
    }
}

impl RegionHandle {
    pub(super) fn skip_unchanged(
        &self,
        memory: &dyn super::UntrackedMemory,
        shadow: &mut Shadow,
    ) -> Result<bool, GuestMemoryError> {
        let policy = &self.inner.adaptive;
        if !policy.enabled || !policy.volatile.load(Ordering::Acquire) {
            return Ok(false);
        }
        Ok(matches!(
            self.check_volatile(memory, shadow)?,
            Check::Unchanged
        ))
    }

    /// Compares a volatile region with the owner's copy and takes the copy again when it
    /// changed. A region unchanged for the idle time is demoted: it is protected first, then
    /// compared again, so earlier writes are observed and later writes fault and create fresh
    /// dirty debt.
    fn check_volatile(
        &self,
        memory: &dyn super::UntrackedMemory,
        shadow: &mut Shadow,
    ) -> Result<Check, GuestMemoryError> {
        let policy = &self.inner.adaptive;
        if policy.discarded.load(Ordering::Acquire) {
            policy.discarded.store(false, Ordering::Relaxed);
            shadow.bytes = Vec::new();
        }
        if self.unmapped() {
            shadow.bytes.clear();
            return Ok(Check::Unreadable);
        }
        let now = tick_count();
        let version = policy.version.load(Ordering::Acquire);
        if shadow.bytes.is_empty() {
            shadow.promoted(now);
        } else if shadow.version == version {
            match memory.matches_untracked(self.real_address(), &shadow.bytes) {
                Ok(true) if now.saturating_sub(shadow.last_change) >= shadow.idle_ms => {
                    let expected = std::mem::take(&mut shadow.bytes);
                    return self.demote(memory, shadow, &expected);
                }
                Ok(true) => return Ok(Check::Unchanged),
                Ok(false) => {}
                Err(error) => {
                    shadow.bytes.clear();
                    return unreadable_or(error);
                }
            }
        }
        if shadow.bytes.is_empty() {
            shadow
                .bytes
                .try_reserve_exact(self.real_size() as usize)
                .map_err(GuestMemoryError::Allocation)?;
            shadow.bytes.resize(self.real_size() as usize, 0);
        }
        if let Err(error) = memory.read_untracked(self.real_address(), &mut shadow.bytes) {
            shadow.bytes.clear();
            return unreadable_or(error);
        }
        shadow.version = version;
        shadow.last_change = now;
        Ok(Check::Changed)
    }

    /// Demotes the region after an idle time: it is protected first, then compared with
    /// `expected`, the copy it was unchanged against.
    fn demote(
        &self,
        memory: &dyn super::UntrackedMemory,
        shadow: &mut Shadow,
        expected: &[u8],
    ) -> Result<Check, GuestMemoryError> {
        let policy = &self.inner.adaptive;
        policy.frequent.store(0, Ordering::Relaxed);
        policy.reset();
        self.reprotect(false)?;
        shadow.demoted = true;
        match memory.matches_untracked(self.real_address(), expected) {
            Ok(true) => Ok(Check::Unchanged),
            Ok(false) => Ok(Check::Changed),
            Err(error) => {
                if !is_mapping_failure(&error) {
                    self.force_dirty();
                }
                unreadable_or(error)
            }
        }
    }
}

/// `Check::Unreadable` for a mapping failure, which a later mapping resolves; the error
/// otherwise.
fn unreadable_or(error: GuestMemoryError) -> Result<Check, GuestMemoryError> {
    if is_mapping_failure(&error) {
        Ok(Check::Unreadable)
    } else {
        Err(error)
    }
}

fn is_mapping_failure(error: &GuestMemoryError) -> bool {
    matches!(
        error,
        GuestMemoryError::Unmapped { .. } | GuestMemoryError::OutOfRange
    )
}

#[cfg(test)]
#[path = "adaptive_tests.rs"]
mod tests;
