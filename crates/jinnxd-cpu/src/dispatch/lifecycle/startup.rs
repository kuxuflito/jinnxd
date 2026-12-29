//! Startup proof, indexed loading and temporary profile compilation.
mod translations;
use super::*;
use crate::dispatch::{
    call_flags, load_state::DiskCacheLoadState, persistence_session::PersistentPaths, persistent,
};
/// How the first guest thread continues after the startup sequence.
pub(super) enum Startup {
    Execute,
    /// The thread ran the precompile pass and its context is stopped.
    Precompiled,
}
pub(super) enum CacheInfo {
    Unregistered,
    Registered {
        paths: PersistentPaths,
        engine: Weak<CpuEngine>,
    },
    Started,
}
impl CpuEngine {
    pub(in crate::dispatch) fn register_cache_info(
        &self,
        paths: PersistentPaths,
        engine: Weak<CpuEngine>,
    ) -> std::io::Result<DiskCacheLoadState> {
        let mut cache = self.cache_info.lock().unwrap();
        if !matches!(*cache, CacheInfo::Unregistered) {
            return Err(std::io::Error::other(
                "CPU persistence must be registered once before guest execution",
            ));
        }
        self.configure_persistence(&paths);
        *cache = CacheInfo::Registered { paths, engine };
        self.load_state.enable();
        Ok(self.load_state.clone())
    }
    pub(in crate::dispatch) fn execution_started(&self) -> bool {
        self.cache_loaded.load(Ordering::Acquire)
    }
    pub(in crate::dispatch) fn wait_startup_flush(&self) -> std::io::Result<()> {
        if let Some(worker) = self.startup_flush.lock().unwrap().take() {
            worker
                .join()
                .map_err(|_| std::io::Error::other("startup disk writer panicked"))??;
        }
        Ok(())
    }
    /// The first guest thread's sequence: the takeover of a cache under another version name, the
    /// call-boundary scan, the cache load and the startup translation, then either a requested
    /// precompile pass or journaling. Later entering threads do not wait for this work.
    pub(super) fn begin_native_execution(
        &self,
        thread: &precompile::GuestThread<'_>,
        entry: u64,
        mode: ExecutionMode,
    ) -> std::io::Result<Startup> {
        if !self.first_execution.swap(false, Ordering::AcqRel) {
            return Ok(Startup::Execute);
        }
        let cache = std::mem::replace(&mut *self.cache_info.lock().unwrap(), CacheInfo::Started);
        let (paths, engine) = match cache {
            CacheInfo::Registered { paths, engine } => (Some(paths), Some(engine)),
            CacheInfo::Unregistered => (None, None),
            CacheInfo::Started => unreachable!("native startup has one owner"),
        };
        let translated_batch = self.prepare_cache_startup(mode, paths.as_ref())?;
        // The startup translations are written on their own thread. The persistence session retains
        // its engine until this flush has been joined at its tick or close boundary.
        let startup_flush = || -> std::io::Result<()> {
            if translated_batch && let Some(engine) = engine.as_ref().and_then(Weak::upgrade) {
                *self.startup_flush.lock().unwrap() = Some(
                    std::thread::Builder::new()
                        .name("Ptc.DiskWriter".into())
                        .spawn(move || engine.flush_startup_translations())?,
                );
            }
            Ok(())
        };
        if self.take_precompile_request() {
            startup_flush()?;
            self.precompile(thread, entry, mode, paths.as_ref())?;
            thread.wait_until_stopped();
            return Ok(Startup::Precompiled);
        }
        if paths.is_some() {
            self.mark_persistence_journaling();
            self.load_state.journaling();
            startup_flush()?;
            self.cache_loaded.store(true, Ordering::Release);
        }
        Ok(Startup::Execute)
    }
    /// The disk-cache progress of this engine, including the precompile pass.
    pub fn load_state(&self) -> DiskCacheLoadState {
        self.load_state.clone()
    }
    fn prepare_cache_startup(
        &self,
        mode: ExecutionMode,
        paths: Option<&PersistentPaths>,
    ) -> std::io::Result<bool> {
        if let Some(paths) = paths
            && let Err(error) = self.take_over_cache_of_same_code(paths)
        {
            log::warn!(target: "Ptc", "No translation cache of another version name was taken over: {error}");
        }
        let proof = call_flags::session();
        if mode == ExecutionMode::A64
            && matches!(
                proof.configuration(),
                call_flags::Configuration::Audit | call_flags::Configuration::Proven
            )
            && let Some(version) = self.shared.provider.call_flags_sweep_version()
        {
            let range = self
                .shared
                .state
                .lock()
                .unwrap()
                .static_ranges
                .iter()
                .filter(|range| !range.is_empty())
                .fold(None, |range: Option<std::ops::Range<u64>>, next| {
                    Some(range.map_or_else(
                        || next.clone(),
                        |range| range.start.min(next.start)..range.end.max(next.end),
                    ))
                });
            if let Some(range) = range {
                let record = paths.map(PersistentPaths::call_flags_record);
                proof.prepare_startup(
                    &*self.memory,
                    (range.start, range.end - range.start),
                    record.as_deref(),
                    version,
                );
                if !proof.active() {
                    super::retire_call_flags(&self.shared);
                }
            }
        }
        if let Some(paths) = paths {
            log_rejection(self.load_cache(&paths.native));
            let profile = self.read_profile(&paths.profile).unwrap_or_else(|error| {
                log_rejection(Err(error));
                Vec::new()
            });
            let pending = profile
                .into_iter()
                .filter(|entry| {
                    // Startup translates the profiled functions that are neither translated nor
                    // cached.
                    !entry.blacklisted
                        && !self.shared.table.contains(&(entry.address, entry.mode))
                        && !self.shared.is_cached(entry.address)
                })
                .collect();
            return if proof.persistence_allowed() {
                self.translate_startup_profiles(pending)
            } else {
                Ok(false)
            };
        }
        Ok(false)
    }
    /// Where the title has no cache under its version name, gives it the one under another name
    /// that best matches the loaded code. A package can name one version by its number and
    /// another package the same version by its display version; the title would otherwise lose
    /// its translations when one replaces the other.
    fn take_over_cache_of_same_code(&self, paths: &PersistentPaths) -> std::io::Result<()> {
        /// The share of the compared units that must match; the rest allows for units saved
        /// before a patch or a mod changed their code.
        const REQUIRED_PERCENTAGE: usize = 75;
        if paths.native.exists() {
            return Ok(());
        }
        let identity = self.cache_identity();
        let mut best = None;
        for other in paths.of_other_versions()? {
            match persistent::matching_percentage(&other.native, &identity, &*self.memory) {
                Ok(share) => {
                    if share
                        > best
                            .as_ref()
                            .map_or(REQUIRED_PERCENTAGE - 1, |&(best, _)| best)
                    {
                        best = Some((share, other));
                    }
                }
                Err(error) => {
                    log::warn!(target: "Ptc", "Translation cache '{}' could not be compared with the loaded code: {error}", other.cache_info.cache_key());
                }
            }
        }
        if let Some((_, other)) = best
            && paths.take_over(&other)?
        {
            log::info!(target: "Ptc", "Translation cache '{}' holds this version's code and is now '{}'.", other.cache_info.cache_key(), paths.cache_info.cache_key());
        }
        Ok(())
    }
}
/// Rejected records leave guest execution and compilation unaffected.
fn log_rejection(result: std::io::Result<()>) {
    if let Err(error) = result
        && error.kind() != std::io::ErrorKind::NotFound
    {
        log::warn!(target: "Ptc", "Translation cache rejected: {error}");
    }
}
