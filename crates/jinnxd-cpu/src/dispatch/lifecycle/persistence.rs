//! Engine integration for the native store and metadata-only profile snapshots.
use super::super::persistence_session::PersistentPaths;
use super::super::persistent::{self, Identity, ProfileEntry, ProfileSnapshot, Store};
use super::*;
use std::{
    io,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Default)]
pub(super) struct Persistence {
    profile: ProfileSnapshot,
    profile_path: Option<PathBuf>,
    profile_backup: Option<PathBuf>,
    cache_info: Option<Arc<super::super::persistence_session::PtcCacheInfo>>,
    journaling: bool,
}
impl State {
    pub(super) fn store_for_save(&self, shared: &Shared, unit: &Unit) -> Option<Arc<Store>> {
        if !super::super::call_flags::session().persistence_allowed()
            || !self.in_static_range(unit.request.entry)
            || self
                .profile
                .get(&unit.request.entry)
                .is_some_and(|entry| entry.blacklisted)
            // The noticed store form embeds this space's tracker tables.
            || shared
                .native_bindings
                .has_noticed_store(coverage(&unit.request))
        {
            return None;
        }
        shared.persistent_store.read().unwrap().clone()
    }
    pub(super) fn set_profile(&mut self, shared: &Shared, key: Key, mut entry: ProfileEntry) {
        let previous = self.profile.get(&key.0);
        if let Some(current) = previous {
            entry.blacklisted |= current.blacklisted;
            if current.tier == CompilationTier::Optimized {
                entry.tier = current.tier;
            }
        }
        if previous.is_some_and(|current| *current == entry) {
            return;
        }
        if entry.blacklisted
            && !previous.is_some_and(|current| current.blacklisted)
            && let Some(store) = shared.persistent_store.read().unwrap().as_ref()
        {
            store.remove_blacklisted(std::iter::once(entry.address));
        }
        self.insert_profile(key, entry);
    }
}
/// `store_for_save` chose the store under the state lock; the session check
/// is repeated here because call flags can retire on another thread between
/// that choice and this append, which runs without the lock.
pub(super) fn persist_unit(store: Option<Arc<Store>>, unit: &Unit) {
    if super::super::call_flags::session().persistence_allowed()
        && let Some(store) = store
        && let Some(artifact) = unit.code.export()
    {
        let _ = store.try_append(persistent::unit_record(&unit.request, unit.tier, &artifact));
    }
}
pub(in crate::dispatch) struct WriterWake {
    stopped: Mutex<bool>,
    changed: Condvar,
}
impl Default for WriterWake {
    fn default() -> Self {
        Self {
            stopped: Mutex::new(false),
            changed: Condvar::new(),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dispatch) enum Woken {
    Stopped,
    Tick,
}
impl WriterWake {
    pub(in crate::dispatch) fn stop(&self) {
        *self.stopped.lock().unwrap() = true;
        self.changed.notify_all();
    }
    pub(in crate::dispatch) fn wait(&self, deadline: Instant) -> Woken {
        let mut stopped = self.stopped.lock().unwrap();
        loop {
            if *stopped {
                return Woken::Stopped;
            }
            let now = Instant::now();
            if now >= deadline {
                return Woken::Tick;
            }
            stopped = self
                .changed
                .wait_timeout(stopped, deadline - now)
                .unwrap()
                .0;
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Trigger {
    Tick,
    Shutdown,
}

impl CpuEngine {
    pub(in crate::dispatch) fn configure_persistence(&self, paths: &PersistentPaths) {
        let info = &paths.cache_info;
        log::info!(target: "Ptc", "PPTC cache owner selected (pid: {}, title: {}, application: {}, version: '{}', kind: {}, selector: '{}', key: '{}', path: '{}').", info.process_id, info.title_id_text, info.application_id_text, info.display_version, info.process_kind, info.cache_selector, info.cache_key(), paths.native.with_extension("").display());
        let mut persistence = self.persistence.lock().unwrap();
        persistence.profile_path = Some(paths.profile.clone());
        persistence.profile_backup = Some(paths.profile_backup.clone());
        persistence.cache_info = Some(paths.cache_info.clone());
        persistence.journaling = false;
    }
    /// What a translation cache must have been written with for this engine to use it.
    pub(super) fn cache_identity(&self) -> Identity {
        Identity::new(
            &self.shared.provider.compatibility(),
            self.memory.native_view().is_some(),
        )
    }
    /// Reads headers and indices; native bodies are installed on first call.
    pub fn load_cache(&self, path: &Path) -> io::Result<()> {
        let store = Store::load(path, self.cache_identity())?;
        let previous = self.shared.persistent_store.write().unwrap().replace(store);
        if let Some(previous) = previous {
            previous.close();
            if let Some(activity) = self.shared.cache_activity.get() {
                activity.record_store(&previous);
            }
        }
        Ok(())
    }
    pub(super) fn try_install(&self, address: u64, mode: ExecutionMode) -> Option<Arc<Unit>> {
        let store = self.shared.persistent_store.read().unwrap().clone()?;
        // Taken before the record is looked up: a retirement after it, such as a store's notice,
        // keeps the unit from being published.
        let sequence = self.shared.state.lock().unwrap().invalidations.sequence();
        let mut location = store.location(address)?;
        // A saved translation has no noticed store form. A record that holds a noticed store
        // was appended after the notice dropped the saved translations of the store, by a save
        // of a unit translated before it.
        let saved = location.guest_start..location.guest_start.saturating_add(location.guest_size);
        if self.shared.native_bindings.has_noticed_store(saved.clone()) {
            store.remove_range(saved.start, saved.end - saved.start);
            return None;
        }
        let mut payload = store.read_payload(&location);
        if payload.is_err()
            && let Some(fresh) = store.location(address)
            && fresh.generation != location.generation
        {
            location = fresh;
            payload = store.read_payload(&location);
        }
        let installed = (|| -> io::Result<Option<_>> {
            let payload = payload?;
            if payload.len() < 5 || persistent::mode(payload[0]) != Some(mode) {
                return Err(io::Error::other("invalid translation cache payload"));
            }
            let instruction_count = u32::from_le_bytes(persistent::number(&payload, 1));
            let tier = if location.high_quality {
                CompilationTier::Optimized
            } else {
                CompilationTier::Baseline
            };
            if !valid_capture_limit(instruction_count, tier) {
                return Err(io::Error::other("invalid translation capture limit"));
            }
            let size = i32::try_from(location.guest_size).map_err(io::Error::other)?;
            let mut bytes = vec![0; size as usize];
            self.memory
                .read(location.guest_start, &mut bytes)
                .map_err(io::Error::other)?;
            if persistent::hash(&bytes) != location.hash {
                return Ok(None);
            }
            let request = TranslationRequest {
                entry: address,
                coverage_start: location.guest_start,
                mode,
                native_memory: self.memory.native_view(),
                bytes: bytes.into(),
                instruction_count,
                compatibility: self.shared.provider.compatibility(),
            };
            if self
                .shared
                .provider
                .prepare_imported_call_flags(&*self.memory, &request)
            {
                retire_call_flags(&self.shared);
            }
            let code = self
                .shared
                .provider
                .import_bound(&request, tier, &payload[5..], &self.shared.native_bindings)
                .map_err(io::Error::other)?;
            Ok(Some((request, code, tier)))
        })();
        let (request, code, tier) = match installed {
            Ok(Some(unit)) => unit,
            result => {
                if let Err(error) = result {
                    log::warn!(target: "Ptc", "Cached unit 0x{address:016X} could not be installed ({error}); translating.");
                }
                store.mark_stale(address, &location);
                return None;
            }
        };
        let mut state = self.shared.state.lock().unwrap();
        if let Some(unit) = self.shared.table.get(&(address, mode)) {
            return Some(unit);
        }
        if state.closed
            || state.invalidations.since(sequence, &coverage(&request)) != Since::Unchanged
        {
            return None;
        }
        // A saved translation has no noticed store form, so it was compiled against no notices.
        let unit = match publish(&self.shared, &mut state, request, code, tier, false, 0) {
            Ok(unit) => unit,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => return None,
            Err(error) => {
                log::warn!(target: "Ptc", "Cached unit 0x{address:016X} could not be published ({error}); translating.");
                return None;
            }
        };
        if tier == CompilationTier::Baseline
            && state
                .profile
                .get(&address)
                .is_some_and(|entry| entry.tier == CompilationTier::Optimized && !entry.blacklisted)
        {
            enqueue(
                &self.shared,
                &mut state,
                (address, mode),
                CompilationTier::Optimized,
                0,
            );
        }
        let retired = std::mem::take(&mut state.retired);
        drop(state);
        retire_units(&self.shared, retired);
        store.installed();
        Some(unit)
    }
    pub(super) fn read_profile(&self, path: &Path) -> io::Result<Vec<ProfileEntry>> {
        let records = {
            let mut persistence = self.persistence.lock().unwrap();
            persistence.profile_path = Some(path.into());
            let Persistence {
                profile,
                profile_backup,
                cache_info,
                ..
            } = &mut *persistence;
            profile.load(path, profile_backup.as_deref(), cache_info.as_deref())?
        };
        {
            let mut state = self.shared.state.lock().unwrap();
            state.profile.clear();
            for entry in &records {
                state.insert_profile((entry.address, entry.mode), *entry);
            }
        }
        if let Some(store) = self.shared.persistent_store.read().unwrap().as_ref() {
            store.remove_blacklisted(
                records
                    .iter()
                    .filter(|entry| entry.blacklisted)
                    .map(|entry| entry.address),
            );
            store.log_indexed();
        }
        Ok(records)
    }
    /// Called when startup translation has entered session journaling.
    pub(in crate::dispatch) fn mark_persistence_journaling(&self) {
        if let Some(store) = self.shared.persistent_store.read().unwrap().as_ref() {
            store.mark_session_start();
        }
        self.persistence.lock().unwrap().journaling = true;
    }
    pub(in crate::dispatch) fn stop_compaction(&self) {
        if let Some(store) = self.shared.persistent_store.read().unwrap().as_ref() {
            store.request_stop();
        }
    }
    /// Appends the startup translations' batch, on the startup writer thread. The profile is saved
    /// by the persistence tick and at close.
    pub(super) fn flush_startup_translations(&self) -> io::Result<()> {
        let store = self.shared.persistent_store.read().unwrap().clone();
        store.map_or(Ok(()), |store| store.flush())
    }
    pub(super) fn flush_stores(&self, trigger: Trigger) -> io::Result<()> {
        let store = self.shared.persistent_store.read().unwrap().clone();
        let mut persistence = self.persistence.lock().unwrap();
        let native_result = if let Some(store) = &store {
            let result = store.flush();
            if trigger == Trigger::Tick && persistence.journaling {
                let started = std::time::Instant::now();
                if store.compact(false) {
                    store.log_compacted(started);
                }
            }
            result
        } else {
            Ok(())
        };
        let records = self.profile();
        let Some(profile) = persistence.profile_path.clone() else {
            return native_result;
        };
        let Persistence {
            profile: snapshot,
            profile_backup,
            cache_info,
            ..
        } = &mut *persistence;
        let profile_result = snapshot.save(
            &profile,
            &records,
            profile_backup.as_deref(),
            cache_info.as_deref(),
        );
        native_result.and(profile_result)
    }
}
