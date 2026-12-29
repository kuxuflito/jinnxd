//! Live-record rewrite, dictionary training and atomic file/index adoption.
use super::super::format::Loaded;
use super::*;
use std::time::Duration;

const MIN_SESSION_AGE: Duration = Duration::from_secs(5 * 60);
const DICTIONARY_MIN_UNITS: usize = 20000;
const TRAINING_SAMPLES: usize = 6000;
const COMPACTION_BATCH: usize = 2000;

impl Store {
    /// Rewrites the live records; true when the store switched to the compacted file.
    pub(in crate::dispatch) fn compact(self: &Arc<Self>, force: bool) -> bool {
        let mut writer = self.write();
        if writer.disposed
            || self.stopped()
            || (!force
                && (writer.compaction_disabled
                    || writer
                        .session_start
                        .is_none_or(|started| started.elapsed() < MIN_SESSION_AGE)))
        {
            return false;
        }
        let (mut live, dead, live_bytes) = {
            let index = self.index.lock().unwrap();
            (
                index
                    .entries
                    .iter()
                    .map(|(&address, location)| (address, location.clone()))
                    .collect::<Vec<_>>(),
                index.dead,
                index.live_bytes,
            )
        };
        if live.is_empty() {
            return false;
        }
        let dictionary = self.handle.read().unwrap().dictionary.clone();
        let live_size = live_bytes
            + (live.len() * format::INDEX_SIZE) as u64
            + dictionary.as_ref().map_or(0, |bytes| bytes.len() as u64);
        let reclaim = force
            || dead as f64 >= (live.len() + dead) as f64 * 0.25
            || fs::metadata(&self.path)
                .is_ok_and(|file| file.len() as f64 > live_size as f64 * 2.0);
        if !force
            && !reclaim
            && (dictionary.is_some() || writer.training_failed || live.len() < DICTIONARY_MIN_UNITS)
        {
            return false;
        }
        live.sort_unstable_by_key(|(address, _)| *address);
        let mut temporary_name = self.path.as_os_str().to_owned();
        temporary_name.push(COMPACTION_SUFFIX);
        let temporary = PathBuf::from(temporary_name);
        let mut moved = false;
        let mut adoption = None;
        let mut trained_count = writer.last_trained_live_count;
        let result = (|| {
            let mut dictionary = dictionary;
            if dictionary.is_none() || live.len() > trained_count * 3 / 2 {
                let sample_order = super::super::sampling::order(live.len());
                let samples: Vec<_> = sample_order
                    .into_iter()
                    .take(TRAINING_SAMPLES)
                    .filter_map(|index| self.read_compaction(&live[index].1).ok())
                    .collect();
                self.stop_check()?;
                let trained = codec::train(&samples);
                if trained.is_none() && dictionary.is_none() {
                    writer.training_failed = true;
                }
                dictionary = trained.or(dictionary);
                trained_count = live.len();
            }
            match fs::remove_file(&temporary) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
            if let Some(dictionary) = &dictionary {
                format::append_dictionary(&temporary, &self.identity, dictionary)?;
            }
            let generation = self.handle.read().unwrap().generation + 1;
            let level = if reclaim {
                codec::COMPACTION_LEVEL
            } else {
                codec::SESSION_LEVEL
            };
            let append = |records: &[Record]| {
                format::append(
                    &temporary,
                    &self.identity,
                    records,
                    level,
                    dictionary.as_ref(),
                    generation,
                )
            };
            let mut records = Vec::with_capacity(COMPACTION_BATCH);
            for (address, location) in &live {
                if let Ok(payload) = self.read_compaction(location) {
                    records.push(Record {
                        address: *address,
                        guest_start: location.guest_start,
                        guest_size: location.guest_size,
                        hash: location.hash,
                        high_quality: location.high_quality,
                        code_length: location.code_length,
                        relocation_count: location.relocation_count,
                        payload,
                    });
                }
                if records.len() == COMPACTION_BATCH {
                    self.stop_check()?;
                    append(&records)?;
                    records.clear();
                }
            }
            if !records.is_empty() {
                append(&records)?;
            }
            let loaded = format::read(&temporary, &self.identity, generation)?;
            self.stop_check()?;
            adoption = Some((loaded, generation));
            let mut handle = self.handle.write().unwrap();
            handle.file = None;
            fs::rename(&temporary, &self.path)?;
            moved = true;
            let (loaded, generation) = adoption.as_ref().unwrap();
            self.adopt(&mut handle, loaded, *generation)?;
            drop(handle);
            writer.last_trained_live_count = trained_count;
            Ok(())
        })();
        let Err(error) = result else {
            return true;
        };
        if let Err(error) = fs::remove_file(&temporary)
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!(target: "Ptc", "Could not delete '{}' ({error}).", temporary.display());
        }
        let replaced = moved.then_some(adoption).flatten();
        self.recover_failed_compaction(&mut writer, &error, replaced.as_ref(), trained_count)
    }
    /// After a failed rewrite: retries adopting a file that already replaced
    /// the old one, otherwise keeps the old file and disables compaction for
    /// the session. True when the compacted file was adopted.
    fn recover_failed_compaction(
        &self,
        writer: &mut Writer,
        error: &io::Error,
        replaced: Option<&(Loaded, u64)>,
        trained_count: usize,
    ) -> bool {
        if let Some((loaded, generation)) = replaced {
            log::warn!(target: "Ptc", "Translation cache compacted, but switching to the new file failed ({error}); retrying.");
            let mut handle = self
                .handle
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match self.adopt(&mut handle, loaded, *generation) {
                Ok(()) => {
                    writer.last_trained_live_count = trained_count;
                    return true;
                }
                Err(error) => self.mark_failed(0, &error),
            }
        } else {
            writer.compaction_disabled = true;
            let mut handle = self.handle.write().unwrap();
            if handle.file.is_none() {
                handle.file = File::open(&self.path).ok();
            }
            if error.kind() == io::ErrorKind::Interrupted {
                log::info!(target: "Ptc", "Translation cache compaction stopped for teardown; keeping the current file.");
            } else {
                log::warn!(target: "Ptc", "Translation cache compaction failed ({error}); keeping the current file, no further compaction this session.");
            }
        }
        false
    }
    pub(in crate::dispatch) fn log_compacted(&self, started: Instant) {
        log::info!(target: "Ptc", "Translation cache compacted in {:.2} s: {} units, dictionary {}.", started.elapsed().as_secs_f64(), self.index.lock().unwrap().entries.len(), if self.has_dictionary() { "yes" } else { "no" });
    }
    pub(in crate::dispatch) fn has_dictionary(&self) -> bool {
        self.handle.read().unwrap().dictionary.is_some()
    }
    fn stop_check(&self) -> io::Result<()> {
        if self.stop_requested.load(Ordering::Acquire) {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "translation cache compaction stopped for teardown",
            ))
        } else {
            Ok(())
        }
    }
    fn adopt(&self, handle: &mut Handle, loaded: &Loaded, generation: u64) -> io::Result<()> {
        let mut index = self.index.lock().unwrap();
        index.dead = 0;
        for (address, location) in &loaded.locations {
            if let Some(previous) = index.entries.remove(address) {
                index.live_bytes -= previous.compressed_length as u64;
                index.insert(*address, location.clone());
            } else {
                index.dead += 1;
            }
        }
        let unreadable: Vec<_> = index
            .entries
            .iter()
            .filter_map(|(&address, location)| {
                (location.generation != generation).then_some(address)
            })
            .collect();
        for address in unreadable {
            if let Some(location) = index.entries.remove(&address) {
                index.live_bytes -= location.compressed_length as u64;
            }
        }
        handle.dictionary = loaded.dictionary.clone();
        handle.generation = generation;
        handle.file = Some(File::open(&self.path)?);
        Ok(())
    }
}
