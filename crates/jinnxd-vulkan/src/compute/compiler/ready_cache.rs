#[path = "code_index.rs"]
mod code_index;
use super::{Artifact, Cached, CompileLimits, Key, WorkSource};
use crate::compute::{ShaderCacheHandle, program_source::ProgramCapture};
use code_index::{Capture, CodeIndex};
use std::{
    collections::{HashMap, HashSet, hash_map::RandomState},
    hash::{BuildHasher, Hash, Hasher},
    sync::Arc,
};

/// The capture slot of vertex program A, after the graphics stages.
const VERTEX_A_SLOT: usize = 6;
/// The capture slots of a guest program: its stages and vertex program A.
const CAPTURE_SLOTS: usize = VERTEX_A_SLOT + 1;
type CodeIds = [usize; CAPTURE_SLOTS];
#[derive(Default)]
struct GuestIndex {
    stages: [CodeIndex; CAPTURE_SLOTS],
    programs: HashMap<CodeIds, HashSet<usize>>,
}
fn captures(key: &Key) -> Option<[Option<Capture<'_>>; CAPTURE_SLOTS]> {
    let WorkSource::Program(source) = &key.source else {
        return None;
    };
    let ProgramCapture::Guest { input, .. } = &source.capture else {
        return None;
    };
    Some(std::array::from_fn(|i| {
        let stage = if i == VERTEX_A_SLOT {
            input.vertex_a()
        } else {
            input.stages().get(i)
        }?;
        Some(Capture {
            header: stage.raw_graphics_header(),
            discovery: stage.discovery(),
        })
    }))
}

struct Slot {
    cached: Cached,
    bucket: u64,
    code: Option<CodeIds>,
    previous: Option<usize>,
    next: Option<usize>,
}
/// Stable slots avoid moving resident artifacts. Only explicitly bounded caches
/// maintain recency; the default cache retains an entry until its game ends or shutdown.
#[derive(Default)]
pub(super) struct ReadyCache {
    hashes: RandomState,
    exact: HashMap<u64, HashSet<usize>>,
    guest: HashMap<u64, GuestIndex>,
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
    oldest: Option<usize>,
    newest: Option<usize>,
    pub bytes: usize,
    pub shaders: usize,
}
impl ReadyCache {
    fn bucket(&self, key: &Key) -> u64 {
        let mut hash = self.hashes.build_hasher();
        key.revision.hash(&mut hash);
        key.cache
            .as_ref()
            .map(|cache| Arc::as_ptr(&cache.0))
            .hash(&mut hash);
        match &key.source {
            WorkSource::Compute(source) => {
                0u8.hash(&mut hash);
                source.hash(&mut hash);
            }
            WorkSource::Program(source) => match &source.capture {
                ProgramCapture::Trusted {
                    stages,
                    layout,
                    local_size,
                } => {
                    1u8.hash(&mut hash);
                    stages.len().hash(&mut hash);
                    for stage in stages {
                        stage.stage.hash(&mut hash);
                        stage.words.hash(&mut hash);
                        stage.specialization.hash(&mut hash);
                        stage.transform_feedback.is_some().hash(&mut hash);
                        if let Some(buffers) = &stage.transform_feedback {
                            buffers.len().hash(&mut hash);
                            for buffer in buffers {
                                (buffer.buffer, buffer.stride, buffer.data_size).hash(&mut hash);
                            }
                        }
                    }
                    local_size.hash(&mut hash);
                    layout.descriptors.len().hash(&mut hash);
                    for d in &layout.descriptors {
                        (d.set, d.binding, d.kind, d.count, d.stages, d.min_size).hash(&mut hash);
                    }
                    layout.push_constants.len().hash(&mut hash);
                    for p in &layout.push_constants {
                        (p.stage_flags, p.offset, p.size).hash(&mut hash);
                    }
                }
                ProgramCapture::Guest { input, .. } => {
                    2u8.hash(&mut hash);
                    input.host().hash(&mut hash);
                    input.bindings().hash(&mut hash);
                    input.options().hash(&mut hash);
                    input.stages().len().hash(&mut hash);
                    for stage in input.stages().iter().chain(input.vertex_a()) {
                        stage.isa().hash(&mut hash);
                        stage.stage().hash(&mut hash);
                    }
                    input.vertex_a().is_some().hash(&mut hash);
                    // Exact raw headers belong to stage code identity. Mutable
                    // state and queried resources remain specialization checks.
                }
            },
        }
        hash.finish()
    }
    /// Whether the cache holds a program made from the code `key` captured in full, with the
    /// modules that replace stages of `key`, whatever state and resources it was translated with.
    pub(super) fn holds_code(&self, key: &Key) -> bool {
        let Some(captures) = captures(key) else {
            return false;
        };
        let Some(guest) = self.guest.get(&self.bucket(key)) else {
            return false;
        };
        let mut ids = [0; CAPTURE_SLOTS];
        for ((id, stage), capture) in ids.iter_mut().zip(&guest.stages).zip(&captures) {
            let Some(capture) = capture else {
                continue;
            };
            match stage.find_with::<std::convert::Infallible>(capture, &self.hashes, None) {
                Some(found) => *id = found,
                None => return false,
            }
        }
        let programs = guest.programs.get(&ids).into_iter().flatten();
        programs
            .filter_map(|&id| self.slots[id].as_ref())
            .any(|slot| {
                matches!(
                    (&slot.cached.key.source, &key.source),
                    (WorkSource::Program(held), WorkSource::Program(source))
                        if held.same_replacements(source)
                )
            })
    }
    pub fn find(&mut self, key: &Key, bounded: bool) -> Option<Artifact> {
        self.find_with::<std::convert::Infallible>(key, bounded, &[])
    }
    pub(super) fn find_with<E>(
        &mut self,
        key: &Key,
        bounded: bool,
        queries: &[&dyn jinnxd_shader::StageInputQueries<AccessError = E>],
    ) -> Option<Artifact> {
        let bucket = self.bucket(key);
        let captures = captures(key);
        let stage_count = match &key.source {
            WorkSource::Program(source) => match &source.capture {
                ProgramCapture::Guest { input, .. } => input.stages().len(),
                ProgramCapture::Trusted { .. } => 0,
            },
            WorkSource::Compute(_) => 0,
        };
        let entries = if let Some(captures) = &captures {
            let guest = self.guest.get(&bucket)?;
            let mut ids = [0; CAPTURE_SLOTS];
            for (i, capture) in captures.iter().enumerate() {
                if let Some(capture) = capture {
                    let query = if i == VERTEX_A_SLOT {
                        queries.get(stage_count).copied()
                    } else {
                        queries.get(i).copied()
                    };
                    ids[i] = guest.stages[i].find_with(capture, &self.hashes, query)?;
                }
            }
            guest.programs.get(&ids)?
        } else {
            self.exact.get(&bucket)?
        };
        let mut found = None;
        for &id in entries {
            if self.slots[id].as_ref().unwrap().cached.matches_with(
                key,
                captures.is_some(),
                queries,
            ) {
                found = Some(id);
                break;
            }
        }
        let id = found?;
        let artifact = self.slots[id].as_ref().unwrap().cached.artifact.clone();
        if bounded {
            self.unlink(id);
            self.append(id);
        }
        Some(artifact)
    }
    pub fn insert(&mut self, cached: Cached, bounded: bool) {
        let bucket = self.bucket(&cached.key);
        let code = captures(&cached.key).map(|captures| {
            let guest = self.guest.entry(bucket).or_default();
            let mut ids = [0; CAPTURE_SLOTS];
            for (i, capture) in captures.iter().enumerate() {
                if let Some(capture) = capture {
                    ids[i] = guest.stages[i].insert(capture.owned(), &self.hashes, bounded);
                }
            }
            ids
        });
        let id = self.free.pop().unwrap_or_else(|| {
            self.slots.push(None);
            self.slots.len() - 1
        });
        if let Some(code) = code {
            self.guest
                .get_mut(&bucket)
                .unwrap()
                .programs
                .entry(code)
                .or_default()
                .insert(id);
        } else {
            self.exact.entry(bucket).or_default().insert(id);
        }
        self.bytes += cached.bytes;
        self.shaders += cached.key.source.shader_count();
        self.slots[id] = Some(Slot {
            cached,
            bucket,
            code,
            previous: None,
            next: None,
        });
        if bounded {
            self.append(id);
        }
    }
    fn unlink(&mut self, id: usize) {
        let slot = self.slots[id].as_ref().unwrap();
        let (previous, next) = (slot.previous, slot.next);
        if let Some(previous) = previous {
            self.slots[previous].as_mut().unwrap().next = next;
        } else {
            self.oldest = next;
        }
        if let Some(next) = next {
            self.slots[next].as_mut().unwrap().previous = previous;
        } else {
            self.newest = previous;
        }
    }
    fn append(&mut self, id: usize) {
        let slot = self.slots[id].as_mut().unwrap();
        slot.previous = self.newest;
        slot.next = None;
        if let Some(newest) = self.newest {
            self.slots[newest].as_mut().unwrap().next = Some(id);
        } else {
            self.oldest = Some(id);
        }
        self.newest = Some(id);
    }
    /// Removes the programs kept for the disk cache `cache`, or for none, and returns them. Every
    /// key of a bucket has the same disk cache, so its index goes as a whole.
    pub(super) fn release(&mut self, cache: Option<&ShaderCacheHandle>) -> Vec<Cached> {
        let mut released = Vec::new();
        for id in 0..self.slots.len() {
            if self.slots[id]
                .as_ref()
                .is_none_or(|slot| slot.cached.key.cache.as_ref() != cache)
            {
                continue;
            }
            self.unlink(id);
            let slot = self.slots[id].take().unwrap();
            self.guest.remove(&slot.bucket);
            self.exact.remove(&slot.bucket);
            self.free.push(id);
            self.bytes -= slot.cached.bytes;
            self.shaders -= slot.cached.key.source.shader_count();
            released.push(slot.cached);
        }
        released
    }
    pub fn evict_oldest(&mut self) -> Cached {
        let id = self.oldest.unwrap();
        self.unlink(id);
        let slot = self.slots[id].take().unwrap();
        if let Some(code) = slot.code {
            let guest = self.guest.get_mut(&slot.bucket).unwrap();
            let programs = guest.programs.get_mut(&code).unwrap();
            programs.remove(&id);
            if programs.is_empty() {
                guest.programs.remove(&code);
            }
            for (stage, id) in guest.stages.iter_mut().zip(code) {
                if id != 0 {
                    stage.remove(id, &self.hashes);
                }
            }
            if guest.stages.iter().all(CodeIndex::is_empty) {
                self.guest.remove(&slot.bucket);
            }
        } else {
            let entries = self.exact.get_mut(&slot.bucket).unwrap();
            entries.remove(&id);
            if entries.is_empty() {
                self.exact.remove(&slot.bucket);
            }
        }
        self.free.push(id);
        self.bytes -= slot.cached.bytes;
        self.shaders -= slot.cached.key.source.shader_count();
        slot.cached
    }
}
impl CompileLimits {
    pub(super) fn bounded_retention(self) -> bool {
        self.max_cached_shaders.is_some() || self.max_cached_key_bytes.is_some()
    }
}
