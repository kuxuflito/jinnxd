//! Compact candidate identities. Resource specialization is checked against the
//! actual canonical capture after these code/parameter filters select a record.
use super::{CompilationInput, digest};
use jinnxd_shader::{StageParameters, SuccessfulSpecialization};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::Arc};

#[derive(Clone)]
pub(super) struct Candidate {
    pub name: String,
    pub bucket: [u8; 32],
    code: Arc<[(usize, [u8; 32])]>,
    successful: Option<PrimedSpecialization>,
}

#[derive(Clone)]
pub(super) struct PrimedSpecialization {
    pub stamp: [u8; super::HEADER],
    pub footprint: Arc<SuccessfulSpecialization>,
}

fn bucket(kind: &str, input: &CompilationInput) -> [u8; 32] {
    let parameters: Vec<_> = input
        .stages()
        .iter()
        .map(|stage| match stage.parameters() {
            StageParameters::Compute(state) => (stage.isa(), Some(state), None),
            StageParameters::Graphics { .. } => (stage.isa(), None, stage.raw_graphics_header()),
        })
        .collect();
    Sha256::digest(
        serde_json::to_vec(&(
            kind,
            input.host(),
            input.bindings(),
            input.options(),
            parameters,
            input
                .vertex_a()
                .map(|stage| (stage.isa(), stage.raw_graphics_header())),
        ))
        .expect("capture parameters are serializable"),
    )
    .into()
}
fn code(words: &[u64]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for word in words {
        hash.update(word.to_le_bytes());
    }
    hash.finalize().into()
}
impl Candidate {
    pub fn with_specialization(
        mut self,
        stamp: [u8; super::HEADER],
        footprint: Arc<SuccessfulSpecialization>,
    ) -> Self {
        self.successful = Some(PrimedSpecialization { stamp, footprint });
        self
    }
    pub fn specialization(&self) -> Option<&PrimedSpecialization> {
        self.successful.as_ref()
    }
    pub(super) fn same_entry(&self, other: &Self) -> bool {
        // Every parsed/published candidate owns a distinct code tuple allocation.
        // Its shared allocation also identifies this live index entry, including
        // replacement by an otherwise identical record.
        Arc::ptr_eq(&self.code, &other.code)
    }
    pub fn new(key: &[u8]) -> Option<Self> {
        let (kind, input): (String, CompilationInput) = serde_json::from_slice(key).ok()?;
        Some(Self {
            name: format!("{}.cache", digest(key)),
            bucket: bucket(&kind, &input),
            successful: None,
            code: input
                .stages()
                .iter()
                .chain(input.vertex_a())
                .map(|stage| {
                    let words = stage.discovery().code_words();
                    (words.len(), code(words))
                })
                .collect::<Vec<_>>()
                .into(),
        })
    }
}

#[derive(Default)]
pub(super) struct Index {
    pub initialized: bool,
    buckets: HashMap<[u8; 32], HashMap<String, Candidate>>,
    names: HashMap<String, [u8; 32]>,
}
impl Index {
    pub fn insert(&mut self, candidate: Candidate) {
        self.remove(&candidate.name);
        self.names.insert(candidate.name.clone(), candidate.bucket);
        self.buckets
            .entry(candidate.bucket)
            .or_default()
            .insert(candidate.name.clone(), candidate);
    }
    pub fn is_current(&self, candidate: &Candidate) -> bool {
        self.buckets
            .get(&candidate.bucket)
            .and_then(|bucket| bucket.get(&candidate.name))
            .is_some_and(|current| current.same_entry(candidate))
    }
    pub fn prime(&mut self, candidate: &Candidate, successful: PrimedSpecialization) {
        if let Some(current) = self
            .buckets
            .get_mut(&candidate.bucket)
            .and_then(|bucket| bucket.get_mut(&candidate.name))
            && current.same_entry(candidate)
        {
            current.successful = Some(successful);
        }
    }
    pub fn remove(&mut self, name: &str) {
        if let Some(identity) = self.names.remove(name)
            && let Some(bucket) = self.buckets.get_mut(&identity)
        {
            bucket.remove(name);
            if bucket.is_empty() {
                self.buckets.remove(&identity);
            }
        }
    }
    pub fn candidates(&self, bucket: &[u8; 32]) -> Vec<Candidate> {
        self.buckets
            .get(bucket)
            .map(|values| values.values().cloned().collect())
            .unwrap_or_default()
    }
}

pub(super) struct Probe<'a> {
    pub bucket: [u8; 32],
    words: Vec<&'a [u64]>,
    prefixes: HashMap<(usize, usize), [u8; 32]>,
}
impl<'a> Probe<'a> {
    pub fn new(kind: &str, input: &'a CompilationInput) -> Self {
        Self {
            bucket: bucket(kind, input),
            words: input
                .stages()
                .iter()
                .chain(input.vertex_a())
                .map(|stage| stage.discovery().code_words())
                .collect(),
            prefixes: HashMap::new(),
        }
    }
    pub fn matches(&mut self, candidate: &Candidate) -> bool {
        if candidate.bucket != self.bucket || candidate.code.len() != self.words.len() {
            return false;
        }
        candidate
            .code
            .iter()
            .enumerate()
            .all(|(stage, &(length, expected))| {
                let Some(words) = self.words[stage].get(..length) else {
                    return false;
                };
                *self
                    .prefixes
                    .entry((stage, length))
                    .or_insert_with(|| code(words))
                    == expected
            })
    }
}
