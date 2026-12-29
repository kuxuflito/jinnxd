//! The surfaces with storage, listed in every chunk of process addresses their storage covers.
use rustc_hash::FxHashMap;
use std::ops::RangeInclusive;

/// Process addresses group into chunks of `1 << CHUNK_SHIFT` bytes: a surface is listed once
/// per chunk it covers.
const CHUNK_SHIFT: u32 = 20;

/// A surface, by the process addresses its storage covers.
#[derive(Clone, Copy)]
struct Listed {
    start: u64,
    end: u64,
    surface: u32,
}

/// The surfaces listed in one chunk, in the order they were listed, and again by start
/// address with the furthest end reached so far, so that a test for any overlap visits only
/// the listings that can overlap.
#[derive(Default)]
struct Chunk {
    listed: Vec<Listed>,
    by_start: Vec<(Listed, u64)>,
}

impl Chunk {
    fn insert(&mut self, listed: Listed) {
        self.listed.push(listed);
        let at = self
            .by_start
            .partition_point(|(other, _)| other.start <= listed.start);
        let before = at.checked_sub(1).map_or(0, |at| self.by_start[at].1);
        self.by_start.insert(at, (listed, before.max(listed.end)));
        for (_, reach) in &mut self.by_start[at + 1..] {
            // The reach never shrinks along the list, so the rest pass the end as well.
            if *reach >= listed.end {
                break;
            }
            *reach = listed.end;
        }
    }
    fn remove(&mut self, surface: u32) {
        self.listed.retain(|listed| listed.surface != surface);
        self.by_start
            .retain(|(listed, _)| listed.surface != surface);
        let mut furthest = 0;
        for (listed, reach) in &mut self.by_start {
            furthest = listed.end.max(furthest);
            *reach = furthest;
        }
    }
    /// The listings that can overlap `start..end`: those that start before `end`, from the
    /// first whose reach passes `start`.
    fn candidates(&self, start: u64, end: u64) -> impl Iterator<Item = &Listed> {
        let first = self.by_start.partition_point(|&(_, reach)| reach <= start);
        let last = self
            .by_start
            .partition_point(|(listed, _)| listed.start < end);
        self.by_start
            .get(first..last)
            .unwrap_or(&[])
            .iter()
            .map(|(listed, _)| listed)
    }
}

/// The chunks that hold surfaces, decided when a surface is listed, so that a transfer's lookup
/// is one probe per chunk it covers and a chunk without surfaces holds no entry.
#[derive(Default)]
pub(super) struct StorageIndex {
    chunks: FxHashMap<u64, Chunk>,
}

impl StorageIndex {
    /// Lists `surface`, whose storage is `start..end`.
    pub(super) fn insert(&mut self, start: u64, end: u64, surface: u32) {
        for chunk in chunks(start, end) {
            let listed = Listed {
                start,
                end,
                surface,
            };
            self.chunks.entry(chunk).or_default().insert(listed);
        }
    }
    /// Removes `surface`, listed with storage `start..end`.
    pub(super) fn remove(&mut self, start: u64, end: u64, surface: u32) {
        for chunk in chunks(start, end) {
            if let Some(listings) = self.chunks.get_mut(&chunk) {
                listings.remove(surface);
                if listings.listed.is_empty() {
                    self.chunks.remove(&chunk);
                }
            }
        }
    }
    /// The surfaces whose storage starts at `address`.
    pub(super) fn starting_at(&self, address: u64) -> impl Iterator<Item = u32> + '_ {
        self.chunks
            .get(&(address >> CHUNK_SHIFT))
            .into_iter()
            .flat_map(|chunk| &chunk.listed)
            .filter(move |listed| listed.start == address)
            .map(|listed| listed.surface)
    }
    /// The furthest end of the surfaces whose storage holds `address`; zero when none does.
    pub(super) fn end_of_holders(&self, address: u64) -> u64 {
        self.chunks
            .get(&(address >> CHUNK_SHIFT))
            .into_iter()
            .flat_map(|chunk| chunk.candidates(address, address + 1))
            .filter(|listed| address < listed.end)
            .map(|listed| listed.end)
            .max()
            .unwrap_or(0)
    }
    /// Adds to `out` the surfaces whose storage overlaps `start..end`, each once, in the order
    /// of the chunks and, within a chunk, in the order they were listed.
    pub(super) fn overlapping(&self, start: u64, end: u64, out: &mut Vec<u32>) {
        for (number, chunk) in self.chunks_over(start, end) {
            // A surface over several chunks counts in the first one it shares with the range.
            let first = |listed: &Listed| listed.start.max(start) >> CHUNK_SHIFT == number;
            out.extend(
                chunk
                    .listed
                    .iter()
                    .filter(|listed| listed.start < end && start < listed.end && first(listed))
                    .map(|listed| listed.surface),
            );
        }
    }

    /// Stops at the first overlapping surface accepted by the caller.
    pub(super) fn any_overlapping(
        &self,
        start: u64,
        end: u64,
        mut accept: impl FnMut(u32) -> bool,
    ) -> bool {
        self.chunks_over(start, end)
            .flat_map(|(_, chunk)| chunk.candidates(start, end))
            .any(|r| start < r.end && accept(r.surface))
    }

    /// The listed chunks `start..end` covers, with their numbers. A range over more chunks than
    /// hold surfaces visits the listed chunks instead of probing each one it covers.
    fn chunks_over(&self, start: u64, end: u64) -> impl Iterator<Item = (u64, &Chunk)> {
        let covered = chunks(start, end);
        let probe = covered.end() - covered.start() < self.chunks.len() as u64;
        let probed = probe
            .then(|| {
                covered
                    .clone()
                    .filter_map(|number| Some((number, self.chunks.get(&number)?)))
            })
            .into_iter()
            .flatten();
        let scanned = (!probe)
            .then(|| {
                self.chunks
                    .iter()
                    .filter(move |(number, _)| covered.contains(number))
                    .map(|(&number, chunk)| (number, chunk))
            })
            .into_iter()
            .flatten();
        probed.chain(scanned)
    }
}

/// The chunks `start..end` covers; an empty range covers the chunk of `start`.
fn chunks(start: u64, end: u64) -> RangeInclusive<u64> {
    (start >> CHUNK_SHIFT)..=((end.max(start + 1) - 1) >> CHUNK_SHIFT)
}
