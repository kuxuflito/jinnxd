//! Update windows: how a program that reads a bank at computed offsets sees the uniform updates
//! waiting over it without their commit. Such a program can read any byte of the bank, which is
//! too large to copy for each draw. Its draw gets three places instead: the bank's pool storage, a
//! version of the bytes from the first to the last waiting update (the window), and the range of
//! the window, by which each load at a computed offset picks one of the two
//! (`jinnxd_shader::blocks::BlockWord`). Loads at fixed offsets take the bank's own word, so they
//! cost no choice: it is the window where an update waits over the bytes they read, which the
//! window then reaches down to include, and pool storage otherwise.
//!
//! A commit ends rendering, so a game that updates a few bytes of a large bank before each draw
//! would otherwise pay one render pass per draw.
use super::{BIND_UNIFORM, UNIFORM_BYTES, VERSION_BYTES};
use crate::{
    draw::{
        DrawState, ResolvedRange,
        blocks::{BankRetention, BankWords},
    },
    pools::{Containment, RangeAccess},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::blocks::WINDOW_VECTOR_BYTES;
use std::ops::Range;

impl DrawState {
    /// The words of a constant bank of NVN stage `nvn`, `(address, size)` in process memory, that
    /// a program reads at computed offsets and in its first `known_extent` bytes at fixed ones,
    /// with an update window over the updates waiting there. None where the bank needs no window
    /// or can have none, which leaves it to `uniform_range`: no update waits over it, a version
    /// can copy it whole, its pool ends inside it, its bytes lie in several pool runs, the window
    /// is larger than a version, or the CPU cannot know the window's bytes.
    pub(super) fn windowed_uniform(
        &mut self,
        nvn: usize,
        binding: Option<usize>,
        (address, size): (u64, u64),
        known_extent: u32,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<(BankWords, BankRetention)>, HostDriverError> {
        let bound = size.min(UNIFORM_BYTES);
        if bound <= VERSION_BYTES
            || address % self.uniform_alignment() != 0
            || !self.pools.waiting_overlaps(address..address + bound)
        {
            return Ok(None);
        }
        let Some(span) = self
            .pools
            .resolve_bound((address, bound), 1, BIND_UNIFORM)
            .filter(|span| span.size == bound && !span.is_composite())
        else {
            return Ok(None);
        };
        let (start, _) = span.storage();
        let Some(updated) = self.pools.updates_within(&(start..start + bound)) else {
            return Ok(None);
        };
        let window = window_bytes(
            updated.start - start..updated.end - start,
            u64::from(known_extent).min(bound),
        );
        let window_size = window.end - window.start;
        if window_size > VERSION_BYTES
            || self.gpu_bytes_unfinished((start + window.start, window_size))
        {
            return Ok(None);
        }
        let Some(version) = self.version(start + window.start..start + window.end)? else {
            return Ok(None);
        };
        let access = RangeAccess::ReadBesideUpdates;
        let segment = self.segment_buffer_range(
            (address, span.size),
            Containment::Whole,
            access,
            BIND_UNIFORM,
            context,
        )?;
        let bank = match segment {
            Some(range) => range,
            None => self.place_buffer(span, access, BIND_UNIFORM, context)?,
        };
        // A window from the bank's first byte holds the bytes read at fixed offsets, and any other
        // window leaves them as pool storage has them (`window_bytes`).
        let known = if window.start == 0 { version } else { bank };
        let words = BankWords::windowed(
            (known, known_extent),
            (
                version,
                (window.start / WINDOW_VECTOR_BYTES) as u32,
                (window_size / WINDOW_VECTOR_BYTES) as u32,
            ),
            bank,
        );
        if segment.is_some() {
            self.keep_uniform(nvn, binding, (address, size), None);
            return Ok(Some((
                words,
                BankRetention::VersionedSegment((address, bound)),
            )));
        }
        let resolved = ResolvedRange::windowed(bank, (start, bound), &self.pools);
        self.keep_uniform(nvn, binding, (address, size), Some(resolved));
        Ok(Some((words, BankRetention::Versioned)))
    }

    /// Whether the GPU may still have to write bytes of physical `(start, size)` in a way that
    /// `HostPools::version_base` does not see: through device addresses, which can reach any
    /// byte, or as a report.
    fn gpu_bytes_unfinished(&self, (start, size): (u64, u64)) -> bool {
        self.pools.has_unfinished_store() || self.reports.read_in_flight(start, size)
    }
}

/// The bytes of an update window, from the bank's start, for waiting updates that write bytes of
/// `updated`: the whole vectors that hold them, from the bank's first byte when an update writes
/// one of the `known_extent` bytes read at fixed offsets, so that the window serves those loads
/// too. The last vector can end past the bound buffer, never past its pool, whose size is a
/// multiple of the page size.
fn window_bytes(updated: Range<u64>, known_extent: u64) -> Range<u64> {
    let (first, end) = match updated.start < known_extent {
        true => (0, updated.end.max(known_extent)),
        false => (updated.start, updated.end),
    };
    first / WINDOW_VECTOR_BYTES * WINDOW_VECTOR_BYTES..end.next_multiple_of(WINDOW_VECTOR_BYTES)
}
