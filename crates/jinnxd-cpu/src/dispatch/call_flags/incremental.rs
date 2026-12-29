//! Coverage, stale arrival indexes and changed-code proof.
use super::probe::{self, Kind, Mode};
use super::{Proof, Violation};
use indexmap::IndexMap;
use jinnxd_memory::GuestMemory;
use std::collections::HashSet;

fn overlap(start: u64, size: u64, range: &std::ops::Range<u64>) -> bool {
    start < range.end && range.start < start.wrapping_add(size)
}
impl Proof {
    fn covered(&self, address: u64, size: u64) -> bool {
        let end = address.wrapping_add(size.max(1));
        self.coverage
            .lock()
            .unwrap()
            .ranges
            .iter()
            .any(|range| address >= range.start && end <= range.end)
    }
    pub(super) fn index_stale_branches(
        &self,
        memory: &dyn GuestMemory,
        added: Option<&[(u64, u64)]>,
    ) {
        let ranges = match added {
            Some(ranges) => ranges.to_vec(),
            None => {
                let text = self.text.lock().unwrap().clone();
                let ranges = if text.is_empty() {
                    self.coverage
                        .lock()
                        .unwrap()
                        .ranges
                        .iter()
                        .filter(|range| range.end != u64::MAX)
                        .cloned()
                        .collect()
                } else {
                    text
                };
                ranges
                    .into_iter()
                    .map(|range| (range.start, range.end - range.start))
                    .collect()
            }
        };
        let mut branches = Vec::new();
        for (start, size) in ranges {
            let mut reader = super::scan::Reader::new(memory, start, size);
            let end = start.wrapping_add(size);
            let mut pc = start.wrapping_add(3) & !3;
            while pc.checked_add(4).is_some_and(|next| next <= end) {
                if !reader.mapped(pc) {
                    pc = (pc | 0xfff).wrapping_add(1);
                    continue;
                }
                let Some(word) = reader.read(pc).map(u32::from_le_bytes) else {
                    self.disable(Violation {
                        kind: "stale branch read (undetermined)".into(),
                        start: pc,
                        reader: pc,
                        site: 0,
                    });
                    return;
                };
                if let Kind::Jump(target) | Kind::Conditional(target) = probe::kind(pc, word)
                    && self.is_stale(pc)
                {
                    branches.push((target, pc));
                }
                pc = pc.wrapping_add(4);
            }
        }
        let mut index = self.index.lock().unwrap();
        if added.is_some() {
            index.branches_added.extend(branches);
        } else {
            branches.sort_by_key(|branch| branch.0);
            index.branches = branches;
        }
    }
    pub(super) fn probe_entries_into(
        &self,
        memory: &dyn GuestMemory,
        ranges: &[(u64, u64)],
        violations: &mut Vec<Violation>,
        probed: &mut HashSet<u64>,
        mode: Mode,
    ) {
        let index = self.index.lock().unwrap();
        let arrivals: Vec<_> = index
            .arrivals
            .iter()
            .chain(&index.arrivals_added)
            .copied()
            .collect();
        let branches: Vec<_> = index
            .branches
            .iter()
            .chain(&index.branches_added)
            .copied()
            .collect();
        drop(index);
        let mut frontiers = IndexMap::new();
        for &(start, size) in ranges {
            let end = start.wrapping_add(size);
            for arrival in arrivals.iter().copied().filter(|&a| a >= start && a < end) {
                if probed.insert(arrival)
                    && let Some(v) = self.check(
                        memory,
                        "arrival point in changed code",
                        arrival,
                        mode,
                        &mut frontiers,
                    )
                {
                    violations.push(v);
                }
            }
            for (target, _) in branches
                .iter()
                .copied()
                .filter(|&(target, _)| target >= start && target < end)
            {
                if probed.insert(target)
                    && let Some(v) =
                        self.check(memory, "stale jump entry", target, mode, &mut frontiers)
                {
                    violations.push(v);
                }
            }
            if start >= 4 && probe::mapped(memory, start - 4) && probe::mapped(memory, start) {
                let Some(before) = probe::word(memory, start - 4) else {
                    violations.push(Violation {
                        kind: "changed-code predecessor read (undetermined)".into(),
                        start,
                        reader: start - 4,
                        site: 0,
                    });
                    continue;
                };
                let kind = probe::kind(start - 4, before);
                let label = if matches!(kind, Kind::Call(_)) && probed.insert(start) {
                    Some("return site")
                } else if matches!(kind, Kind::Other | Kind::Supervisor | Kind::Conditional(_))
                    && self.is_stale(start - 4)
                    && !probe::flags(before).1
                    && probed.insert(start)
                {
                    Some("stale fall-through entry")
                } else {
                    None
                };
                if let Some(label) = label
                    && let Some(v) = self.check(memory, label, start, mode, &mut frontiers)
                {
                    violations.push(v);
                }
            }
        }
    }
    /// Returns true only when this check disabled an active proof. Its caller retires eliding
    /// entries, while generated frames already in flight retain the old executable owners.
    pub fn ensure_covered(&self, memory: &dyn GuestMemory, address: u64, size: u64) -> bool {
        if self.configuration() != super::Configuration::Proven
            || !self.active()
            || self.covered(address, size)
        {
            return false;
        }
        let _incremental = self.incremental.lock().unwrap();
        if !self.active() || self.covered(address, size) {
            return false;
        }
        let mut regions: Vec<_> = std::mem::take(&mut self.coverage.lock().unwrap().dirty)
            .into_iter()
            .map(|range| (range.start, range.end - range.start))
            .collect();
        let end = address.wrapping_add(size.max(1));
        let mut page = address & !0xfff;
        let free = |page: u64, regions: &[(u64, u64)]| {
            probe::mapped(memory, page)
                && !regions.iter().any(|&(start, size)| {
                    page < start.wrapping_add(size) && start < page.wrapping_add(0x1000)
                })
                && !self
                    .coverage
                    .lock()
                    .unwrap()
                    .ranges
                    .iter()
                    .any(|range| overlap(page, 0x1000, range))
        };
        while page < end {
            if !free(page, &regions) {
                page = page.wrapping_add(0x1000);
                continue;
            }
            let mut lo = page;
            let mut hi = page.wrapping_add(0x1000);
            while lo > 0 && page - lo < 0x800_0000 && free(lo - 0x1000, &regions) {
                lo -= 0x1000;
            }
            while hi < u64::MAX - 0x1000 && hi - page < 0x800_0000 && free(hi, &regions) {
                hi += 0x1000;
            }
            regions.push((lo, hi - lo));
            page = hi;
        }
        if regions.is_empty() {
            return false;
        }
        self.prescan_inner(memory, &regions, true);
        !self.active()
    }
    pub fn drop_coverage(&self, memory: &dyn GuestMemory, address: u64, size: u64) -> bool {
        if self.configuration() != super::Configuration::Proven || !self.active() || size == 0 {
            return false;
        }
        let end = address.wrapping_add(size);
        let mut coverage = self.coverage.lock().unwrap();
        let mut dropped = false;
        for index in (0..coverage.ranges.len()).rev() {
            let range = &coverage.ranges[index];
            if overlap(address, size, range) {
                let range = coverage.ranges.remove(index);
                coverage
                    .dirty
                    .push(range.start.max(address)..range.end.min(end));
                dropped = true;
                if range.start < address {
                    coverage.ranges.push(range.start..address);
                }
                if end < range.end {
                    coverage.ranges.push(end..range.end);
                }
            }
        }
        drop(coverage);
        if !dropped {
            return false;
        }
        let sync = self.sync.lock().unwrap();
        let touches_sync = if size / 4 < sync.region.len() as u64 {
            (0..(size / 4 + 1).min(i32::MAX as u64)).any(|index| {
                sync.region
                    .contains(&((address & !3).wrapping_add(index * 4)))
            })
        } else {
            sync.region.iter().any(|&pc| pc >= address && pc < end)
        };
        drop(sync);
        if touches_sync {
            return self.disable(Violation {
                kind: "modified flag-live region".into(),
                start: address,
                reader: address,
                site: 0,
            });
        }
        let _incremental = self.incremental.lock().unwrap();
        let regions = std::mem::take(&mut self.coverage.lock().unwrap().dirty);
        let mut mapped = Vec::new();
        for range in regions {
            let mut all = true;
            let mut page = range.start & !0xfff;
            while page < range.end {
                all &= probe::mapped(memory, page);
                page = page.wrapping_add(0x1000);
            }
            if all {
                mapped.push((range.start, range.end - range.start));
            }
        }
        if mapped.is_empty() {
            return false;
        }
        self.prescan_inner(memory, &mapped, true);
        !self.active()
    }
}
