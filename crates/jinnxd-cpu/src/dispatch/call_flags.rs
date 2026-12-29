//! Session-wide call-boundary NZCV proof and its persisted prescan records (CBF2).
mod diagnostics;
mod incremental;
mod startup;
pub use startup::{Startup, StartupSource};
mod probe;
pub mod record;
mod resolve;
mod scan;
mod snapshot;
#[cfg(test)]
mod tests;
mod transfers;
use indexmap::IndexMap;
use jinnxd_memory::GuestMemory;
use probe::{Kind, Mode};
use resolve::Sync;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU8, Ordering},
    },
};

/// Candidate and call-site sets collected by one prescan, under the one
/// configuration the prescan read at its start.
struct Scan {
    configuration: Configuration,
    address_taken: Vec<Violation>,
    sources: HashMap<u64, &'static str>,
    probed: HashSet<u64>,
    unmapped: HashSet<u64>,
    frontiers: IndexMap<u64, Option<Vec<u64>>>,
    calls: HashMap<u64, Vec<u64>>,
    returns: HashSet<u64>,
    call_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub kind: String,
    pub start: u64,
    pub reader: u64,
    pub site: u64,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub sync_calls: Vec<u64>,
    pub sync_returns: Vec<u64>,
    pub reading_calls: Vec<u64>,
    pub sync_region: Vec<u64>,
    pub coverage: Vec<Range<u64>>,
    pub arrivals: Vec<u64>,
    pub stale_indirect: Vec<(u64, bool)>,
    pub stale_branches: Vec<(u64, u64)>,
    pub stale_pages: Vec<(u64, [u64; 16])>,
    pub assumed_dead: Vec<Violation>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Configuration {
    Off,
    Proven,
    Audit,
    Unchecked,
}
impl Configuration {
    fn probe_mode(self) -> Mode {
        match self {
            Self::Proven => Mode::Proven,
            Self::Audit => Mode::Observers,
            Self::Off | Self::Unchecked => Mode::Lenient,
        }
    }
}
/// Emission identity attached to each executable owner and its cache payload.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryPolicy {
    #[default]
    Full = 0,
    Elide = 1,
    Audit = 2,
}
impl BoundaryPolicy {
    pub fn parse(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Full),
            1 => Some(Self::Elide),
            2 => Some(Self::Audit),
            _ => None,
        }
    }
}
/// Exact proof decisions under which a native body was emitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Emission {
    pub policy: BoundaryPolicy,
    pub digest: u64,
}
impl Emission {
    pub fn current() -> Self {
        let proof = session();
        let policy = proof.boundary_policy();
        Self {
            policy,
            digest: if policy == BoundaryPolicy::Full {
                0
            } else {
                proof.sync_digest()
            },
        }
    }
    pub fn admitted(self) -> bool {
        session().admits_policy(self.policy, self.digest)
    }
    pub fn elides(self) -> bool {
        self.policy == BoundaryPolicy::Elide
    }
    pub fn tagged(self) -> bool {
        self.policy != BoundaryPolicy::Full
    }
}
#[derive(Default)]
struct Coverage {
    ranges: Vec<Range<u64>>,
    dirty: Vec<Range<u64>>,
}
#[derive(Default)]
struct Index {
    arrivals: Vec<u64>,
    arrivals_added: Vec<u64>,
    branches: Vec<(u64, u64)>,
    branches_added: Vec<(u64, u64)>,
}
struct Environment {
    explicit: bool,
    configuration: Configuration,
    address_taken_vetoes: bool,
}
static CONFIG_LOGS: AtomicU8 = AtomicU8::new(0);
static ENVIRONMENT: LazyLock<Environment> = LazyLock::new(|| {
    let explicit = std::env::var_os("JINNXD_CPU_CALL_FLAGS").is_some();
    let configuration =
        if !prerequisites() || std::env::var("JINNXD_CPU_CALL_FLAGS").as_deref() != Ok("1") {
            Configuration::Off
        } else {
            match std::env::var("JINNXD_CPU_CALL_FLAGS_CHECKS").as_deref() {
                Err(_) | Ok("") | Ok("2") => Configuration::Proven,
                Ok("0") => Configuration::Unchecked,
                _ => Configuration::Audit,
            }
        };
    Environment {
        explicit,
        configuration,
        address_taken_vetoes: std::env::var("JINNXD_CPU_CALL_FLAGS_ADDRTAKEN").as_deref()
            == Ok("1"),
    }
});
pub(crate) fn configured_mode(elide: bool) -> Configuration {
    if ENVIRONMENT.explicit {
        ENVIRONMENT.configuration
    } else if elide && prerequisites() {
        Configuration::Proven
    } else {
        Configuration::Off
    }
}

fn prerequisites() -> bool {
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    {
        crate::x86_64::compiler::packed_nzcv_supported()
            && std::env::var("JINNXD_CPU_PACKED_NZCV").as_deref() != Ok("0")
    }
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    {
        false
    }
}

/// A session's claim on the proof, which the next `Proof::configure` ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofClaim(u64);

/// Each part of the proof has its own lock. No memory callback runs while a
/// coverage/text/sync/stale/index lock is held. Incremental sweeps serialize with each other while
/// ordinary compiler decisions take only sync.
pub struct Proof {
    configuration: AtomicU8,
    state: AtomicU8,
    ever_armed: AtomicU8,
    /// The claim of the session that configured the proof last. Locked while
    /// the proof is cleared, before the locks of its parts.
    claim: Mutex<ProofClaim>,
    incremental: Mutex<()>,
    coverage: Mutex<Coverage>,
    text: Mutex<Vec<Range<u64>>>,
    sync: Mutex<Sync>,
    stale: Mutex<HashMap<u64, [u64; 16]>>,
    stale_indirect: Mutex<HashMap<u64, bool>>,
    index: Mutex<Index>,
    violations: Mutex<Vec<Violation>>,
    address_taken: Mutex<Vec<Violation>>,
    address_taken_vetoes: bool,
}
impl Proof {
    pub fn new(configuration: Configuration, address_taken_vetoes: bool) -> Self {
        Self {
            configuration: AtomicU8::new(configuration as u8),
            state: AtomicU8::new(0),
            ever_armed: AtomicU8::new(0),
            claim: Mutex::new(ProofClaim(0)),
            incremental: Mutex::new(()),
            coverage: Mutex::new(Coverage::default()),
            text: Mutex::new(Vec::new()),
            sync: Mutex::new(Sync::default()),
            stale: Mutex::new(HashMap::new()),
            stale_indirect: Mutex::new(HashMap::new()),
            index: Mutex::new(Index::default()),
            violations: Mutex::new(Vec::new()),
            address_taken: Mutex::new(Vec::new()),
            address_taken_vetoes,
        }
    }
    pub fn configuration(&self) -> Configuration {
        match self.configuration.load(Ordering::Acquire) {
            1 => Configuration::Proven,
            2 => Configuration::Audit,
            3 => Configuration::Unchecked,
            _ => Configuration::Off,
        }
    }
    /// Claims the empty proof for a session before guest loading. A preparation that was left
    /// behind may still hold the previous claim; its later `end_session` changes nothing.
    pub fn configure(&self, elide: bool) -> ProofClaim {
        let mut claim = self.claim.lock().unwrap();
        claim.0 += 1;
        self.clear();
        self.select_configuration(elide);
        *claim
    }
    /// Empties the proof at the session's end, unless another session has claimed it.
    pub fn end_session(&self, session: ProofClaim) {
        let claim = self.claim.lock().unwrap();
        if *claim == session {
            self.clear();
        }
    }
    /// Any explicit environment value keeps the environment's selection, including the audit and
    /// unchecked modes that only the environment can select.
    fn select_configuration(&self, elide: bool) {
        if ENVIRONMENT.explicit {
            if log::log_enabled!(target: "Cpu", log::Level::Info)
                && CONFIG_LOGS.fetch_or(1, Ordering::Relaxed) & 1 == 0
            {
                log::info!(target: "Cpu", "Call-boundary flags: JINNXD_CPU_CALL_FLAGS overrides the host setting.");
            }
            return;
        }
        let configuration = configured_mode(elide);
        self.configuration
            .store(configuration as u8, Ordering::Release);
        if elide && !prerequisites() && CONFIG_LOGS.fetch_or(2, Ordering::Relaxed) & 2 == 0 {
            log::info!(target: "Cpu", "Call-boundary flags require x64 and packed NZCV.");
        }
    }
    pub(in crate::dispatch) fn persistence_allowed(&self) -> bool {
        matches!(
            self.configuration(),
            Configuration::Off | Configuration::Proven
        ) || self.active()
    }
    pub fn boundary_policy(&self) -> BoundaryPolicy {
        if !self.active() {
            return BoundaryPolicy::Full;
        }
        match self.configuration() {
            Configuration::Proven | Configuration::Unchecked => BoundaryPolicy::Elide,
            Configuration::Audit => BoundaryPolicy::Audit,
            Configuration::Off => BoundaryPolicy::Full,
        }
    }
    pub fn admits_policy(&self, policy: BoundaryPolicy, digest: u64) -> bool {
        if policy == BoundaryPolicy::Full {
            return digest == 0;
        }
        self.boundary_policy() == policy && self.sync_digest() == digest
    }
    pub fn active(&self) -> bool {
        self.state.load(Ordering::Acquire) == 1
    }
    pub fn ever_armed(&self) -> bool {
        self.ever_armed.load(Ordering::Acquire) != 0
    }
    pub fn register_text_range(&self, address: u64, size: u64) {
        if self.configuration() != Configuration::Off && size != 0 {
            self.text
                .lock()
                .unwrap()
                .push(address..address.wrapping_add(size));
        }
    }
    pub fn must_sync_call(&self, pc: u64) -> bool {
        self.sync.lock().unwrap().calls.contains(&pc)
    }
    pub fn must_sync_return(&self, pc: u64) -> bool {
        self.sync.lock().unwrap().returns.contains(&pc)
    }
    pub fn sync_digest(&self) -> u64 {
        let sync = self.sync.lock().unwrap();
        if sync.calls.is_empty() && sync.returns.is_empty() {
            return 0;
        }
        let mut calls: Vec<_> = sync.calls.iter().copied().collect();
        calls.sort_unstable();
        let mut returns: Vec<_> = sync.returns.iter().copied().collect();
        returns.sort_unstable();
        calls
            .into_iter()
            .chain([0])
            .chain(returns)
            .fold(1469598103934665603, |hash, address| {
                (hash ^ address).wrapping_mul(1099511628211)
            })
    }
    fn disable(&self, violation: Violation) -> bool {
        let active = self.state.swap(2, Ordering::AcqRel) == 1;
        log::warn!(target: "Cpu", "Call-boundary flags: transfer at {:#x}, target {:#x} ({}), reader or unresolved path {:#x}; {}.",
            violation.site, violation.start, violation.kind, violation.reader,
            if active { "disabling and retiring eliding translations" } else { "stays disabled" });
        self.violations.lock().unwrap().push(violation);
        active
    }
    fn is_stale(&self, pc: u64) -> bool {
        let index = ((pc & 0xfff) >> 2) as usize;
        self.stale
            .lock()
            .unwrap()
            .get(&(pc >> 12))
            .is_some_and(|bits| bits[index >> 6] & (1 << (index & 63)) != 0)
    }
    fn instruction_ranges(&self, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let text = self.text.lock().unwrap().clone();
        let mut result = Vec::new();
        for &(start, size) in ranges {
            let end = start.wrapping_add(size);
            let mut clipped = false;
            for range in &text {
                let lo = start.max(range.start);
                let hi = end.min(range.end);
                if lo < hi {
                    result.push((lo, hi - lo));
                    clipped = true;
                }
            }
            if !clipped {
                result.push((start, size));
            }
        }
        result
    }
    pub fn prescan(&self, memory: &dyn GuestMemory, ranges: &[(u64, u64)]) -> Vec<Violation> {
        self.prescan_inner(memory, ranges, false)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "prescan updates shared discovery sets and records violations for one candidate"
    )]
    fn candidate(
        &self,
        memory: &dyn GuestMemory,
        target: u64,
        source: &'static str,
        sources: &mut HashMap<u64, &'static str>,
        ranges: &[(u64, u64)],
        probed: &mut HashSet<u64>,
        violations: &mut Vec<Violation>,
        frontiers: &mut IndexMap<u64, Option<Vec<u64>>>,
    ) {
        if self.configuration() == Configuration::Proven
            && target & 3 == 0
            && ranges
                .iter()
                .any(|&(start, size)| target >= start && target - start < size)
            && probe::mapped(memory, target)
            && probed.insert(target)
        {
            sources.insert(target, source);
            if let Some(v) = self.check(
                memory,
                "address-taken target",
                target,
                Mode::Proven,
                frontiers,
            ) {
                violations.push(v);
            }
        }
    }
    fn prescan_inner(
        &self,
        memory: &dyn GuestMemory,
        ranges: &[(u64, u64)],
        incremental: bool,
    ) -> Vec<Violation> {
        let configuration = self.configuration();
        if configuration == Configuration::Off {
            return Vec::new();
        }
        let mode = configuration.probe_mode();
        let proven = configuration == Configuration::Proven;
        // The mapped query must not read bytes or run tracking callbacks. Missing an owner's
        // mapped-only capability cannot establish proof coverage.
        if ranges
            .iter()
            .any(|&(start, _)| memory.mapped_size(start, 1).is_none())
        {
            let violation = Violation {
                kind: "mapped query unavailable".into(),
                start: ranges.first().map_or(0, |range| range.0),
                reader: 0,
                site: 0,
            };
            self.disable(violation.clone());
            return vec![violation];
        }
        let mut violations = Vec::new();
        let mut scan = Scan {
            configuration,
            address_taken: Vec::new(),
            sources: HashMap::new(),
            probed: HashSet::new(),
            unmapped: HashSet::new(),
            frontiers: IndexMap::new(),
            calls: HashMap::new(),
            returns: HashSet::new(),
            call_count: 0,
        };
        let instruction_ranges = self.instruction_ranges(ranges);
        self.scan_instructions(
            memory,
            ranges,
            &instruction_ranges,
            incremental,
            &mut scan,
            &mut violations,
        );
        if proven {
            self.scan_pointers(memory, ranges, &mut scan);
        }
        if proven && incremental {
            self.probe_entries_into(memory, ranges, &mut violations, &mut scan.probed, mode);
        }
        let mut resolved = Vec::new();
        let mut assumed = Vec::new();
        if proven && !incremental {
            violations =
                self.resolve_startup(memory, &mut scan, violations, &mut resolved, &mut assumed);
        }
        if proven && !incremental && violations.is_empty() {
            self.log_sites(memory, &resolved, &assumed);
        }
        self.dump_sites(
            memory,
            &scan.sources,
            incremental,
            &resolved,
            &assumed,
            &violations,
            &scan.address_taken,
        );
        if !incremental {
            *self.address_taken.lock().unwrap() = scan.address_taken.clone();
        }
        if self.address_taken_vetoes {
            violations.extend(std::mem::take(&mut scan.address_taken));
        }
        if violations.is_empty() {
            self.arm(
                memory,
                ranges,
                &instruction_ranges,
                scan,
                incremental,
                resolved.len(),
            );
        } else {
            for violation in &violations {
                self.disable(violation.clone());
            }
        }
        violations
    }

    /// Instruction words: ADR/ADRP+ADD address-taken candidates (proof mode),
    /// call targets and return sites.
    fn scan_instructions(
        &self,
        memory: &dyn GuestMemory,
        ranges: &[(u64, u64)],
        instruction_ranges: &[(u64, u64)],
        incremental: bool,
        scan: &mut Scan,
        violations: &mut Vec<Violation>,
    ) {
        let mode = scan.configuration.probe_mode();
        let proven = scan.configuration == Configuration::Proven;
        for &(start, size) in instruction_ranges {
            let mut reader = scan::Reader::new(memory, start, size);
            let mut adrp = HashMap::new();
            let mut offset = (4 - (start & 3)) & 3;
            while offset <= size && size - offset >= 4 {
                let Some(pc) = start.checked_add(offset) else {
                    violations.push(Violation {
                        kind: "range (undetermined)".into(),
                        start,
                        reader: start,
                        site: 0,
                    });
                    break;
                };
                offset += 4;
                if !reader.mapped(pc) {
                    continue;
                }
                let word = if mode == Mode::Observers {
                    probe::instruction(memory, pc, mode)
                } else {
                    reader.read(pc).map(u32::from_le_bytes)
                };
                let Some(word) = word else {
                    violations.push(Violation {
                        kind: "prescan read (undetermined)".into(),
                        start: pc,
                        reader: pc,
                        site: 0,
                    });
                    break;
                };
                if proven {
                    if word & 0x9f00_0000 == 0x1000_0000 {
                        self.candidate(
                            memory,
                            pc.wrapping_add(adr_immediate(word)),
                            "adr",
                            &mut scan.sources,
                            ranges,
                            &mut scan.probed,
                            &mut scan.address_taken,
                            &mut scan.frontiers,
                        );
                    } else if word & 0x9f00_0000 == 0x9000_0000 {
                        adrp.insert(
                            word & 31,
                            ((pc & !0xfff).wrapping_add(adr_immediate(word) << 12), pc),
                        );
                    } else if word & 0x7f80_0000 == 0x1100_0000
                        && let Some(&(page, definition)) = adrp.get(&(word >> 5 & 31))
                        && pc.wrapping_sub(definition) <= 0x1000
                    {
                        let mut immediate = u64::from(word >> 10 & 0xfff);
                        if word >> 22 & 1 != 0 {
                            immediate <<= 12;
                        }
                        self.candidate(
                            memory,
                            page.wrapping_add(immediate),
                            "adrp+add",
                            &mut scan.sources,
                            ranges,
                            &mut scan.probed,
                            &mut scan.address_taken,
                            &mut scan.frontiers,
                        );
                    }
                }
                let Kind::Call(target) = probe::kind(pc, word) else {
                    continue;
                };
                if let Some(target) = target {
                    if proven && !probe::mapped(memory, target) {
                        scan.unmapped.insert(pc);
                    }
                    if proven && !incremental {
                        scan.calls.entry(target).or_default().push(pc);
                    }
                    if scan.probed.insert(target)
                        && let Some(v) =
                            self.check(memory, "call target", target, mode, &mut scan.frontiers)
                    {
                        violations.push(v);
                    }
                }
                scan.call_count += 1;
                if proven && !incremental {
                    scan.returns.insert(pc.wrapping_add(4));
                }
                if scan.probed.insert(pc.wrapping_add(4))
                    && let Some(v) = self.check(
                        memory,
                        "return site",
                        pc.wrapping_add(4),
                        mode,
                        &mut scan.frontiers,
                    )
                {
                    violations.push(v);
                }
            }
        }
    }
    /// Pointer-sized data words naming code are address-taken candidates.
    fn scan_pointers(&self, memory: &dyn GuestMemory, ranges: &[(u64, u64)], scan: &mut Scan) {
        for &(start, size) in ranges {
            let mut reader = scan::Reader::new(memory, start, size);
            let mut offset = (8 - (start & 7)) & 7;
            while offset <= size && size - offset >= 8 {
                let Some(pc) = start.checked_add(offset) else {
                    break;
                };
                offset += 4;
                if !reader.mapped(pc) || !reader.mapped(pc.wrapping_add(7)) {
                    continue;
                }
                if let Some(bytes) = reader.read(pc) {
                    self.candidate(
                        memory,
                        u64::from_le_bytes(bytes),
                        "pointer",
                        &mut scan.sources,
                        ranges,
                        &mut scan.probed,
                        &mut scan.address_taken,
                        &mut scan.frontiers,
                    );
                }
            }
        }
    }
    /// Startup proof: resolves return-site violations through live returns,
    /// dead-call assumptions and synchronized calls.
    fn resolve_startup(
        &self,
        memory: &dyn GuestMemory,
        scan: &mut Scan,
        violations: Vec<Violation>,
        resolved: &mut Vec<Violation>,
        assumed: &mut Vec<Violation>,
    ) -> Vec<Violation> {
        let mut sync = Sync::default();
        let mut unresolved = Vec::new();
        for v in violations {
            if v.kind == "return site" && resolve::live_return(memory, v.start, &mut sync) {
                resolved.push(v);
            } else {
                unresolved.push(v);
            }
        }
        loop {
            resolve::assume_dead(&mut unresolved, &scan.calls, &mut sync);
            if !unresolved.is_empty() {
                break;
            }
            self.through_synced_calls(
                memory,
                &mut scan.frontiers,
                &scan.calls,
                &scan.returns,
                &scan.unmapped,
                &mut sync,
                resolved,
                &mut unresolved,
                &mut scan.address_taken,
            );
            if unresolved.is_empty() {
                break;
            }
        }
        if unresolved.is_empty() && (!self.address_taken_vetoes || scan.address_taken.is_empty()) {
            *assumed = sync.assumed.clone();
            let mut current = self.sync.lock().unwrap();
            current.calls.extend(sync.calls);
            current.returns.extend(sync.returns);
            current.region.extend(sync.region);
            current.reading_calls.extend(sync.reading_calls);
            current.assumed.extend(sync.assumed);
        } else {
            unresolved.extend(sync.assumed);
            unresolved.extend(resolved.iter().cloned());
            resolved.clear();
        }
        unresolved
    }
    /// Records proof coverage and arms the session after a clean prescan.
    fn arm(
        &self,
        memory: &dyn GuestMemory,
        ranges: &[(u64, u64)],
        instruction_ranges: &[(u64, u64)],
        scan: Scan,
        incremental: bool,
        resolved: usize,
    ) {
        let configuration = scan.configuration;
        let proven = configuration == Configuration::Proven;
        if proven {
            self.coverage.lock().unwrap().ranges.extend(
                ranges
                    .iter()
                    .filter(|(_, size)| *size != 0)
                    .map(|&(start, size)| start..start.wrapping_add(size)),
            );
            self.sync.lock().unwrap().calls.extend(scan.unmapped);
            let mut index = self.index.lock().unwrap();
            let mut arrivals: Vec<_> = scan.probed.into_iter().collect();
            arrivals.sort_unstable();
            if index.arrivals.is_empty() {
                index.arrivals = arrivals;
            } else {
                index.arrivals_added.extend(arrivals);
            }
            drop(index);
            self.index_stale_branches(
                memory,
                if incremental {
                    Some(instruction_ranges)
                } else {
                    None
                },
            );
        }
        if self
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.ever_armed.store(1, Ordering::Release);
            log::info!(target: "Cpu", "Call-boundary flags {:?} enabled: {} calls; {} flag-live sites resolved.", configuration, scan.call_count, resolved);
        }
    }
}
fn adr_immediate(word: u32) -> u64 {
    let immediate = u64::from((word >> 29 & 3) | ((word >> 5 & 0x7ffff) << 2));
    (((immediate << 43) as i64) >> 43) as u64
}

/// The host claims the proof once before loading a title. Later processes in
/// that title share its proof sets and merge their startup sweeps.
pub fn session() -> &'static Proof {
    static SESSION: LazyLock<Proof> =
        LazyLock::new(|| Proof::new(ENVIRONMENT.configuration, ENVIRONMENT.address_taken_vetoes));
    &SESSION
}
