//! Startup flag-live closure and synchronized-call fixed point.
use super::probe::{self, Kind};
use super::{Proof, Violation};
use indexmap::IndexMap;
use jinnxd_memory::GuestMemory;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct Sync {
    pub calls: HashSet<u64>,
    pub returns: HashSet<u64>,
    pub reading_calls: HashSet<u64>,
    pub region: HashSet<u64>,
    pub assumed: Vec<Violation>,
}

fn reaches_return(memory: &dyn GuestMemory, start: u64, budget: &mut i32) -> Option<bool> {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(mut pc) = work.pop() {
        while seen.insert(pc) {
            *budget -= 1;
            if *budget < 0 || pc & 3 != 0 {
                return None;
            }
            if !probe::mapped(memory, pc) {
                break;
            }
            let word = probe::word(memory, pc)?;
            let kind = probe::kind(pc, word);
            if !probe::defined(word, kind) {
                break;
            }
            let (reads, writes) = probe::flags(word);
            if reads || kind == Kind::Return {
                return Some(true);
            }
            if writes || matches!(kind, Kind::Call(_) | Kind::Trap) {
                break;
            }
            match kind {
                Kind::Indirect => return None,
                Kind::Jump(target) => {
                    pc = target;
                    continue;
                }
                Kind::Conditional(target) => work.push(target),
                _ => {}
            }
            pc = pc.wrapping_add(4);
        }
    }
    Some(false)
}

pub(super) fn live_return(memory: &dyn GuestMemory, arrival: u64, sync: &mut Sync) -> bool {
    let Some(site) = arrival.checked_sub(4) else {
        return false;
    };
    if !probe::mapped(memory, site) {
        return false;
    }
    let Some(word) = probe::word(memory, site) else {
        return false;
    };
    let Kind::Call(Some(callee)) = probe::kind(site, word) else {
        return false;
    };
    sync.calls.insert(site);
    sync.region.extend([site, arrival]);
    let mut budget = 65536;
    let mut walked = HashSet::new();
    let mut functions = vec![callee];
    while let Some(entry) = functions.pop() {
        if !walked.insert(entry) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut work = vec![entry];
        while let Some(mut pc) = work.pop() {
            while seen.insert(pc) {
                budget -= 1;
                if budget < 0 || pc & 3 != 0 {
                    return false;
                }
                if !probe::mapped(memory, pc) {
                    break;
                }
                sync.region.insert(pc);
                let Some(word) = probe::word(memory, pc) else {
                    return false;
                };
                let kind = probe::kind(pc, word);
                if !probe::defined(word, kind) {
                    break;
                }
                match kind {
                    Kind::Return => {
                        sync.returns.insert(pc);
                        break;
                    }
                    Kind::Indirect | Kind::Call(None) => return false,
                    Kind::Trap => break,
                    Kind::Call(Some(target)) => {
                        match reaches_return(memory, pc.wrapping_add(4), &mut budget) {
                            None => return false,
                            Some(true) => {
                                if !probe::mapped(memory, target) {
                                    return false;
                                }
                                sync.calls.insert(pc);
                                functions.push(target);
                            }
                            Some(false) => {}
                        }
                    }
                    Kind::Jump(target) => {
                        pc = target;
                        continue;
                    }
                    Kind::Conditional(target) => work.push(target),
                    Kind::Other | Kind::Supervisor => {}
                }
                pc = pc.wrapping_add(4);
            }
        }
    }
    true
}

fn passes_flags_on(memory: &dyn GuestMemory, site: u64, reading: &HashSet<u64>) -> bool {
    let Some(word) = probe::word(memory, site) else {
        return true;
    };
    let Kind::Call(Some(callee)) = probe::kind(site, word) else {
        return true;
    };
    let mut budget = 65536;
    let mut seen = HashSet::new();
    let mut work = vec![callee];
    while let Some(mut pc) = work.pop() {
        while seen.insert(pc) {
            budget -= 1;
            if budget < 0 || pc & 3 != 0 {
                return true;
            }
            if !probe::mapped(memory, pc) {
                if pc == callee {
                    return true;
                }
                break;
            }
            let Some(word) = probe::word(memory, pc) else {
                return true;
            };
            let kind = probe::kind(pc, word);
            if !probe::defined(word, kind) {
                break;
            }
            let (reads, writes) = probe::flags(word);
            if reads || matches!(kind, Kind::Return | Kind::Indirect) {
                return true;
            }
            if writes || kind == Kind::Trap {
                break;
            }
            match kind {
                Kind::Call(target) => {
                    if target.is_none() || reading.contains(&pc) {
                        return true;
                    }
                    break;
                }
                Kind::Jump(target) => {
                    pc = target;
                    continue;
                }
                Kind::Conditional(target) => work.push(target),
                _ => {}
            }
            pc = pc.wrapping_add(4);
        }
    }
    false
}

pub(super) fn assume_dead(
    unresolved: &mut Vec<Violation>,
    calls: &HashMap<u64, Vec<u64>>,
    sync: &mut Sync,
) {
    unresolved.retain(|v| {
        if v.kind.starts_with("return site") && (v.site != 0 || v.start >= 4) {
            let site = if v.site != 0 { v.site } else { v.start - 4 };
            sync.calls.insert(site);
            sync.region.extend([site, v.start]);
            sync.assumed.push(Violation { site, ..v.clone() });
            false
        } else if v.kind.starts_with("call target")
            && let Some(sites) = calls.get(&v.start).filter(|sites| !sites.is_empty())
        {
            for &site in sites {
                sync.calls.insert(site);
                sync.region.insert(site);
                sync.reading_calls.insert(site);
            }
            sync.assumed.push(Violation {
                site: if v.site != 0 { v.site } else { sites[0] },
                ..v.clone()
            });
            false
        } else {
            true
        }
    });
}

impl Proof {
    #[expect(
        clippy::too_many_arguments,
        reason = "flag propagation combines discovery frontiers, call edges and separate synchronization findings"
    )]
    pub(super) fn through_synced_calls(
        &self,
        memory: &dyn GuestMemory,
        frontiers: &mut IndexMap<u64, Option<Vec<u64>>>,
        calls: &HashMap<u64, Vec<u64>>,
        returns: &HashSet<u64>,
        unmapped: &HashSet<u64>,
        sync: &mut Sync,
        resolved: &mut Vec<Violation>,
        unresolved: &mut Vec<Violation>,
        address_taken: &mut Vec<Violation>,
    ) {
        sync.reading_calls.extend(unmapped);
        let mut previous = None;
        while previous != Some((sync.reading_calls.len(), sync.calls.len()))
            && unresolved.is_empty()
        {
            previous = Some((sync.reading_calls.len(), sync.calls.len()));
            for &site in &sync.calls {
                if !sync.reading_calls.contains(&site)
                    && passes_flags_on(memory, site, &sync.reading_calls)
                {
                    sync.reading_calls.insert(site);
                }
            }
            // Empty values leave insertion-order holes, matching Dictionary.Remove
            // without shifting later entries or copying every frontier list.
            for index in 0..frontiers.len() {
                let (&start, frontier) = frontiers.get_index(index).unwrap();
                let Some(via) = frontier
                    .as_ref()
                    .and_then(|frontier| {
                        frontier
                            .iter()
                            .find(|site| sync.reading_calls.contains(site))
                    })
                    .copied()
                else {
                    continue;
                };
                frontiers.get_index_mut(index).unwrap().1.take();
                let target_sites = calls.get(&start);
                let is_return = returns.contains(&start);
                if let Some(sites) = target_sites {
                    for &site in sites {
                        sync.calls.insert(site);
                        sync.region.insert(site);
                        sync.reading_calls.insert(site);
                    }
                    resolved.push(Violation {
                        kind: "call target through a synchronized call".into(),
                        start,
                        reader: via,
                        site: 0,
                    });
                }
                if is_return {
                    let v = Violation {
                        kind: "return site through a synchronized call".into(),
                        start,
                        reader: via,
                        site: 0,
                    };
                    if live_return(memory, start, sync) {
                        resolved.push(v);
                    } else {
                        unresolved.push(v);
                    }
                }
                if target_sites.is_none() && !is_return {
                    address_taken.push(Violation {
                        kind: "address-taken target through a synchronized call".into(),
                        start,
                        reader: via,
                        site: 0,
                    });
                }
            }
        }
    }
}
