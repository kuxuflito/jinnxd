//! A64 NZCV arrival probes.
use super::{Proof, Violation};
use crate::guest::ExecutionMode;
use jinnxd_memory::GuestMemory;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Lenient,
    Observers,
    Proven,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Result {
    Dead,
    Live(u64),
    Undetermined(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Other,
    Jump(u64),
    Conditional(u64),
    Call(Option<u64>),
    Return,
    Indirect,
    Supervisor,
    Trap,
}
pub(super) fn kind(pc: u64, word: u32) -> Kind {
    if word == 0 || word & 0xffe0_001f == 0xd420_0000 || word >> 16 == 0 {
        Kind::Trap
    } else if word & 0x7c00_0000 == 0x1400_0000 {
        let target = pc.wrapping_add_signed(((u64::from(word) << 38) as i64) >> 36);
        if word >> 31 != 0 {
            Kind::Call(Some(target))
        } else {
            Kind::Jump(target)
        }
    } else if word & 0xff00_0010 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
        Kind::Conditional(pc.wrapping_add_signed(((u64::from(word >> 5) << 45) as i64) >> 43))
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        Kind::Conditional(pc.wrapping_add_signed(((u64::from(word >> 5) << 50) as i64) >> 48))
    } else if word & 0xfe00_0000 == 0xd600_0000 {
        match (word >> 21) & 3 {
            1 => Kind::Call(None),
            2 => Kind::Return,
            _ => Kind::Indirect,
        }
    } else if word & 0xff00_0000 == 0xd400_0000 {
        if word & 0xffe0_001f == 0xd400_0001 {
            Kind::Supervisor
        } else {
            Kind::Trap
        }
    } else {
        Kind::Other
    }
}

/// Raw flag-use classification is shared by all probe modes. Reading precedes
/// writing when an instruction does both, including ADC, CCMP and FCCMP.
pub(super) fn flags(word: u32) -> (bool, bool) {
    let op0 = (word >> 25) & 15;
    if word & 0xff00_0010 == 0x5400_0000 {
        return (word & 14 != 14, false);
    }
    if matches!(op0, 8 | 9) {
        return (
            false,
            match (word >> 23) & 7 {
                2 => word >> 29 & 1 != 0,
                4 => word >> 29 & 3 == 3,
                _ => false,
            },
        );
    }
    if word & 0xffff_ffe0 == 0xd53b_4200 {
        return (true, false);
    }
    if word & 0xffff_ffe0 == 0xd51b_4200 {
        return (false, true);
    }
    if word & 0xffff_f0ff == 0xd500_401f {
        return (true, true);
    }
    if op0 & 7 == 5 {
        if word >> 28 & 1 == 0 {
            return (
                false,
                if word >> 24 & 1 != 0 {
                    word >> 29 & 1 != 0
                } else {
                    word >> 29 & 3 == 3
                },
            );
        }
        return match word >> 21 & 255 {
            0xd0 if word >> 10 & 63 != 0 => (true, true),
            0xd0 => (true, word >> 29 & 1 != 0),
            0xd2 => (true, true),
            0xd4 => (true, false),
            _ => (false, false),
        };
    }
    if op0 & 7 == 7 && word & 0x5f20_0000 == 0x1e20_0000 {
        if word & 0x3c00 == 0x2000 && word & 7 == 0 {
            return (false, true);
        }
        return match word >> 10 & 3 {
            1 => (true, true),
            3 => (true, false),
            _ => (false, false),
        };
    }
    (false, false)
}

pub(super) fn mapped(memory: &dyn GuestMemory, address: u64) -> bool {
    memory.mapped_size(address, 1) == Some(1)
}
pub(super) fn word(memory: &dyn GuestMemory, address: u64) -> Option<u32> {
    let mut bytes = [0; 4];
    memory.read(address, &mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}
pub(super) fn instruction(memory: &dyn GuestMemory, address: u64, mode: Mode) -> Option<u32> {
    if mode == Mode::Observers {
        memory.fetch_word(address).ok()
    } else {
        word(memory, address)
    }
}
pub(super) fn defined(word: u32, kind: Kind) -> bool {
    matches!(kind, Kind::Trap | Kind::Supervisor)
        || crate::guest::instruction_name(ExecutionMode::A64, word).is_some()
}

impl Proof {
    pub(super) fn probe(
        &self,
        memory: &dyn GuestMemory,
        start: u64,
        mode: Mode,
        frontier: &mut Vec<u64>,
    ) -> Result {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        let result = 'probe: loop {
            let Some(mut pc) = work.pop() else {
                break Result::Dead;
            };
            while seen.insert(pc) {
                if seen.len() > 4096 {
                    break 'probe Result::Undetermined(pc);
                }
                if pc & 3 != 0 || !mapped(memory, pc) {
                    if mode == Mode::Observers {
                        break 'probe Result::Undetermined(pc);
                    }
                    break;
                }
                let Some(word) = instruction(memory, pc, mode) else {
                    break 'probe Result::Undetermined(pc);
                };
                let kind = kind(pc, word);
                if mode == Mode::Observers
                    && (matches!(kind, Kind::Indirect | Kind::Trap) || !defined(word, kind))
                {
                    break 'probe Result::Undetermined(pc);
                }
                if mode == Mode::Proven && !defined(word, kind) {
                    break;
                }
                if mode == Mode::Observers && kind == Kind::Supervisor {
                    break 'probe Result::Live(pc);
                }
                let (reads, writes) = flags(word);
                if reads {
                    break 'probe Result::Live(pc);
                }
                if writes {
                    break;
                }
                match kind {
                    Kind::Indirect => {
                        if mode == Mode::Proven {
                            self.stale_indirect
                                .lock()
                                .unwrap()
                                .entry(pc)
                                .or_insert(matches!(word >> 5 & 31, 16 | 17));
                        }
                        break;
                    }
                    Kind::Call(_) => {
                        if mode == Mode::Proven {
                            if self.sync.lock().unwrap().reading_calls.contains(&pc) {
                                break 'probe Result::Live(pc);
                            }
                            frontier.push(pc);
                        }
                        break;
                    }
                    Kind::Return | Kind::Trap => break,
                    Kind::Jump(target) => {
                        pc = target;
                        continue;
                    }
                    Kind::Conditional(target) => work.push(target),
                    Kind::Other | Kind::Supervisor => {}
                }
                pc = pc.wrapping_add(4);
            }
        };
        if mode == Mode::Proven {
            let mut stale = self.stale.lock().unwrap();
            for pc in seen {
                let bits = stale.entry(pc >> 12).or_insert([0; 16]);
                let index = ((pc & 0xfff) >> 2) as usize;
                bits[index >> 6] |= 1 << (index & 63);
            }
        }
        result
    }
    pub(super) fn check(
        &self,
        memory: &dyn GuestMemory,
        label: &str,
        start: u64,
        mode: Mode,
        frontiers: &mut indexmap::IndexMap<u64, Option<Vec<u64>>>,
    ) -> Option<Violation> {
        let mut frontier = Vec::new();
        match self.probe(memory, start, mode, &mut frontier) {
            Result::Dead => {
                if !frontier.is_empty() {
                    frontiers.insert(start, Some(frontier));
                }
                None
            }
            Result::Live(reader) => Some(Violation {
                kind: label.into(),
                start,
                reader,
                site: 0,
            }),
            Result::Undetermined(reader) => Some(Violation {
                kind: format!("{label} (undetermined)"),
                start,
                reader,
                site: 0,
            }),
        }
    }
}
