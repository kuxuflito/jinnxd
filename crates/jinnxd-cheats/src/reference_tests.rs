//! Replays `tests/fixtures/cheats.jsonl`, recorded from a reference
//! implementation: memory writes, run failures, the code-tampering flag and
//! the final memory.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::compiler::compile;
use crate::machine::{PlayerIndex, TamperMachine};
use crate::process::{MemoryFault, ProcessAccess, RegionBases, TamperedProcess};

/// Flat guest memory, laid out as the recording's process: byte-granular
/// mapping, a code region and a log of writes.
pub(crate) struct FlatProcess {
    pid: u64,
    valid: AtomicBool,
    ranges: Mutex<Vec<(u64, Vec<u8>)>>,
    code: Range<u64>,
    writes: Mutex<Vec<(u64, usize, u64)>>,
}

impl FlatProcess {
    /// One 4 KiB range at 0x1000.
    pub(crate) fn new(pid: u64, seed: u64) -> Self {
        Self::with_layout(pid, seed, &[(0x1000, 0x1000)], 0x1000..0x1800)
    }

    /// Ranges filled from SplitMix64(seed), eight little-endian bytes per value.
    fn with_layout(pid: u64, seed: u64, layout: &[(u64, usize)], code: Range<u64>) -> Self {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let ranges = layout
            .iter()
            .map(|&(start, size)| {
                let mut data = Vec::with_capacity(size + 8);
                while data.len() < size {
                    data.extend_from_slice(&next().to_le_bytes());
                }
                data.truncate(size);
                (start, data)
            })
            .collect();
        Self {
            pid,
            valid: AtomicBool::new(true),
            ranges: Mutex::new(ranges),
            code,
            writes: Mutex::default(),
        }
    }

    fn from_record(pid: u64, seed: u64, memory: &Value) -> Self {
        let layout: Vec<(u64, usize)> = memory["ranges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|range| {
                (
                    range[0].as_u64().unwrap(),
                    range[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        let code = &memory["code"];
        Self::with_layout(
            pid,
            seed,
            &layout,
            code[0].as_u64().unwrap()..code[1].as_u64().unwrap(),
        )
    }

    pub(crate) fn set_valid(&self, valid: bool) {
        self.valid.store(valid, Ordering::Relaxed);
    }

    fn with_byte<R>(&self, address: u64, f: impl FnOnce(&mut u8) -> R) -> Option<R> {
        let mut ranges = self.ranges.lock().unwrap();
        let byte = ranges.iter_mut().find_map(|(start, data)| {
            let offset = address.checked_sub(*start)?;
            data.get_mut(usize::try_from(offset).ok()?)
        })?;
        Some(f(byte))
    }

    fn take_writes(&self) -> Vec<(u64, usize, u64)> {
        std::mem::take(&mut *self.writes.lock().unwrap())
    }

    /// FNV-1a over every range in order.
    fn digest(&self) -> String {
        let ranges = self.ranges.lock().unwrap();
        let hash = ranges
            .iter()
            .flat_map(|(_, data)| data)
            .fold(0xCBF2_9CE4_8422_2325u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
            });
        format!("{hash:016x}")
    }
}

impl TamperedProcess for FlatProcess {
    fn pid(&self) -> u64 {
        self.pid
    }

    fn is_valid(&self) -> bool {
        self.valid.load(Ordering::Relaxed)
    }

    fn is_mapped(&self, address: u64) -> bool {
        self.with_byte(address, |_| ()).is_some()
    }

    fn is_range_mapped(&self, address: u64, size: u64) -> bool {
        (0..size).all(|i| self.is_mapped(address.wrapping_add(i)))
    }

    fn code_region(&self) -> Range<u64> {
        self.code.clone()
    }

    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
        let fault = MemoryFault {
            address,
            size: data.len() as u64,
        };
        for (i, byte) in data.iter_mut().enumerate() {
            *byte = self
                .with_byte(address.wrapping_add(i as u64), |value| *value)
                .ok_or(fault)?;
        }
        Ok(())
    }

    fn write(&self, address: u64, data: &[u8]) -> Result<(), MemoryFault> {
        let mut value = [0; 8];
        value[..data.len()].copy_from_slice(data);
        self.writes
            .lock()
            .unwrap()
            .push((address, data.len(), u64::from_le_bytes(value)));
        for (i, &byte) in data.iter().enumerate() {
            self.with_byte(address.wrapping_add(i as u64), |value| *value = byte)
                .unwrap();
        }
        Ok(())
    }
}

fn records() -> impl Iterator<Item = Value> {
    include_str!("../../../tests/fixtures/cheats.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_owned())
        .collect()
}

fn bases(value: &Value) -> RegionBases {
    let base = |index: usize| value[index].as_u64().unwrap();
    RegionBases {
        exe: base(0),
        heap: base(1),
        alias: base(2),
        aslr: base(3),
    }
}

fn writes(value: &Value) -> Vec<Vec<u64>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|write| {
            write
                .as_array()
                .unwrap()
                .iter()
                .map(|field| field.as_u64().unwrap())
                .collect()
        })
        .collect()
}

fn replay_program(record: &Value) {
    let id = record["id"].as_str().unwrap();
    let process = Arc::new(FlatProcess::from_record(
        0x51,
        record["seed"].as_u64().unwrap(),
        &record["memory"],
    ));
    let access = ProcessAccess::new(Arc::clone(&process) as Arc<dyn TamperedProcess>);
    let program = compile(
        record["name"].as_str().unwrap(),
        strings(&record["lines"]),
        bases(&record["bases"]),
    );
    assert_eq!(
        program.is_some(),
        record["compiled"].as_bool().unwrap(),
        "{id}: compiled"
    );
    if let Some(mut program) = program {
        let keys = record["runs"].as_array().unwrap();
        let answers = record["results"].as_array().unwrap();
        assert_eq!(keys.len(), answers.len(), "{id}: runs");
        for (run, (keys, answer)) in keys.iter().zip(answers).enumerate() {
            let keys = keys.as_i64().unwrap();
            access.set_tampered_code_memory(false);
            let failed = program.execute(&access, keys).is_err();
            assert_eq!(failed, !answer["error"].is_null(), "{id} run {run}: error");
            assert_eq!(
                access.tampered_code_memory(),
                answer["tampered"].as_bool().unwrap(),
                "{id} run {run}"
            );
            let expected = writes(&answer["writes"]);
            let actual: Vec<Vec<u64>> = process
                .take_writes()
                .into_iter()
                .map(|(a, size, value)| vec![a, size as u64, value])
                .collect();
            assert_eq!(actual, expected, "{id} run {run}: writes");
        }
    }
    assert_eq!(
        process.digest(),
        record["digest"].as_str().unwrap(),
        "{id}: memory"
    );
}

fn replay_machine(record: &Value) {
    let id = record["id"].as_str().unwrap();
    let processes: Vec<Arc<FlatProcess>> = record["processes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let pid = p["pid"].as_u64().unwrap();
            Arc::new(FlatProcess::from_record(
                pid,
                p["seed"].as_u64().unwrap(),
                &record["memory"],
            ))
        })
        .collect();
    let machine = TamperMachine::new();
    let actions = record["actions"].as_array().unwrap();
    let steps = record["steps"].as_array().unwrap();
    assert_eq!(actions.len(), steps.len());
    for (index, (action, expected)) in actions.iter().zip(steps).enumerate() {
        let mut result = None;
        match action["op"].as_str().unwrap() {
            "install" => {
                let process = &processes[action["process"].as_u64().unwrap() as usize];
                machine.install_without_runner(
                    action["name"].as_str().unwrap(),
                    action["build_id"].as_str().unwrap(),
                    strings(&action["lines"]),
                    Arc::clone(process) as Arc<dyn TamperedProcess>,
                    bases(&action["bases"]),
                );
            }
            "enable" => machine.enable_cheats(strings(&action["names"])),
            "input" => {
                machine.update_input(action["inputs"].as_array().unwrap().iter().map(|input| {
                    (
                        PlayerIndex::from(input[0].as_u64().unwrap()),
                        input[1].as_i64().unwrap(),
                    )
                }))
            }
            "state" => {
                let state = action["state"].as_u64().unwrap();
                // The recording's process states: crashed 3, exiting 5, exited 6.
                processes[action["process"].as_u64().unwrap() as usize]
                    .set_valid(!matches!(state, 3 | 5 | 6));
            }
            "step" => result = Some(machine.advance()),
            other => panic!("unknown action {other}"),
        }
        assert_eq!(
            result,
            expected["result"].as_bool(),
            "{id} action {index}: result"
        );
        let actual: Vec<Vec<u64>> = processes
            .iter()
            .enumerate()
            .flat_map(|(i, process)| {
                process
                    .take_writes()
                    .into_iter()
                    .map(move |(a, size, value)| vec![i as u64, a, size as u64, value])
            })
            .collect();
        assert_eq!(
            actual,
            writes(&expected["writes"]),
            "{id} action {index}: writes"
        );
    }
    let digests: Vec<String> = processes.iter().map(|process| process.digest()).collect();
    assert_eq!(digests, strings(&record["digests"]), "{id}: memory");
}

#[test]
fn runs_and_memory_match_the_recording() {
    let mut count = 0;
    for record in records() {
        match record["kind"].as_str().unwrap() {
            "program" => replay_program(&record),
            "machine" => replay_machine(&record),
            other => panic!("unknown record kind {other}"),
        }
        count += 1;
    }
    assert!(count > 100);
}

/// Guest-supplied cheat text and memory never panic: random instructions,
/// random fields and characters, executed against flat memory.
#[test]
fn random_cheats_do_not_panic() {
    let mut state = 0x5EED_u64;
    let mut next = move |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    const DIGITS: &[u8] = b"0123456789ABCDEFabcdef";
    let process = Arc::new(FlatProcess::new(0x60, 7));
    let access = ProcessAccess::new(Arc::clone(&process) as Arc<dyn TamperedProcess>);
    let bases = RegionBases {
        exe: 0x1000,
        heap: 0x1400,
        alias: 0x1800,
        aslr: 0x1000,
    };
    for _ in 0..3000 {
        let lines: Vec<String> = (0..1 + next(8))
            .map(|_| {
                let words: Vec<String> = (0..1 + next(4))
                    .map(|_| {
                        (0..8)
                            .map(|_| DIGITS[next(DIGITS.len() as u64) as usize] as char)
                            .collect()
                    })
                    .collect();
                let mut line = words.join(" ");
                if line.starts_with('3') && line.len() > 9 {
                    // Bound loop counts so the test stays fast.
                    line.replace_range(9..16, "0000000");
                }
                if next(50) == 0 {
                    line.insert(
                        next(line.len() as u64) as usize,
                        ['x', ' ', '\u{3000}', 'é'][next(4) as usize],
                    );
                }
                line
            })
            .collect();
        if let Some(mut program) = compile("random", &lines, bases) {
            for _ in 0..2 {
                let _ = program.execute(&access, next(u64::MAX) as i64);
            }
        }
    }
}
