//! Comparison with `tests/fixtures/vic.jsonl`, recorded from a reference
//! implementation. Each case replays its executes on one
//! [`Vic`] over the same seeded memory and compares every memory write.

use crate::{ConfigStruct, DeviceMemory, MemoryFault, PlaneOffsets, Vic, VicError};
use serde_json::Value;

const FIXTURE: &str = include_str!("../../../tests/fixtures/vic.jsonl");

/// Flat memory at address 0 that logs writes as (address, length, FNV-1a).
pub(crate) struct Flat {
    bytes: Vec<u8>,
    pub(crate) writes: Vec<(u64, u64, String)>,
}

impl Flat {
    pub(crate) fn seeded(size: usize, seed: u64) -> Self {
        let mut state = seed;
        let mut bytes = Vec::with_capacity(size);
        for _ in 0..size / 8 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            bytes.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        Self {
            bytes,
            writes: Vec::new(),
        }
    }

    fn range(&self, address: u64, size: usize) -> Result<std::ops::Range<usize>, MemoryFault> {
        let fault = MemoryFault {
            address,
            size: size as u64,
        };
        let start = usize::try_from(address).map_err(|_| fault)?;
        let end = start
            .checked_add(size)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(fault)?;
        Ok(start..end)
    }
}

impl DeviceMemory for Flat {
    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
        data.copy_from_slice(&self.bytes[self.range(address, data.len())?]);
        Ok(())
    }

    fn write(&mut self, address: u64, data: &[u8]) -> Result<(), MemoryFault> {
        let range = self.range(address, data.len())?;
        self.bytes[range].copy_from_slice(data);
        let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &value| {
            (hash ^ u64::from(value)).wrapping_mul(0x100_0000_01b3)
        });
        self.writes
            .push((address, data.len() as u64, format!("{hash:016x}")));
        Ok(())
    }
}

fn number(value: &Value) -> u64 {
    value.as_u64().expect("unsigned number")
}

/// The error name the recording gives each failure.
fn recorded_error(error: &VicError) -> &'static str {
    match error {
        VicError::Memory(_) => "MemoryFault",
        VicError::SoftClampRange { .. } => "ArgumentException",
        VicError::Deinterlace => "ArgumentOutOfRangeException|IndexOutOfRangeException",
        VicError::OutOfMemory { .. } => "OutOfMemoryException",
    }
}

#[test]
fn executes_match_the_recording() {
    let mut mismatches = Vec::new();
    let mut executes = 0;
    for line in FIXTURE.lines() {
        let case: Value = serde_json::from_str(line).unwrap();
        let mut memory = Flat::seeded(number(&case["mem_size"]) as usize, number(&case["seed"]));
        let mut vic = Vic::new();
        let mut slot_surfaces = [[PlaneOffsets::default(); 8]; 8];
        for (index, execute) in case["executes"].as_array().unwrap().iter().enumerate() {
            executes += 1;
            let config_offset = number(&execute["config_offset"]) as u32;
            let config_address = (u64::from(config_offset) << 8) as usize;
            if config_address + ConfigStruct::SIZE <= memory.bytes.len() {
                memory.bytes[config_address..config_address + ConfigStruct::SIZE].fill(0);
                for word in execute["config"].as_array().unwrap() {
                    let at = config_address + 8 * number(&word[0]) as usize;
                    memory.bytes[at..at + 8].copy_from_slice(&number(&word[1]).to_le_bytes());
                }
            }
            for surface in execute["surfaces"].as_array().unwrap() {
                let plane = |i: usize| number(&surface[i]) as u32;
                slot_surfaces[number(&surface[0]) as usize][number(&surface[1]) as usize] =
                    PlaneOffsets {
                        luma: plane(2),
                        chroma_u: plane(3),
                        chroma_v: plane(4),
                    };
            }
            let output = &execute["output"];
            let output = PlaneOffsets {
                luma: number(&output[0]) as u32,
                chroma_u: number(&output[1]) as u32,
                chroma_v: number(&output[2]) as u32,
            };

            memory.writes.clear();
            let mut config = [0; ConfigStruct::SIZE];
            let result = memory
                .read(config_address as u64, &mut config)
                .map_err(VicError::Memory)
                .and_then(|()| {
                    let config = ConfigStruct::from_bytes(&config);
                    vic.execute(&mut memory, &config, &slot_surfaces, &output)
                });
            let expected: Vec<(u64, u64, String)> = execute["writes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| {
                    (
                        number(&w[0]),
                        number(&w[1]),
                        w[2].as_str().unwrap().to_owned(),
                    )
                })
                .collect();
            let error_matches = match (&result, execute["error"].as_str()) {
                (Ok(()), None) => true,
                (Err(error), Some(name)) => recorded_error(error).split('|').any(|n| n == name),
                _ => false,
            };
            if memory.writes != expected || !error_matches {
                mismatches.push(format!(
                    "{}/{index}: writes {:?} expected {:?}, result {result:?} expected {}",
                    case["id"], memory.writes, expected, execute["error"]
                ));
            }
        }
    }
    assert!(executes > 100, "fixture holds {executes} executes");
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
