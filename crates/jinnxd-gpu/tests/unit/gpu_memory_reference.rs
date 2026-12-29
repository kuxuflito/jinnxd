use crate::{GpuAddressSpace, MapError, MappingKind};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::GuestMemory;
#[path = "../common/mod.rs"]
mod common;

const CPU_BASES: [u64; 2] = [0x123400000, 0x700000000];
const BACKING_SIZE: usize = 0x8000;

fn hex(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}

fn decode(value: &str) -> Vec<u8> {
    assert_eq!(value.len() % 2, 0);
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn cpu_range(address: u64, size: usize) -> (usize, u64) {
    CPU_BASES
        .iter()
        .enumerate()
        .find_map(|(bank, &base)| {
            let offset = address.checked_sub(base)?;
            (offset.checked_add(size as u64)? <= BACKING_SIZE as u64).then_some((bank, offset))
        })
        .expect("CPU address must refer to an explicit backing window")
}

// Check the translated process byte as well as the address metadata.
fn translated_byte(
    map: &GpuAddressSpace,
    owner: &RetainedProcessMemory,
    cpu: u64,
    address: u64,
) -> Option<u64> {
    let mut value = [0];
    match map.read_untracked(&owner.device_view(), address, &mut value) {
        Ok(()) => {}
        Err(MapError::Unmapped { .. } | MapError::OutOfRange) => return None,
        Err(error) => panic!("unexpected translation failure: {error}"),
    }
    let mut before = vec![0; BACKING_SIZE * 2];
    owner.read(cpu, &mut before).unwrap();
    map.write_untracked(&owner.device_view(), address, &[value[0] ^ 0xff])
        .unwrap();
    let mut after = vec![0; BACKING_SIZE * 2];
    owner.read(cpu, &mut after).unwrap();
    let changed: Vec<_> = before
        .iter()
        .zip(&after)
        .enumerate()
        .filter_map(|(offset, (&old, &new))| {
            if old == new {
                return None;
            }
            assert_eq!(old, value[0]);
            assert_eq!(new, old ^ 0xff);
            Some(CPU_BASES[offset / BACKING_SIZE] + (offset % BACKING_SIZE) as u64)
        })
        .collect();
    map.write_untracked(&owner.device_view(), address, &value)
        .unwrap();
    assert_eq!(
        changed.len(),
        1,
        "one GPU byte must select exactly one process byte"
    );
    Some(changed[0])
}

#[test]
fn gpu_translations_ranges_and_bytes_match_recording() {
    let recording = std::env::var_os("JINNXD_GPU_MEMORY_REFERENCE")
        .map(|path| std::fs::read_to_string(path).unwrap())
        .unwrap_or_else(|| include_str!("../../../../tests/fixtures/gpu-memory.tsv").to_owned());
    assert!(
        !recording.trim().is_empty(),
        "reference has no observations"
    );
    let (memory, cpu) = common::process((BACKING_SIZE * 2 / 0x1000) as u64);
    for bank in 0..2 {
        let bytes: Vec<_> = (0..BACKING_SIZE)
            .map(|offset| (bank * 83 + (offset >> 12) * 37 + (offset & 0xfff) * 13) as u8)
            .collect();
        memory
            .write(cpu + (bank * BACKING_SIZE) as u64, &bytes)
            .unwrap();
    }
    let owner = memory.retained_owner();
    let mut map = GpuAddressSpace::default();
    for (row, line) in recording.lines().enumerate() {
        let fields: Vec<_> = line.split('\t').collect();
        let address = hex(fields[1]);
        let expected = fields.last().unwrap();
        match fields[0] {
            "M" => {
                let size = hex(fields[3]);
                let (bank, offset) = cpu_range(hex(fields[2]), size as usize);
                map.map(
                    address,
                    cpu + (bank * BACKING_SIZE) as u64 + offset,
                    size,
                    MappingKind::PITCH,
                )
                .unwrap();
                assert_eq!(*expected, "ok");
            }
            "U" => {
                map.unmap(address, hex(fields[2])).unwrap();
                assert_eq!(*expected, "ok");
            }
            "T" => {
                let translated = translated_byte(&map, &owner, cpu, address);
                let expected = (*expected != "-").then(|| hex(expected));
                assert_eq!(translated, expected, "row {row}: {line}");
            }
            "E" => {
                let size = map.mapped_size(address, hex(fields[2])).unwrap();
                assert_eq!(size, hex(expected), "row {row}: {line}");
            }
            "R" | "S" => {
                let requested = hex(fields[2]);
                let size = if fields[0] == "S" {
                    map.mapped_copy_size(&owner.device_view(), address, requested)
                        .unwrap()
                } else {
                    requested
                };
                let mut bytes = vec![0; size as usize];
                map.read_untracked(&owner.device_view(), address, &mut bytes)
                    .unwrap();
                assert_eq!(bytes, decode(expected), "row {row}: {line}");
            }
            "W" => {
                let input = decode(fields[2]);
                map.write(&owner.device_view(), address, &input).unwrap();
                assert_eq!(*expected, "ok");
            }
            "C" => {
                let size = hex(fields[2]) as usize;
                let (bank, offset) = cpu_range(address, size);
                let mut bytes = vec![0; size];
                owner
                    .read(cpu + (bank * BACKING_SIZE) as u64 + offset, &mut bytes)
                    .unwrap();
                assert_eq!(bytes, decode(expected), "row {row}: {line}");
            }
            other => panic!("unknown recorded operation: {other}"),
        }
    }
}
