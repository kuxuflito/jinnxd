//! Measures checked guest reads through the CPU view of a process whose heap is
//! split into many mapping pieces. Run with `--ignored --nocapture` and compare
//! the printed rates between builds; the test asserts nothing about speed.

use super::common;
use crate::{MemoryPools, MemoryRegion, MemoryRegionConfig};
use jinnxd_memory::GuestMemory;
use std::time::Instant;

const PIECES: u64 = 2048;
const READS: u64 = 4_000_000;

#[test]
#[ignore = "throughput measurement"]
fn checked_reads_through_a_fragmented_heap() {
    let pools = MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x2000000,
    }))
    .unwrap();
    let process = common::loaded_in_pool(pools.clone());
    let owner = process.retained_owner();
    owner.set_heap_capacity(PIECES * 0x1000);
    // A pool page taken after each heap page keeps the heap physically
    // discontiguous, so every heap page is its own mapping piece.
    let mut spacers = Vec::new();
    let mut heap = 0;
    for piece in 1..=PIECES {
        heap = owner.set_heap_size(piece * 0x1000).unwrap();
        spacers.push(pools.allocate(MemoryRegion::Application, 1).unwrap());
    }
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut addresses = Vec::with_capacity(4096);
    for _ in 0..4096 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        addresses.push((heap + seed % (PIECES * 0x1000 - 8)) & !7);
    }
    for (name, cpu) in [("cpu view", true), ("checked view", false)] {
        let view = if cpu {
            owner.cpu_view()
        } else {
            owner.checked_view()
        };
        let mut output = [0; 8];
        let start = Instant::now();
        for index in 0..READS {
            view.read(addresses[(index & 4095) as usize], &mut output)
                .unwrap();
        }
        let elapsed = start.elapsed();
        println!(
            "{name}: {:.2} M reads/s ({PIECES} heap pieces, {READS} reads in {elapsed:?})",
            READS as f64 / elapsed.as_secs_f64() / 1e6
        );
    }
    let threads = 4;
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let view = owner.cpu_view();
                let mut output = [0; 8];
                for index in 0..READS / threads {
                    view.read(addresses[(index & 4095) as usize], &mut output)
                        .unwrap();
                }
            });
        }
    });
    let elapsed = start.elapsed();
    println!(
        "cpu view, {threads} threads: {:.2} M reads/s in total",
        READS as f64 / elapsed.as_secs_f64() / 1e6
    );
    drop(spacers);
}
