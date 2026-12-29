//! The precompile action: the first guest thread discovers the title's static code from its images
//! and compiles it into the translation cache instead of running the guest. Discovery is
//! deliberately loose; only the decoder and compiler decide what is code.
use super::*;
use crate::{
    dispatch::{
        load_state::PtcLoadingState, persistence_session::PersistentPaths,
        persistent::PreparationStore,
    },
    guest::{NativeCallbackResult, NativeKernelCallbacks},
};
use std::{collections::BTreeSet, ops::Range, time::Duration};

#[path = "precompile/jump_tables.rs"]
mod jump_tables;
#[path = "precompile/tables.rs"]
mod tables;
#[path = "precompile/workers.rs"]
mod workers;

/// Why the precompile pass cannot run, in the order the checks are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    CacheDisabled,
    NotAarch64,
    CallFlagsInactive,
    NoText,
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CacheDisabled => "the translation cache is disabled",
            Self::NotAarch64 => "the process is not AArch64",
            Self::CallFlagsInactive => "call-boundary flags are configured but not armed",
            Self::NoText => "no executable image was registered",
        })
    }
}

/// The first guest thread while it runs the pass.
pub(super) struct GuestThread<'a> {
    pub(super) control: &'a ExecutionControl,
    pub(super) callbacks: &'a NativeKernelCallbacks<'a>,
}
impl GuestThread<'_> {
    /// Re-arms the counter before it claims a pending interrupt. The kernel's termination request
    /// stops the context here. Returns whether an interrupt was pending.
    fn check_interrupt(&self) -> bool {
        if !self.control.synchronization_pending() {
            return false;
        }
        self.control.rearm_counter();
        let interrupted = self.control.claim_native_interrupt();
        if interrupted && self.callbacks.synchronize() == NativeCallbackResult::Stop {
            self.control.stop();
        }
        interrupted
    }
    /// After the pass the thread returns only once the kernel has stopped its context, so process
    /// termination does not wait on a thread that still counts as running.
    pub(super) fn wait_until_stopped(&self) {
        while !self.control.is_stopped() {
            if !self.check_interrupt() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

impl CpuEngine {
    /// The first guest thread runs the precompile pass instead of the guest, reports Precompiled
    /// through the disk-cache load state and then waits until the kernel stops it. The translation
    /// workers are not started. Call before the process starts.
    pub fn request_precompile(&self) {
        self.precompile_requested.store(true, Ordering::Release);
    }
    /// The request is consumed whether or not the pass can run.
    pub(super) fn take_precompile_request(&self) -> bool {
        self.precompile_requested.swap(false, Ordering::AcqRel)
    }
    /// Refuses with a reason or runs the pass, logs its summary and reports Precompiled, which the
    /// front end answers by closing the game.
    pub(super) fn precompile(
        &self,
        thread: &GuestThread<'_>,
        entry: u64,
        mode: ExecutionMode,
        paths: Option<&PersistentPaths>,
    ) -> std::io::Result<()> {
        let store = self.shared.persistent_store.read().unwrap().clone();
        let refusal = if paths.is_none() || store.is_none() {
            Some(Refusal::CacheDisabled)
        } else if mode != ExecutionMode::A64 {
            Some(Refusal::NotAarch64)
        } else if !super::super::call_flags::session().persistence_allowed() {
            Some(Refusal::CallFlagsInactive)
        } else if self.shared.state.lock().unwrap().text_ranges.is_empty() {
            Some(Refusal::NoText)
        } else {
            None
        };
        let (Some(paths), Some(store), None) = (paths, store, refusal) else {
            log::warn!(target: "Ptc", "Precompile skipped: {}.", refusal.unwrap());
            self.load_state.notify(PtcLoadingState::Precompiled, 0, 0);
            return Ok(());
        };
        let result = self.run_precompile(thread, entry, PreparationStore::new(store))?;
        let cache = std::fs::metadata(&paths.native).map_or(0, |file| file.len());
        log::info!(target: "Ptc", "Precompiled {} units ({} seeds, {} by closure, {} failed, {} rejected, {} dropped) in {:.1} s: cache {:.1} MB, dictionary {}{}.",
            result.units, result.seeds, result.closure, result.failed, result.skipped,
            result.dropped, result.elapsed.as_secs_f64(), cache as f64 / (1024.0 * 1024.0),
            if result.dictionary { "yes" } else { "no" },
            if result.write_failed { ", write failed" } else if result.stopped { ", stopped early" } else if result.compacted { ", compacted" } else { ", not compacted" });
        self.load_state
            .notify(PtcLoadingState::Precompiled, result.units, result.units);
        Ok(())
    }
}

fn in_text(ranges: &[Range<u64>], address: u64) -> bool {
    address.is_multiple_of(4) && ranges.iter().any(|range| range.contains(&address))
}
/// The pass's candidates before the acceptance filter: the entry, the sweep's branch,
/// jump-table, and materialized targets, image unwind/dynamic tables, and data pointers
/// in non-executable static segments, deduplicated.
fn discover(
    memory: &dyn GuestMemory,
    text_ranges: &[Range<u64>],
    static_ranges: &[Range<u64>],
    entry: u64,
) -> BTreeSet<u64> {
    let mut candidates = BTreeSet::from([entry]);
    for range in text_ranges {
        sweep(memory, range, text_ranges, &mut candidates);
        if !tables::discover_image_tables(memory, range.start, text_ranges, &mut candidates) {
            log::debug!(target: "Ptc", "Precompile: image at 0x{:X} has no usable MOD0/.dynamic tables; sweep seeds only.", range.start);
        }
    }
    scan_data_pointers(memory, static_ranges, text_ranges, &mut candidates);
    candidates
}
fn signed(value: u32, bits: u32) -> i64 {
    ((value << (32 - bits)) as i32 >> (32 - bits)) as i64
}
fn sweep(
    memory: &dyn GuestMemory,
    range: &Range<u64>,
    ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let mut adrp: [Option<(u64, u64)>; 31] = [None; 31];
    let mut window: Vec<(u64, u32)> = Vec::new();
    let mut page = range.start & !4095;
    while page < range.end {
        let mut bytes = [0; 4096];
        if memory.read(page, &mut bytes).is_err() {
            adrp = [None; 31];
            window.clear();
        } else {
            for (index, bytes) in bytes.chunks_exact(4).enumerate() {
                let pc = page + (index * 4) as u64;
                if !range.contains(&pc) {
                    continue;
                }
                let word = u32::from_le_bytes(bytes.try_into().unwrap());
                let rn = ((word >> 5) & 31) as usize;
                let rd = (word & 31) as usize;
                if word & 0xff80_0000 == 0x9100_0000 {
                    if let Some(base) = resolve_adrp_base(&adrp, rn, pc) {
                        let mut imm = u64::from((word >> 10) & 4095);
                        if word & (1 << 22) != 0 {
                            imm <<= 12;
                        }
                        record_text_candidate(ranges, base.wrapping_add(imm), candidates);
                    }
                    clear_adrp(&mut adrp, rd);
                } else if word & 0xffc0_0000 == 0xf940_0000 {
                    if let Some(base) = resolve_adrp_base(&adrp, rn, pc) {
                        let addr = base.wrapping_add(u64::from((word >> 10) & 4095) * 8);
                        if let Some(loaded) = read::<8>(memory, addr) {
                            record_pointer_candidate(loaded, ranges, candidates);
                        }
                    }
                    clear_adrp(&mut adrp, rd);
                }
                if word & 0x7c00_0000 == 0x1400_0000 {
                    let target = pc.wrapping_add_signed(signed(word & 0x03ff_ffff, 26) * 4);
                    record_text_candidate(ranges, target, candidates);
                } else if word & 0x9f00_0000 == 0x1000_0000 {
                    let immediate = ((word >> 5) & 0x7ffff) << 2 | ((word >> 29) & 3);
                    let target = pc.wrapping_add_signed(signed(immediate, 21));
                    record_text_candidate(ranges, target, candidates);
                    clear_adrp(&mut adrp, rd);
                } else if word & 0x9f00_0000 == 0x9000_0000 {
                    let immediate = ((word >> 5) & 0x7ffff) << 2 | ((word >> 29) & 3);
                    if rd < 31 {
                        adrp[rd] = Some((
                            (pc & !4095).wrapping_add_signed(signed(immediate, 21) << 12),
                            pc,
                        ));
                    }
                } else if let Some(target_reg) = jump_tables::indirect_branch_register(word) {
                    jump_tables::recover(
                        memory,
                        range.start,
                        target_reg,
                        &window,
                        ranges,
                        candidates,
                    );
                }
                if window.len() == 64 {
                    window.drain(..32);
                }
                window.push((pc, word));
            }
        }
        let Some(next) = page.checked_add(4096) else {
            break;
        };
        page = next;
    }
}

fn resolve_adrp_base(adrp: &[Option<(u64, u64)>; 31], rn: usize, pc: u64) -> Option<u64> {
    if rn >= 31 {
        return None;
    }
    let (base, def_pc) = adrp[rn]?;
    (pc.wrapping_sub(def_pc) <= 0x1000).then_some(base)
}

fn clear_adrp(adrp: &mut [Option<(u64, u64)>; 31], rd: usize) {
    if rd < 31 {
        adrp[rd] = None;
    }
}

fn record_text_candidate(ranges: &[Range<u64>], target: u64, candidates: &mut BTreeSet<u64>) {
    if in_text(ranges, target) {
        candidates.insert(target);
    }
}

fn record_pointer_candidate(
    bytes: [u8; 8],
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    record_text_candidate(text_ranges, u64::from_le_bytes(bytes), candidates);
}

fn scan_data_pointers(
    memory: &dyn GuestMemory,
    static_ranges: &[Range<u64>],
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    for range in static_ranges {
        let mut page = range.start & !4095;
        while page < range.end {
            let page_end = page.saturating_add(4096);
            if text_ranges
                .iter()
                .all(|text| text.end <= page || text.start >= page_end)
            {
                let mut bytes = [0; 4096];
                if memory.read(page, &mut bytes).is_ok() {
                    for (index, chunk) in bytes.chunks_exact(8).enumerate() {
                        let addr = page + (index * 8) as u64;
                        if addr >= range.start && addr.saturating_add(8) <= range.end {
                            record_pointer_candidate(
                                chunk.try_into().unwrap(),
                                text_ranges,
                                candidates,
                            );
                        }
                    }
                }
            } else {
                let mut addr = page.max(range.start);
                addr = (addr + 7) & !7;
                while addr.saturating_add(8) <= page_end && addr.saturating_add(8) <= range.end {
                    if !text_ranges.iter().any(|text| text.contains(&addr))
                        && let Some(bytes) = read::<8>(memory, addr)
                    {
                        record_pointer_candidate(bytes, text_ranges, candidates);
                    }
                    addr += 8;
                }
            }
            let Some(next) = page.checked_add(4096) else {
                break;
            };
            page = next;
        }
    }
}

fn read<const N: usize>(memory: &dyn GuestMemory, address: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    memory.read(address, &mut bytes).ok()?;
    Some(bytes)
}
fn mapped(memory: &dyn GuestMemory, address: u64, size: u64) -> bool {
    if size == 0 {
        return true;
    }
    let Some(end) = address.checked_add(size - 1) else {
        return false;
    };
    let mut at = address;
    loop {
        if read::<1>(memory, at).is_none() {
            return false;
        }
        let Some(next) = (at | 4095).checked_add(1) else {
            break;
        };
        if next > end {
            break;
        }
        at = next;
    }
    read::<1>(memory, end).is_some()
}
#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};

    fn memory(words: &[(u64, u32)]) -> GuestAddressSpace {
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
        memory.map(0x1000, 0, PAGE_SIZE).unwrap();
        for &(at, word) in words {
            memory.write(at, &word.to_le_bytes()).unwrap();
        }
        memory
    }
    #[test]
    fn sweep_and_image_tables_seed_valid_tables_independently() {
        let memory = memory(&[
            (0x1000, 0x94000008), // BL 1020
            (0x1004, 0x300),      // MOD0 at 1300
            (0x1008, 0x100001c0), // ADR x0,1040
            (0x100c, 0x90000005), // ADRP x5,1000
            (0x1010, 0xd503201f), // NOP (ADRP+ADD separated across >4 instructions)
            (0x1014, 0xd503201f),
            (0x1018, 0xd503201f),
            (0x101c, 0xd503201f),
            (0x1020, 0x910180a0), // ADD x0,x5,0x60
            (0x1024, 0x1400000b), // B 1050
        ]);
        memory.write(0x1300, b"MOD0").unwrap();
        memory.write(0x1304, &0x40u32.to_le_bytes()).unwrap();
        for (index, (tag, value)) in [(7u64, 0x500u64), (8, 24), (6, 0x600), (5, 0x618), (0, 0)]
            .into_iter()
            .enumerate()
        {
            memory
                .write(0x1340 + index as u64 * 16, &tag.to_le_bytes())
                .unwrap();
            memory
                .write(0x1348 + index as u64 * 16, &value.to_le_bytes())
                .unwrap();
        }
        memory.write(0x1508, &1027u64.to_le_bytes()).unwrap();
        memory.write(0x1510, &0x80u64.to_le_bytes()).unwrap();
        memory.write(0x1604, &[2, 0, 1, 0]).unwrap();
        memory.write(0x1608, &0xa0u64.to_le_bytes()).unwrap();
        let range = 0x1000..0x1100;
        let ranges = std::slice::from_ref(&range);
        let found = discover(&memory, ranges, &[], 0x1000);
        assert_eq!(
            found,
            BTreeSet::from([0x1000, 0x1020, 0x1040, 0x1050, 0x1060, 0x1080, 0x10a0])
        );
        // Invalid symbol bounds must not discard valid sibling relocation seeds.
        memory.write(0x1378, &0x2000u64.to_le_bytes()).unwrap();
        let mut table_seeds = BTreeSet::new();
        assert!(tables::discover_image_tables(
            &memory,
            0x1000,
            ranges,
            &mut table_seeds
        ));
        assert_eq!(table_seeds, BTreeSet::from([0x1080]));
        assert!(!mapped(&memory, u64::MAX - 1, 4));
    }

    #[test]
    fn eh_frame_hdr_fdes_seed_function_entries() {
        let memory = memory(&[(0x1004, 0x300)]);
        memory.write(0x1300, b"MOD0").unwrap();
        memory.write(0x1304, &0x100u32.to_le_bytes()).unwrap();
        memory.write(0x1310, &0x200u32.to_le_bytes()).unwrap(); // eh_frame_hdr start at 0x1500
        memory.write(0x1314, &0x220u32.to_le_bytes()).unwrap(); // eh_frame_hdr end at 0x1520
        // version=1, eh_frame_ptr_enc=sdata4|pcrel (0x1b), fde_count_enc=udata4 (0x03), table_enc=sdata4|datarel (0x3b)
        memory.write(0x1500, &[1, 0x1b, 0x03, 0x3b]).unwrap();
        memory.write(0x1504, &0i32.to_le_bytes()).unwrap();
        memory.write(0x1508, &2u32.to_le_bytes()).unwrap();
        // FDE entries relative to 0x1500: -0x480 -> 0x1080, -0x440 -> 0x10c0
        memory.write(0x150c, &(-0x480i32).to_le_bytes()).unwrap();
        memory.write(0x1510, &0x100i32.to_le_bytes()).unwrap();
        memory.write(0x1514, &(-0x440i32).to_le_bytes()).unwrap();
        memory.write(0x1518, &0x120i32.to_le_bytes()).unwrap();

        let range = 0x1000..0x1200;
        let found = discover(&memory, std::slice::from_ref(&range), &[], 0x1000);
        assert!(found.contains(&0x1080));
        assert!(found.contains(&0x10c0));
    }

    #[test]
    fn dynamic_relr_gnu_hash_and_init_array_seed_entries() {
        let memory = memory(&[(0x1004, 0x300)]);
        memory.write(0x1300, b"MOD0").unwrap();
        memory.write(0x1304, &0x40u32.to_le_bytes()).unwrap();
        // DT_RELR, DT_RELRSZ, DT_RELRENT, DT_INIT_ARRAY, DT_INIT_ARRAYSZ, DT_SYMTAB,
        // DT_GNU_HASH and DT_NULL.
        for (index, (tag, value)) in [
            (36u64, 0x500u64),
            (35, 16),
            (37, 8),
            (25, 0x540),
            (27, 8),
            (6, 0x600),
            (0x6fff_fef5, 0x580),
            (0, 0),
        ]
        .into_iter()
        .enumerate()
        {
            memory
                .write(0x1340 + index as u64 * 16, &tag.to_le_bytes())
                .unwrap();
            memory
                .write(0x1348 + index as u64 * 16, &value.to_le_bytes())
                .unwrap();
        }
        // RELR: relocate slot 0x1700 and 0x1710 (bit 1 in bitmap = +16 bytes after 0x1708)
        memory.write(0x1500, &0x700u64.to_le_bytes()).unwrap();
        memory.write(0x1508, &0b101u64.to_le_bytes()).unwrap();
        memory.write(0x1700, &0x40u64.to_le_bytes()).unwrap(); // base+0x40 = 0x1040
        memory.write(0x1710, &0x60u64.to_le_bytes()).unwrap(); // base+0x60 = 0x1060
        // INIT_ARRAY[0] -> base+0x80 = 0x1080
        memory.write(0x1540, &0x80u64.to_le_bytes()).unwrap();
        // GNU_HASH: nbuckets=1, symoffset=1, bloom_size=1, bloom_shift=0; bucket[0]=1; chain[0]=1 (end)
        memory.write(0x1580, &1u32.to_le_bytes()).unwrap();
        memory.write(0x1584, &1u32.to_le_bytes()).unwrap();
        memory.write(0x1588, &1u32.to_le_bytes()).unwrap();
        memory.write(0x1598, &1u32.to_le_bytes()).unwrap();
        memory.write(0x159c, &1u32.to_le_bytes()).unwrap();
        // SYMTAB[1]: STT_FUNC, shndx=1, value=0xa0 -> 0x10a0
        memory.write(0x1618 + 4, &[2, 0, 1, 0]).unwrap();
        memory.write(0x1618 + 8, &0xa0u64.to_le_bytes()).unwrap();

        let range = 0x1000..0x1200;
        let found = discover(&memory, std::slice::from_ref(&range), &[], 0x1000);
        assert!(found.contains(&0x1040));
        assert!(found.contains(&0x1060));
        assert!(found.contains(&0x1080));
        assert!(found.contains(&0x10a0));
    }

    #[test]
    fn jump_table_recovery_handles_offset_and_pointer_tables() {
        let memory = memory(&[
            (0x1000, 0x7100_081f), // CMP w0, #2
            (0x1004, 0x5400_0108), // B.HI +0x20
            (0x1008, 0x1000_07c1), // ADR x1, 0x1100
            (0x100c, 0x1000_0fa2), // ADR x2, 0x1200
            (0x1010, 0x3860_6843), // LDRB w3, [x2, x0]
            (0x1014, 0x8b03_0823), // ADD x3, x1, x3, lsl #2
            (0x1018, 0xd61f_0060), // BR x3
            (0x1020, 0x1200_0000), // AND w0, w0, #1
            (0x1024, 0x1000_0f64), // ADR x4, 0x1210
            (0x1028, 0xf860_7885), // LDR x5, [x4, x0, lsl #3]
            (0x102c, 0xd61f_08bf), // BRAAZ x5
        ]);
        // Byte offsets (scaled by 4 from 0x1100): 0x1110, 0x1120, 0x1130
        memory.write(0x1200, &[4u8, 8, 12]).unwrap();
        // 64-bit pointers: 0x1140, 0x1150
        memory.write(0x1210, &0x1140u64.to_le_bytes()).unwrap();
        memory.write(0x1218, &0x1150u64.to_le_bytes()).unwrap();

        let text = 0x1000..0x1200;
        let static_range = 0x1000..0x1400;
        let found = discover(&memory, &[text], &[static_range], 0x1000);
        for target in [0x1110, 0x1120, 0x1130, 0x1140, 0x1150] {
            assert!(found.contains(&target), "missing {target:#x}");
        }
    }

    #[test]
    fn data_pointer_scan_seeds_rodata_targets() {
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new((PAGE_SIZE * 2) as usize).unwrap(), 32)
                .unwrap();
        memory.map(0x1000, 0, PAGE_SIZE * 2).unwrap();
        // Text is 0x1000..0x2000; rodata is 0x2000..0x3000.
        memory.write(0x2018, &0x10c0u64.to_le_bytes()).unwrap();
        // Unaligned or out-of-text values are ignored.
        memory.write(0x2020, &0x10c2u64.to_le_bytes()).unwrap();
        memory.write(0x2028, &0x2018u64.to_le_bytes()).unwrap();
        let text = 0x1000..0x2000;
        let static_range = 0x1000..0x3000;
        let found = discover(&memory, &[text], &[static_range], 0x1000);
        assert!(found.contains(&0x10c0));
        assert!(!found.contains(&0x10c2));
        assert!(!found.contains(&0x2018));
    }
}
