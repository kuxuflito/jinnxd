use super::*;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
fn memory(words: &[(u64, u32)]) -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x3000).unwrap(), 32).unwrap();
    memory.map(0x1000, 0, 0x3000).unwrap();
    for &(pc, word) in words {
        memory.write(pc, &word.to_le_bytes()).unwrap();
    }
    memory
}
fn live_return() -> (Proof, GuestAddressSpace) {
    let memory = memory(&[
        (0x1000, 0x94000008),
        (0x1004, 0xd53b4201),
        (0x1008, 0xd4000001),
        (0x1020, 0x91000400),
        (0x1024, 0xd65f03c0),
    ]);
    let proof = Proof::new(Configuration::Proven, false);
    proof.register_text_range(0x1000, 0x1000);
    assert!(proof.prescan(&memory, &[(0x1000, 0x1000)]).is_empty());
    (proof, memory)
}
#[test]
fn probes_follow_both_paths_and_read_before_write() {
    let memory = memory(&[
        (0x1000, 0xb4000040),
        (0x1004, 0xb1000400),
        (0x1008, 0xd53b4201),
        (0x1020, 0xd4000001),
        (0x1024, 0xb1000400),
        (0x1040, 0x9a020020),
    ]);
    let proof = Proof::new(Configuration::Proven, false);
    assert_eq!(
        proof.probe(&memory, 0x1000, Mode::Proven, &mut Vec::new()),
        probe::Result::Live(0x1008)
    );
    assert_eq!(
        proof.probe(&memory, 0x1020, Mode::Proven, &mut Vec::new()),
        probe::Result::Dead
    );
    assert_eq!(
        proof.probe(&memory, 0x1020, Mode::Observers, &mut Vec::new()),
        probe::Result::Live(0x1020)
    );
    assert_eq!(
        proof.probe(&memory, 0x1040, Mode::Proven, &mut Vec::new()),
        probe::Result::Live(0x1040)
    );
    assert_eq!(
        proof.probe(&memory, 0x9000, Mode::Proven, &mut Vec::new()),
        probe::Result::Dead
    );
    assert_eq!(
        proof.probe(&memory, 0x9000, Mode::Observers, &mut Vec::new()),
        probe::Result::Undetermined(0x9000)
    );
}
#[test]
fn startup_resolves_flag_returns_and_disables_modified_code() {
    let (proof, memory) = live_return();
    assert!(proof.active());
    assert!(proof.ever_armed());
    assert!(proof.must_sync_call(0x1000));
    assert!(proof.must_sync_return(0x1024));
    assert!(!proof.must_sync_call(0x1020));
    assert_ne!(proof.sync_digest(), 0);
    memory.write(0x1020, &0xb1000400u32.to_le_bytes()).unwrap();
    assert!(proof.drop_coverage(&memory, 0x1020, 4));
    assert!(!proof.active());
    assert!(proof.ever_armed());
    assert!(proof.snapshot().is_none());
}
#[test]
fn changed_arrivals_are_reprobed_before_translation() {
    let memory = memory(&[
        (0x1000, 0x94000008),
        (0x1004, 0xb1000400),
        (0x1008, 0xd4000001),
        (0x1020, 0xb1000400),
        (0x1024, 0xd65f03c0),
    ]);
    let proof = Proof::new(Configuration::Proven, false);
    proof.register_text_range(0x1000, 0x1000);
    assert!(proof.prescan(&memory, &[(0x1000, 0x1000)]).is_empty());
    assert!(proof.active());
    assert!(!proof.must_sync_call(0x1000));
    memory.write(0x1020, &0xd53b4201u32.to_le_bytes()).unwrap();
    assert!(proof.drop_coverage(&memory, 0x1020, 4));
    assert!(!proof.active());
    assert!(
        proof
            .violations
            .lock()
            .unwrap()
            .iter()
            .any(|v| v.start == 0x1020)
    );
}
#[test]
fn unresolved_startup_return_sites_keep_their_calls_synced() {
    let memory = memory(&[
        (0x1000, 0xd63f0020),
        (0x1004, 0xd53b4201),
        (0x1008, 0xd4000001),
    ]);
    let proof = Proof::new(Configuration::Proven, false);
    proof.register_text_range(0x1000, 0x1000);
    assert!(proof.prescan(&memory, &[(0x1000, 0x1000)]).is_empty());
    assert!(proof.active());
    assert!(proof.must_sync_call(0x1000));
    assert!(
        proof
            .snapshot()
            .unwrap()
            .assumed_dead
            .iter()
            .any(|v| v.site == 0x1000)
    );
}
#[test]
fn second_process_sweep_merges_with_the_active_session() {
    let (proof, memory) = live_return();
    let first = proof.snapshot().unwrap();
    memory.write(0x2000, &0xb1000400u32.to_le_bytes()).unwrap();
    proof.register_text_range(0x2000, 0x1000);
    assert!(proof.prescan(&memory, &[(0x2000, 0x1000)]).is_empty());
    let merged = proof.snapshot().unwrap();
    assert_eq!(merged.sync_calls, first.sync_calls);
    assert_eq!(merged.sync_returns, first.sync_returns);
    assert!(merged.coverage.contains(&(0x1000..0x2000)));
    assert!(merged.coverage.contains(&(0x2000..0x3000)));
}
#[test]
fn proof_records_reject_identity_and_payload_changes() {
    let (proof, _) = live_return();
    let snapshot = proof.snapshot().unwrap();
    let ranges = [(0x1000, 0x1000)];
    let bytes = record::serialize(19, &ranges, 0x12345678, true, &snapshot).unwrap();
    let (armed, restored) = record::parse(&bytes, 19, &ranges, 0x12345678).unwrap();
    assert!(armed);
    assert_eq!(restored, snapshot);
    let receiver = Proof::new(Configuration::Proven, false);
    receiver.restore(restored);
    assert_eq!(receiver.snapshot(), proof.snapshot());
    assert_eq!(receiver.sync_digest(), proof.sync_digest());
    assert!(record::parse(&bytes, 20, &ranges, 0x12345678).is_err());
    assert!(record::parse(&bytes, 19, &[(0x1000, 0x2000)], 0x12345678).is_err());
    assert!(record::parse(&bytes, 19, &ranges, 0x87654321).is_err());
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    assert!(record::parse(&corrupt, 19, &ranges, 0x12345678).is_err());
    for truncated in [0, 7, bytes.len() - 1] {
        assert!(record::parse(&bytes[..truncated], 19, &ranges, 0x12345678).is_err());
    }
}

#[test]
fn startup_restores_good_records_and_sweeps_bad_or_missing_ones() {
    use super::startup::StartupSource;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "jinnxd-cbf-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("native.cbf2");
    let memory = memory(&[
        (0x1000, 0x94000008),
        (0x1004, 0xb1000400),
        (0x1020, 0xb1000400),
        (0x1024, 0xd65f03c0),
    ]);
    let prepare = |proof: &Proof, version| {
        proof.register_text_range(0x1000, 0x1000);
        proof.prepare_startup(&memory, (0x1000, 0x1000), Some(&path), version)
    };
    let first = Proof::new(Configuration::Proven, false);
    assert_eq!(prepare(&first, 7).source, StartupSource::Sweep);
    assert!(first.active());
    let fresh = Proof::new(Configuration::Proven, false);
    assert_eq!(prepare(&fresh, 7).source, StartupSource::Restored);
    assert_eq!(fresh.snapshot(), first.snapshot());
    let wrong_version = Proof::new(Configuration::Proven, false);
    assert_eq!(prepare(&wrong_version, 8).source, StartupSource::Sweep);
    assert!(wrong_version.active());
    std::fs::write(&path, b"truncated record").unwrap();
    let corrupt = Proof::new(Configuration::Proven, false);
    assert_eq!(prepare(&corrupt, 8).source, StartupSource::Sweep);
    assert!(corrupt.active());
    // A second process merges proof even if its path cannot contain a record.
    let invalid_record = directory.join("missing-parent").join("native.cbf2");
    let merged = corrupt.prepare_startup(&memory, (0x2000, 0x1000), Some(&invalid_record), 8);
    assert_eq!(merged.source, StartupSource::Merged);
    assert!(
        corrupt
            .snapshot()
            .unwrap()
            .coverage
            .iter()
            .any(|range| range.contains(&0x2000))
    );
}

#[test]
fn audit_checks_actual_targets_without_changing_guest_flags() {
    let memory = memory(&[(0x1000, 0xb1000400), (0x1020, 0xd53b4201)]);
    let proof = Proof::new(Configuration::Audit, false);
    assert!(proof.prescan(&memory, &[(0x1000, 0x1000)]).is_empty());
    assert!(!proof.check_transfer(&memory, 0, 0x1040, true));
    assert!(!proof.check_transfer(&memory, 0x1000, 0x1040, false));
    assert!(proof.check_transfer(&memory, 0x1020, 0x1040, false));
    assert!(!proof.active());
    assert_eq!(proof.violations.lock().unwrap()[0].site, 0x1040);
}

#[test]
fn scans_keep_pointers_that_cross_a_page_boundary() {
    let memory = memory(&[(0x3020, 0xd53b4201)]);
    memory.write(0x1ffc, &0x3020u64.to_le_bytes()).unwrap();
    let proof = Proof::new(Configuration::Proven, true);
    proof.register_text_range(0x1000, 0x1000);
    let violations = proof.prescan(&memory, &[(0x1000, 0x3000)]);
    assert!(violations.iter().any(|violation| violation.start == 0x3020));
    assert!(!proof.active());
}
