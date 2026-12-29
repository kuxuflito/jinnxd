//! Quantum deadlines compared with deadlines recorded from a reference
//! implementation under a scripted clock.
use jinnxd_audio::pacing::QuantumPacer;

#[test]
fn deadlines_match_the_recording() {
    let mut steps = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer-pacing.jsonl").lines() {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let name = case["name"].as_str().unwrap();
        let mut pacer = QuantumPacer::new(case["start"].as_i64().unwrap());
        for (index, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            if let Some(start) = step["restart"].as_i64() {
                pacer = QuantumPacer::new(start);
                continue;
            }
            let deadline = pacer.next_deadline(step["now"].as_i64().unwrap());
            assert_eq!(
                deadline,
                step["deadline"].as_i64().unwrap(),
                "{name} step {index}"
            );
            steps += 1;
        }
    }
    assert!(steps > 300);
}

#[test]
fn stall_skips_missed_quanta_beyond_the_buffer_target() {
    const MS: i64 = 1_000_000;
    let mut pacer = QuantumPacer::new(0);
    assert_eq!(pacer.next_deadline(0), 5 * MS);
    // After a 100 ms stall only two quanta run back to back; the other
    // missed quanta are skipped and the 5 ms grid resumes.
    let mut now = 105 * MS;
    let mut immediate = 0;
    loop {
        let deadline = pacer.next_deadline(now);
        if deadline > now {
            break;
        }
        immediate += 1;
        now += MS / 10;
    }
    assert_eq!(immediate, 2);
}
