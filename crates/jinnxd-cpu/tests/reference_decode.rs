//! Decodes compared with output recorded from a reference implementation's opcode table. This
//! checks decoded operands, not execution or hardware behavior.
use jinnxd_cpu::a64::{AddSubImmediate, Operation, Width};

#[test]
fn decoded_operands_match_the_recorded_decodes() {
    let rows = include_str!("data/a64-add-sub-decode.tsv");
    assert!(
        !rows.trim().is_empty(),
        "decoder recording must contain cases"
    );
    let mut words = std::collections::HashSet::new();
    let mut accepted = 0;
    let mut rejected = 0;
    for row in rows.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert!(
            fields.len() == 2 || fields.len() == 6,
            "malformed row: {row}"
        );
        let word = u32::from_str_radix(fields[0], 16).unwrap();
        assert!(words.insert(word), "duplicate case {word:08x}");
        let decoded = AddSubImmediate::decode(word);
        if fields[1] == "unsupported" {
            assert_eq!(fields.len(), 2);
            assert!(decoded.is_err(), "word {word:08x} should be unsupported");
            rejected += 1;
            continue;
        }
        assert_eq!(fields.len(), 6);
        let op = decoded.unwrap();
        let name = match (op.operation(), op.sets_flags()) {
            (Operation::Add, false) => "Add",
            (Operation::Add, true) => "Adds",
            (Operation::Subtract, false) => "Sub",
            (Operation::Subtract, true) => "Subs",
        };
        assert_eq!(name, fields[1], "{word:08x}");
        let width = match op.width() {
            Width::W32 => 32,
            Width::X64 => 64,
        };
        assert_eq!(width, fields[2].parse::<u32>().unwrap(), "{word:08x}");
        assert_eq!(op.source(), fields[3].parse::<u8>().unwrap(), "{word:08x}");
        assert_eq!(
            op.destination(),
            fields[4].parse::<u8>().unwrap(),
            "{word:08x}"
        );
        assert_eq!(
            op.immediate(),
            fields[5].parse::<u64>().unwrap(),
            "{word:08x}"
        );
        accepted += 1;
    }
    assert!(
        accepted > 0 && rejected > 0,
        "recording must cover supported and unsupported words"
    );
}
