use jinnxd_content::partition::{PartitionArchive, PartitionError, PartitionLimits};
use std::io::Cursor;

fn hex(text: &str) -> Vec<u8> {
    assert!(!text.is_empty(), "hex fields must be nonempty");
    assert!(
        text.len().is_multiple_of(2),
        "hex fields must contain complete bytes"
    );
    assert!(
        text.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "invalid hex field"
    );
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn generated_archive_behavior_matches_the_recording() {
    for line in include_str!("data/partitions.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 9, "reference rows must contain nine fields");
        let case = fields[0];
        let bytes = hex(fields[1]);
        let mut archive = PartitionArchive::open(
            Cursor::new(bytes.as_slice()),
            PartitionLimits {
                max_metadata_bytes: 4096,
                max_entries: 32,
            },
        )
        .unwrap();
        let expected: Vec<_> = fields[5]
            .split(',')
            .map(|item| {
                let (name, size) = item.split_once(':').unwrap();
                (hex(name), size.parse::<u64>().unwrap())
            })
            .collect();
        let actual: Vec<_> = archive
            .entries()
            .map(|entry| (entry.name.to_vec(), entry.size))
            .collect();
        assert_eq!(actual, expected, "{case}: enumeration");
        let mut destination = vec![0xcc; fields[4].parse().unwrap()];
        let (status, read) = match archive.find(fields[2].as_bytes()) {
            None => ("missing", -1),
            Some(index) => {
                match archive.read(index, fields[3].parse().unwrap(), &mut destination) {
                    Ok(read) => ("ok", read as i64),
                    Err(PartitionError::HashMismatch) => ("hash", -1),
                    Err(PartitionError::InvalidHashTarget) => ("target", -1),
                    Err(PartitionError::OutOfRange) => ("range", -1),
                    Err(error) => panic!("{case}: unexpected error {error}"),
                }
            }
        };
        assert_eq!(status, fields[6], "{case}: read status");
        assert_eq!(
            read,
            fields[7].parse::<i64>().unwrap(),
            "{case}: bytes read"
        );
        assert_eq!(
            destination,
            if fields[8] == "-" {
                Vec::new()
            } else {
                hex(fields[8])
            },
            "{case}: returned bytes and untouched buffer suffix"
        );
    }
}
