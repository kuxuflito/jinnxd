use jinnxd_content::npdm::{NpdmError, parse_npdm};

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return vec![];
    }
    assert!(!text.is_empty() && text.len().is_multiple_of(2));
    assert!(text.bytes().all(|b| b.is_ascii_hexdigit()));
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn metadata_fields_and_raw_regions_match_the_recording() {
    let mut accepted = 0;
    let mut rejected = 0;
    let mut exceptions = 0;
    for line in include_str!("data/metadata.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let (case, bytes) = (fields[0], hex(fields[1]));
        let result = parse_npdm(&bytes);
        match fields[2] {
            "too-large" => {
                assert_eq!(result.unwrap_err(), NpdmError::TooLarge, "{case}");
                rejected += 1;
            }
            "invalid" => {
                assert!(result.is_err(), "{case}");
                rejected += 1;
            }
            "exception:ArgumentOutOfRangeException" => {
                // Source unchecked declared extents throw; the native boundary
                // returns a typed structural error instead of panicking.
                assert_eq!(result.unwrap_err(), NpdmError::InvalidRegion, "{case}");
                exceptions += 1;
            }
            "ok" => {
                let n = result.unwrap_or_else(|error| panic!("{case}: {error}"));
                let expected: Vec<_> = fields[3].split(';').collect();
                assert_eq!(expected.len(), 17, "{case}");
                let number = |index: usize| expected[index].parse::<u64>().unwrap();
                assert_eq!(n.program_id(), number(0), "{case}");
                assert_eq!(n.program_name(), hex(expected[1]), "{case}");
                assert_eq!(n.flags() as u64, number(2), "{case}");
                assert_eq!(n.is_64_bit(), number(2) & 1 != 0, "{case}");
                assert_eq!(n.main_thread_priority() as u64, number(3), "{case}");
                assert_eq!(n.default_cpu_id() as u64, number(4), "{case}");
                assert_eq!(n.system_resource_size() as u64, number(5), "{case}");
                assert_eq!(n.version() as u64, number(6), "{case}");
                assert_eq!(n.main_thread_stack_size() as u64, number(7), "{case}");
                assert_eq!(n.acid_flags() as u64, number(8), "{case}");
                for (index, access) in [n.descriptors(), n.access_control()]
                    .into_iter()
                    .enumerate()
                {
                    assert_eq!(
                        access.filesystem,
                        hex(expected[11 + index * 3]),
                        "{case}: filesystem"
                    );
                    assert_eq!(
                        access.services,
                        hex(expected[12 + index * 3]),
                        "{case}: services"
                    );
                    assert_eq!(
                        access.kernel_capabilities,
                        hex(expected[13 + index * 3]),
                        "{case}: kernel"
                    );
                }
                accepted += 1;
            }
            status => panic!("{case}: unexpected reference status {status}"),
        }
        if fields[2] != "ok" {
            assert_eq!(fields[3], "-");
        }
    }
    assert!(accepted > 0 && rejected > 0 && exceptions > 0);
}
