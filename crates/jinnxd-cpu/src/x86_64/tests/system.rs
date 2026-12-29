fn number(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}

#[test]
fn tls_decode_matches_recording_and_rejects_other_selectors() {
    use crate::a64::TlsRead;
    for line in crate::test_fixture("a64-system-decode.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let word = number(fields[0]) as u32;
        assert!(matches!(fields[1], "Mrs" | "Msr"));
        if fields[1] == "Mrs" && fields[2..7] == ["3", "3", "13", "0", "3"] {
            let actual = TlsRead::decode(word).unwrap();
            assert_eq!(&fields[2..7], &["3", "3", "13", "0", "3"]);
            assert_eq!(actual.destination.to_string(), fields[7]);
        } else {
            assert!(TlsRead::decode(word).is_err());
        }
    }
}
