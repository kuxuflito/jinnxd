//! Exact result profiles for the compressor's host log10f and powf calls.
use serde_json::Value;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Profile {
    Captured,
    LegacyLog10,
}
fn from_signature(signature: [u32; 3]) -> Option<Profile> {
    match signature {
        [0xbed5_3b73, 0xc004_c997, 0x3fd6_e30d] => Some(Profile::Captured),
        [0xbed5_3b72, 0xc004_c998, 0x3fd6_e30d] => Some(Profile::LegacyLog10),
        _ => None,
    }
}

pub(crate) fn profile() -> Profile {
    // These inputs occur in the existing compressor captures. Opaque operands
    // preserve the native calls instead of constant-folding their results.
    let signature = [
        std::hint::black_box(f32::from_bits(0x3ec4_3ef9))
            .log10()
            .to_bits(),
        std::hint::black_box(f32::from_bits(0x3c09_ea96))
            .log10()
            .to_bits(),
        std::hint::black_box(10.0f32)
            .powf(std::hint::black_box(f32::from_bits(0x3e66_6666)))
            .to_bits(),
    ];
    from_signature(signature).unwrap_or_else(|| {
        panic!("unrecorded compressor host-math profile {signature:#010x?}; record the compact compressor cases on this host before adding expectations")
    })
}

fn expected_output(path: &str) -> bool {
    let fields: Vec<_> = path.split('/').collect();
    let index = |value: &str| value.parse::<usize>().is_ok();
    match fields.as_slice() {
        ["", "state", i] => index(i),
        ["", "changed", i, "1"] => index(i),
        ["", "effects", i, "state", j] => index(i) && index(j),
        ["", "samples", "runs", i, "1"] => index(i),
        _ => false,
    }
}

pub(crate) fn select(record: &mut Value, profile: Profile) {
    if profile == Profile::Captured {
        return;
    }
    let Some(alternatives) = record["mathVariants"]["legacy_log10"].as_object().cloned() else {
        return;
    };
    for (path, expected) in alternatives {
        assert!(
            expected_output(&path),
            "host-math variant changes an input field: {path}"
        );
        *record
            .pointer_mut(&path)
            .unwrap_or_else(|| panic!("host-math variant target is missing: {path}")) = expected;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_math_results_match_no_profile() {
        assert_eq!(from_signature([0; 3]), None);
        assert_eq!(
            from_signature([0xbed5_3b72, 0xc004_c998, 0x3fd6_e30e]),
            None
        );
    }
    #[test]
    fn variants_only_replace_expected_outputs() {
        let mut record = serde_json::json!({"parameter": "unchanged", "state": [4,5], "mathVariants": {"legacy_log10": {"/state/1": 6}}});
        select(&mut record, Profile::Captured);
        assert_eq!(record["state"][1], 5);
        select(&mut record, Profile::LegacyLog10);
        assert_eq!(record["state"][1], 6);
        assert_eq!(record["parameter"], "unchanged");
        assert!(!expected_output("/parameter"));
        assert!(!expected_output("/changed/0/0"));
        assert!(!expected_output("/effects/0/parameter/1"));
    }
}
