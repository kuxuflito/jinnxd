use jinnxd_content::nca::{NcaError, NcaKeyKind, NcaUnsupportedFeature};
use std::error::Error;

#[test]
fn nca_errors_describe_failures_and_retain_context() {
    let cases = [
        (NcaError::InvalidLayout, "invalid NCA section layout"),
        (
            NcaError::MissingKey(NcaKeyKind::Title),
            "missing NCA title key",
        ),
        (
            NcaError::UnsupportedFeature(NcaUnsupportedFeature::Encryption(9)),
            "unsupported NCA encryption type 9",
        ),
        (
            NcaError::FsHeaderHashMismatch(2),
            "NCA filesystem header hash mismatch in section 2",
        ),
        (
            NcaError::IntegrityMismatch {
                section: 1,
                level: 2,
                block: 3,
            },
            "NCA integrity mismatch in section 1, level 2, block 3",
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(error.to_string(), expected);
    }
    let error = NcaError::Io(std::io::Error::other("source unavailable"));
    assert_eq!(error.to_string(), "NCA I/O: source unavailable");
    assert_eq!(
        error.source().expect("I/O cause").to_string(),
        "source unavailable"
    );
}
