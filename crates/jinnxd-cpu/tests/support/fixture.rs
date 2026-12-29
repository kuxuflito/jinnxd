//! Reads the CPU test tables.

/// The text of `tests/data/NAME`, decompressed when the name ends in `.zst`.
pub(crate) fn test_fixture(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let bytes = std::fs::read(&path)
        .and_then(|bytes| match path.extension() {
            Some(extension) if extension == "zst" => zstd::decode_all(bytes.as_slice()),
            _ => Ok(bytes),
        })
        .unwrap_or_else(|error| panic!("cannot read fixture {}: {error}", path.display()));
    String::from_utf8(bytes)
        .unwrap_or_else(|error| panic!("fixture {} is not UTF-8: {error}", path.display()))
}
