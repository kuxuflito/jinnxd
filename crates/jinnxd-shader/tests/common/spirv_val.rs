/// Runs `SPIRV_VAL` (or `spirv-val` from `PATH`) for Vulkan 1.3 on the module.
pub fn validate(name: &str, words: &[u32]) {
    let path = std::env::temp_dir().join(format!("{name}-{}.spv", std::process::id()));
    std::fs::write(
        &path,
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let result = std::process::Command::new(
        std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
    )
    .args(["--target-env", "vulkan1.3"])
    .arg(&path)
    .output()
    .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}
