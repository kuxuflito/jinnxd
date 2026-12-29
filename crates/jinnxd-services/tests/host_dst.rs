#[cfg(target_os = "linux")]
#[test]
fn host_dst_reads_new_york_summer_and_winter() {
    // Select the host zone before process startup, including ordinary cargo test.
    if std::env::var("TZ").as_deref() != Ok("America/New_York") {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "host_dst_reads_new_york_summer_and_winter",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("TZ", "America/New_York")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use jinnxd_services::system::time::host_is_daylight_saving_time;
    assert!(host_is_daylight_saving_time(1_720_000_000));
    assert!(!host_is_daylight_saving_time(1_705_000_000));
}
