#[path = "support/compute.rs"]
mod support;
#[test]
#[ignore = "requires X11 display and validation layers"]
fn native_shader_failure_cleanup() {
    support::with_presenter(|_, _, device| {
        let report = jinnxd_vulkan::fault::compute_failure_cleanup(device.clone()).unwrap();
        assert_eq!(report.errors, 3);
        assert_eq!(report.panics, 3);
        assert_eq!(report.partial_batch_handles, 2);
        assert_eq!(report.created, report.destroyed);
        assert!(report.created.iter().all(|n| *n > 0));
        assert_eq!(report.startup_threads_joined, 2);
        assert_eq!(report.live, 0);
        assert!(!report.duplicate_destroy);
        let diagnostics = jinnxd_vulkan::fault::compute_diagnostic_cleanup(device).unwrap();
        assert!(
            diagnostics.panic_failed,
            "worker must publish a terminal panic failure"
        );
        assert_eq!(
            diagnostics.created, diagnostics.destroyed,
            "every native owner must be destroyed after a post-return panic"
        );
        assert_eq!(diagnostics.live, 0);
        assert!(!diagnostics.duplicate_destroy);
        assert!(
            diagnostics.write_ready,
            "a broken diagnostic sink must not fail compilation"
        );
        assert_eq!(
            diagnostics.retries_ready, 2,
            "failed compilation must release its sole permit"
        );
    });
}
