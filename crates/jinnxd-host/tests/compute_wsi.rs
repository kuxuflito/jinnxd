//! Exercises the shipping session; controls and compiler gates require test features.
#![cfg(feature = "test-support")]
use jinnxd_host::{
    Options,
    test_support::{self, Notice},
};
use jinnxd_vulkan::fault::ComputeBuildGate;
use std::sync::Arc;

#[test]
#[ignore = "requires X11, Vulkan and validation layers"]
fn retained_compute_session() {
    let Ok(scenario) = std::env::var("JINNXD_COMPUTE_SCENARIO") else {
        for scenario in [
            "translation",
            "native",
            "close",
            "retry",
            "submission-close",
        ] {
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "retained_compute_session",
                        "--nocapture"
                    ])
                    .env("JINNXD_COMPUTE_SCENARIO", scenario)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        return;
    };
    if scenario == "retry" || scenario == "submission-close" {
        run_retirement(&scenario);
        return;
    }
    let gate = if scenario == "translation" {
        ComputeBuildGate::arm_translation()
    } else {
        ComputeBuildGate::arm()
    };
    test_support::run(
        Options {
            compute_probe: true,
            validation: true,
            width: 320,
            height: 240,
            ..Default::default()
        },
        test_support::Settings::default(),
        move |control, notices| {
            let next = || notices.recv().expect("the session ended before its notice");
            gate.wait_entered(2);
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            let mut frames = 0;
            let mut pending = false;
            while frames < 2 || !pending {
                match next() {
                    Notice::Presented => frames += 1,
                    Notice::PendingMarker => pending = true,
                    Notice::Completed(..) => panic!("compute completed before gate release"),
                    _ => {}
                }
            }
            control.resize([400, 300]);
            control.pointer();
            let mut resized = false;
            let mut input = false;
            while !resized || !input {
                match next() {
                    Notice::Resized([400, 300]) => resized = true,
                    Notice::Input => input = true,
                    Notice::Completed(..) => panic!("compute completed before gate release"),
                    _ => {}
                }
            }
            if scenario == "close" {
                control.stop();
                while !matches!(next(), Notice::Teardown) {}
                control.ping();
                while !matches!(next(), Notice::Pong) {}
                // Teardown is waiting on workers; the window event thread still responds.
                drop(gate);
                return;
            }
            // Arrival order is scheduling-dependent. The read/write declaration
            // identifies B without relying on generated shader bytes.
            let later = gate
                .layouts()
                .iter()
                .position(|layout| {
                    layout.bindings()[0].access == jinnxd_vulkan::compute::BufferAccess::ReadWrite
                })
                .unwrap();
            gate.release(later);
            gate.wait_finished(later);
            control.ping();
            loop {
                match next() {
                    Notice::Pong => break,
                    Notice::Completed(..) => panic!("marker crossed a held dependency"),
                    _ => {}
                }
            }
            control.minimize();
            while !matches!(next(), Notice::Resized([0, 0])) {}
            drop(gate);
            let mut results = Vec::new();
            while results.len() < 3 {
                match next() {
                    Notice::Completed(index, values) => results.push((index, values)),
                    Notice::Presented => panic!("presentation while minimized"),
                    _ => {}
                }
            }
            assert_eq!(results.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1, 2]);
            assert_eq!(results[0].1, (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>());
            assert_eq!(
                results[1].1,
                (0..64).map(|i| 3 * i + 18).collect::<Vec<_>>()
            );
            assert!(results[2].1.is_empty());
            control.stop();
        },
    )
    .unwrap();
}

fn run_retirement(scenario: &str) {
    let submission = scenario == "submission-close";
    let build_gate = submission.then(ComputeBuildGate::arm);
    test_support::run(
        Options {
            compute_probe: true,
            validation: true,
            width: 320,
            height: 240,
            ..Default::default()
        },
        test_support::Settings {
            gate_submission: submission,
        },
        move |control, notices| {
            let next = || notices.recv().expect("the session ended before its notice");
            if submission {
                struct Release(Arc<jinnxd_vulkan::fault::SubmissionGate>);
                impl Drop for Release {
                    fn drop(&mut self) {
                        self.0.release();
                    }
                }
                let gate = loop {
                    if let Notice::SubmissionGate(gate) = next() {
                        break Release(gate);
                    }
                };
                let build_gate = build_gate.unwrap();
                build_gate.wait_entered(1);
                control.minimize();
                while !matches!(next(), Notice::Resized([0, 0])) {}
                gate.0.arm();
                drop(build_gate);
                while !matches!(next(), Notice::Submitted) {}
                control.stop();
                while !matches!(next(), Notice::Teardown) {}
                control.ping();
                while !matches!(next(), Notice::Pong) {}
                drop(gate);
            } else {
                let mut results = Vec::new();
                while results.len() < 3 {
                    if let Notice::Completed(index, values) = next() {
                        results.push((index, values));
                    }
                }
                assert_eq!(results.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1, 2]);
                assert_eq!(results[0].1, (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>());
                assert_eq!(
                    results[1].1,
                    (0..64).map(|i| 3 * i + 18).collect::<Vec<_>>()
                );
                assert!(results[2].1.is_empty());
            }
        },
    )
    .unwrap();
}
