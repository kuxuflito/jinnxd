#![cfg(feature = "test-support")]
use jinnxd_host::{
    Options,
    test_support::{self, Notice},
};
use jinnxd_vulkan::{
    AntiAliasing, PresentationEffectStatus, PresentationSettings, ScalingFilter,
    fault::ComputeBuildGate, graphics::SmaaQuality,
};
use std::time::Duration;

#[test]
#[ignore = "requires native WSI, shader objects and validation layers"]
fn effects_in_the_native_session() {
    let Ok(scenario) = std::env::var("JINNXD_PRESENTATION_SCENARIO") else {
        for scenario in ["preparation", "resize", "default-fsr", "default-smaa-fsr"] {
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "effects_in_the_native_session",
                        "--nocapture"
                    ])
                    .env("JINNXD_PRESENTATION_SCENARIO", scenario)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        return;
    };
    let preparation = scenario == "preparation";
    let default_size = scenario.starts_with("default-");
    let build_gate = preparation.then(ComputeBuildGate::arm);
    let defaults = Options::default();
    test_support::run(
        Options {
            width: if default_size { defaults.width } else { 64 },
            height: if default_size { defaults.height } else { 64 },
            validation: true,
            presentation: if preparation || default_size {
                PresentationSettings {
                    anti_aliasing: if scenario == "default-fsr" {
                        AntiAliasing::None
                    } else {
                        AntiAliasing::Smaa(SmaaQuality::High)
                    },
                    scaling_filter: ScalingFilter::Fsr,
                    ..Default::default()
                }
            } else {
                PresentationSettings::default()
            },
            ..Default::default()
        },
        test_support::Settings::default(),
        move |control, notices| {
            let next_for = |phase: &str| {
                notices
                    .recv_timeout(Duration::from_secs(20))
                    .unwrap_or_else(|error| panic!("{phase} watchdog: {error}"))
            };
            let next = || next_for("presentation session");
            if default_size {
                while !matches!(
                    next_for("default-size window"),
                    Notice::Resized([1280, 720])
                ) {}
                while !matches!(
                    next_for("default-size effect preparation"),
                    Notice::PresentationStatus(PresentationEffectStatus::Ready)
                ) {}
                eprintln!("default-size effect ready; requesting retained redraw");
                control.restore();
                let mut presented = false;
                loop {
                    match next_for("default-size processed redraw") {
                        Notice::Presented => presented = true,
                        Notice::PresentationStatus(PresentationEffectStatus::Ready) => {
                            assert!(presented, "prepared effect was not presented");
                            eprintln!("default-size processed redraw presented");
                            break;
                        }
                        _ => {}
                    }
                }
            } else if preparation {
                let build_gate = build_gate.unwrap();
                build_gate.wait_entered(1);
                while !matches!(
                    next(),
                    Notice::PresentationStatus(PresentationEffectStatus::Preparing)
                ) {}
                control.minimize();
                while !matches!(next(), Notice::Resized([0, 0])) {}
                drop(build_gate);
                control.ping();
                loop {
                    match next() {
                        Notice::Pong => break,
                        Notice::Presented => panic!("new frame while minimized"),
                        _ => {}
                    }
                }
                control.restore();
                while !matches!(
                    next(),
                    Notice::PresentationStatus(PresentationEffectStatus::Ready)
                ) {}
                control.resize([80, 48]);
                while !matches!(next(), Notice::Resized([80, 48])) {}
                while !matches!(
                    next(),
                    Notice::PresentationStatus(PresentationEffectStatus::Ready)
                ) {}
            } else {
                while !matches!(next(), Notice::Presented) {}
                control.resize([80, 48]);
                while !matches!(next(), Notice::Resized([80, 48])) {}
                while !matches!(next(), Notice::Presented) {}
                control.minimize();
                while !matches!(next(), Notice::Resized([0, 0])) {}
                control.ping();
                loop {
                    match next() {
                        Notice::Pong => break,
                        Notice::Presented => panic!("presentation while minimized"),
                        _ => {}
                    }
                }
            }
            control.stop();
        },
    )
    .unwrap();
}
