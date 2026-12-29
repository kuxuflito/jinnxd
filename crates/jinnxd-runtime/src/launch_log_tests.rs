use super::*;
use std::cell::RefCell;
use std::sync::Once;
type Record = (log::Level, String, String);
thread_local! {
    static RECORDS: RefCell<Option<Vec<Record>>> = const { RefCell::new(None) };
}
struct Capture;
impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        RECORDS.with_borrow_mut(|records| {
            if let Some(records) = records {
                records.push((
                    record.level(),
                    record.target().into(),
                    record.args().to_string(),
                ));
            }
        });
    }
    fn flush(&self) {}
}
fn capture<T>(body: impl FnOnce() -> T) -> (T, Vec<Record>) {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        log::set_logger(&Capture).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RECORDS.set(None);
        }
    }
    RECORDS.with_borrow_mut(|records| {
        assert!(records.is_none());
        *records = Some(Vec::new());
    });
    let reset = Reset;
    let result = body();
    let records = RECORDS.take().unwrap();
    drop(reset);
    (result, records)
}
fn loader(records: &[Record]) -> Vec<(log::Level, String)> {
    records
        .iter()
        .filter(|(_, target, _)| target == "Loader")
        .map(|(level, _, text)| (*level, text.clone()))
        .collect()
}
fn bad_region(mut metadata: Vec<u8>) -> Vec<u8> {
    let acid = u32::from_le_bytes(metadata[0x78..0x7c].try_into().unwrap()) as usize;
    metadata[acid + 0x20c..acid + 0x210].copy_from_slice(&(0xfu32 << 2).to_le_bytes());
    metadata
}
fn logged_package(data: bool, rejected: bool, exception: bool, code: bool) -> Vec<u8> {
    use package::*;
    let mut metadata = program_npdm(APP);
    if rejected {
        metadata = bad_region(metadata);
    }
    if exception {
        metadata[0xc] = 9;
    }
    let exefs = pfs(&[
        ("rtld".into(), exefs_nso()),
        ("main".into(), exefs_nso()),
        ("main.npdm".into(), metadata),
    ]);
    let mut control = nacp("1.0");
    for index in 0..16 {
        control[index * 0x300..index * 0x300 + 4].copy_from_slice(b"Game");
    }
    let mut sections = Vec::new();
    if code {
        sections.push((0, false, exefs));
    }
    if data {
        sections.push((1, true, rom("data", b"romfs control")));
    }
    pfs(&[
        (
            format!("{}.cnmt.nca", hex(1)),
            meta_nca(
                APP,
                0x80,
                cnmt(
                    APP,
                    0x80,
                    APP,
                    1,
                    &[(0x10, 1, 0, [0; 32]), (0x11, 3, 0, [0; 32])],
                    &[],
                ),
            ),
        ),
        (format!("{}.nca", hex(0x10)), nca(APP, 0, &sections)),
        (
            format!("{}.nca", hex(0x11)),
            nca(APP, 2, &[(0, true, rom("control.nacp", &control))]),
        ),
    ])
}
fn prepare_records(
    path: &std::path::Path,
    root: &std::path::Path,
) -> (bool, Vec<Record>, Vec<u64>) {
    let ((ok, bases), records) = capture(|| {
        match Session::prepare(
            data_options(root),
            LaunchRequest::new(path),
            package_providers(),
        ) {
            Ok(mut session) => {
                let registry = session.control().process_registry().unwrap();
                let bases = registry
                    .lock()
                    .unwrap()
                    .process(session.process_id())
                    .unwrap()
                    .memory()
                    .unwrap()
                    .modules()
                    .iter()
                    .map(|m| m.base_address)
                    .collect();
                drop(registry);
                bounded(&session.control(), "shutdown", || session.shutdown()).unwrap();
                (true, bases)
            }
            Err(_) => (false, Vec::new()),
        }
    });
    (ok, records, bases)
}
#[test]
fn launch_logs_the_loader_lines() {
    use log::Level::{Info, Warn};
    let root = package::Temp::new();
    let mut observed = Vec::new();
    for data in [false, true] {
        let path = root.0.join(if data { "data.nsp" } else { "plain.nsp" });
        std::fs::write(&path, logged_package(data, false, false, true)).unwrap();
        let (ok, records, bases) = prepare_records(&path, &root.0);
        assert!(ok);
        assert_eq!(bases.len(), 2);
        let mut expected = vec![
            (Info, "Load: Loading rtld...".into()),
            (Info, "Load: Loading main...".into()),
        ];
        expected.extend(bases.iter().enumerate().map(|(i, base)| {
            (
                Info,
                format!("LoadNsos: Loading image {i} at 0x{base:016x}..."),
            )
        }));
        if !data {
            expected.push((Warn, "Load: No RomFS found in NCA".into()));
        }
        observed.push((data, loader(&records), expected));
    }
    eprintln!("NCA loader records: {observed:?}");
    for (_, actual, expected) in observed {
        assert_eq!(actual, expected);
    }
}
#[test]
fn launch_logs_standalone_and_unpacked_guards() {
    let root = package::Temp::new();
    let app = Application::new(&[0xd40000e1]);
    let nso = root.0.join("standalone.nso");
    std::fs::write(&nso, exefs_nso()).unwrap();
    let unpacked = root.0.join("exefs");
    std::fs::create_dir(&unpacked).unwrap();
    std::fs::write(unpacked.join("main"), exefs_nso()).unwrap();
    std::fs::write(unpacked.join("main.npdm"), program_npdm(package::APP)).unwrap();
    let mut observed = Vec::new();
    for (path, exefs) in [(&app.path, false), (&nso, false), (&unpacked, true)] {
        let (ok, records, bases) = prepare_records(path, &root.0);
        assert!(ok);
        let records = loader(&records);
        observed.push((
            exefs,
            records
                .iter()
                .filter(|(_, m)| m.starts_with("Load: Loading "))
                .count(),
            records
                .iter()
                .filter(|(_, m)| m.starts_with("LoadNsos: Loading image "))
                .count(),
            records.iter().any(|(_, m)| m.contains("No RomFS")),
            bases.len(),
        ));
    }
    eprintln!("standalone/unpacked controls: {observed:?}");
    assert_eq!(
        observed,
        [
            (false, 0, 1, false, 1),
            (false, 0, 1, false, 1),
            (true, 1, 1, false, 1)
        ]
    );
}
#[test]
fn launch_logs_returned_nca_failure_before_fallback_only() {
    let root = package::Temp::new();
    let mut observed = Vec::new();
    for (kind, rejected, exception, code) in [
        ("returned", true, false, true),
        ("exception", false, true, true),
        ("missing_exefs", false, false, false),
    ] {
        let path = root.0.join(format!("{kind}.nsp"));
        std::fs::write(&path, logged_package(false, rejected, exception, code)).unwrap();
        let (ok, records, _) = prepare_records(&path, &root.0);
        let records = loader(&records);
        observed.push((
            kind,
            ok,
            records
                .iter()
                .filter(|(_, m)| m == "Load: No RomFS found in NCA")
                .count(),
            records.iter().any(|(_, m)| m.starts_with("TryLoad:")),
        ));
        if kind == "returned" {
            let warning = records
                .iter()
                .position(|(_, m)| m == "Load: No RomFS found in NCA");
            let fallback = records.iter().position(|(_, m)| m.starts_with("GetNpdm:"));
            assert!(
                warning.zip(fallback).is_some_and(|(a, b)| a < b),
                "{records:?}"
            );
        }
        eprintln!("{kind} records: {records:?}");
    }
    assert_eq!(
        observed,
        [
            ("returned", false, 1, false),
            ("exception", false, 0, false),
            ("missing_exefs", false, 0, false)
        ]
    );
}
#[test]
fn launch_logs_application_after_actual_start() {
    let app = Application::new(&[0x14000000]);
    let root = package::Temp::new();
    let path = root.0.join("application.nsp");
    std::fs::write(&path, logged_package(false, false, false, true)).unwrap();
    let mut observed = Vec::new();
    for case in ["nro", "nca", "prewarm", "stopped"] {
        let ((count, status), records) = capture(|| {
            let mut request = LaunchRequest::new(&app.path);
            if case == "prewarm" {
                request.mode = LaunchMode::PrewarmShaders;
            }
            let (events_tx, events_rx) = std::sync::mpsc::channel();
            let mut providers = if case == "nca" {
                package_providers()
            } else {
                RuntimeProviders::default()
            };
            providers.event_sink = Some(Arc::new(move |event| {
                assert!(events_tx.send(event).is_ok())
            }));
            let mut session = if case == "nca" {
                Session::prepare(data_options(&root.0), LaunchRequest::new(&path), providers)
                    .unwrap()
            } else {
                Session::prepare(app.options(), request, providers).unwrap()
            };
            let control = session.control();
            assert!(GuestLifecycle::start(&mut session).is_err());
            session.attached = true;
            if case == "stopped" {
                control.stop();
            }
            GuestLifecycle::start(&mut session).unwrap();
            let status = control
                .process_registry()
                .unwrap()
                .lock()
                .unwrap()
                .process(session.pid)
                .unwrap()
                .status();
            if matches!(case, "nro" | "nca") {
                assert!(GuestLifecycle::start(&mut session).is_err());
            }
            let count = events_rx
                .try_iter()
                .filter(|e| matches!(e, SessionEvent::ApplicationLoaded { .. }))
                .count();
            bounded(&control, "shutdown", || session.shutdown()).unwrap();
            (count, status)
        });
        let starts: Vec<_> = loader(&records)
            .into_iter()
            .filter(|(_, m)| m.starts_with("Start:"))
            .collect();
        observed.push((case, count, status, starts));
    }
    eprintln!("actual Start/event/status controls: {observed:?}");
    assert_eq!(observed, [
        ("nro", 1, ProcessStatus::Started, vec![(log::Level::Info, "Start: Application Loaded: Firmware Application <Unknown Name> v<Unknown Version> [0000000000000000] [64-bit]".into())]),
        ("nca", 1, ProcessStatus::Started, vec![(log::Level::Info, format!("Start: Application Loaded: Game v1.0 [{:016x}] [64-bit]", package::APP))]),
        ("prewarm", 0, ProcessStatus::Created, vec![]), ("stopped", 0, ProcessStatus::Created, vec![]),
    ]);
}
#[test]
fn launch_logs_application_metadata_branches() {
    use super::super::application_loaded_message;
    let cases = [
        (
            0x0100000012340000,
            "Game",
            "1.0",
            true,
            None,
            "Game v1.0",
            "64-bit",
        ),
        (
            0x0100000012340000,
            " ",
            "\t",
            false,
            None,
            "<Unknown Name> v<Unknown Version>",
            "32-bit",
        ),
        (
            0x0100000000000818,
            "System",
            "2",
            true,
            Some("99"),
            "Firmware Application System v2",
            "64-bit",
        ),
        (
            0x0100000000000819,
            "ignored",
            "ignored",
            true,
            Some("20.1.0"),
            "Firmware v20.1.0",
            "64-bit",
        ),
        (
            0x010000000000081c,
            "ignored",
            "ignored",
            false,
            None,
            "Firmware v?",
            "32-bit",
        ),
        (
            0x010000000000081d,
            "System",
            "2",
            true,
            None,
            "Firmware Application System v2",
            "64-bit",
        ),
        (
            0x0100000000007fff,
            "System",
            "2",
            true,
            None,
            "Firmware Application System v2",
            "64-bit",
        ),
        (
            0x0100000000008000,
            "System",
            "2",
            true,
            None,
            "System v2",
            "64-bit",
        ),
    ];
    for (id, name, version, is_64, firmware, expected, architecture) in cases {
        assert_eq!(
            application_loaded_message(id, name, version, is_64, firmware),
            format!("Start: Application Loaded: {expected} [{id:016x}] [{architecture}]")
        );
    }
    eprintln!(
        "pending Option<Error>={}B Composition firmware Option<String>={}B",
        std::mem::size_of::<Option<Error>>(),
        std::mem::size_of::<Option<String>>()
    );
}

#[test]
fn try_load_logs_failures_and_retains_error_until_start() {
    use package::*;
    let root = Temp::new();
    let mut observed = Vec::new();
    for case in ["xci", "rejected", "exception", "success", "start_failure"] {
        let metadata = match case {
            "rejected" => bad_region(program_npdm(APP)),
            "exception" => {
                let mut m = program_npdm(APP);
                m[0xc] = 9;
                m
            }
            _ => program_npdm(APP),
        };
        let exefs = pfs(&[("main".into(), exefs_nso()), ("main.npdm".into(), metadata)]);
        let path = root.0.join(if case == "xci" {
            "missing.xci"
        } else {
            "fallback.nsp"
        });
        std::fs::write(
            &path,
            if case == "xci" {
                xci(&[("secure".into(), hfs(&[]))])
            } else {
                exefs
            },
        )
        .unwrap();
        let ((prepared, start_ok), records) = capture(|| {
            match Session::prepare(
                data_options(&root.0),
                LaunchRequest::new(&path),
                package_providers(),
            ) {
                Err(_) => (false, false),
                Ok(mut session) => {
                    let control = session.control();
                    if case == "start_failure" {
                        let registry = control.process_registry().unwrap();
                        let process = registry
                            .lock()
                            .unwrap()
                            .process(session.process_id())
                            .unwrap();
                        process.set_execution_paused(true).unwrap();
                        process.start().unwrap();
                    }
                    assert!(session.pending_package_error.is_some());
                    assert!(GuestLifecycle::start(&mut session).is_err());
                    assert!(
                        session.pending_package_error.is_some(),
                        "attachment failure must not consume the original error"
                    );
                    session.attached = true;
                    let started = GuestLifecycle::start(&mut session).is_ok();
                    assert!(session.pending_package_error.is_none());
                    bounded(&control, "shutdown", || session.shutdown()).unwrap();
                    (true, started)
                }
            }
        });
        let failures = loader(&records)
            .into_iter()
            .filter(|(level, _)| *level == log::Level::Error)
            .count();
        eprintln!("TryLoad {case}: prepared={prepared} start={start_ok} {failures:?}");
        observed.push((case, prepared, start_ok, failures));
    }
    assert_eq!(
        observed,
        [
            ("xci", false, false, 1),
            // Rejected NPDM logs both initialization and package failures.
            ("rejected", false, false, 2),
            ("exception", false, false, 0),
            ("success", true, true, 0),
            ("start_failure", true, false, 1),
        ]
    );
}
