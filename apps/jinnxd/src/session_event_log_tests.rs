#[path = "../../../tests/support/log_file.rs"]
mod log_file;
use super::*;
use jinnxd_diagnostics::logging::LogOptions;
use log_file::log_path;
use std::sync::atomic::AtomicU64;

#[test]
fn session_event_logs_follow_level_and_class_filters() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "session-event-file-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut observed = Vec::new();
    for case in [
        "default",
        "guest_disabled",
        "kernel_svc",
        "kernel",
        "warning_disabled",
        "empty",
    ] {
        let mut options = LogOptions {
            console: false,
            file_directory: Some(root.join(case)),
            redact_home: None,
            ..Default::default()
        };
        match case {
            "guest_disabled" => {
                options.enabled_levels.remove(&Level::Guest);
            }
            "kernel_svc" => options.filtered_classes = ["KernelSvc".into()].into(),
            "kernel" => options.filtered_classes = ["Kernel".into()].into(),
            "warning_disabled" => {
                options.enabled_levels.remove(&Level::Warning);
            }
            "empty" => options.enabled_levels.clear(),
            _ => {}
        }
        let mut logger = Logger::new(options).unwrap();
        let path = log_path(&root.join(case));
        let handle = logger.handle();
        log_session_event(
            &handle,
            &SessionEvent::DebugOutput("marker debug packet".into()),
        );
        log_session_event(
            &handle,
            &SessionEvent::Failed(jinnxd_runtime::Error::new("marker", "failure control")),
        );
        log_session_event(
            &handle,
            &SessionEvent::ApplicationLoaded {
                process_id: 1,
                program_id: 0x0100000012340000,
                name: "loaded application event".into(),
            },
        );
        handle.log(Level::Info, "KernelSvc", "Control", "marker info control");
        logger.flush().unwrap();
        logger.shutdown().unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.ends_with("---- End of Log ----\n"));
        observed.push((
            case,
            text.contains("marker debug packet"),
            text.lines().any(|line| {
                line.contains("|W|")
                    && line.contains("KernelSvc OutputDebugString: marker debug packet")
            }),
            text.contains("marker info control"),
            text.contains("marker: failure control"),
        ));
    }
    std::fs::remove_dir_all(root).unwrap();
    eprintln!(
        "joined file (case, debug text, Warning/KernelSvc/caller, Info, Failed): {observed:?}"
    );
    assert_eq!(
        observed,
        [
            ("default", true, true, true, true),
            ("guest_disabled", true, true, true, true),
            ("kernel_svc", true, true, true, false),
            ("kernel", false, false, false, false),
            ("warning_disabled", false, false, true, true),
            ("empty", false, false, false, false),
        ]
    );
}

#[test]
fn application_loaded_event_does_not_duplicate_runtime_log() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "session-event-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut logger = Logger::new(LogOptions {
        console: false,
        file_directory: Some(root.clone()),
        redact_home: None,
        ..Default::default()
    })
    .unwrap();
    let path = log_path(&root);
    let handle = logger.handle();
    log_session_event(
        &handle,
        &SessionEvent::ApplicationLoaded {
            process_id: 1,
            program_id: 0x0100000012340000,
            name: "loaded duplicate marker".into(),
        },
    );
    handle.log(Level::Info, "Loader", "Start", "loaded sole runtime marker");
    logger.flush().unwrap();
    logger.shutdown().unwrap();
    let text = std::fs::read_to_string(path).unwrap();
    std::fs::remove_dir_all(root).unwrap();
    assert!(text.ends_with("---- End of Log ----\n"));
    assert_eq!(text.matches("loaded sole runtime marker").count(), 1);
    assert!(!text.contains("loaded duplicate marker"), "{text}");
}

#[test]
fn terminal_fetch_fault_logs_failure_and_releases_owners() {
    use jinnxd_runtime::{AudioBackend, AudioOptions, LaunchRequest, RuntimeOptions};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "fetch-file-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("fault.nro");
    let mut bytes = vec![0; 0x3000];
    let word = |bytes: &mut [u8], at: usize, value: u32| {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };
    word(&mut bytes, 0, 0x14000020);
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    word(&mut bytes, 0x18, 0x3000);
    for (at, start) in [(0x20, 0), (0x28, 0x1000), (0x30, 0x2000)] {
        word(&mut bytes, at, start);
        word(&mut bytes, at + 4, 0x1000);
    }
    // MOV X9,#0x55; MOV X16,#0; BR X16. Fetch from zero reports a halt.
    for (index, code) in [0xd2800aa9, 0xd2800010, 0xd61f0200].into_iter().enumerate() {
        word(&mut bytes, 0x80 + index * 4, code);
    }
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::prepare(
        RuntimeOptions {
            data_directory: root.clone(),
            audio: AudioOptions {
                backend: AudioBackend::Dummy,
                volume: 1.0,
            },
            ..Default::default()
        },
        LaunchRequest::new(path),
        RuntimeProviders::default(),
    )
    .unwrap();
    let registry = session.control().process_registry().unwrap();
    let registry_weak = Arc::downgrade(&registry);
    let process = registry
        .lock()
        .unwrap()
        .process(session.process_id())
        .unwrap();
    let identity_weak = Arc::downgrade(&process.identity());
    process.start().unwrap();
    process.open_execution_admission();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let halt = loop {
        if let Some(halt) = process.halt() {
            break halt;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "fetch fault did not complete"
        );
        std::thread::yield_now();
    };
    assert!(matches!(
        halt.as_ref(),
        jinnxd_kernel::ProcessHalt::Cpu(jinnxd_cpu::dispatch::lifecycle::ExecutionExit::Fetch {
            address: 0,
            error: jinnxd_memory::GuestMemoryError::Unmapped { address: 0 }
        })
    ));
    let halt_text = format!("{halt:?}");
    let event = SessionEvent::Failed(jinnxd_runtime::Error::new("guest execution", &halt_text));
    let mut logger = Logger::new(LogOptions {
        console: false,
        file_directory: Some(root.join("logs")),
        redact_home: None,
        ..Default::default()
    })
    .unwrap();
    let log_path = log_path(&root.join("logs"));
    log_session_event(&logger.handle(), &event);
    logger.flush().unwrap();
    logger.shutdown().unwrap();
    let text = std::fs::read_to_string(log_path).unwrap();
    let shutdown = session.shutdown();
    drop(halt);
    drop(process);
    drop(registry);
    drop(session);
    assert!(shutdown.is_ok());
    assert!(registry_weak.upgrade().is_none() && identity_weak.upgrade().is_none());
    assert!(
        text.lines().any(|line| {
            let fields: Vec<_> = line.split('|').collect();
            fields.get(1) == Some(&"E")
                && fields.get(2).is_some_and(|entry| {
                    entry.split_whitespace().any(|field| field == "Application")
                })
        }),
        "{text}"
    );
    std::fs::remove_dir_all(root).unwrap();
}
