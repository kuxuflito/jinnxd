use super::*;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, PreparationOptions, ProcessMemoryInput, SvcCall,
    service_host::{HostedRunError, SmClient},
};
use jinnxd_services::system::time::{DEFAULT_SOURCE_ID, SteadyClockTimePoint};

fn query(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
) -> std::result::Result<(Vec<u8>, Option<u32>), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&command.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    let response = thread.call(SvcCall::SendSyncRequest {
        handle: handle as i32,
    })?;
    assert_eq!(response.result, 0);
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[..4], b"SFCO");
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
    Ok((raw[16..].to_vec(), message.move_handles().next()))
}

#[test]
fn timezone_update_uses_runtime_steady_clock() {
    let app = Application::new(&[0xd40000e1]);
    let mut rule = vec![0; 44];
    rule[36..40].copy_from_slice(&1i32.to_be_bytes());
    rule[40..44].copy_from_slice(&4i32.to_be_bytes());
    rule.extend(0i32.to_be_bytes());
    rule.extend([0, 0]);
    rule.extend(b"UTC\0");
    let archive = package::nca(
        0x010000000000080e,
        4,
        &[(
            0,
            false,
            package::pfs(&[
                ("binaryList.txt".into(), b"UTC\n".to_vec()),
                ("zoneinfo/UTC".into(), rule),
            ]),
        )],
    );
    let catalog = jinnxd_catalog::InstalledCatalog::new(&app.root).unwrap();
    let directory = catalog
        .storage_directory(jinnxd_catalog::StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("112233445566778899aabbccddeeff00.nca"),
        archive,
    )
    .unwrap();
    std::fs::create_dir_all(app.root.join("system")).unwrap();
    std::fs::write(
        app.root.join("system/prod.keys"),
        format!("header_key = {}\n", "41".repeat(32)),
    )
    .unwrap();
    with_time_service(&app, app.options(), |thread, time| {
        let timezone = query(thread, time, 3)?.1.unwrap();
        let steady = query(thread, time, 2)?.1.unwrap();
        let updated = query(thread, timezone, 6)?.0;
        assert_eq!(&updated[..4], b"UTC\0");
        let updated = SteadyClockTimePoint::decode(&updated[40..64]).unwrap();
        let current = SteadyClockTimePoint::decode(&query(thread, steady, 0)?.0).unwrap();
        eprintln!("timezone updated={updated:?}, current steady={current:?}");
        assert_eq!(updated.source_id, DEFAULT_SOURCE_ID);
        assert_eq!(updated.source_id, current.source_id);
        assert!(updated.span_to(current).unwrap() >= 0);
        for handle in [timezone, steady] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}

fn with_time_service(
    app: &Application,
    options: RuntimeOptions,
    inspect: impl FnOnce(&mut HostedThread, u32) -> std::result::Result<(), HostedRunError>
    + Send
    + 'static,
) {
    let mut session = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .unwrap();
    let processes = session.control().process_registry().unwrap();
    let input =
        ProcessMemoryInput::hosted_service(b"Time setup query", PreparationOptions::default())
            .unwrap();
    let client = processes.lock().unwrap().create_hosted(input).unwrap();
    client.start_hosted().unwrap();
    let client_pid = client.identity().id;
    let thread_id = client.main_thread_id();
    let mut thread = HostedThread::attach(client, thread_id).unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    jinnxd_kernel::spawn_hosted_callback(
        &processes,
        client_pid,
        "Time setup query".into(),
        move || {
            let _caller = thread.enter_callback();
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let time = sm.get_service(&mut thread, ServiceName(*b"time:s\0\0"))?;
            inspect(&mut thread, time)?;
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: time as i32
                    })?
                    .result,
                0
            );
            sm.close(&mut thread)?;
            thread.finish()?;
            send.send(()).unwrap();
            Ok(())
        },
    )
    .unwrap();
    let completion = receive.recv_timeout(Duration::from_secs(3));
    assert!(
        !matches!(completion, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "time setup query did not complete"
    );
    jinnxd_kernel::join_hosted_callback(&processes, client_pid).unwrap();
    let result = processes
        .lock()
        .unwrap()
        .take_hosted_callback_result(client_pid)
        .unwrap();
    match result {
        Ok(result) => result.unwrap(),
        Err(payload) => std::panic::resume_unwind(payload),
    }
    session.shutdown().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn runtime_offset_compensates_dst() {
    // Ordinary test invocations also isolate TZ before starting the test process.
    // The contained validation runner already supplies this environment.
    if std::env::var("TZ").as_deref() != Ok("America/New_York") {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "session::tests::time_setup_tests::runtime_offset_compensates_dst",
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
    use jinnxd_services::system::time::{SystemClockContext, host_is_daylight_saving_time};
    let app = Application::new(&[0xd40000e1]);
    let before = chrono::Utc::now().timestamp();
    let host_dst = host_is_daylight_saving_time(before);
    let opposite = if host_dst {
        1_705_000_000
    } else {
        1_720_000_000
    };
    assert_ne!(host_is_daylight_saving_time(opposite), host_dst);
    let offset = opposite - before;
    let compensation = if host_dst { 3600 } else { -3600 };
    let expected_offset = offset + compensation;
    let mut options = app.options();
    options.system.clock_start = ClockStart::Host {
        offset_seconds: offset,
    };
    with_time_service(&app, options, move |thread, time| {
        let local = query(thread, time, 4)?.1.unwrap();
        let context = SystemClockContext::decode(&query(thread, local, 2)?.0).unwrap();
        let setup = context.current_time(context.steady).unwrap();
        let after = chrono::Utc::now().timestamp();
        eprintln!(
            "host_dst={host_dst} offset={offset} compensation={compensation} setup={setup} rtc_window={before}..={after}"
        );
        assert!(setup >= before + expected_offset && setup <= after + expected_offset);
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: local as i32
                })?
                .result,
            0
        );
        Ok(())
    });
    let mut options = app.options();
    options.system.clock_start = ClockStart::Host {
        offset_seconds: i64::MAX,
    };
    let error = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .err()
    .expect("time offset overflow must fail startup");
    assert_eq!(error.phase, "system time");
    assert_eq!(error.message, "time offset overflow");
}

/// A fixed start replaces the host clock and its offset: the system clocks
/// start at the configured instant, and both real-time clock commands read
/// the same time as the local system clock.
#[test]
fn fixed_start_sets_the_system_clock() {
    use jinnxd_services::system::time::SystemClockContext;
    const START: i64 = 1_700_000_000;
    let app = Application::new(&[0xd40000e1]);
    let mut options = app.options();
    options.system.clock_start = ClockStart::Fixed {
        unix_seconds: START,
    };
    with_time_service(&app, options, |thread, time| {
        let close =
            |thread: &mut HostedThread, handle: u32| -> std::result::Result<(), HostedRunError> {
                let result = thread.call(SvcCall::CloseHandle {
                    handle: handle as i32,
                })?;
                assert_eq!(result.result, 0);
                Ok(())
            };
        let seconds = |reply: Vec<u8>| i64::from_le_bytes(reply[..8].try_into().unwrap());
        let local = query(thread, time, 4)?.1.unwrap();
        let context = SystemClockContext::decode(&query(thread, local, 2)?.0).unwrap();
        assert_eq!(context.current_time(context.steady), Ok(START));
        let before = seconds(query(thread, local, 0)?.0);
        let mut sm = SmClient::new();
        sm.initialize(thread)?;
        let rtc = sm.get_service(thread, ServiceName(*b"bpc:r\0\0\0"))?;
        let glue = sm.get_service(thread, ServiceName(*b"time:u\0\0"))?;
        let readings = [
            seconds(query(thread, rtc, 0)?.0),
            seconds(query(thread, glue, 51)?.0),
        ];
        let after = seconds(query(thread, local, 0)?.0);
        for reading in readings {
            assert!((before..=after).contains(&reading), "{reading}");
        }
        for handle in [rtc, glue, local] {
            close(thread, handle)?;
        }
        sm.close(thread)?;
        Ok(())
    });
}
