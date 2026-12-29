use super::*;
use std::{cell::RefCell, sync::Once};
type Record = (log::Level, String, String);
thread_local! {
    static RECORDS: RefCell<Option<Vec<Record>>> = const { RefCell::new(None) };
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
struct Capture;
impl log::Log for Capture {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        ENABLED.get() && matches!(metadata.target(), "KernelIpc" | "Service" | "ServiceSm")
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            RECORDS.with_borrow_mut(|records| {
                records.as_mut().unwrap().push((
                    record.level(),
                    record.target().into(),
                    record.args().to_string(),
                ));
            });
        }
    }
    fn flush(&self) {}
}
fn captured<T>(enabled: bool, run: impl FnOnce() -> T) -> (T, Vec<Record>) {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        log::set_logger(&Capture).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENABLED.set(false);
            RECORDS.with_borrow_mut(|records| *records = None);
        }
    }
    RECORDS.with_borrow_mut(|records| {
        assert!(records.is_none(), "nested log capture");
        *records = Some(Vec::new());
    });
    let _reset = Reset;
    ENABLED.set(enabled);
    let result = run();
    let records = RECORDS.with_borrow_mut(|records| records.take().unwrap());
    (result, records)
}
fn record(level: log::Level, target: &str, text: &str) -> Record {
    (level, target.into(), text.into())
}

struct Named {
    name: &'static str,
    names: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
    result: u32,
    child: Option<ServiceObject>,
}
impl Service for Named {
    fn diagnostic_name(&self) -> &'static str {
        self.names.fetch_add(1, Ordering::Relaxed);
        self.name
    }
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            0 => Some(CommandSpec::default()),
            1 if self.child.is_some() => Some(CommandSpec {
                output_objects: 1,
                ..Default::default()
            }),
            _ => None,
        }
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        self.calls.fetch_add(1, Ordering::Relaxed);
        ServiceReply {
            result: self.result,
            objects: if context.command_id == 1 {
                vec![self.child.clone()]
            } else {
                Vec::new()
            },
            ..Default::default()
        }
    }
}
fn named(name: &'static str, result: u32, child: Option<ServiceObject>) -> Arc<Named> {
    Arc::new(Named {
        name,
        names: Arc::new(AtomicUsize::new(0)),
        calls: Arc::new(AtomicUsize::new(0)),
        result,
        child,
    })
}

#[test]
fn ignored_dispatch_logs_keep_identity_and_skip_disabled_work() {
    let (_, records) = captured(true, || {
        for (profile, kind) in [
            (ServiceProfile::Hle, 4),
            (ServiceProfile::Hle, 115),
            (ServiceProfile::Horizon, 4),
        ] {
            let object = named("Test.Interface", 0, None);
            let mut active = session(object.clone(), profile, DomainPool::new(8, 2));
            active.ignore_missing = true;
            let response = reply(call(
                &mut active,
                &mut Host::default(),
                &request(kind, 99, &[]),
            ));
            assert_eq!(response.reply.result, 0);
            assert_eq!(object.calls.load(Ordering::Relaxed), 0);
            active.close().unwrap();
        }
        let object = named("Test.Handled", 0, None);
        let mut active = session(object.clone(), ServiceProfile::Hle, DomainPool::new(8, 2));
        assert_eq!(
            reply(call(&mut active, &mut Host::default(), &request(4, 0, &[])))
                .reply
                .result,
            0
        );
        assert_eq!(object.calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            call(&mut active, &mut Host::default(), &request(4, 99, &[])),
            DispatchOutcome::Unsupported { command_id: 99, .. }
        ));
        active.close().unwrap();
        let object = named("Test.Control", 0, None);
        let mut active = session(
            object.clone(),
            ServiceProfile::Horizon,
            DomainPool::new(8, 2),
        );
        active.ignore_missing = true;
        assert_eq!(
            reply(call(
                &mut active,
                &mut Host::default(),
                &request(5, 99, &[])
            ))
            .reply
            .result,
            0
        );
        assert_eq!(object.calls.load(Ordering::Relaxed), 0);
        active.close().unwrap();
        let child = named("Test.Child", 0, None);
        let root = named("Test.Root", 0, Some(child.clone()));
        let mut active = session(root.clone(), ServiceProfile::Hle, DomainPool::new(8, 2));
        let mut host = Host::default();
        let root_id = convert(&mut active, &mut host);
        let response = reply(call(
            &mut active,
            &mut host,
            &domain_request(root_id, 1, &[], &[]),
        ));
        let child_id = response.domain_objects.unwrap()[0];
        active.ignore_missing = true;
        assert_eq!(
            reply(call(
                &mut active,
                &mut host,
                &domain_request(child_id, 99, &[], &[])
            ))
            .reply
            .result,
            0
        );
        assert_eq!(root.calls.load(Ordering::Relaxed), 1);
        assert_eq!(child.calls.load(Ordering::Relaxed), 0);
        active.close().unwrap();
    });
    // The logger deliberately rejects this target/thread, despite Trace global
    // max level, so an explicit log_enabled! guard must precede name work.
    let object = named("Test.Disabled", 0, None);
    let mut active = session(object.clone(), ServiceProfile::Hle, DomainPool::new(8, 2));
    active.ignore_missing = true;
    let (_, disabled) = captured(false, || {
        assert_eq!(
            reply(call(
                &mut active,
                &mut Host::default(),
                &request(4, 99, &[])
            ))
            .reply
            .result,
            0
        );
    });
    assert!(disabled.is_empty());
    assert_eq!(object.names.load(Ordering::Relaxed), 0);
    active.close().unwrap();
    eprintln!(
        "ignored dispatch completed with selected child, zero handler calls and disabled-name control; records={records:?}"
    );
    assert_eq!(
        records,
        [
            record(
                log::Level::Warn,
                "KernelIpc",
                "CallCmifMethod: Missing service Test.Interface: 99 ignored"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "CallTipcMethod: Missing service Test.Interface: 99 ignored"
            ),
            record(
                log::Level::Warn,
                "Service",
                "ProcessMessageImpl: Missing service Test.Interface (command ID: 99) ignored"
            ),
            record(
                log::Level::Warn,
                "Service",
                "ProcessMessageImpl: Missing service Test.Control (command ID: 99) ignored"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "CallCmifMethod: Missing service Test.Child: 99 ignored"
            ),
        ]
    );
}

#[test]
fn horizon_warnings_preserve_header_and_result_boundaries() {
    let object = named("Test.Interface", 0, None);
    let mut active = session(
        object.clone(),
        ServiceProfile::Horizon,
        DomainPool::new(8, 2),
    );
    let (_, records) = captured(true, || {
        let mut short = vec![0; 24];
        short[..4].copy_from_slice(&4u32.to_le_bytes());
        short[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            call(&mut active, &mut Host::default(), &short),
            DispatchOutcome::Rejected(sf::INVALID_HEADER_SIZE)
        ));
        let mut bad = request(4, 0, &[]);
        bad[16..20].fill(0);
        assert!(matches!(
            call(&mut active, &mut Host::default(), &bad),
            DispatchOutcome::Rejected(sf::INVALID_IN_HEADER)
        ));
        let mut version = request(4, 0, &[]);
        version[20..24].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            call(&mut active, &mut Host::default(), &version),
            DispatchOutcome::Rejected(sf::INVALID_IN_HEADER)
        ));
        assert_eq!(object.calls.load(Ordering::Relaxed), 0);
        active.close().unwrap();
        for result in [sf::INVALID_IN_HEADER, hipc::INVALID_REQUEST_SIZE, 99] {
            let object = named("Test.Interface", result, None);
            let mut active = session(
                object.clone(),
                ServiceProfile::Horizon,
                DomainPool::new(8, 2),
            );
            assert_eq!(
                reply(call(&mut active, &mut Host::default(), &request(4, 0, &[])))
                    .reply
                    .result,
                result
            );
            assert_eq!(object.calls.load(Ordering::Relaxed), 1);
            active.close().unwrap();
        }
    });
    eprintln!("header/result behavior completed; records={records:?}");
    assert_eq!(
        records,
        [
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: Request message size 0x8 is invalid"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: Request message header magic value 0x0 is invalid"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: Request message header magic value 0x49434653 is invalid"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: command 0 returned error InvalidCmifInHeader"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: command 0 returned error InvalidRequestSize"
            ),
        ]
    );
}
