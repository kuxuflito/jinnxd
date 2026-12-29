use super::*;
use std::{cell::RefCell, sync::Once};
type Record = (log::Level, String, String);
thread_local! {
    static RECORDS: RefCell<Option<Vec<Record>>> = const { RefCell::new(None) };
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CLOSE_OBSERVER: RefCell<Option<Arc<AtomicUsize>>> = const { RefCell::new(None) };
    static CLOSE_AT_WARNING: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}
struct Capture;
impl log::Log for Capture {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        ENABLED.get() && matches!(metadata.target(), "KernelIpc" | "Service" | "ServiceSm")
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            if record.target() == "KernelIpc"
                && record.args().to_string().starts_with("ProcessRequest: ")
            {
                CLOSE_OBSERVER.with_borrow(|observer| {
                    if let Some(closes) = observer {
                        CLOSE_AT_WARNING.set(Some(closes.load(Ordering::SeqCst)));
                    }
                });
            }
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
            CLOSE_OBSERVER.with_borrow_mut(|observer| *observer = None);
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

#[test]
fn sa33_named_sm_logs_registration_and_ignored_absent_service() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::with_ignore_missing(0x51, false, true, true, true);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let common = Actor::with_kernel(server.process.kernel.clone(), 0x53, false, false);
    let registry = Arc::new(KernelSmRegistry::new());
    let common_host = common.host.clone();
    let named = server.process.kernel.named_ports.clone();
    let port = SmKernelBackend::install_named_sm(
        &server.host,
        &named,
        registry.clone(),
        Arc::new(move || Ok(hle_owner(common_host.clone()))),
    )
    .unwrap();
    server.initialize_hle();
    let factory_host = common.host.clone();
    registry
        .register_factory(
            jinnxd_ipc::sm::ServiceName::decode(b"factory\0").unwrap(),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: probe(false, false).0,
                    server: Some(factory_host.clone()),
                })
            }),
        )
        .unwrap();
    let endpoint = named.lookup("sm:").unwrap().connect(None).unwrap();
    let initial = KernelReference::initial(endpoint.clone());
    client
        .process
        .handles
        .lock()
        .unwrap()
        .insert(endpoint.clone())
        .unwrap();
    retire(initial.into_owned());
    let handle = match server.host.process_ready(port).unwrap() {
        HostedOutcome::Accepted(handle) => handle,
        other => panic!("{other:?}"),
    };
    let dispatch = |id, data: &[u8]| {
        let ticket = client.send(&endpoint, &request(4, id, data));
        assert!(matches!(
            server.host.process_ready(handle).unwrap(),
            HostedOutcome::Replied
        ));
        assert_eq!(ticket.result(), Some(Ok(())));
        let wire = client.read_tls();
        let message = Message::decode(&wire).unwrap();
        let raw = message
            .cmif_data(jinnxd_ipc::CmifAlignment::MessageStart)
            .unwrap();
        assert_eq!(&raw[..4], b"SFCO");
        u32::from_le_bytes(raw[8..12].try_into().unwrap())
    };
    let (_, records) = captured(true, || {
        assert_eq!(dispatch(0, &[]), 0);
        let mut data = b"sa33svc\0".to_vec();
        data.extend(0u32.to_le_bytes());
        data.extend(1i32.to_le_bytes());
        assert_eq!(dispatch(2, &data), 0);
        let registered = client
            .process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerPort>(moved(&client))
            .unwrap();
        assert!(registry.is_registered(jinnxd_ipc::sm::ServiceName::decode(b"sa33svc\0").unwrap()));
        assert_eq!(
            dispatch(2, &data),
            jinnxd_ipc::result::sm::ALREADY_REGISTERED
        );
        assert_eq!(dispatch(1, b"sa33svc\0"), 0);
        let accepted = registered.accept().unwrap();
        retire(accepted);
        assert_eq!(dispatch(1, b"factory\0"), 0);

        assert_eq!(dispatch(1, b"absent\0\0"), 0);
        let ignored = moved(&client);
        assert!(
            client
                .process
                .handles
                .lock()
                .unwrap()
                .get_typed::<ClientSession>(ignored)
                .is_some()
        );
        assert_eq!(
            dispatch(1, b"\0\0\0\0\0\0\0\0"),
            jinnxd_ipc::result::sm::INVALID_NAME
        );
    });
    server.host.shutdown_hle().unwrap();
    common.host.shutdown_hle().unwrap();
    client.host.shutdown_hle().unwrap();
    eprintln!(
        "real named SM init/register/duplicate/ignored handle/invalid name completed; records={records:?}"
    );
    assert_eq!(
        records,
        [
            record(
                log::Level::Debug,
                "ServiceSm",
                "RegisterService: Register \"sa33svc\"."
            ),
            record(
                log::Level::Debug,
                "ServiceSm",
                "RegisterService: Register \"sa33svc\"."
            ),
            record(
                log::Level::Warn,
                "Service",
                "GetService: Missing service absent ignored"
            ),
        ]
    );
}

#[test]
fn sa33_horizon_rejection_logs_before_session_retirement() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, true, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (object, closes) = probe(false, false);
    let (handle, endpoint) = server.session(&client, object);
    let mut wire = request(4, 0, &[]);
    wire[16..20].fill(0);
    CLOSE_AT_WARNING.set(None);
    CLOSE_OBSERVER.with_borrow_mut(|observer| *observer = Some(closes.clone()));
    let (_, records) = captured(true, || {
        let _ticket = client.send(&endpoint, &wire);
        assert!(matches!(
            server.host.process_ready(handle).unwrap(),
            HostedOutcome::Rejected(jinnxd_ipc::result::sf::INVALID_IN_HEADER)
        ));
        assert!(server.host.session_handles().is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    });
    assert_eq!(
        CLOSE_AT_WARNING.get(),
        Some(0),
        "warning must precede service close"
    );
    eprintln!("actual Horizon rejection closed exactly one session; records={records:?}");
    assert_eq!(
        records,
        [
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessMessageImpl: Request message header magic value 0x0 is invalid"
            ),
            record(
                log::Level::Warn,
                "KernelIpc",
                "ProcessRequest: Request processing returned error InvalidCmifInHeader"
            ),
        ]
    );
    let (object, closes) = probe(false, true);
    let (handle, endpoint) = server.session(&client, object);
    let (_, changed_records) = captured(true, || {
        let _ticket = client.send(&endpoint, &request(4, 0, &[]));
        assert!(matches!(
            server.host.process_ready(handle).unwrap(),
            HostedOutcome::Fault(HostedFault::Service(ServiceFault::Host(
                jinnxd_ipc::result::sf::REQUEST_DEFERRED
            )))
        ));
        assert_eq!(server.host.session_handles(), [handle]);
        assert!(server.host.wait_handles().unwrap().is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 0);
    });
    server.host.close_session(handle).unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    client.host.shutdown_hle().unwrap();
    assert_eq!(
        changed_records,
        [record(
            log::Level::Warn,
            "KernelIpc",
            "ProcessMessageImpl: command 0 returned error RequestDeferredByUser"
        )]
    );
}
