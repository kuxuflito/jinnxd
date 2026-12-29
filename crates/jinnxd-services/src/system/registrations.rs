//! System service factories and SDK declarations.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply, sm::ServiceName};
use jinnxd_kernel::service_host::{
    HostedOptions, HostedService, ServiceStorage, SessionFactory, SmServiceFactory,
};
use std::sync::Arc;
struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("empty service has no handlers")
    }
}
pub fn empty_hle_registrations() -> Vec<(ServiceName, SmServiceFactory)> {
    [
        "set:cal", "set:fd", "bgtc:sc", "bgtc:t", "btm", "btm:dbg", "btm:sys", "cec-mgr", "ectx:r",
        "ectx:w", "erpt:c", "erpt:r", "eupld:c", "eupld:r", "fatal:p", "pcie", "pcie:log", "fan",
        "fgm:dbg", "fgm", "fgm:0", "fgm:9", "pcm", "tc", "bpc", "pcv", "clkrst:a", "rgltr", "rtc",
        "time:al", "time:p",
    ]
    .into_iter()
    .map(|name| {
        (
            ServiceName::decode(name.as_bytes()).unwrap(),
            Arc::new(|_: &RequestContext<'_>| {
                Ok(HostedService {
                    object: Arc::new(EmptyService),
                    server: None,
                })
            }) as SmServiceFactory,
        )
    })
    .collect()
}

pub fn hshl_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 0,
            max_sessions: 20,
        },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    };
    let ports = [("hshl:set", 10), ("hshl:sys", 10)]
        .into_iter()
        .map(|(name, maximum)| {
            // Retain one root instance across sessions.
            let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect();
    (options, ports)
}

pub fn ins_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 512,
            max_sessions: 16,
        },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    };
    let ports = [("ins:r", 8), ("ins:s", 8)]
        .into_iter()
        .map(|(name, maximum)| {
            // Retain one root instance across sessions.
            let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect();
    (options, ports)
}

pub fn ovln_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 0,
            max_sessions: 22,
        },
        domain_entries: 60,
        max_domains: 21,
        ignore_missing: false,
    };
    let ports = [("ovln:rcv", 2), ("ovln:snd", 20)]
        .into_iter()
        .map(|(name, maximum)| {
            // Retain one root instance across sessions.
            let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect();
    (options, ports)
}

pub fn psc_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 0,
            max_sessions: 56,
        },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    };
    let ports = [("psc:c", 1), ("psc:m", 50), ("psc:l", 5)]
        .into_iter()
        .map(|(name, maximum)| {
            // Retain one root instance across sessions.
            let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect();
    (options, ports)
}

pub fn srepo_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 128,
            max_sessions: 32,
        },
        domain_entries: 192,
        max_domains: 32,
        ignore_missing: false,
    };
    let ports = [("srepo:a", 2), ("srepo:u", 30)]
        .into_iter()
        .map(|(name, maximum)| {
            // Retain one root instance across sessions.
            let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect();
    (options, ports)
}

pub fn usb_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 0,
            max_sessions: 49,
        },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    };
    let ports = [
        ("usb:ds", 4),
        ("usb:hs", 20),
        ("usb:hs:a", 3),
        ("usb:obsv", 2),
        ("usb:pd", 6),
        ("usb:pd:c", 4),
        ("usb:pd:m", 1),
        ("usb:pm", 5),
        ("usb:qdb", 4),
    ]
    .into_iter()
    .map(|(name, maximum)| {
        // Retain one root instance across sessions.
        let object: jinnxd_ipc::ServiceObject = Arc::new(EmptyService);
        (
            ServiceName::decode(name.as_bytes()).unwrap(),
            maximum,
            Arc::new(move || object.clone()) as SessionFactory,
        )
    })
    .collect();
    (options, ports)
}

pub fn prepo_registrations(
    pointer_address: u64,
    arp: Arc<crate::application::arp::ArpRegistry>,
    sink: super::prepo::PlayReportSink,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    (
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address,
                pointer_size: 0x80,
                max_sessions: 72,
            },
            domain_entries: 16,
            max_domains: 64,
            ignore_missing: false,
        },
        [
            ("prepo:a", -1),
            ("prepo:a2", -1),
            ("prepo:m", 6),
            ("prepo:u", 1),
            ("prepo:s", 2),
            ("prepo:d", 0x80000006u32 as i32),
        ]
        .into_iter()
        .map(|(name, permission)| {
            let arp = arp.clone();
            let sink = sink.clone();
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                12,
                Arc::new(move || {
                    Arc::new(super::prepo::PrepoService::new(
                        arp.clone(),
                        permission,
                        sink.clone(),
                    )) as jinnxd_ipc::ServiceObject
                }) as SessionFactory,
            )
        })
        .collect(),
    )
}

pub fn ts_registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let object: jinnxd_ipc::ServiceObject = Arc::new(super::adjunct::TemperatureService {
        session: false,
        device_code: 0,
    });
    (
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address,
                pointer_size: 0,
                max_sessions: 4,
            },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        vec![(
            ServiceName::decode(b"ts").unwrap(),
            4,
            Arc::new(move || object.clone()),
        )],
    )
}

pub fn lm_registrations(
    pointer_address: u64,
    sink: super::logging::LogSink,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    let root: jinnxd_ipc::ServiceObject = Arc::new(super::logging::LogService::new(sink));
    (
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address,
                pointer_size: 0x400,
                max_sessions: 42,
            },
            domain_entries: 61,
            max_domains: 31,
            ignore_missing: false,
        },
        vec![(
            ServiceName::decode(b"lm").unwrap(),
            42,
            Arc::new(move || root.clone()),
        )],
    )
}

/// Creates settings roots with the version selected during runtime composition.
pub fn settings_hle_registrations(
    settings: Arc<std::sync::RwLock<super::settings::SettingsState>>,
    firmware_data: [u8; 0x100],
) -> Vec<(ServiceName, SmServiceFactory)> {
    let user_settings = settings.clone();
    vec![
        (
            name("set"),
            common(move || {
                Arc::new(super::settings::SettingsService {
                    state: user_settings.clone(),
                    system: false,
                })
            }),
        ),
        (
            name("set:sys"),
            common(move || {
                Arc::new(super::settings::SystemSettingsService {
                    state: settings.clone(),
                    firmware_data,
                })
            }),
        ),
    ]
}
pub fn power_hle_registrations(
    performance: Arc<std::sync::Mutex<super::power::PerformanceState>>,
) -> Vec<(ServiceName, SmServiceFactory)> {
    use super::power::{ApmKind, ApmService};
    [
        ("apm", ApmKind::Manager),
        ("apm:am", ApmKind::Manager),
        ("apm:p", ApmKind::Privileged),
        ("apm:sys", ApmKind::System),
    ]
    .into_iter()
    .map(|(port, kind)| {
        let performance = performance.clone();
        (
            name(port),
            common(move || {
                Arc::new(ApmService {
                    state: performance.clone(),
                    kind,
                })
            }),
        )
    })
    .collect()
}
/// Glue roots carry the dedicated Time server assignment; PSC and manager roots
/// retain Common hosting. Every lookup starts a fresh native-handle cache.
pub fn time_hle_registrations(
    time: Arc<super::time::TimeState>,
    timezone: Arc<super::timezone_service::TimeZoneState>,
    time_server: Arc<jinnxd_kernel::service_host::HostedServer>,
) -> Vec<(ServiceName, SmServiceFactory)> {
    let mut factories = Vec::new();
    for (port, permissions, glue) in [
        ("time:a", 11, true),
        ("time:r", 16, true),
        ("time:u", 0, true),
        ("time:s", 4, false),
        ("time:su", 32, false),
    ] {
        let time = time.clone();
        let timezone = timezone.clone();
        let server = glue.then(|| time_server.clone());
        let factory: SmServiceFactory = Arc::new(move |_| {
            Ok(HostedService {
                object: Arc::new(super::time::StaticTimeService {
                    time: time.clone(),
                    timezone: timezone.clone(),
                    permissions,
                    glue,
                    shared_handle: std::sync::Mutex::new(None),
                }),
                server: server.clone(),
            })
        });
        factories.push((name(port), factory));
    }
    factories.push((
        name("time:m"),
        common(move || {
            Arc::new(super::time::TimeManagerService::new(
                time.clone(),
                timezone.clone(),
            ))
        }),
    ));
    factories
}
pub fn adjunct_hle_registrations(
    time: Arc<super::time::TimeState>,
    bluetooth: Arc<super::bluetooth::BluetoothEvents>,
    programs: Arc<crate::filesystem::LoadedPrograms>,
    context_sink: super::control::ContextSink,
    fatal_sink: super::fatal::FatalSink,
) -> Vec<(ServiceName, SmServiceFactory)> {
    use super::{
        adjunct::BatteryService,
        bluetooth::{BluetoothDriver, BluetoothManagerUser, BluetoothUser},
        control::{ClockRateManager, ContextWriter, RtcManager},
        fatal::FatalService,
    };
    let user_events = bluetooth.clone();
    vec![
        (name("psm"), common(|| Arc::new(BatteryService))),
        (
            name("clkrst"),
            common(|| Arc::new(ClockRateManager::default())),
        ),
        (
            name("clkrst:i"),
            common(|| Arc::new(ClockRateManager::default())),
        ),
        (
            name("bpc:r"),
            common(move || Arc::new(RtcManager { time: time.clone() })),
        ),
        (
            name("ectx:aw"),
            common(move || Arc::new(ContextWriter::new(context_sink.clone()))),
        ),
        (
            name("bt"),
            common(move || Arc::new(BluetoothUser::new(user_events.clone()))),
        ),
        (
            name("btdrv"),
            common(move || Arc::new(BluetoothDriver::new(bluetooth.clone()))),
        ),
        (name("btm:u"), common(|| Arc::new(BluetoothManagerUser))),
        (
            name("fatal:u"),
            common(move || Arc::new(FatalService::new(programs.clone(), fatal_sink.clone()))),
        ),
    ]
}
fn name(service: &str) -> ServiceName {
    ServiceName::decode(service.as_bytes()).unwrap()
}
fn common(
    make: impl Fn() -> jinnxd_ipc::ServiceObject + Send + Sync + 'static,
) -> SmServiceFactory {
    Arc::new(move |_| {
        Ok(HostedService {
            object: make(),
            server: None,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::call;
    #[test]
    fn prepo_ports_preserve_new_session_state_and_permissions() {
        let (options, ports) = prepo_registrations(
            0x8000,
            Arc::new(crate::application::arp::ArpRegistry::new()),
            Arc::new(|_| {}),
        );
        assert!(matches!(
            options.storage,
            ServiceStorage::Horizon {
                pointer_address: 0x8000,
                pointer_size: 0x80,
                max_sessions: 72
            }
        ));
        assert_eq!((options.domain_entries, options.max_domains), (16, 64));
        assert_eq!(ports.len(), 6);
        for (name, maximum, factory) in ports {
            assert_eq!(maximum, 12);
            let first = factory();
            let second = factory();
            assert!(!Arc::ptr_eq(&first, &second));
            assert_eq!(call(first.clone(), 10200, &[]).result, 0);
            assert_eq!(call(first.clone(), 10300, &[]).data, 1i32.to_le_bytes());
            assert_eq!(call(second, 10300, &[]).data, 0i32.to_le_bytes());
            let agreement = call(first, 40100, &[]);
            if name == ServiceName::decode(b"prepo:u").unwrap()
                || name == ServiceName::decode(b"prepo:s").unwrap()
            {
                assert_eq!(agreement.result, 0);
                assert_eq!(agreement.data, [1]);
            } else {
                assert_eq!(agreement.result, (90 << 9) | 129);
                assert_eq!(agreement.data, [0]);
            }
        }
    }
    #[test]
    fn temperature_port_retains_one_root_and_query_payload() {
        let (options, ports) = ts_registrations(0);
        assert!(matches!(
            options.storage,
            ServiceStorage::Horizon {
                pointer_size: 0,
                max_sessions: 4,
                ..
            }
        ));
        assert_eq!(ports.len(), 1);
        let (name, maximum, factory) = &ports[0];
        assert_eq!(*name, ServiceName::decode(b"ts").unwrap());
        assert_eq!(*maximum, 4);
        let first = factory();
        let second = factory();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(
            call(first, 3, &123u32.to_le_bytes()).data,
            42000i32.to_le_bytes()
        );
    }
}
