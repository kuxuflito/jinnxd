//! WLAN SDK service roots expose no commands.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply, sm::ServiceName};
use jinnxd_kernel::service_host::{HostedOptions, ServiceStorage, SessionFactory};
struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("empty WLAN root")
    }
}
pub fn registrations(
    pointer_address: u64,
) -> (HostedOptions, Vec<(ServiceName, i32, SessionFactory)>) {
    (
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address,
                pointer_size: 0x1000,
                max_sessions: 129,
            },
            domain_entries: 10,
            max_domains: 16,
            ignore_missing: false,
        },
        [
            ("wlan", 30),
            ("wlan:dtc", 4),
            ("wlan:inf", 10),
            ("wlan:lcl", 10),
            ("wlan:lg", 10),
            ("wlan:lga", 10),
            ("wlan:nd", 5),
            ("wlan:p", 30),
            ("wlan:sg", 10),
            ("wlan:soc", 10),
        ]
        .into_iter()
        .map(|(name, maximum)| {
            let object: jinnxd_ipc::ServiceObject = std::sync::Arc::new(EmptyService);
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                maximum,
                std::sync::Arc::new(move || object.clone()) as SessionFactory,
            )
        })
        .collect(),
    )
}
