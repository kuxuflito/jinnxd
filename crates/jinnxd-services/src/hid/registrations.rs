use super::{HidServer, HidState, adjunct::*};
use crate::application::empty::EmptyService;
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{ServiceObject, sm::ServiceName};
use jinnxd_kernel::service_host::{HostedServer, HostedService, SmServiceFactory};
use std::sync::{Arc, Mutex};

/// `hid` uses Horizon's dedicated Hid receiver; adjuncts use the common HLE
/// receiver. Every root sees the same boot storage and sampled device owner.
/// `target` selects the commands of the guest's console.
pub fn hle_factories(
    hid: Arc<HidState>,
    hid_server: Arc<HostedServer>,
    target: GuestTarget,
) -> Vec<(ServiceName, SmServiceFactory)> {
    let state = hid.clone();
    let main: SmServiceFactory = Arc::new(move |_| {
        Ok(HostedService {
            object: Arc::new(HidServer::new(state.clone(), target)),
            server: Some(hid_server.clone()),
        })
    });
    let system = hid.clone();
    let infrared = hid.infrared_memory.clone();
    vec![
        (ServiceName(*b"hid\0\0\0\0\0"), main),
        (
            ServiceName(*b"hid:sys\0"),
            common(move || Arc::new(HidSystem(system.clone()))),
        ),
        (ServiceName(*b"hidbus\0\0"), common(|| Arc::new(HidBus))),
        (
            ServiceName(*b"irs\0\0\0\0\0"),
            common(move || {
                Arc::new(Infrared {
                    memory: infrared.clone(),
                    handle: Mutex::new(0),
                })
            }),
        ),
        (
            ServiceName(*b"hid:dbg\0"),
            common(|| Arc::new(EmptyService)),
        ),
        (
            ServiceName(*b"irs:sys\0"),
            common(|| Arc::new(EmptyService)),
        ),
        (
            ServiceName(*b"xcd:sys\0"),
            common(|| Arc::new(EmptyService)),
        ),
    ]
}
fn common(make: impl Fn() -> ServiceObject + Send + Sync + 'static) -> SmServiceFactory {
    Arc::new(move |_| {
        Ok(HostedService {
            object: make(),
            server: None,
        })
    })
}
