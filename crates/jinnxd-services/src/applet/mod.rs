//! Applet manager (AM) services, library applet sessions and the applet provider contract.
pub mod am;
pub(crate) mod applets;
pub mod configured;
pub mod context;
pub mod functions;
pub mod layers;
pub mod library;
pub mod operation_mode;
pub mod provider;
pub mod result;
pub mod seams;
pub mod state;
pub mod storage;

/// `crate::stub!` for AM and the library applets, whose stubs log under
/// the `Stub::ServiceAm` target unless they name another one.
macro_rules! stub {
    (class $($rest:tt)+) => {
        $crate::stub!(class $($rest)+)
    };
    ($($rest:tt)+) => {
        $crate::stub!(class "ServiceAm", $($rest)+)
    };
}
pub(crate) use stub;

pub use am::{AmEnvironment, ApplicationFunctionsFactory};

use crate::application::empty::EmptyService;
use am::{ProxyRoot, ProxyRootKind};
use jinnxd_ipc::sm::ServiceName;
use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
use std::sync::Arc;

/// AM registrations on the common server, each lookup getting a fresh root.
/// `omm`, `spsm`, `idle:sys` and `tcap` are registered with no commands.
pub fn am_hle_registrations(env: Arc<AmEnvironment>) -> Vec<(ServiceName, SmServiceFactory)> {
    let mut factories = Vec::new();
    for (name, kind) in [
        (*b"appletOE", ProxyRootKind::Application),
        (*b"appletAE", ProxyRootKind::AllSystemApplets),
    ] {
        let env = env.clone();
        factories.push((
            ServiceName(name),
            common(move || Arc::new(ProxyRoot::new(env.clone(), kind))),
        ));
    }
    for name in [
        *b"omm\0\0\0\0\0",
        *b"spsm\0\0\0\0",
        *b"idle:sys",
        *b"tcap\0\0\0\0",
    ] {
        factories.push((ServiceName(name), common(|| Arc::new(EmptyService))));
    }
    factories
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
