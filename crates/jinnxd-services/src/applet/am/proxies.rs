//! `appletOE` / `appletAE` roots and the application, system applet and library
//! applet proxies. Each proxy creates fresh controller objects per request.
use super::{
    AmEnvironment,
    common_state::CommonStateGetter,
    controllers::{
        AudioController, DisplayController, GraphicsScaleController, HomeMenuFunctions,
        ProcessWindingController, WindowController,
    },
    self_controller::SelfController,
};
use crate::application::{empty::EmptyService, wire};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyRootKind {
    /// `appletOE` (`IApplicationProxyService`).
    Application,
    /// `appletAE` (`IAllSystemAppletProxiesService`).
    AllSystemApplets,
}

pub struct ProxyRoot {
    env: Arc<AmEnvironment>,
    kind: ProxyRootKind,
}

impl ProxyRoot {
    pub fn new(env: Arc<AmEnvironment>, kind: ProxyRootKind) -> Self {
        Self { env, kind }
    }
    fn proxy_kind(&self, id: u32) -> Option<AppletProxyKind> {
        let nx2 = self.env.target == GuestTarget::Nx2;
        match (self.kind, id) {
            (ProxyRootKind::Application, 0) | (ProxyRootKind::AllSystemApplets, 350) => {
                Some(AppletProxyKind::Application)
            }
            // Switch 2 applications open their proxy with command 10, which has
            // command 0's request shape. Its u64 is 2 in observed requests and
            // its meaning is undocumented; the proxy depends only on the
            // descriptor's PID, so the u64 is not read, as for command 0.
            (ProxyRootKind::Application, 10) if nx2 => Some(AppletProxyKind::Application),
            (ProxyRootKind::AllSystemApplets, 100) => Some(AppletProxyKind::SystemApplet),
            (ProxyRootKind::AllSystemApplets, 200 | 201) => Some(AppletProxyKind::LibraryApplet),
            _ => None,
        }
    }
}

impl Service for ProxyRoot {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && self.proxy_kind(id).is_some()).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        // The PID comes from the handle descriptor: a missing descriptor faults,
        // a descriptor without a PID reads as 0. The copied handle is unused.
        if c.message.special_header_word().is_none() {
            return crate::fault_reply(wire::native("AM proxy request has no handle descriptor"));
        }
        let pid = c.message.pid().unwrap_or(0);
        let kind = self.proxy_kind(c.command_id).unwrap();
        wire::object(Arc::new(AppletProxy {
            env: self.env.clone(),
            kind,
            pid,
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppletProxyKind {
    /// `IApplicationProxy`.
    Application,
    /// `ISystemAppletProxy`.
    SystemApplet,
    /// `ILibraryAppletProxy`.
    LibraryApplet,
}

/// The three proxy interfaces share commands 0-4, 11 and 1000; the rest differ.
/// Switch 2 adds application proxy commands 40 and 60.
struct AppletProxy {
    env: Arc<AmEnvironment>,
    kind: AppletProxyKind,
    pid: u64,
}

impl AppletProxy {
    fn supports(&self, id: u32) -> bool {
        use AppletProxyKind::*;
        matches!(id, 0..=4 | 11 | 1000)
            || match self.kind {
                Application => {
                    id == 20 || (self.env.target == GuestTarget::Nx2 && matches!(id, 40 | 60))
                }
                SystemApplet => matches!(id, 20..=23),
                LibraryApplet => matches!(id, 10 | 20 | 21),
            }
    }
    fn create(&self, id: u32) -> Result<ServiceObject, ServiceFault> {
        use AppletProxyKind::*;
        let env = &self.env;
        Ok(match (self.kind, id) {
            (_, 0) => Arc::new(CommonStateGetter::new(env.clone())),
            (_, 1) => Arc::new(SelfController::new(env.clone(), self.pid)),
            (_, 2) => Arc::new(WindowController::new(env.clone(), self.pid)),
            (_, 3) => Arc::new(AudioController),
            (_, 4) => Arc::new(DisplayController::default()),
            (_, 11) => env.library_applet_creator()?,
            (LibraryApplet, 10) => Arc::new(ProcessWindingController),
            (Application, 20) => env.application_functions(self.pid)?,
            // A stand-in for the undocumented Switch 2 interface of command 40,
            // whose request carries a u64 (4 in observed requests). It exposes
            // no commands, so the first command an application sends to it is
            // rejected and identifies the interface's next contract.
            (Application, 40) => Arc::new(EmptyService),
            (Application, 60) => Arc::new(GraphicsScaleController),
            (SystemApplet, 20) => Arc::new(HomeMenuFunctions::new(&self.env.state.wake)),
            (LibraryApplet, 20) => env.library_applet_self_accessor(self.pid)?,
            // IGlobalStateController, IApplicationCreator, IAppletCommonFunctions
            // and IDebugFunctions expose no commands.
            (SystemApplet, 21..=23) | (LibraryApplet, 21) | (_, 1000) => Arc::new(EmptyService),
            _ => unreachable!(),
        })
    }
}

impl Service for AppletProxy {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && self.supports(id)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match self.create(c.command_id) {
            Ok(object) => wire::object(object),
            Err(fault) => crate::fault_reply(fault),
        }
    }
}
