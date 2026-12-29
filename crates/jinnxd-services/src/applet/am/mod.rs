//! AM service roots, proxies and the controller interfaces they return.
mod common_state;
mod controllers;
mod proxies;
mod self_controller;
#[cfg(test)]
mod tests;
pub mod types;

pub use proxies::{AppletProxyKind, ProxyRoot, ProxyRootKind};

use super::{
    context::AppletContext,
    library::{LibraryAppletCreator, LibraryAppletSelfAccessor},
    result,
    seams::Seams,
    state::AppletState,
};
use crate::application::wire;
use crate::filesystem::LoadedPrograms;
use crate::system::{power::PerformanceState, settings::SettingsState};
use jinnxd_ipc::{RequestContext, ServiceFault, ServiceObject};
use jinnxd_kernel::ReadableEvent;
use std::sync::{Arc, Mutex, RwLock};

pub(crate) use super::stub;
pub(crate) use crate::log_bool;

/// Builds `IApplicationFunctions` for a client PID.
pub type ApplicationFunctionsFactory = Arc<dyn Fn(u64) -> ServiceObject + Send + Sync>;

/// Owners shared by every AM root and proxy.
pub struct AmEnvironment {
    pub state: Arc<AppletState>,
    /// Library applet sessions; built over the same `state`, which provides
    /// `return_focus`.
    pub applets: Arc<AppletContext>,
    /// Resolves a client PID to its program.
    pub programs: Arc<LoadedPrograms>,
    /// Docked mode and the desired region code.
    pub settings: Arc<RwLock<SettingsState>>,
    /// The apm owner (`system::power`); AM reads and changes the same state.
    pub performance: Arc<Mutex<PerformanceState>>,
    pub seams: Seams,
    pub application_functions: Option<ApplicationFunctionsFactory>,
    /// The launched guest target; Switch 2 adds commands to these interfaces.
    pub target: jinnxd_content::GuestTarget,
    /// The owners of the Switch 2 graphics supervisor, which
    /// `GetGraphicsSupervisor` serves; `None` for Switch 1 launches.
    pub graphics: Option<Arc<crate::gsv::GraphicsSystem>>,
}

impl AmEnvironment {
    /// `GetLibraryAppletCreator` (proxy command 11).
    pub(crate) fn library_applet_creator(&self) -> Result<ServiceObject, ServiceFault> {
        Ok(Arc::new(LibraryAppletCreator::new(self.applets.clone())))
    }

    /// `OpenLibraryAppletSelfAccessor` (library applet proxy command 20). A `pid`
    /// with no loaded program is a host fault.
    pub(crate) fn library_applet_self_accessor(
        &self,
        pid: u64,
    ) -> Result<ServiceObject, ServiceFault> {
        let program_id = self
            .programs
            .try_get(pid)
            .ok_or_else(|| wire::native("library applet proxy PID has no loaded program"))?
            .program_id;
        Ok(Arc::new(LibraryAppletSelfAccessor::new(program_id)?))
    }

    /// `GetApplicationFunctions` (application proxy command 20).
    pub(crate) fn application_functions(&self, pid: u64) -> Result<ServiceObject, ServiceFault> {
        self.application_functions
            .as_ref()
            .map(|make| make(pid))
            .ok_or_else(|| unavailable("IApplicationFunctions"))
    }
}

pub(crate) fn unavailable(owner: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(super::seams::Unavailable(owner)))
}

/// Exports `event` to the receiving process once per interface object and
/// returns the cached handle afterwards.
pub(crate) fn cached_handle(
    c: &RequestContext<'_>,
    handle: &mut u32,
    event: &ReadableEvent,
) -> Result<u32, ServiceFault> {
    if *handle == 0 {
        *handle = crate::receiving_host(c.host)?
            .export_readable_event(event)
            .map_err(|error| ServiceFault::Host(error.result_code()))?;
    }
    Ok(*handle)
}

pub(crate) use crate::application::wire::copy_handle;
