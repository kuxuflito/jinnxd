//! State shared by the AM services and every library applet session.
use super::{layers::IndirectLayers, provider::AppletProvider, seams::Seams};
use crate::application::AccountStore;
use crate::system::settings::SettingsState;
use jinnxd_kernel::service_host::HostedServer;
use std::sync::{Arc, RwLock, Weak};

/// Called by library applets that return focus when they finish: the applet
/// state enqueues the focus messages again, although the application never lost
/// focus, and signals the message event.
pub trait AppletFocus: Send + Sync {
    fn return_focus(&self);
}
impl AppletFocus for super::state::AppletState {
    fn return_focus(&self) {
        super::state::AppletState::return_focus(self);
    }
}

pub struct AppletContext {
    pub wake: jinnxd_kernel::SchedulerWake,
    /// Receiving process that owns the AM event handles.
    pub host: Weak<HostedServer>,
    pub provider: Arc<dyn AppletProvider>,
    pub accounts: Arc<AccountStore>,
    pub focus: Arc<dyn AppletFocus>,
    pub layers: Arc<IndirectLayers>,
    /// Docked mode and the desired language, shared with AM and `set`.
    pub settings: Arc<RwLock<SettingsState>>,
    /// HID, NFP and system content owners the applets use.
    pub seams: Seams,
}
impl AppletContext {
    pub fn new(
        host: &Arc<HostedServer>,
        provider: Arc<dyn AppletProvider>,
        accounts: Arc<AccountStore>,
        focus: Arc<dyn AppletFocus>,
    ) -> Arc<Self> {
        Self::composed(
            host,
            provider,
            accounts,
            focus,
            Arc::default(),
            Seams::default(),
        )
    }
    /// The runtime composition: applets share AM's settings and seams.
    pub fn composed(
        host: &Arc<HostedServer>,
        provider: Arc<dyn AppletProvider>,
        accounts: Arc<AccountStore>,
        focus: Arc<dyn AppletFocus>,
        settings: Arc<RwLock<SettingsState>>,
        seams: Seams,
    ) -> Arc<Self> {
        Arc::new(Self {
            wake: host.scheduler_wake(),
            host: Arc::downgrade(host),
            provider,
            accounts,
            focus,
            layers: Arc::default(),
            settings,
            seams,
        })
    }
    pub(crate) fn host(&self) -> Result<Arc<HostedServer>, jinnxd_ipc::ServiceFault> {
        self.host.upgrade().ok_or(jinnxd_ipc::ServiceFault::Sm(
            jinnxd_ipc::sm::SmHostFault::MissingHost,
        ))
    }
}
