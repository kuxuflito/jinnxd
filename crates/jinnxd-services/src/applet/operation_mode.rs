//! The console's operation mode, docked or handheld, which the frontend can
//! change while a game runs.
use super::state::AppletState;
use crate::hid::HidState;
use crate::system::{power::PerformanceState, settings::SettingsState};
use std::sync::{Arc, Mutex, RwLock};

/// Everything the operation mode decides: the settings AM, VI and the
/// graphics supervisor read it from, the performance mode, HID's handheld
/// state and the application's notifications.
pub struct OperationMode {
    pub settings: Arc<RwLock<SettingsState>>,
    pub performance: Arc<Mutex<PerformanceState>>,
    pub hid: Arc<HidState>,
    pub applet: Arc<AppletState>,
}

impl OperationMode {
    /// Docks or undocks the console. A change notifies the application as
    /// AM does; setting the current mode changes nothing.
    pub fn set_docked(&self, docked: bool) {
        if self.settings.read().unwrap().docked == docked {
            return;
        }
        self.apply(docked);
        self.applet.change_operation_mode();
        let mode = if docked { "docked" } else { "handheld" };
        log::info!(target: "ServiceAm", "Operation mode: {mode}");
    }

    /// Sets the mode without telling the application: the launch mode, set
    /// before the application runs.
    pub fn apply(&self, docked: bool) {
        self.settings.write().unwrap().docked = docked;
        self.performance.lock().unwrap().mode = i32::from(docked);
        self.hid.set_docked(docked);
    }
}
