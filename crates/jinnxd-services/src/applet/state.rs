//! Applet state shared by every AM proxy: the application's pending messages
//! and their event, the focus state, applet resource user IDs and the events
//! an operation mode change signals.
use super::am::types::{AppletMessage, FocusState};
use jinnxd_kernel::{ReadableEvent, WritableEvent, event_pair};
use std::collections::BTreeMap;
use std::sync::Mutex;

pub struct AppletState {
    pub wake: jinnxd_kernel::SchedulerWake,
    messages: Mutex<Messages>,
    message_read: ReadableEvent,
    message_write: WritableEvent,
    /// `GetDefaultDisplayResolutionChangeEvent`, signalled at each operation
    /// mode change, as the default display's resolution follows the mode.
    resolution_read: ReadableEvent,
    resolution_write: WritableEvent,
    /// `IApplicationFunctions` 210, `GetOperationModeRefreshEvent`, signalled
    /// at each operation mode change.
    refresh_read: ReadableEvent,
    refresh_write: WritableEvent,
    resource_user_ids: Mutex<BTreeMap<i32, u64>>,
}

/// The application's message state. AM keeps a focus change as a pending flag,
/// not a queue entry: several changes before `ReceiveMessage` give one
/// `FocusStateChanged`. An application learns of focus changes only through
/// `FocusStateChanged`.
struct Messages {
    /// `None` until the first `return_focus`.
    focus: Option<FocusState>,
    /// A focus change the application has not received.
    focus_changed: bool,
    /// The notify flag of `SetFocusHandlingMode`, on until the application
    /// clears it. While it is off a focus change stays pending and the
    /// application gets no `FocusStateChanged`.
    focus_notifications: bool,
    /// An operation mode change the application has not received; set only
    /// while `SetOperationModeChangedNotification` leaves it on, as is the
    /// default.
    operation_mode_changed: bool,
    operation_mode_notifications: bool,
    /// The same for the performance mode, which follows the operation mode.
    performance_mode_changed: bool,
    performance_mode_notifications: bool,
}
impl Messages {
    fn focus_message_ready(&self) -> bool {
        self.focus_changed && self.focus_notifications
    }
    fn ready(&self) -> bool {
        self.focus_message_ready() || self.operation_mode_changed || self.performance_mode_changed
    }
}

impl AppletState {
    /// State before boot: no messages and no focus value.
    pub fn new(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        let (message_read, message_write) = event_pair(wake);
        let (resolution_read, resolution_write) = event_pair(wake);
        let (refresh_read, refresh_write) = event_pair(wake);
        Self {
            wake: wake.clone(),
            messages: Mutex::new(Messages {
                focus: None,
                focus_changed: false,
                focus_notifications: true,
                operation_mode_changed: false,
                operation_mode_notifications: true,
                performance_mode_changed: false,
                performance_mode_notifications: true,
            }),
            message_read,
            message_write,
            resolution_read,
            resolution_write,
            refresh_read,
            refresh_write,
            resource_user_ids: Mutex::new(BTreeMap::new()),
        }
    }

    /// State after boot: in focus, with the focus change pending.
    pub fn boot(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        let state = Self::new(wake);
        state.return_focus();
        state
    }

    /// Puts the application in focus and marks the change pending. Library
    /// applets call it when they finish, although the application never lost
    /// focus.
    pub fn return_focus(&self) {
        let mut messages = self.messages.lock().unwrap();
        messages.focus = Some(FocusState::InFocus);
        messages.focus_changed = true;
        self.update_message_event(&messages);
    }

    /// `SetFocusHandlingMode`'s notify flag.
    pub(crate) fn set_focus_notifications(&self, enabled: bool) {
        let mut messages = self.messages.lock().unwrap();
        messages.focus_notifications = enabled;
        self.update_message_event(&messages);
    }

    /// `SetOperationModeChangedNotification`.
    pub(crate) fn set_operation_mode_notifications(&self, enabled: bool) {
        self.messages.lock().unwrap().operation_mode_notifications = enabled;
    }

    /// `SetPerformanceModeChangedNotification`.
    pub(crate) fn set_performance_mode_notifications(&self, enabled: bool) {
        self.messages.lock().unwrap().performance_mode_notifications = enabled;
    }

    /// The console changed between docked and handheld: the application's
    /// `OperationModeChanged` and `PerformanceModeChanged` become pending
    /// where it receives them, and the resolution change and operation mode
    /// refresh events signal.
    pub(crate) fn change_operation_mode(&self) {
        let mut messages = self.messages.lock().unwrap();
        messages.operation_mode_changed |= messages.operation_mode_notifications;
        messages.performance_mode_changed |= messages.performance_mode_notifications;
        self.update_message_event(&messages);
        self.resolution_write.signal();
        self.refresh_write.signal();
    }

    /// `ReceiveMessage`: the pending messages in AM's order, a focus change
    /// before an operation mode change before a performance mode change.
    pub fn receive(&self) -> Option<AppletMessage> {
        let mut messages = self.messages.lock().unwrap();
        let message = if messages.focus_message_ready() {
            messages.focus_changed = false;
            AppletMessage::FocusStateChanged
        } else if messages.operation_mode_changed {
            messages.operation_mode_changed = false;
            AppletMessage::OperationModeChanged
        } else if messages.performance_mode_changed {
            messages.performance_mode_changed = false;
            AppletMessage::PerformanceModeChanged
        } else {
            return None;
        };
        self.update_message_event(&messages);
        Some(message)
    }

    /// Signals the message event while a message is ready and clears it
    /// otherwise.
    fn update_message_event(&self, messages: &Messages) {
        if messages.ready() {
            self.message_write.signal();
        } else {
            self.message_read.clear();
        }
    }

    /// `GetCurrentFocusState`: the `FocusState` value, zero before boot.
    pub fn focus(&self) -> u8 {
        self.messages
            .lock()
            .unwrap()
            .focus
            .map_or(0, |focus| focus as u8)
    }

    pub fn message_event(&self) -> &ReadableEvent {
        &self.message_read
    }

    pub fn resolution_change_event(&self) -> &ReadableEvent {
        &self.resolution_read
    }

    pub(crate) fn operation_mode_refresh_event(&self) -> &ReadableEvent {
        &self.refresh_read
    }

    /// Registers `pid` under the lowest free ID from 1. Every call adds a new ID,
    /// including for a process that already has one.
    pub fn add_resource_user_id(&self, pid: u64) -> Result<i32, AruidExhausted> {
        let mut ids = self.resource_user_ids.lock().unwrap();
        let mut id = 1;
        for &used in ids.keys() {
            if used != id {
                break;
            }
            id = id.checked_add(1).ok_or(AruidExhausted)?;
        }
        if id == i32::MAX {
            return Err(AruidExhausted);
        }
        ids.insert(id, pid);
        Ok(id)
    }

    /// The process registered under an applet resource user ID (VI's lookup).
    pub fn resource_user_process(&self, id: i32) -> Option<u64> {
        self.resource_user_ids.lock().unwrap().get(&id).copied()
    }
}

/// Every applet resource user ID is taken.
#[derive(Debug)]
pub struct AruidExhausted;
impl std::fmt::Display for AruidExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("applet resource user IDs exhausted")
    }
}
impl std::error::Error for AruidExhausted {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_user_ids_reuse_lowest_free_id_per_call() {
        let state = AppletState::new(&crate::tests::fixture_wake());
        assert_eq!(state.add_resource_user_id(0x51).unwrap(), 1);
        assert_eq!(state.add_resource_user_id(0x51).unwrap(), 2);
        state.resource_user_ids.lock().unwrap().remove(&1);
        assert_eq!(state.add_resource_user_id(0x52).unwrap(), 1);
        assert_eq!(state.add_resource_user_id(0x53).unwrap(), 3);
        assert_eq!(state.resource_user_process(1), Some(0x52));
        assert_eq!(state.resource_user_process(2), Some(0x51));
        assert_eq!(state.resource_user_process(4), None);
    }
}
