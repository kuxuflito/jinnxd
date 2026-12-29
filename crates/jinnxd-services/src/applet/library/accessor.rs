//! `ILibraryAppletAccessor`: the guest's handle on one library applet.
use super::super::stub;
use super::{
    super::{context::AppletContext, result, storage::StorageService},
    AppletId,
    engine::{AppletSession, LibraryApplet, SessionLayer},
};
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};

pub struct LibraryAppletAccessor {
    session: Arc<AppletSession>,
    /// Handle of the latest command 160 registration; closing removes only
    /// that one.
    layer: Mutex<i32>,
}
impl LibraryAppletAccessor {
    pub(super) fn new(id: AppletId, context: Arc<AppletContext>) -> Result<Self, ServiceFault> {
        let accessor = Self::with_applet(super::super::applets::create(id)?, context);
        log::info!(target: "ServiceAm", "Library applet {id} created");
        Ok(accessor)
    }
    pub(super) fn with_applet(applet: Box<dyn LibraryApplet>, context: Arc<AppletContext>) -> Self {
        Self {
            session: AppletSession::new(context, applet),
            layer: Mutex::new(0),
        }
    }
    fn event_handle(
        &self,
        event: &crate::guest_event::GuestEvent,
    ) -> Result<ServiceReply, ServiceFault> {
        let host = self.session.context.host()?;
        Ok(wire::copy_handle(event.handle(&host)?))
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let events = &self.session.events;
        Ok(match c.command_id {
            0 => self.event_handle(&events.state_changed)?,
            10 => ServiceReply::error(self.session.start()?),
            20 => {
                events.state_changed.signal();
                stub!("RequestExit");
                ServiceReply::default()
            }
            30 => ServiceReply::error(self.session.result()?),
            60 => {
                stub!("PresetLibraryAppletGpuTimeSliceZero");
                ServiceReply::default()
            }
            90 => {
                for offset in [0, 8, 16, 24] {
                    if wire::input_u64(c, offset)? != 0 {
                        return Err(wire::native(
                            "library applet accessor command 90 has nonzero arguments",
                        ));
                    }
                }
                stub!("Unknown90");
                ServiceReply::default()
            }
            100 | 103 => {
                let data = wire::input_object::<StorageService>(c, 0)
                    .ok_or_else(|| wire::native("library applet push has no storage object"))?
                    .data()
                    .clone();
                if c.command_id == 100 {
                    self.session.push_normal(data)?;
                } else {
                    self.session.push_interactive(data)?;
                }
                ServiceReply::default()
            }
            101 | 104 => {
                let (popped, event) = if c.command_id == 101 {
                    (self.session.pop_normal()?, &events.normal_out)
                } else {
                    (self.session.pop_interactive()?, &events.interactive_out)
                };
                match popped {
                    Some(data) => {
                        // The event is cleared even when more output remains.
                        event.clear();
                        wire::object(Arc::new(StorageService::new(data, false)))
                    }
                    None => ServiceReply::error(result::NOT_AVAILABLE),
                }
            }
            105 => self.event_handle(&events.normal_out)?,
            106 => self.event_handle(&events.interactive_out)?,
            110 | 150 => ServiceReply::error(result::STUBBED),
            160 => {
                let source = Arc::new(SessionLayer(Arc::downgrade(&self.session)));
                let handle = self.session.context.layers.add(source);
                *self.layer.lock().unwrap() = handle;
                wire::data((handle as i64 as u64).to_le_bytes())
            }
            170 => self.event_handle(&events.command_170)?,
            _ => unreachable!("command table admits only accessor commands"),
        })
    }
}
impl Service for LibraryAppletAccessor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && matches!(
                id,
                0 | 10 | 20 | 30 | 60 | 90 | 100 | 101 | 103..=106 | 110 | 150 | 160 | 170
            ))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    /// Closes the event handles and removes the indirect layer.
    fn close(&self) -> Result<(), ServiceFault> {
        let events = self.session.close();
        let layer = std::mem::take(&mut *self.layer.lock().unwrap());
        self.session.context.layers.remove(layer);
        events
    }
}
