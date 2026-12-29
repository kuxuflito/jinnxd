//! AOC queries use the shared content-manager catalogue rather than a caller-only list.
use super::{empty::EmptyService, wire};
use crate::filesystem::LoadedPrograms;
use jinnxd_catalog::AddOnContentCatalog;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, event_pair};
use std::sync::{Arc, Mutex};
#[derive(Default)]
struct State {
    base: u64,
    mounted: Vec<u64>,
    event_handle: u32,
}
pub struct AddOnContentService {
    catalog: Arc<Mutex<AddOnContentCatalog>>,
    programs: Arc<LoadedPrograms>,
    state: Mutex<State>,
    event: ReadableEvent,
}
impl AddOnContentService {
    pub fn new(
        wake: &jinnxd_kernel::SchedulerWake,
        catalog: Arc<Mutex<AddOnContentCatalog>>,
        programs: Arc<LoadedPrograms>,
    ) -> Self {
        Self {
            catalog,
            programs,
            state: Mutex::new(State::default()),
            event: event_pair(wake).0,
        }
    }
    fn program_id(&self, c: &RequestContext<'_>) -> Result<u64, ServiceFault> {
        self.programs
            .get(wire::descriptor_pid(c)?)
            .map(|p| p.program_id)
            .ok_or_else(|| wire::native("application process metadata missing"))
    }
    fn base(
        &self,
        c: &RequestContext<'_>,
        title: u64,
        state: &mut State,
    ) -> Result<(), ServiceFault> {
        let program = self
            .programs
            .get(wire::client_pid(c)?)
            .ok_or_else(|| wire::native("application process metadata missing"))?;
        state.base = program.control.add_on_content_base_id();
        if state.base == 0 {
            state.base = title.wrapping_add(0x1000);
        }
        Ok(())
    }
    fn event(
        &self,
        c: &RequestContext<'_>,
        state: &mut State,
    ) -> Result<ServiceReply, ServiceFault> {
        if state.event_handle == 0 {
            state.event_handle = crate::receiving_host(c.host)?
                .export_readable_event(&self.event)
                .map_err(|_| wire::native("service handle table is full"))?;
        }
        Ok(ServiceReply {
            copy_handles: vec![state.event_handle],
            ..ServiceReply::default()
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut state = self.state.lock().unwrap();
        Ok(match c.command_id {
            0..=7 => {
                let title = if matches!(c.command_id, 0 | 1 | 4 | 6) {
                    u64::from_le_bytes(wire::input(c, 0)?)
                } else {
                    self.program_id(c)?
                };
                match c.command_id {
                    0 | 2 => {
                        self.base(c, title, &mut state)?;
                        wire::data((self.catalog.lock().unwrap().len() as u32).to_le_bytes())
                    }
                    1 | 3 => {
                        let position = if c.command_id == 1 { 8 } else { 0 };
                        let start = u32::from_le_bytes(wire::input(c, position)?);
                        let number = u32::from_le_bytes(wire::input(c, position + 4)?);
                        let buffer = wire::receive_alias(c, 0)?;
                        let total = self.catalog.lock().unwrap().len() as u32;
                        if u64::from(number) > buffer.size / 4 {
                            return Ok(ServiceReply::error(0x190a6));
                        }
                        if total <= start {
                            return Ok(wire::data(0u32.to_le_bytes()));
                        }
                        let titles: Vec<_> = self.catalog.lock().unwrap().title_ids().collect();
                        self.base(c, title, &mut state)?;
                        let mut count = 0u32;
                        for title in titles
                            .into_iter()
                            .skip(start as usize)
                            .take(number as usize)
                        {
                            c.host
                                .write(
                                    buffer.address + u64::from(count) * 4,
                                    &(title.wrapping_sub(state.base) as u32).to_le_bytes(),
                                )
                                .map_err(ServiceFault::Host)?;
                            count += 1;
                        }
                        wire::data(count.to_le_bytes())
                    }
                    4 | 5 => {
                        self.base(c, title, &mut state)?;
                        wire::data(state.base.to_le_bytes())
                    }
                    6 | 7 => {
                        let index = u32::from_le_bytes(wire::input(
                            c,
                            if c.command_id == 6 { 8 } else { 0 },
                        )?);
                        self.base(c, title, &mut state)?;
                        crate::stub!(class "ServiceNs", "PrepareAddOnContentImpl", "index" = index);
                        ServiceReply::default()
                    }
                    _ => unreachable!(),
                }
            }
            8 => self.event(c, &mut state)?,
            9 => wire::data((2164u64 + (1000u64 << 32)).to_le_bytes()),
            10 => {
                let title = self.program_id(c)?;
                self.base(c, title, &mut state)?;
                self.event(c, &mut state)?
            }
            11 | 12 => {
                wire::descriptor_pid(c)?;
                let title = u64::from_le_bytes(wire::input(c, 0)?);
                if c.command_id == 11 {
                    if state.mounted.len() <= 127 {
                        state.mounted.push(title);
                    }
                } else if let Some(index) = state.mounted.iter().position(|id| *id == title) {
                    state.mounted.remove(index);
                }
                ServiceReply::default()
            }
            50 => {
                wire::descriptor_pid(c)?;
                crate::stub!(class "ServiceNs", "CheckAddOnContentMountStatus");
                ServiceReply::default()
            }
            100 | 101 => wire::object(Arc::new(PurchaseEventService {
                event: event_pair(&crate::receiving_host(c.host)?.scheduler_wake()).0,
            })),
            110 => wire::object(Arc::new(EmptyService)),
            _ => unreachable!(),
        })
    }
}
impl Service for AddOnContentService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0..=12 | 50 | 100 | 101 | 110))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
struct PurchaseEventService {
    event: ReadableEvent,
}
impl PurchaseEventService {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => {
                let range = wire::send_alias(c, 0)?;
                wire::read(c, range)?;
                crate::stub!(class "ServiceNs", "SetDefaultDeliveryTarget");
                ServiceReply::default()
            }
            2 => {
                let handle = crate::receiving_host(c.host)?
                    .export_readable_event(&self.event)
                    .map_err(|_| wire::native("service handle table is full"))?;
                ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                }
            }
            3 => {
                let mut reply = wire::data([0; 0x80]);
                reply.result = 0x320a4;
                // Repeated notifications are logged at debug level.
                log::debug!(target: "ServiceNs", "PopPurchasedProductInfo: Stubbed. ");
                reply
            }
            _ => unreachable!(),
        })
    }
}
impl Service for PurchaseEventService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 2 | 3)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
