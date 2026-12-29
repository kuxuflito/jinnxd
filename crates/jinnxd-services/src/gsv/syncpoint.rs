//! The syncpoint session (gsv command 202).
use super::{
    gpu::Events,
    protocol::{self, DoubleWord, Request, RequestSlotEvent, Word},
    tipc,
};
use crate::{application::wire, nv::NvDriver};
use jinnxd_gpu::SyncpointWaiter;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// The count command 1 reports. nn::syncpt requires it below 0x400 and sends
/// it, capped at 63, to command 21; its meaning is undocumented.
const COMMAND_1_COUNT: u32 = 32;

/// The value mode command 103 reports: a host1x syncpoint is 32 bits, which
/// the SDK compares with wrapping.
const VALUE_MODE_32_BIT: u8 = 0;

/// Reads the GPU's syncpoints for the counter commands, and signals slot
/// events when a syncpoint reaches a requested value.
pub(super) struct SyncpointSession {
    nv: Arc<NvDriver>,
    /// The slot events, by slot; a slot is an event id of the GPU session's
    /// kind.
    slots: Events,
    /// The pending request of each slot; dropping a waiter cancels it.
    waiters: Mutex<HashMap<u32, SyncpointWaiter>>,
}

impl SyncpointSession {
    pub(super) fn new(nv: Arc<NvDriver>) -> Self {
        Self {
            nv,
            slots: Events::default(),
            waiters: Mutex::new(HashMap::new()),
        }
    }
    fn syncpoint_error(error: jinnxd_gpu::SyncpointError) -> ServiceFault {
        ServiceFault::Native(Box::new(error))
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // `Ping`: the reply echoes the u64, the caller's system tick.
            0 => {
                let DoubleWord(tick) = protocol::decode(c)?;
                wire::data(tick.to_le_bytes())
            }
            1 => wire::data(COMMAND_1_COUNT.to_le_bytes()),
            // `GetSlotEvent {u32 slot}`: the slot's event.
            22 => {
                let Word(slot) = protocol::decode(c)?;
                wire::copy_handle(self.slots.handle(c, slot)?)
            }
            // `RequestSlotEvent`: replaces the slot's request. The event is
            // cleared, then signalled when the syncpoint reaches the value's
            // low 32 bits, at once when it already has.
            201 => {
                let request: RequestSlotEvent = protocol::decode(c)?;
                let event = self.slots.get(c, request.slot)?.writable();
                let mut waiters = self.waiters.lock().unwrap();
                waiters.remove(&request.slot);
                event.clear();
                let waiter = self
                    .nv
                    .runtime()
                    .syncpoints()
                    .register(!request.counter, request.value as u32, move || {
                        event.signal()
                    })
                    .map_err(Self::syncpoint_error)?;
                if let Some(waiter) = waiter {
                    waiters.insert(request.slot, waiter);
                }
                ServiceReply::default()
            }
            // `CancelSlotEvent {u32 slot}`: drops the slot's request and
            // signals its event, which nn::syncpt waits on after the reply
            // whether a request was pending or not; the program then reads
            // the counter itself.
            202 => {
                let Word(slot) = protocol::decode(c)?;
                let event = self.slots.get(c, slot)?;
                self.waiters.lock().unwrap().remove(&slot);
                event.signal();
                ServiceReply::default()
            }
            21 => {
                let Word(value) = protocol::decode(c)?;
                stub!("SyncpointSession21", "value" = value);
                ServiceReply::default()
            }
            // `QueryCounter {u32 counter}`: the counter's u64 value and its
            // value mode. A counter id is the NOT of a syncpoint id.
            103 => {
                let Word(counter) = protocol::decode(c)?;
                let value = self
                    .nv
                    .runtime()
                    .syncpoints()
                    .value(!counter)
                    .map_err(Self::syncpoint_error)?;
                let mut reply = [0; 12];
                reply[..8].copy_from_slice(&u64::from(value).to_le_bytes());
                reply[8] = VALUE_MODE_32_BIT;
                wire::data(reply)
            }
            _ => unreachable!(),
        })
    }
}

impl Service for SyncpointSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            0 => tipc(protocol, DoubleWord::SIZE, 0),
            1 => tipc(protocol, 0, 0),
            21 | 22 | 103 | 202 => tipc(protocol, Word::SIZE, 0),
            201 => tipc(protocol, RequestSlotEvent::SIZE, 0),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.slots.close()
    }
}
