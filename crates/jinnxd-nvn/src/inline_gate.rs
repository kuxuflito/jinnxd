//! `nvnPrivate0`, the word the console's driver exports and its `nvnDeviceGetProcAddress` sets
//! to 1. While it is nonzero, a game's own code writes GPU methods and control records into
//! command buffers and edits vertex state words itself, which requires the console driver's
//! layouts. While it is 0, that code calls the entries. The host never writes it, so it stays 0
//! unless the game writes it; bind requires 0 and the first submission checks it once more.
use crate::{
    BindError, guest,
    module::Export,
    release::family::{Family, GateRule},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_kernel::RetainedProcessMemory;
use std::sync::atomic::{AtomicU64, Ordering};

const NAME: &str = "nvnPrivate0";

/// The gate word of a bound driver, where the driver exports it.
pub(crate) struct InlineGate {
    /// A successful first submission clears the pending guest address for every queue.
    pending: AtomicU64,
}
impl InlineGate {
    /// Finds the gate among the driver module's exports and requires it to read 0, or its
    /// absence where `family` allows that.
    pub(crate) fn find(
        exports: &[Export],
        family: &Family,
        memory: &RetainedProcessMemory,
    ) -> Result<Self, BindError> {
        let address = exports
            .iter()
            .find(|export| export.name == NAME && !export.function)
            .map(|export| export.address);
        match address {
            Some(address) => {
                let mut word = [0; 4];
                memory
                    .read_mapped(address, &mut word)
                    .map_err(BindError::InlineGateUnreadable)?;
                let value = u32::from_le_bytes(word);
                if value != 0 {
                    return Err(BindError::InlineGateSet(value));
                }
            }
            None if family.gate == GateRule::Required => return Err(BindError::NoInlineGate),
            None => {}
        }
        Ok(Self {
            pending: AtomicU64::new(address.unwrap_or(0)),
        })
    }
    /// At the first submission: fails when the game set the gate since bind.
    pub(crate) fn check_once(&self, call: &mut HostCall<'_>) -> guest::Result {
        let address = self.pending.load(Ordering::Relaxed);
        if address == 0 {
            return Ok(());
        }
        match guest::read_u32(call, address)? {
            0 => {
                self.pending.store(0, Ordering::Relaxed);
                Ok(())
            }
            value => Err(call.fail(unsupported(
                "nvnQueueSubmitCommands",
                format!("{NAME} set to {value}, which runs the game's inline command code"),
            ))),
        }
    }
}
