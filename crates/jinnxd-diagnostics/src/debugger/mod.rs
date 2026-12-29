//! The guest debugger protocol. The runtime owns scheduling and memory access.
mod terminal;
pub use terminal::format_guest_state;
mod breakpoint;
mod monitor;
mod protocol;
mod registers;
mod server;
use breakpoint::BreakpointManager;
pub use monitor::Monitor;
use protocol::GdbSession;
pub use protocol::StopNotification;
use registers::register_size;
pub use registers::{read_register, write_register};
pub use server::GdbServer;

use serde::{Deserialize, Serialize};
use std::{io, net::SocketAddr};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DebuggerOptions {
    pub enabled: bool,
    pub address: SocketAddr,
    pub suspend_on_start: bool,
}
impl Default for DebuggerOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            address: "0.0.0.0:55555".parse().unwrap(),
            suspend_on_start: false,
        }
    }
}
#[derive(Clone, Debug)]
pub struct DebugThread {
    pub id: u64,
    pub name: String,
    pub paused: bool,
}
/// Operations must synchronize with leased CPU workers before accessing state.
/// Successful writes invalidate the executable cache in the runtime adapter.
pub trait DebugTarget: Send + Sync + 'static {
    fn is_32_bit(&self) -> bool;
    fn threads(&self) -> io::Result<Vec<DebugThread>>;
    fn stop(&self) -> io::Result<()>;
    fn resume(&self, thread: Option<u64>) -> io::Result<()>;
    fn step(&self, thread: u64) -> io::Result<()>;
    fn read_register(&self, thread: u64, register: u32) -> io::Result<Vec<u8>>;
    fn write_register(&self, thread: u64, register: u32, bytes: &[u8]) -> io::Result<()>;
    fn read_memory(&self, address: u64, bytes: &mut [u8]) -> io::Result<()>;
    fn write_memory(&self, address: u64, bytes: &[u8]) -> io::Result<()>;
    fn monitor(&self, command: &str, thread: Option<u64>) -> io::Result<String>;
}

#[cfg(test)]
mod tests;
