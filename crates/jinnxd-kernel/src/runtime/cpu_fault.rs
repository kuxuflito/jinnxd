//! CPU fault snapshots and synchronous current-thread diagnostics.
use super::*;

#[derive(Clone, Debug)]
pub struct CpuFaultSnapshot {
    pub process_id: u64,
    pub thread_id: ThreadId,
    pub process_name: [u8; 12],
    pub registers: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub mode: ExecutionMode,
}
impl Process {
    #[expect(
        unsafe_code,
        reason = "fault snapshots copy the owned architectural cell without execution copyback"
    )]
    pub(super) fn invalid_access(&self, address: u64) {
        if let Some(current) = super::current::current() {
            let process = &current.process;
            // SAFETY: The fault interrupted this native owner's guest access.
            // Generated code and memory helpers retain no architectural Rust
            // reference across that access. End this diagnostic read before any
            // mapping read, logger or runtime callback can re-enter the kernel.
            let state = unsafe {
                current
                    .slot
                    .thread
                    .context
                    .with(|context| context.architectural_state())
            };
            let mut process_name = [0; 12];
            for (out, byte) in process_name.iter_mut().zip(&process.identity.metadata.name) {
                *out = *byte;
            }
            let snapshot = Arc::new(CpuFaultSnapshot {
                process_id: process.identity.id,
                thread_id: current.slot.identity.id,
                process_name,
                registers: state.registers.x,
                sp: if state.mode == ExecutionMode::A64 {
                    state.registers.sp
                } else {
                    u64::from(state.registers.x[13] as u32)
                },
                pc: state.pc,
                mode: state.mode,
            });
            let endpoint = process.environment.lock().unwrap().notify.clone();
            if let Some(endpoint) = endpoint {
                endpoint(super::ProcessNotification::InvalidAccess {
                    snapshot,
                    memory: process.resources.memory.clone(),
                });
            } else {
                print_basic_diagnostics(&snapshot, &process.resources.memory);
            }
        }
        jinnxd_memory::log_invalid_access(address);
    }
}

fn print_basic_diagnostics(snapshot: &CpuFaultSnapshot, memory: &crate::RetainedProcessMemory) {
    use std::fmt::Write;
    let end = snapshot
        .process_name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(snapshot.process_name.len());
    let mut stack = format!(
        "Guest stack trace:\nProcess: {}, PID: {}\nThread ID: {}\n0x{:016X}\n",
        String::from_utf8_lossy(&snapshot.process_name[..end]),
        snapshot.process_id,
        snapshot.thread_id.0,
        snapshot.pc
    );
    let a64 = snapshot.mode == ExecutionMode::A64;
    let mut frame = if a64 {
        snapshot.registers[29]
    } else {
        u64::from(snapshot.registers[11] as u32)
    };
    for _ in 0..64 {
        let mut bytes = [0; 16];
        let width = if a64 { 16 } else { 8 };
        if frame == 0 || memory.read_mapped(frame, &mut bytes[..width]).is_err() {
            break;
        }
        let (next, address) = if a64 {
            (
                u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                u64::from_le_bytes(bytes[8..].try_into().unwrap()),
            )
        } else {
            (
                u64::from(u32::from_le_bytes(bytes[..4].try_into().unwrap())),
                u64::from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())),
            )
        };
        writeln!(stack, "0x{address:016X}").expect("writing to a String cannot fail");
        if next <= frame {
            break;
        }
        frame = next;
    }
    log::info!(target: "Cpu", "{stack}");
    let mut registers = String::from("Guest CPU registers:\n");
    for (index, value) in snapshot.registers.iter().enumerate() {
        writeln!(registers, "X[{index:02}]: 0x{value:016X}")
            .expect("writing to a String cannot fail");
    }
    writeln!(
        registers,
        "SP: 0x{:016X}\nPC: 0x{:016X}",
        snapshot.sp, snapshot.pc
    )
    .expect("writing to a String cannot fail");
    log::info!(target: "Cpu", "{registers}");
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "cpu_fault/native_tests.rs"]
mod native_tests;
