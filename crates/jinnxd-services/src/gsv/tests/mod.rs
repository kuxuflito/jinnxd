//! Graphics server sessions driven with encoded TIPC requests: GPU memory
//! lifetimes through the worker, native image presentation and the display
//! session's event bindings, the syncpoint memory and the video decoder
//! sessions.
mod memory;
mod presentation;
mod syncpoint_memory;
mod video;

/// A buffer descriptor's three words.
fn descriptor(address: u64, size: u64) -> [u32; 3] {
    [
        size as u32,
        address as u32,
        (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
    ]
}
