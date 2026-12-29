//! Native x86-64 byte accesses for mapped-memory and OS fault probes.

/// Read one byte, or let the OS terminate this disposable child on a fault.
///
/// # Safety
/// Retain a readable test mapping, with no conflicting Rust references. Other
/// native instructions may access the same bytes. For a protected or released
/// address, run in an isolated fault-test child. Do not install a handler that
/// unwinds through this assembly.
pub unsafe fn read_byte(address: usize) -> u8 {
    let value: u8;
    // SAFETY: caller retains the byte or isolates its fault. MOV
    // changes only the declared output, not flags or stack. Default asm memory
    // effects and side effects are retained: no pure, nomem or readonly promise.
    unsafe {
        std::arch::asm!(
            "mov {value}, byte ptr [{address}]",
            address = in(reg) address,
            value = out(reg_byte) value,
            options(nostack, preserves_flags),
        );
    }
    value
}

/// Write one byte, or let the OS terminate this disposable child on a fault.
///
/// # Safety
/// Retain a writable test mapping with no conflicting Rust references, or follow
/// `read_byte`'s fault isolation rules. Concurrent native accesses are allowed.
pub unsafe fn write_byte(address: usize, value: u8) {
    // SAFETY: caller retains the byte or isolates its fault. MOV has no register,
    // flag or stack clobbers; the default memory clobber covers its store.
    unsafe {
        std::arch::asm!(
            "mov byte ptr [{address}], {value}",
            address = in(reg) address,
            value = in(reg_byte) value,
            options(nostack, preserves_flags),
        );
    }
}
