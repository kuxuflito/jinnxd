//! Scalar and vector-width accesses do not form references into guest storage.

pub(crate) unsafe fn read(pointer: *const u8, output: *mut u8, length: usize) {
    if length > 16 {
        // SAFETY: the caller retains the full mapped range and separate output.
        unsafe { crate::copy::read_to(pointer, output, length) };
        return;
    }
    let mut offset = 0;
    while offset < length {
        let width = width(length - offset);
        let mut value = [0u8; 16];
        // SAFETY: each width stays inside the retained guest span. The only
        // reference passed to assembly points into separate host scratch.
        unsafe {
            let source = pointer.add(offset);
            match width {
                1 => {
                    let byte: u8;
                    core::arch::asm!("mov {value}, byte ptr [{source}]", value = out(reg_byte) byte, source = in(reg) source, options(nostack));
                    value[0] = byte;
                }
                2 => {
                    let word: u16;
                    core::arch::asm!("mov {value:x}, word ptr [{source}]", value = out(reg) word, source = in(reg) source, options(nostack));
                    value[..2].copy_from_slice(&word.to_le_bytes());
                }
                4 => {
                    let word: u32;
                    core::arch::asm!("mov {value:e}, dword ptr [{source}]", value = out(reg) word, source = in(reg) source, options(nostack));
                    value[..4].copy_from_slice(&word.to_le_bytes());
                }
                8 => {
                    let word: u64;
                    core::arch::asm!("mov {value}, qword ptr [{source}]", value = out(reg) word, source = in(reg) source, options(nostack));
                    value[..8].copy_from_slice(&word.to_le_bytes());
                }
                16 => {
                    core::arch::asm!("movdqu xmm0, [{source}]", "movdqu [{output}], xmm0", source = in(reg) source, output = in(reg) value.as_mut_ptr(), out("xmm0") _, options(nostack))
                }
                _ => unreachable!(),
            }
        }
        // SAFETY: this width stays in the caller's writable output range;
        // only the initialized prefix of separate host scratch is copied.
        unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), output.add(offset), width) };
        offset += width;
    }
}

pub(crate) unsafe fn write(pointer: *mut u8, input: &[u8]) {
    if input.len() > 16 {
        // SAFETY: the caller retains the full mapped range and separate input.
        unsafe { crate::copy::write(pointer, input) };
        return;
    }
    let mut offset = 0;
    while offset < input.len() {
        let width = width(input.len() - offset);
        let mut value = [0u8; 16];
        value[..width].copy_from_slice(&input[offset..offset + width]);
        // SAFETY: the full destination is mapped and input is host-owned scratch.
        unsafe {
            let destination = pointer.add(offset);
            match width {
                1 => {
                    core::arch::asm!("mov byte ptr [{destination}], {value}", destination = in(reg) destination, value = in(reg_byte) value[0], options(nostack))
                }
                2 => {
                    core::arch::asm!("mov word ptr [{destination}], {value:x}", destination = in(reg) destination, value = in(reg) u16::from_le_bytes(value[..2].try_into().unwrap()), options(nostack))
                }
                4 => {
                    core::arch::asm!("mov dword ptr [{destination}], {value:e}", destination = in(reg) destination, value = in(reg) u32::from_le_bytes(value[..4].try_into().unwrap()), options(nostack))
                }
                8 => {
                    core::arch::asm!("mov qword ptr [{destination}], {value}", destination = in(reg) destination, value = in(reg) u64::from_le_bytes(value[..8].try_into().unwrap()), options(nostack))
                }
                16 => {
                    core::arch::asm!("movdqu xmm0, [{input}]", "movdqu [{destination}], xmm0", input = in(reg) value.as_ptr(), destination = in(reg) destination, out("xmm0") _, options(nostack))
                }
                _ => unreachable!(),
            }
        }
        offset += width;
    }
}

/// As [`write`], from bytes other threads may change meanwhile: up to 16
/// bytes are read first, then written at their widths.
pub(crate) unsafe fn write_shared(pointer: *mut u8, input: crate::copy::SharedBytes<'_>) {
    if input.len() > 16 {
        // SAFETY: the caller retains the full mapped range and separate input.
        unsafe { input.copy_to(pointer) };
        return;
    }
    let mut bytes = [0u8; 16];
    // SAFETY: host scratch of at least the input's length.
    unsafe { input.copy_to(bytes.as_mut_ptr()) };
    // SAFETY: the caller's contract.
    unsafe { write(pointer, &bytes[..input.len()]) };
}

fn width(remaining: usize) -> usize {
    match remaining {
        1 => 1,
        2..=3 => 2,
        4..=7 => 4,
        8..=15 => 8,
        _ => 16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FaultMapping, GuestAddressSpace, GuestBacking, MemoryTracker, PAGE_SIZE};
    use std::sync::{Arc, Mutex, mpsc};

    #[test]
    fn protected_widths_run_blocking_actions_on_the_faulting_thread() {
        for bytes in [1, 2, 4, 8, 16] {
            let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
            let mut owner =
                GuestAddressSpace::with_base_view(backing.clone(), crate::PAGE_BITS).unwrap();
            owner.map(0, 0, PAGE_SIZE).unwrap();
            let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
            tracker.notify_map(0, PAGE_SIZE).unwrap();
            let handle = tracker
                .begin_tracking(0, PAGE_SIZE, 1, crate::RegionFlags::NONE)
                .unwrap();
            handle.reprotect(false).unwrap();
            let mapping = Arc::new(
                // SAFETY: this fixture retains the owner without replacing its storage;
                // mapping transitions use the registration until all native views retire.
                unsafe {
                    let base = owner.base_view().unwrap();
                    let mirror = owner.ensure_mirror().unwrap();
                    FaultMapping::new_guarded_with_mirror(tracker, base, mirror, Arc::new(owner))
                }
                .unwrap(),
            );
            let (entered, received) = mpsc::sync_channel(1);
            let (release, released) = mpsc::sync_channel(1);
            let released = Mutex::new(released);
            handle
                .register_action(Some(Arc::new({
                    let backing = backing.clone();
                    move |_, _| {
                        entered.send(std::thread::current().id()).unwrap();
                        released.lock().unwrap().recv().unwrap();
                        backing.write(19, &[0x5a; 16][..bytes]).unwrap();
                    }
                })))
                .unwrap();
            let worker = std::thread::spawn({
                let mapping = mapping.clone();
                move || {
                    let mut output = [0xa5; 16];
                    let pointer = (mapping.registration.base + 19) as *mut u8;
                    // SAFETY: mapping owns the range; this worker is its sole accessor.
                    unsafe {
                        read(pointer, output.as_mut_ptr(), bytes);
                        write(pointer, &[0x11; 16][..bytes]);
                    }
                    (std::thread::current().id(), output)
                }
            });
            let callback_thread = received.recv_timeout(std::time::Duration::from_secs(2));
            let released = release.send(());
            let (worker_thread, output) = worker.join().unwrap();
            released.expect("fault callback must receive its release before the worker exits");
            assert_eq!(callback_thread.unwrap(), worker_thread);
            assert_eq!(&output[..bytes], &[0x5a; 16][..bytes]);
            assert!(handle.dirty());
            let mut stored = [0; 16];
            backing.read(19, &mut stored[..bytes]).unwrap();
            assert_eq!(&stored[..bytes], &[0x11; 16][..bytes]);
        }
    }
}
