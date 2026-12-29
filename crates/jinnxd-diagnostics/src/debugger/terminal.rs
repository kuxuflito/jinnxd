//! Current-thread diagnostics use owned register snapshots and temporary mapped reads.
use super::monitor::{Image, find_symbol, load_mod0_limited, module_name};
use jinnxd_cpu::guest::ExecutionMode;
use jinnxd_kernel::{CpuFaultSnapshot, PageState, Permission, RetainedProcessMemory};
use std::fmt::{self, Write};

const STACK_BYTES: usize = 8 * 1024;
const REGISTER_BYTES: usize = 23 * 1024;
const FRAMES: usize = 64;
const IMAGES: usize = 64;
const SYMBOLS: usize = 4096;
const MARKER: &str = "\n[diagnostic output truncated]\n";

struct BoundedText {
    text: String,
    limit: usize,
    truncated: bool,
}
impl BoundedText {
    fn new(limit: usize) -> Self {
        Self {
            text: String::with_capacity(limit),
            limit,
            truncated: false,
        }
    }
    fn finish(mut self) -> String {
        if self.truncated {
            self.text.push_str(MARKER);
        }
        self.text
    }
    fn append(&mut self, arguments: fmt::Arguments<'_>) {
        if self.write_fmt(arguments).is_err() {
            self.truncated = true;
        }
    }
}
impl Write for BoundedText {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.truncated {
            return Err(fmt::Error);
        }
        let remaining = self.limit - MARKER.len() - self.text.len();
        if text.len() > remaining {
            let mut end = remaining;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            self.text.push_str(&text[..end]);
            self.truncated = true;
            Err(fmt::Error)
        } else {
            self.text.push_str(text);
            Ok(())
        }
    }
}
fn images(memory: &RetainedProcessMemory) -> (Vec<Image>, bool) {
    let mut images = Vec::with_capacity(IMAGES);
    let mut address = 0;
    let mut candidates = 0;
    let mut symbols = SYMBOLS;
    // Malformed image candidates and nonexecutable mappings also consume work.
    for _ in 0..1024 {
        if address >= memory.layout().address_space.end {
            return (images, false);
        }
        let Ok(page) = memory.query_memory(address) else {
            return (images, false);
        };
        if page.state == PageState::Reserved {
            return (images, false);
        }
        if page.state == PageState::CodeStatic && page.permission == Permission::ReadExecute {
            if candidates == IMAGES || symbols == 0 {
                return (images, true);
            }
            candidates += 1;
            if let Ok(mut image) = load_mod0_limited(
                &|at, bytes| memory.read_mapped(at, bytes).map_err(std::io::Error::other),
                page.range.start,
                page.size(),
                256,
                256,
                true,
                &mut symbols,
            ) {
                image.name = module_name(memory, &image)
                    .unwrap_or_else(|| format!("(unknown{})", images.len()));
                images.push(image);
            }
        }
        if page.range.end <= address {
            return (images, false);
        }
        address = page.range.end;
    }
    (images, true)
}
fn pointer(out: &mut BoundedText, address: u64, images: &[Image]) {
    let Some(image) = images
        .iter()
        .rev()
        .find(|image| address >= image.base && address - image.base < image.size)
    else {
        return;
    };
    let offset = address - image.base;
    out.append(format_args!(" ({}:0x{offset:04x}", image.name));
    if let Some(symbol) = find_symbol(&image.symbols, offset) {
        out.append(format_args!("\t=> "));
        let start = out.text.len();
        let parsed = symbol
            .name
            .starts_with("_Z")
            .then(|| {
                cpp_demangle::Symbol::new_with_options(
                    symbol.name.as_bytes(),
                    &cpp_demangle::ParseOptions::default().recursion_limit(32),
                )
            })
            .and_then(Result::ok);
        if let Some(symbol) = parsed {
            // Keep partial demangling; use the raw name below only if no text was written.
            symbol
                .structured_demangle(out, &cpp_demangle::DemangleOptions::default())
                .unwrap_or(());
        } else {
            out.append(format_args!("{}", &symbol.name));
        }
        if out.text.len() == start {
            out.append(format_args!("{}", &symbol.name));
        }
        if offset != symbol.value {
            out.append(format_args!(":0x{:04x}", offset - symbol.value));
        }
    }
    out.append(format_args!(")"));
}
fn stack(
    out: &mut BoundedText,
    snapshot: &CpuFaultSnapshot,
    read: &dyn Fn(u64, &mut [u8]) -> bool,
    images: &[Image],
) {
    let is32 = snapshot.mode != ExecutionMode::A64;
    let width = if is32 { 4 } else { 8 };
    let mut fp = snapshot.registers[if is32 { 11 } else { 29 }];
    if is32 {
        fp = u64::from(fp as u32);
    }
    for _ in 0..FRAMES {
        if fp == 0 {
            return;
        }
        if !fp.is_multiple_of(width) {
            out.append(format_args!("[frame walk stopped: misaligned FP]\n"));
            return;
        }
        if fp.checked_add(width * 2).is_none() {
            out.append(format_args!("[frame walk stopped: address overflow]\n"));
            return;
        }
        let mut pair = [0; 16];
        if !read(fp, &mut pair[..width as usize * 2]) {
            out.append(format_args!(
                "[frame walk stopped: unmapped/unreadable frame]\n"
            ));
            return;
        }
        let (next, address) = if is32 {
            (
                u64::from(u32::from_le_bytes(pair[..4].try_into().unwrap())),
                u64::from(u32::from_le_bytes(pair[4..8].try_into().unwrap())),
            )
        } else {
            (
                u64::from_le_bytes(pair[..8].try_into().unwrap()),
                u64::from_le_bytes(pair[8..].try_into().unwrap()),
            )
        };
        out.append(format_args!("   0x{address:016x}"));
        pointer(out, address, images);
        out.append(format_args!("\n"));
        if next == 0 {
            return;
        }
        if next <= fp {
            out.append(format_args!("[frame walk stopped: non-increasing FP]\n"));
            return;
        }
        if out.truncated {
            return;
        }
        fp = next;
    }
    out.append(format_args!("[frame walk stopped: 64-frame limit]\n"));
}

/// Formats an owned live-thread diagnostic without selecting a terminal halt.
pub fn format_guest_state(
    snapshot: &CpuFaultSnapshot,
    memory: Option<&RetainedProcessMemory>,
) -> (String, String) {
    let (images, limited) = memory.map(images).unwrap_or_default();
    let mut trace = BoundedText::new(STACK_BYTES);
    trace.append(format_args!("Guest stack trace:\n"));
    let name_end = snapshot
        .process_name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(12);
    trace.append(format_args!(
        "Process: {}, PID: {}\nThread ID: {}\n",
        String::from_utf8_lossy(&snapshot.process_name[..name_end]),
        snapshot.process_id,
        snapshot.thread_id.0
    ));
    trace.append(format_args!(
        "Register values (and therefore the stack) may predate the fault.\n"
    ));
    stack(
        &mut trace,
        snapshot,
        &|at, bytes| memory.is_some_and(|memory| memory.read_mapped(at, bytes).is_ok()),
        &images,
    );
    if limited {
        trace.append(format_args!("[symbol scan limited]\n"));
    }
    if memory.is_none() {
        trace.append(format_args!("[mapped memory unavailable]\n"));
    }
    let mut registers = BoundedText::new(REGISTER_BYTES);
    registers.append(format_args!("Guest CPU registers:\n"));
    for index in 0..33 {
        let value = match index {
            0..=30 => snapshot.registers[index],
            31 => snapshot.sp,
            _ => snapshot.pc,
        };
        match index {
            29 => {
                registers.append(format_args!("\tFP:\t"));
            }
            30 => {
                registers.append(format_args!("\tLR:\t"));
            }
            31 => {
                registers.append(format_args!("\tSP:\t"));
            }
            32 => {
                registers.append(format_args!("\tPC:\t"));
            }
            _ => {
                registers.append(format_args!("\tX[{index:02}]:\t"));
            }
        }
        registers.append(format_args!("0x{value:016x}"));
        pointer(&mut registers, value, &images);
        if !images
            .iter()
            .any(|image| value >= image.base && value - image.base < image.size)
            && memory.is_some_and(|memory| {
                memory
                    .query_memory(value)
                    .is_ok_and(|page| page.state == PageState::Stack)
            })
        {
            let offset = value.wrapping_sub(snapshot.sp);
            if offset == 0 {
                registers.append(format_args!(" (SP)"));
            } else {
                registers.append(format_args!(" (SP:-0x{offset:04x})"));
            }
        }
        registers.append(format_args!("\n"));
        if registers.truncated {
            break;
        }
    }
    (trace.finish(), registers.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_kernel::ThreadId;
    fn snapshot(mode: ExecutionMode) -> CpuFaultSnapshot {
        let mut registers = [0; 31];
        registers[9] = 0x55;
        CpuFaultSnapshot {
            process_id: 7,
            thread_id: ThreadId(9),
            process_name: *b"fault-test\0\0",
            registers,
            sp: 0x1800,
            pc: 0x1110,
            mode,
        }
    }
    #[test]
    fn a32_and_a64_frames_stop_on_nonincreasing_and_unmapped_tails() {
        for mode in [ExecutionMode::A64, ExecutionMode::Arm] {
            let mut snapshot = snapshot(mode);
            snapshot.registers[if mode == ExecutionMode::A64 { 29 } else { 11 }] = 0x1000;
            let width = if mode == ExecutionMode::A64 { 8 } else { 4 };
            for next in [0, 0xff0, 0x1000, 0x1010] {
                let calls = std::cell::Cell::new(0);
                let read = |at, output: &mut [u8]| {
                    calls.set(calls.get() + 1);
                    if at != 0x1000 {
                        return false;
                    }
                    assert_eq!(output.len(), width * 2);
                    output[..width].copy_from_slice(&u64::to_le_bytes(next)[..width]);
                    output[width..].copy_from_slice(&u64::to_le_bytes(0x1234)[..width]);
                    true
                };
                let mut out = BoundedText::new(STACK_BYTES);
                stack(&mut out, &snapshot, &read, &[]);
                let text = out.finish();
                assert!(text.contains("0x0000000000001234"));
                if next != 0 && next <= 0x1000 {
                    assert!(text.contains("non-increasing FP"));
                }
                if next > 0x1000 {
                    assert!(text.contains("unmapped/unreadable"));
                }
            }
        }
    }
    #[test]
    fn frame_walk_enforces_limit_alignment_and_checked_addresses() {
        let mut snapshot = snapshot(ExecutionMode::A64);
        snapshot.registers[29] = 0x1000;
        let calls = std::cell::Cell::new(0);
        let read = |at: u64, output: &mut [u8]| {
            calls.set(calls.get() + 1);
            output[..8].copy_from_slice(&(at + 16).to_le_bytes());
            output[8..].copy_from_slice(&0x5555u64.to_le_bytes());
            true
        };
        let mut out = BoundedText::new(STACK_BYTES);
        stack(&mut out, &snapshot, &read, &[]);
        assert_eq!(calls.get(), 64);
        assert!(out.finish().contains("64-frame limit"));
        for (fp, reason) in [(3, "misaligned FP"), (u64::MAX - 7, "address overflow")] {
            snapshot.registers[29] = fp;
            let mut out = BoundedText::new(STACK_BYTES);
            stack(
                &mut out,
                &snapshot,
                &|_, _| panic!("invalid frame must not read"),
                &[],
            );
            assert!(out.finish().contains(reason));
        }
    }
    #[test]
    fn bounded_demangle_and_utf8_output_preserve_other_blocks() {
        let images = [Image {
            name: "main".into(),
            base: 0x1000,
            size: 0x100,
            symbols: vec![super::super::monitor::Symbol {
                name: "_ZN5space3fooEii".into(),
                value: 0x80,
                size: 0x40,
            }],
        }];
        let mut out = BoundedText::new(256);
        pointer(&mut out, 0x1084, &images);
        assert!(
            out.finish()
                .contains("main:0x0084\t=> space::foo(int, int):0x0004")
        );
        let mut out = BoundedText::new(128);
        out.append(format_args!("{}", &"é".repeat(256)));
        let text = out.finish();
        assert!(text.len() <= 128);
        assert!(text.ends_with(MARKER));
        let mut out = BoundedText::new(128);
        // Valid repeated template arguments expand beyond the bounded output.
        let symbol = cpp_demangle::Symbol::new(
            b"_Z1fIiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiEvT_".as_slice(),
        )
        .unwrap();
        let _ = symbol.structured_demangle(&mut out, &Default::default());
        let text = out.finish();
        assert!(text.len() <= 128);
        assert!(text.ends_with(MARKER));
    }
}
