//! Source monitor commands read stopped guest state and bounded MOD0 metadata.
use jinnxd_cpu::guest::GuestState;
use jinnxd_kernel::{PageInfo, PageState, Permission, Process, RetainedProcessMemory, ThreadId};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    io,
};
#[derive(Clone, Debug)]
pub(super) struct Symbol {
    pub(super) name: String,
    pub(super) value: u64,
    pub(super) size: u64,
}
#[derive(Clone, Debug)]
pub(super) struct Image {
    pub(super) name: String,
    pub(super) base: u64,
    pub(super) size: u64,
    pub(super) symbols: Vec<Symbol>,
}
#[derive(Default)]
pub struct Monitor {
    images: Option<Vec<Image>>,
}
impl Monitor {
    pub fn command(
        &mut self,
        process: &Process,
        command: &str,
        thread: Option<u64>,
    ) -> io::Result<String> {
        let original = command;
        let command = command.trim();
        let Some((name, arguments)) = [
            "help",
            "get info",
            "backtrace",
            "bt",
            "registers",
            "reg",
            "minidump",
            "get mappings",
            "get mapping",
        ]
        .into_iter()
        .find_map(|name| command_arguments(command, name).map(|arguments| (name, arguments))) else {
            return Ok(format!("Unknown command: {original}\n"));
        };
        if name == "help" {
            return Ok("get info\nbacktrace\nbt\nregisters\nreg\nminidump\nget mappings\nget mappings {address}\nget mapping {address}\n".into());
        }
        let Some(memory) = process.memory().map(|m| m.retained_owner()) else {
            return Ok("No application process found\n".into());
        };
        match name {
            "get info" => self.process_info(process),
            "backtrace" | "bt" => match thread {
                Some(thread) => {
                    let state = process
                        .debug_thread_state(ThreadId(thread))
                        .map_err(error)?;
                    Ok(self.stack_trace(process, thread, &state, &memory))
                }
                None => Ok("No thread selected\n".into()),
            },
            "registers" | "reg" => match thread {
                Some(thread) => {
                    let state = process
                        .debug_thread_state(ThreadId(thread))
                        .map_err(error)?;
                    Ok(self.registers(process, &state, &memory))
                }
                None => Ok("No thread selected\n".into()),
            },
            "minidump" => {
                let output = self.minidump(process, &memory)?;
                log::info!(target: "GdbStub", "{output}");
                Ok(output)
            }
            "get mappings" => match if arguments.is_empty() {
                Some(0)
            } else {
                parse_address(arguments)
            } {
                Some(address) => self.mappings(&memory, address, false),
                None => Ok(format!("Invalid address: {arguments}\n")),
            },
            "get mapping" if arguments.is_empty() => {
                Ok("Missing address argument for `get mapping`\n".into())
            }
            "get mapping" => match parse_address(arguments) {
                Some(address) => self.mappings(&memory, address, true),
                None => Ok(format!("Invalid address: {arguments}\n")),
            },
            _ => unreachable!("recognized source monitor command"),
        }
    }
    fn images(&mut self, memory: &RetainedProcessMemory) -> &[Image] {
        self.images.get_or_insert_with(|| scan_images(memory))
    }
    fn process_info(&mut self, process: &Process) -> io::Result<String> {
        let memory = process.memory().ok_or(io::ErrorKind::NotFound)?;
        let metadata = memory.metadata();
        let layout = memory.layout();
        let mut out = format!(
            "Process: {}, PID: {}\nProgram Id: 0x{:016x}\nApplication: {}\nLayout:\n",
            String::from_utf8_lossy(&metadata.name),
            process.identity().id,
            metadata.program_id,
            u8::from(metadata.creation_flags & 0x40 != 0)
        );
        for (name, range) in [
            ("Alias", &layout.alias),
            ("Heap", &layout.heap),
            ("Aslr", &layout.code),
            ("Stack", &layout.stack),
        ] {
            writeln!(
                out,
                "  {name}: 0x{:010x} - 0x{:010x}",
                range.start,
                range.end.saturating_sub(1)
            )
            .unwrap();
        }
        out.push_str("Modules:\n");
        for image in self.images(&memory.retained_owner()) {
            writeln!(
                out,
                "  0x{:010x} - 0x{:010x} {}",
                image.base,
                image.base.saturating_add(image.size).saturating_sub(1),
                image.name
            )
            .unwrap();
        }
        Ok(out)
    }
    fn analyze(
        &mut self,
        address: u64,
        process: &Process,
        state: &GuestState,
        memory: &RetainedProcessMemory,
    ) -> String {
        if let Some(function) = process.host_functions().get(address) {
            return format!("host function {}", function.name);
        }
        if let Some(image) = self
            .images(memory)
            .iter()
            .rev()
            .find(|image| address >= image.base && address - image.base < image.size)
        {
            let offset = address - image.base;
            let mut extra = String::new();
            if let Some(symbol) = find_symbol(&image.symbols, offset) {
                let name = if symbol.name.starts_with("_Z") {
                    cpp_demangle::Symbol::new(symbol.name.as_bytes())
                        .ok()
                        .and_then(|s| s.demangle().ok())
                        .unwrap_or_else(|| symbol.name.clone())
                } else {
                    symbol.name.clone()
                };
                extra = name;
                if offset != symbol.value {
                    write!(extra, ":0x{:04x}", offset - symbol.value).unwrap();
                }
            }
            return format!("{}:0x{offset:04x}\t{extra}", image.name);
        }
        if memory
            .query_memory(address)
            .is_ok_and(|page| page.state == PageState::Stack)
        {
            let offset = address.wrapping_sub(state.registers.sp);
            return if offset == 0 {
                "SP".into()
            } else {
                format!("SP:-0x{offset:04x}")
            };
        }
        String::new()
    }
    fn stack_trace(
        &mut self,
        process: &Process,
        thread: u64,
        state: &GuestState,
        memory: &RetainedProcessMemory,
    ) -> String {
        let mut out = format!(
            "Process: {}, PID: {}\nThread ID: {thread}\n",
            String::from_utf8_lossy(&process.identity().metadata.name),
            process.identity().id
        );
        let is32 = state.mode != jinnxd_cpu::guest::ExecutionMode::A64;
        let width = if is32 { 4 } else { 8 };
        let mut pointer = state.registers.x[if is32 { 11 } else { 29 }];
        let mut seen = BTreeSet::new();
        while pointer != 0
            && pointer.is_multiple_of(width)
            && seen.len() < 65536
            && seen.insert(pointer)
        {
            let mut pair = [0; 16];
            if process
                .debug_read_memory(pointer, &mut pair[..width as usize * 2])
                .is_err()
            {
                break;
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
            writeln!(
                out,
                "   0x{address:016x}\t{}",
                self.analyze(address, process, state, memory)
            )
            .unwrap();
            pointer = next;
        }
        out
    }
    fn registers(
        &mut self,
        process: &Process,
        state: &GuestState,
        memory: &RetainedProcessMemory,
    ) -> String {
        let mut out = String::new();
        for index in 0..33 {
            let value = match index {
                0..=30 => state.registers.x[index],
                31 => state.registers.sp,
                _ => state.pc,
            };
            let label = match index {
                29 => "FP".into(),
                30 => "LR".into(),
                31 => "SP".into(),
                32 => "PC".into(),
                _ => format!("X[{index:02}]"),
            };
            let pointer = self.analyze(value, process, state, memory);
            writeln!(
                out,
                "\t{label}:\t0x{value:016x}{}",
                if pointer.is_empty() {
                    String::new()
                } else {
                    format!(" ({pointer})")
                }
            )
            .unwrap();
        }
        out
    }
    fn minidump(
        &mut self,
        process: &Process,
        memory: &RetainedProcessMemory,
    ) -> io::Result<String> {
        let mut out = "=== Minidump ===\n".to_owned();
        out.push_str(&self.process_info(process)?);
        for thread in process.debug_threads() {
            writeln!(out, "=== Thread {} ===", thread.id.0).unwrap();
            match process.debug_thread_state(thread.id) {
                Ok(state) => {
                    out.push_str(&self.stack_trace(process, thread.id.0, &state, memory));
                    out.push_str(&self.registers(process, &state, memory));
                }
                Err(error) => {
                    writeln!(out, "[Error getting registers: {error:?}]").unwrap();
                }
            }
        }
        out.push_str("=== End Minidump ===\n");
        Ok(out)
    }
    fn mappings(
        &self,
        memory: &RetainedProcessMemory,
        start: u64,
        single: bool,
    ) -> io::Result<String> {
        let mut out = if single {
            String::new()
        } else {
            format!("Mappings (starting from 0x{start:010x}):\n")
        };
        let mut address = if single {
            start
        } else {
            start.max(memory.layout().address_space.start)
        };
        let end = memory.layout().address_space.end;
        let mut count = 0;
        while (single || address < end) && count < 1 << 20 {
            let page = memory.query_memory(address).map_err(error)?;
            writeln!(out, "{}", format_mapping(&page, !single)).unwrap();
            if single || page.state == PageState::Reserved || page.range.end <= address {
                break;
            }
            address = page.range.end;
            count += 1;
        }
        Ok(out)
    }
}
fn command_arguments<'a>(command: &'a str, name: &str) -> Option<&'a str> {
    if command.eq_ignore_ascii_case(name) {
        return Some("");
    }
    if command
        .get(..name.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(name))
    {
        let rest = command.get(name.len()..)?;
        if rest.chars().next().is_some_and(char::is_whitespace) {
            return Some(rest.trim());
        }
    }
    None
}
pub(super) fn find_symbol(symbols: &[Symbol], address: u64) -> Option<&Symbol> {
    let mut left = 0;
    let mut right = symbols.len().checked_sub(1)?;
    while left <= right {
        let middle = left + ((right - left) >> 1);
        let symbol = &symbols[middle];
        if address >= symbol.value && address < symbol.value.wrapping_add(symbol.size) {
            return Some(symbol);
        }
        if address < symbol.value {
            right = middle.checked_sub(1)?;
        } else {
            left = middle + 1;
        }
    }
    None
}
fn format_mapping(page: &PageInfo, indent: bool) -> String {
    const STATES: [&str; 23] = [
        "----- Free -----",
        "Io              ",
        "Static          ",
        "Code            ",
        "CodeData        ",
        "Normal          ",
        "Shared          ",
        "Alias           ",
        "AliasCode       ",
        "AliasCodeData   ",
        "Ipc             ",
        "Stack           ",
        "ThreadLocal     ",
        "Transfered      ",
        "SharedTransfered",
        "SharedCode      ",
        "Inaccessible    ",
        "NonSecureIpc    ",
        "NonDeviceIpc    ",
        "Kernel          ",
        "GeneratedCode   ",
        "CodeOut         ",
        "Coverage        ",
    ];
    let state = STATES
        .get((page.state.flags() & 0xff) as usize)
        .copied()
        .unwrap_or("Unknown         ");
    let permission = if page.state == PageState::Unmapped {
        "   "
    } else {
        match page.permission {
            Permission::ReadExecute => "r-x",
            Permission::Read => "r--",
            Permission::ReadWrite => "rw-",
            _ => "---",
        }
    };
    let flags: String = [(1, 'L'), (2, 'I'), (4, 'D'), (8, 'U')]
        .into_iter()
        .map(|(bit, character)| {
            if page.attribute & bit != 0 {
                character
            } else {
                '-'
            }
        })
        .collect();
    let end = if page.size() == 0 {
        page.range.start
    } else {
        page.range.start.saturating_add(page.size() - 1)
    };
    format!(
        "{}0x{:010x} - 0x{end:010x} {permission} {state} {flags} [{}, {}]",
        if indent { "  " } else { "" },
        page.range.start,
        page.ipc_ref_count,
        page.device_ref_count
    )
}
fn parse_address(text: &str) -> Option<u64> {
    u64::from_str_radix(
        text.strip_prefix("0x")
            .or_else(|| text.strip_prefix("0X"))
            .unwrap_or(text),
        16,
    )
    .ok()
}
fn error(error: impl std::fmt::Debug) -> io::Error {
    io::Error::other(format!("{error:?}"))
}
fn scan_images(memory: &RetainedProcessMemory) -> Vec<Image> {
    let mut images = Vec::new();
    let mut address = 0;
    let end = memory.layout().address_space.end;
    for _ in 0..1 << 20 {
        if address >= end {
            break;
        }
        let Ok(page) = memory.query_memory(address) else {
            break;
        };
        if page.state == PageState::Reserved {
            break;
        }
        if page.state == PageState::CodeStatic
            && page.permission == Permission::ReadExecute
            && let Ok(mut image) = load_mod0(
                &|address, bytes| memory.read_mapped(address, bytes).map_err(error),
                page.range.start,
                page.size(),
            )
        {
            image.name =
                module_name(memory, &image).unwrap_or_else(|| format!("(unknown{})", images.len()));
            images.push(image);
        }
        if page.range.end <= address {
            break;
        }
        address = page.range.end;
    }
    images
}
type ReadMemory<'a> = dyn Fn(u64, &mut [u8]) -> io::Result<()> + 'a;
fn read<const N: usize>(memory: &ReadMemory<'_>, address: u64) -> io::Result<[u8; N]> {
    let mut out = [0; N];
    memory(address, &mut out)?;
    Ok(out)
}
fn u32_at(memory: &ReadMemory<'_>, address: u64) -> io::Result<u32> {
    Ok(u32::from_le_bytes(read(memory, address)?))
}
fn u64_at(memory: &ReadMemory<'_>, address: u64) -> io::Result<u64> {
    Ok(u64::from_le_bytes(read(memory, address)?))
}
fn add(base: u64, offset: u64) -> io::Result<u64> {
    base.checked_add(offset)
        .ok_or(io::ErrorKind::InvalidData.into())
}
fn load_mod0(memory: &ReadMemory<'_>, base: u64, size: u64) -> io::Result<Image> {
    load_mod0_limited(memory, base, size, 65536, 4096, false, &mut (1 << 20))
}
pub(super) fn load_mod0_limited(
    memory: &ReadMemory<'_>,
    base: u64,
    size: u64,
    dynamic_limit: usize,
    name_limit: usize,
    require_terminated_name: bool,
    remaining_symbols: &mut usize,
) -> io::Result<Image> {
    let mod0 = add(base, u64::from(u32_at(memory, add(base, 4)?)?))?;
    if mod0 % 4 != 0 || &read::<4>(memory, mod0)? != b"MOD0" {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut dynamic = add(mod0, u64::from(u32_at(memory, add(mod0, 4)?)?))?;
    // 32-bit dynamic entries pack a tag and a value into each 64-bit word, so
    // a first or third word above `u32::MAX` marks a 32-bit table.
    let is32 = u64_at(memory, dynamic)? > u64::from(u32::MAX)
        || u64_at(memory, add(dynamic, 0x10)?)? > u64::from(u32::MAX);
    let mut tags = BTreeMap::new();
    let mut terminated = false;
    for _ in 0..dynamic_limit {
        let (tag, value) = if is32 {
            (
                u64::from(u32_at(memory, dynamic)?),
                u64::from(u32_at(memory, add(dynamic, 4)?)?),
            )
        } else {
            (u64_at(memory, dynamic)?, u64_at(memory, add(dynamic, 8)?)?)
        };
        if tag == 0 {
            terminated = true;
            break;
        }
        tags.insert(tag, value);
        dynamic = add(dynamic, if is32 { 8 } else { 16 })?;
    }
    if !terminated {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let strtab = add(base, *tags.get(&5).ok_or(io::ErrorKind::InvalidData)?)?;
    let mut symtab = add(base, *tags.get(&6).ok_or(io::ErrorKind::InvalidData)?)?;
    let entry_size = *tags.get(&11).ok_or(io::ErrorKind::InvalidData)?;
    if entry_size < if is32 { 16 } else { 24 }
        || symtab > strtab
        || (strtab - symtab) / entry_size > *remaining_symbols as u64
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let count = (strtab - symtab).div_ceil(entry_size) as usize;
    if require_terminated_name && count > *remaining_symbols {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut symbols = if require_terminated_name {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    while symtab < strtab {
        if require_terminated_name {
            *remaining_symbols -= 1;
        }
        let name_offset = u64::from(u32_at(memory, symtab)?);
        let (value, size) = if is32 {
            (
                u64::from(u32_at(memory, add(symtab, 4)?)?),
                u64::from(u32_at(memory, add(symtab, 8)?)?),
            )
        } else {
            (
                u64_at(memory, add(symtab, 8)?)?,
                u64_at(memory, add(symtab, 16)?)?,
            )
        };
        let mut name = if require_terminated_name {
            Vec::with_capacity(name_limit)
        } else {
            Vec::new()
        };
        let mut name_terminated = false;
        let start = add(strtab, name_offset)?;
        for offset in 0..name_limit {
            let byte = read::<1>(memory, add(start, offset as u64)?)?[0];
            if byte == 0 {
                name_terminated = true;
                break;
            }
            name.push(byte);
        }
        if require_terminated_name && !name_terminated {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // Preserve byte-to-Latin-1 presentation with an explicit UTF-8 capacity:
        // every input byte needs at most two bytes, including high-byte names.
        let decoded = if require_terminated_name {
            let mut decoded = String::with_capacity(name.len() * 2);
            for byte in name {
                decoded.push(char::from(byte));
            }
            decoded
        } else {
            name.into_iter().map(char::from).collect()
        };
        symbols.push(Symbol {
            name: decoded,
            value,
            size,
        });
        symtab = add(symtab, entry_size)?;
    }
    symbols.sort_by_key(|symbol| symbol.value);
    Ok(Image {
        name: String::new(),
        base,
        size,
        symbols,
    })
}
pub(super) fn module_name(memory: &RetainedProcessMemory, image: &Image) -> Option<String> {
    let rodata = add(image.base, image.size).ok()?;
    let ro = memory.query_memory(rodata).ok()?;
    if ro.permission != Permission::Read {
        return None;
    }
    for extra in [0, 12] {
        let bytes = read::<0x208>(
            &|address, bytes| memory.read_mapped(address, bytes).map_err(error),
            add(rodata, extra).ok()?,
        )
        .ok()?;
        if u64::from_le_bytes(bytes[..8].try_into().unwrap()).wrapping_add(image.base)
            == ro.range.end
        {
            return None;
        }
        let zero = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let length = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if zero != 0 || length <= 0 {
            continue;
        }
        let name = &bytes[8..8 + (length as usize).min(0x200)];
        let start = name
            .iter()
            .rposition(|b| matches!(b, b'/' | b'\\'))
            .map_or(0, |n| n + 1);
        let end = name.iter().rposition(|&b| b != 0).map_or(start, |n| n + 1);
        return Some(
            name[start..end]
                .iter()
                .map(|&byte| if byte < 128 { char::from(byte) } else { '?' })
                .collect(),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn image() -> Vec<u8> {
        let mut bytes = vec![0; 0x300];
        bytes[4..8].copy_from_slice(&0x40u32.to_le_bytes());
        bytes[0x40..0x44].copy_from_slice(b"MOD0");
        bytes[0x44..0x48].copy_from_slice(&0x20u32.to_le_bytes());
        for (index, (tag, value)) in [(5u64, 0x218u64), (6, 0x200), (11, 24), (0, 0)]
            .into_iter()
            .enumerate()
        {
            let offset = 0x60 + index * 16;
            bytes[offset..offset + 8].copy_from_slice(&tag.to_le_bytes());
            bytes[offset + 8..offset + 16].copy_from_slice(&value.to_le_bytes());
        }
        bytes[0x208..0x210].copy_from_slice(&0x80u64.to_le_bytes());
        bytes[0x210..0x218].copy_from_slice(&0x40u64.to_le_bytes());
        bytes[0x218..0x229].copy_from_slice(b"_ZN5space3fooEii\0");
        bytes
    }
    #[test]
    fn mod0_symbols_preserve_names_through_demangling() {
        let bytes = image();
        let reader = |address: u64, output: &mut [u8]| {
            let offset = address
                .checked_sub(0x1000)
                .ok_or(io::ErrorKind::InvalidInput)? as usize;
            output.copy_from_slice(
                bytes
                    .get(offset..offset + output.len())
                    .ok_or(io::ErrorKind::InvalidInput)?,
            );
            Ok(())
        };
        let image = load_mod0(&reader, 0x1000, 0x100).unwrap();
        assert_eq!(image.symbols.len(), 1);
        assert_eq!(image.symbols[0].value, 0x80);
        assert_eq!(image.symbols[0].size, 0x40);
        assert_eq!(
            cpp_demangle::Symbol::new(image.symbols[0].name.as_bytes())
                .unwrap()
                .demangle()
                .unwrap(),
            "space::foo(int, int)"
        );
    }
    #[test]
    fn malformed_mod0_entry_size_bounds_reads() {
        let mut bytes = image();
        bytes[0x88..0x90].fill(0);
        let reader = |address: u64, output: &mut [u8]| {
            let offset = address
                .checked_sub(0x1000)
                .ok_or(io::ErrorKind::InvalidInput)? as usize;
            output.copy_from_slice(
                bytes
                    .get(offset..offset + output.len())
                    .ok_or(io::ErrorKind::InvalidInput)?,
            );
            Ok(())
        };
        assert!(load_mod0(&reader, 0x1000, 0x100).is_err());
    }
    #[test]
    fn terminal_mod0_limits_cover_elf32_and_rejected_symbol_work() {
        let mut bytes = image();
        bytes[0x60..0xa0].fill(0);
        for (index, (tag, value)) in [(5u32, 0x210u32), (6, 0x200), (11, 16), (0, 0)]
            .into_iter()
            .enumerate()
        {
            let at = 0x60 + index * 8;
            bytes[at..at + 4].copy_from_slice(&tag.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes[0x200..0x230].fill(0);
        bytes[0x204..0x208].copy_from_slice(&0x80u32.to_le_bytes());
        bytes[0x208..0x20c].copy_from_slice(&0x40u32.to_le_bytes());
        bytes[0x210..0x221].copy_from_slice(b"_ZN5space3fooEii\0");
        let read = |address: u64, output: &mut [u8]| {
            let at = address
                .checked_sub(0x1000)
                .ok_or(io::ErrorKind::InvalidData)? as usize;
            output.copy_from_slice(
                bytes
                    .get(at..at + output.len())
                    .ok_or(io::ErrorKind::UnexpectedEof)?,
            );
            Ok(())
        };
        let mut budget = 1;
        let image = load_mod0_limited(&read, 0x1000, 0x100, 256, 256, true, &mut budget).unwrap();
        assert_eq!(budget, 0);
        assert_eq!(image.symbols[0].value, 0x80);
        assert_eq!(image.symbols[0].size, 0x40);
        assert_eq!(image.symbols[0].name, "_ZN5space3fooEii");
        assert!(load_mod0_limited(&read, 0x1000, 0x100, 256, 256, true, &mut budget).is_err());
        // A malformed name consumes its symbol admission even when image drops.
        bytes[0x200..0x204].copy_from_slice(&0x1000u32.to_le_bytes());
        let read = |address: u64, output: &mut [u8]| {
            let at = address
                .checked_sub(0x1000)
                .ok_or(io::ErrorKind::InvalidData)? as usize;
            output.copy_from_slice(
                bytes
                    .get(at..at + output.len())
                    .ok_or(io::ErrorKind::UnexpectedEof)?,
            );
            Ok(())
        };
        let mut budget = 1;
        assert!(load_mod0_limited(&read, 0x1000, 0x100, 256, 256, true, &mut budget).is_err());
        assert_eq!(budget, 0);
        assert!(load_mod0_limited(&read, 0x1000, 0x100, 1, 256, true, &mut 1).is_err());
    }
}
