use super::{GUARD_SIZE, INSUFFICIENT_ADDRESS_SPACE, MAX_MAP_RETRIES, Module, native};
use jinnxd_content::{ExecutableImage, SegmentKind};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{KernelError, PageState, Permission, PreparationError, RetainedProcessMemory};

fn result(result: Result<(), PreparationError>) -> Result<u32, ServiceFault> {
    match result {
        Ok(()) => Ok(0),
        Err(PreparationError::Kernel(error)) => Ok(error.result_code()),
        Err(error) => Err(ServiceFault::Native(Box::new(error))),
    }
}
fn guard(memory: &RetainedProcessMemory, address: u64, size: u64) -> Result<bool, ServiceFault> {
    let before = memory
        .query_memory(address.wrapping_sub(1))
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    if before.state == PageState::Unmapped && address.wrapping_sub(GUARD_SIZE) >= before.range.start
    {
        let after = memory
            .query_memory(address.wrapping_add(size))
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        return Ok(after.state == PageState::Unmapped
            && address.wrapping_add(size).wrapping_add(GUARD_SIZE) <= after.range.end);
    }
    Ok(false)
}
fn random_page(limit: u32) -> Result<u64, ServiceFault> {
    if limit == 0 || limit > i32::MAX as u32 {
        return Err(native("invalid runtime loader random address bound"));
    }
    let threshold = limit.wrapping_neg() % limit;
    loop {
        let mut bytes = [0; 4];
        getrandom::getrandom(&mut bytes)
            .map_err(|_| native("runtime loader address randomization failed"))?;
        let value = u32::from_le_bytes(bytes);
        if value >= threshold {
            return Ok(u64::from(value % limit) << 12);
        }
    }
}
/// Maps the `size` bytes at `source` as code at a random address where the
/// layout allows the module's whole `span`, its BSS included.
fn map_code(
    memory: &RetainedProcessMemory,
    source: u64,
    size: u64,
    span: u64,
    mapped: &mut u64,
) -> Result<u32, ServiceFault> {
    let layout = memory.layout();
    let base = layout.mode.aslr_start();
    let limit = (layout.address_space.end - base).wrapping_sub(span) >> 12;
    for _ in 0..MAX_MAP_RETRIES {
        loop {
            *mapped = base + random_page(limit as u32)?;
            if layout.can_contain(*mapped..mapped.wrapping_add(span), PageState::ModCodeStatic) {
                break;
            }
        }
        let code = result(memory.map_process_code_memory(*mapped, source, size))?;
        if code == KernelError::InvalidMemoryState.result_code() {
            continue;
        }
        if code != 0 {
            return Ok(code);
        }
        // Retain a successful mapping when its guard check fails.
        if guard(memory, *mapped, size)? {
            return Ok(0);
        }
    }
    Ok(INSUFFICIENT_ADDRESS_SPACE)
}
pub(super) fn map_module(
    memory: &RetainedProcessMemory,
    module: &Module,
    mapped: &mut u64,
) -> Result<u32, ServiceFault> {
    let total = (module.image.segment(SegmentKind::Text).data.len() as u32)
        .wrapping_add(module.image.segment(SegmentKind::Ro).data.len() as u32)
        .wrapping_add(module.image.segment(SegmentKind::Data).data.len() as u32)
        .wrapping_add(module.bss_size as u32);
    for _ in 0..MAX_MAP_RETRIES {
        let span = module.size + module.bss_size;
        let code = map_code(memory, module.source, module.size, span, mapped)?;
        if code != 0 {
            return Ok(code);
        }
        if module.bss_size != 0 {
            let code = result(memory.map_process_code_memory(
                *mapped + module.size,
                module.bss_address,
                module.bss_size,
            ))?;
            if code != 0 {
                let _ = result(memory.unmap_process_code_memory(
                    *mapped + module.size,
                    module.bss_address,
                    module.bss_size,
                ))?;
                let _ =
                    result(memory.unmap_process_code_memory(*mapped, module.source, module.size))?;
                if code == KernelError::InvalidMemoryState.result_code() {
                    continue;
                }
                return Ok(code);
            }
        }
        if guard(memory, *mapped, u64::from(total))? {
            return Ok(0);
        }
    }
    Ok(INSUFFICIENT_ADDRESS_SPACE)
}
pub(super) fn permissions(
    memory: &RetainedProcessMemory,
    image: &ExecutableImage,
    address: u64,
) -> Result<u32, ServiceFault> {
    let text = image.segment(SegmentKind::Text);
    let ro = image.segment(SegmentKind::Ro);
    let data = image.segment(SegmentKind::Data);
    let bss = image.bss_range();
    for segment in [&text, &ro, &data] {
        if segment.data.is_empty() {
            continue;
        }
        memory
            .resolve_pages(
                address + u64::from(segment.memory_offset),
                segment.data.len() as u64,
            )
            .and_then(|pages| pages.write(0, segment.data))
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    }
    let bss_start = address + u64::from(bss.start);
    let bss_end = (address + u64::from(bss.end)).next_multiple_of(0x1000);
    if bss_start != bss_end {
        memory
            .resolve_pages(bss_start, bss_end - bss_start)
            .and_then(|pages| pages.fill(0))
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    }
    for (start, end, permission) in [
        (
            address + u64::from(text.memory_offset),
            address + u64::from(ro.memory_offset),
            Permission::ReadExecute,
        ),
        (
            address + u64::from(ro.memory_offset),
            address + u64::from(data.memory_offset),
            Permission::Read,
        ),
        (
            address + u64::from(data.memory_offset),
            bss_end,
            Permission::ReadWrite,
        ),
    ] {
        let code =
            result(memory.set_process_memory_permission_raw(start, end - start, permission))?;
        if code != 0 {
            return Ok(code);
        }
    }
    Ok(0)
}
pub(super) fn unmap_module(
    memory: &RetainedProcessMemory,
    module: &Module,
) -> Result<u32, ServiceFault> {
    let text = module.image.segment(SegmentKind::Text).data.len() as u64;
    let ro = module.image.segment(SegmentKind::Ro).data.len() as u64;
    let data = module.image.segment(SegmentKind::Data).data.len() as u64;
    if module.bss_size != 0 {
        let code = result(memory.unmap_process_code_memory(
            module.mapped + text + ro + data,
            module.bss_address,
            module.bss_size,
        ))?;
        if code != 0 {
            return Ok(code);
        }
    }
    let code = result(memory.unmap_process_code_memory(
        module.mapped + text + ro,
        module.source + text + ro,
        data,
    ))?;
    if code != 0 {
        return Ok(code);
    }
    result(memory.unmap_process_code_memory(module.mapped, module.source, text + ro))
}
