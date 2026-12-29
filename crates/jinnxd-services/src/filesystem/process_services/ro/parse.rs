use super::{
    ALREADY_LOADED, INVALID_ADDRESS, INVALID_NRO, INVALID_NRR, INVALID_SIZE, MAX_RECORDS, Module,
    NOT_REGISTERED, NroPatches, Registration, State, TOO_MANY_NRO, native,
};
use jinnxd_content::{GuestTarget, parse_nro};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::RetainedProcessMemory;
use sha2::{Digest, Sha256};

fn read(
    memory: &RetainedProcessMemory,
    address: u64,
    bytes: &mut [u8],
) -> Result<(), ServiceFault> {
    let base = address & !0xfff;
    let end = address
        .checked_add(bytes.len() as u64)
        .and_then(|end| end.checked_add(0xfff))
        .ok_or_else(|| native("runtime loader memory range overflow"))?
        & !0xfff;
    memory
        .resolve_pages(base, end - base)
        .and_then(|pages| pages.read(address - base, bytes))
        .map_err(|error| ServiceFault::Native(Box::new(error)))
}
/// Offsets of the NRR fields that follow its certificate and signature. Switch 2
/// NRRs carry 3072-bit keys and signatures, which move those fields 0x180 bytes
/// later.
struct NrrLayout {
    size: usize,
    hash_list: usize,
}
impl NrrLayout {
    const fn for_target(target: GuestTarget) -> Self {
        match target {
            GuestTarget::Nx1 => Self {
                size: 0x338,
                hash_list: 0x340,
            },
            GuestTarget::Nx2 => Self {
                size: 0x4b8,
                hash_list: 0x4c0,
            },
        }
    }
}
/// Bytes of the longest NRR header the loader reads: up to the end of the
/// Switch 2 hash list count.
const HEADER_CAPACITY: usize = NrrLayout::for_target(GuestTarget::Nx2).hash_list + 8;
pub(super) fn registration(
    state: &State,
    target: GuestTarget,
    address: u64,
    size: u64,
) -> Result<Result<Registration, u32>, ServiceFault> {
    if size == 0 || address.wrapping_add(size) <= address || size & 0xfff != 0 {
        return Ok(Err(INVALID_SIZE));
    }
    if address & 0xfff != 0 {
        return Ok(Err(INVALID_ADDRESS));
    }
    let memory = state.memory()?;
    let layout = NrrLayout::for_target(target);
    let mut header = [0; HEADER_CAPACITY];
    let header = &mut header[..layout.hash_list + 8];
    read(&memory, address, header)?;
    if &header[..4] != b"NRR0" {
        return Ok(Err(INVALID_NRR));
    }
    if u64::from(word(header, layout.size)) != size {
        return Ok(Err(INVALID_SIZE));
    }
    let offset = word(header, layout.hash_list);
    let count = word(header, layout.hash_list + 4);
    // The hash list lies inside the registered NRR.
    if u64::from(offset) + u64::from(count) * 32 > size {
        return Ok(Err(INVALID_NRR));
    }
    let mut hashes = Vec::new();
    for index in 0..count {
        let mut hash = [0; 32];
        read(
            &memory,
            address + u64::from(offset) + u64::from(index) * 32,
            &mut hash,
        )?;
        hashes.push(hash);
    }
    Ok(Ok(Registration { address, hashes }))
}
pub(super) fn module(
    state: &State,
    address: u64,
    size: u64,
    bss_address: u64,
    bss_size: u64,
    patches: &NroPatches,
) -> Result<Result<(Module, RetainedProcessMemory), u32>, ServiceFault> {
    if state.modules.len() >= MAX_RECORDS {
        return Ok(Err(TOO_MANY_NRO));
    }
    if size == 0 || address.wrapping_add(size) <= address || size & 0xfff != 0 {
        return Ok(Err(INVALID_SIZE));
    }
    if bss_size != 0 && bss_address.wrapping_add(bss_size) <= bss_address {
        return Ok(Err(INVALID_SIZE));
    }
    if address & 0xfff != 0 {
        return Ok(Err(INVALID_ADDRESS));
    }
    let memory = state.memory()?;
    let mut header = [0; 12];
    read(&memory, address.wrapping_add(0x10), &mut header)?;
    if &header[..4] != b"NRO0" || u64::from(word(&header, 8)) != size {
        return Ok(Err(INVALID_NRO));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size as usize)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    bytes.resize(size as usize, 0);
    read(&memory, address, &mut bytes)?;
    let hash: [u8; 32] = Sha256::digest(&bytes).into();
    if !state
        .registrations
        .iter()
        .any(|record| record.hashes.contains(&hash))
    {
        return Ok(Err(NOT_REGISTERED));
    }
    if state.modules.iter().any(|module| module.hash == hash) {
        return Ok(Err(ALREADY_LOADED));
    }
    let segments: [(u32, u32); 3] = std::array::from_fn(|index| {
        let offset = 0x20 + index * 8;
        (word(&bytes, offset), word(&bytes, offset + 4))
    });
    // Construct segment spans before checking their layout.
    for &(offset, length) in &segments {
        if offset > i32::MAX as u32
            || length > i32::MAX as u32
            || u64::from(offset) + u64::from(length) > size
        {
            return Err(native("NRO segment lies outside its program allocation"));
        }
    }
    let [
        (text_offset, text_size),
        (ro_offset, ro_size),
        (data_offset, data_size),
    ] = segments;
    let header_bss_size = word(&bytes, 0x38);
    if [text_size, ro_size, data_size, header_bss_size]
        .iter()
        .any(|size| size & 0xfff != 0)
        || u64::from(ro_offset) != u64::from(text_offset) + u64::from(text_size)
        || u64::from(data_offset) != u64::from(ro_offset) + u64::from(ro_size)
        || size != u64::from(data_offset) + u64::from(data_size)
        || u64::from(header_bss_size) != bss_size
    {
        return Ok(Err(INVALID_NRO));
    }
    let mut image =
        parse_nro(&bytes, u32::MAX).map_err(|error| ServiceFault::Native(Box::new(error)))?;
    patches(&mut image)?;
    Ok(Ok((
        Module {
            image,
            hash,
            source: address,
            size,
            bss_address,
            bss_size,
            mapped: 0,
        },
        memory,
    )))
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
