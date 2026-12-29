use jinnxd_memory::{GuestMemory, GuestMemoryError};

pub(super) fn read_debug_string(
    memory: &impl GuestMemory,
    address: u64,
    size: u64,
) -> Result<String, GuestMemoryError> {
    let mut output = String::new();
    let mut offset = 0;
    while (offset as i64) < size as i64 || size == u64::MAX {
        let mut byte = [0];
        memory.read(address.wrapping_add(offset), &mut byte)?;
        if byte[0] == 0 {
            break;
        }
        output.push(if byte[0] < 128 {
            char::from(byte[0])
        } else {
            '?'
        });
        offset += 1;
    }
    Ok(output)
}
