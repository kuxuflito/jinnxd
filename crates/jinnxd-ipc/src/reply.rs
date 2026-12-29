use crate::{ReceiveEntry, WireError};

#[derive(Debug)]
pub struct ReplyHandles<'a> {
    pub copy: &'a [u32],
    pub move_: &'a [u32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplyPointer {
    pub address: u64,
    pub size: u16,
    pub receive_index: u8,
}
#[derive(Debug)]
pub struct CmifReply<'a> {
    pub result: u32,
    pub version: u32,
    pub token: u32,
    pub data: &'a [u8],
    /// None is a session reply; Some, including an empty slice, is a domain reply.
    pub objects: Option<&'a [u32]>,
    pub handles: ReplyHandles<'a>,
    pub pointers: &'a [ReplyPointer],
    /// Caller-selected HLE automatic entry; Horizon replies use None.
    pub auto_receive: Option<ReceiveEntry>,
}
#[derive(Debug)]
pub struct TipcReply<'a> {
    pub command_type: u16,
    pub result: u32,
    pub data: &'a [u8],
    pub handles: ReplyHandles<'a>,
    /// The receive list entry of the server's next receive, as in a CMIF
    /// reply: the reply buffer is also the receive buffer.
    pub auto_receive: Option<ReceiveEntry>,
}

fn handle_end(handles: &ReplyHandles<'_>) -> Result<usize, WireError> {
    if handles.copy.len() > 15 {
        return Err(WireError::FieldOutOfRange("copy_handles"));
    }
    if handles.move_.len() > 15 {
        return Err(WireError::FieldOutOfRange("move_handles"));
    }
    Ok(if handles.copy.is_empty() && handles.move_.is_empty() {
        8
    } else {
        12 + (handles.copy.len() + handles.move_.len()) * 4
    })
}
fn put_u32(output: &mut [u8], offset: usize, value: u32) {
    output[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn write_handles(output: &mut [u8], handles: &ReplyHandles<'_>) {
    if handles.copy.is_empty() && handles.move_.is_empty() {
        return;
    }
    put_u32(
        output,
        8,
        (handles.copy.len() as u32) << 1 | (handles.move_.len() as u32) << 5,
    );
    for (index, handle) in handles.copy.iter().chain(handles.move_.iter()).enumerate() {
        put_u32(output, 12 + index * 4, *handle);
    }
}
fn check_capacity(output: &[u8], required: usize) -> Result<(), WireError> {
    if output.len() < required {
        return Err(WireError::OutputTooSmall {
            required,
            available: output.len(),
        });
    }
    Ok(())
}
fn raw_words(len: usize) -> Result<u32, WireError> {
    if len / 4 > 0x3ff {
        return Err(WireError::FieldOutOfRange("raw_words"));
    }
    Ok((len / 4) as u32)
}

/// Encode into caller storage after validating every supplied field and extent.
/// Host output atomicity does not select kernel transaction or guest error policy.
pub fn write_cmif_reply(
    output: &mut [u8],
    command_address: u64,
    reply: &CmifReply<'_>,
) -> Result<usize, WireError> {
    write_cmif_envelope(output, command_address, reply, true)
}

/// HLE's domain-close response consists of eight zero bytes without SFCO.
pub fn write_hle_domain_close_reply(
    output: &mut [u8],
    command_address: u64,
    pointers: &[ReplyPointer],
    auto_receive: Option<ReceiveEntry>,
) -> Result<usize, WireError> {
    write_cmif_envelope(
        output,
        command_address,
        &CmifReply {
            result: 0,
            version: 0,
            token: 0,
            data: &[0; 8],
            objects: None,
            handles: ReplyHandles {
                copy: &[],
                move_: &[],
            },
            pointers,
            auto_receive,
        },
        false,
    )
}

/// ServerBase writes an empty response into TLS even when closing without reply.
pub fn write_hle_session_close_reply(
    output: &mut [u8],
    command_address: u64,
    pointers: &[ReplyPointer],
    auto_receive: ReceiveEntry,
) -> Result<usize, WireError> {
    write_cmif_envelope(
        output,
        command_address,
        &CmifReply {
            result: 0,
            version: 0,
            token: 0,
            data: &[],
            objects: None,
            handles: ReplyHandles {
                copy: &[],
                move_: &[],
            },
            pointers,
            auto_receive: Some(auto_receive),
        },
        false,
    )
}

/// The receive-list flags of a reply header's second word: one entry, after
/// the raw data.
const AUTO_RECEIVE_LIST: u32 = 2 << 10;

/// A reply's receive-list entry: the 48-bit address and the size above it.
fn encode_receive_list(entry: Option<ReceiveEntry>) -> Result<Option<[u8; 8]>, WireError> {
    entry
        .map(|entry| {
            if entry.address >= 1 << 48 {
                return Err(WireError::FieldOutOfRange("receive_address"));
            }
            Ok((entry.address | u64::from(entry.size) << 48).to_le_bytes())
        })
        .transpose()
}

fn write_cmif_envelope(
    output: &mut [u8],
    command_address: u64,
    reply: &CmifReply<'_>,
    cmif_header: bool,
) -> Result<usize, WireError> {
    let handle_end = handle_end(&reply.handles)?;
    if reply.pointers.len() > 15 {
        return Err(WireError::FieldOutOfRange("pointers"));
    }
    for pointer in reply.pointers {
        if pointer.address >= 1 << 39 {
            return Err(WireError::FieldOutOfRange("pointer_address"));
        }
        if pointer.receive_index >= 16 {
            return Err(WireError::FieldOutOfRange("receive_index"));
        }
    }
    let receive_list = encode_receive_list(reply.auto_receive)?;
    let object_bytes = match reply.objects {
        Some(objects) => {
            if objects.len() > u32::MAX as usize {
                return Err(WireError::FieldOutOfRange("objects"));
            }
            objects
                .len()
                .checked_mul(4)
                .and_then(|len| len.checked_add(16))
                .ok_or(WireError::InvalidLayout)?
        }
        None => 0,
    };
    let envelope_len = reply
        .data
        .len()
        .checked_add(if cmif_header { 16 } else { 0 })
        .and_then(|len| len.checked_add(object_bytes))
        .ok_or(WireError::InvalidLayout)?;
    let raw_len = envelope_len
        .checked_add(3)
        .map(|len| len & !3)
        .and_then(|len| len.checked_add(16))
        .ok_or(WireError::InvalidLayout)?;
    let words = raw_words(raw_len)?;
    let raw_start = handle_end + reply.pointers.len() * 8;
    let raw_end = raw_start + raw_len;
    let total = raw_end + receive_list.map_or(0, |entry| entry.len());
    check_capacity(output, total)?;
    let leading = (16 - (((command_address & 15) as usize + (raw_start & 15)) & 15)) & 15;

    // From this point, every write lies in the checked prefix and cannot fail.
    output[..total].fill(0);
    put_u32(output, 0, (reply.pointers.len() as u32) << 16);
    put_u32(
        output,
        4,
        words
            | if handle_end != 8 { 1 << 31 } else { 0 }
            | if receive_list.is_some() {
                AUTO_RECEIVE_LIST
            } else {
                0
            },
    );
    write_handles(output, &reply.handles);
    for (index, pointer) in reply.pointers.iter().enumerate() {
        let word0 = ((pointer.address & 0xf00000000) >> 20) as u32
            | ((pointer.address & 0x7000000000) >> 30) as u32
            | u32::from(pointer.receive_index)
            | (u32::from(pointer.size) << 16);
        put_u32(output, handle_end + index * 8, word0);
        put_u32(output, handle_end + index * 8 + 4, pointer.address as u32);
    }
    let mut cursor = raw_start + leading;
    if let Some(objects) = reply.objects {
        put_u32(output, cursor, objects.len() as u32);
        cursor += 16;
    }
    if cmif_header {
        for (index, field) in [0x4f434653, reply.version, reply.result, reply.token]
            .into_iter()
            .enumerate()
        {
            put_u32(output, cursor + index * 4, field);
        }
        cursor += 16;
    }
    output[cursor..cursor + reply.data.len()].copy_from_slice(reply.data);
    cursor += reply.data.len();
    if let Some(objects) = reply.objects {
        for (index, object) in objects.iter().enumerate() {
            put_u32(output, cursor + index * 4, *object);
        }
    }
    if let Some(entry) = receive_list {
        output[raw_end..total].copy_from_slice(&entry);
    }
    Ok(total)
}

/// Encode a TIPC result followed by caller-supplied, word-sized command data.
pub fn write_tipc_reply(output: &mut [u8], reply: &TipcReply<'_>) -> Result<usize, WireError> {
    if reply.command_type < 16 {
        return Err(WireError::FieldOutOfRange("command_type"));
    }
    if !reply.data.len().is_multiple_of(4) {
        return Err(WireError::InvalidLayout);
    }
    let raw_start = handle_end(&reply.handles)?;
    let raw_len = reply
        .data
        .len()
        .checked_add(4)
        .ok_or(WireError::InvalidLayout)?;
    let words = raw_words(raw_len)?;
    let raw_end = raw_start + raw_len;
    let receive_list = encode_receive_list(reply.auto_receive)?;
    let total = raw_end + receive_list.map_or(0, |entry| entry.len());
    check_capacity(output, total)?;
    output[..total].fill(0);
    put_u32(output, 0, u32::from(reply.command_type));
    put_u32(
        output,
        4,
        words
            | if raw_start != 8 { 1 << 31 } else { 0 }
            | if receive_list.is_some() {
                AUTO_RECEIVE_LIST
            } else {
                0
            },
    );
    write_handles(output, &reply.handles);
    put_u32(output, raw_start, reply.result);
    output[raw_start + 4..raw_end].copy_from_slice(reply.data);
    if let Some(entry) = receive_list {
        output[raw_end..total].copy_from_slice(&entry);
    }
    Ok(total)
}
