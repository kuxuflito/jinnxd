use crate::{
    BufferKind, CmifAlignment, Message, ReceivePlacement, ReplyPointer, WireError, result::hipc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRange {
    pub address: u64,
    pub size: u64,
}
impl BufferRange {
    pub fn subrange(self, offset: u64, size: usize) -> Result<u64, u32> {
        let size = u64::try_from(size).map_err(|_| hipc::INVALID_CMIF_REQUEST)?;
        if offset.checked_add(size).is_none_or(|end| end > self.size) {
            return Err(hipc::INVALID_CMIF_REQUEST);
        }
        self.address
            .checked_add(offset)
            .ok_or(hipc::INVALID_CMIF_REQUEST)
    }
}
#[derive(Clone, Copy, Debug)]
pub enum BufferTransport {
    MapAlias { mode: u8 },
    Pointer { fixed_size: Option<u16> },
    Auto { mode: u8, fixed_size: Option<u16> },
}
#[derive(Clone, Copy, Debug)]
pub struct BufferArgument {
    pub input: bool,
    pub transport: BufferTransport,
}
#[derive(Debug)]
pub struct PreparedBuffers {
    pub ranges: Vec<BufferRange>,
    pub reply_pointers: Vec<ReplyPointer>,
}

pub struct HleReceiveBuffers {
    pub ranges: Vec<BufferRange>,
    pub reply_pointers: Vec<ReplyPointer>,
}

/// HLE assigns output pointers consecutively from its receive area when every
/// map-alias receive descriptor is null. Size table words are signed.
pub fn prepare_hle_receive(
    message: &Message<'_>,
    alignment: CmifAlignment,
    pointer_address: u64,
) -> Result<HleReceiveBuffers, WireError> {
    let ranges: Vec<_> = message
        .receive_list(ReceivePlacement::AfterRawData)?
        .map(|entry| BufferRange {
            address: entry.address,
            size: u64::from(entry.size),
        })
        .collect();
    let mut prepared = HleReceiveBuffers {
        ranges,
        reply_pointers: Vec::new(),
    };
    if message
        .buffers(BufferKind::Receive)
        .any(|buffer| buffer.address != 0)
    {
        return Ok(prepared);
    }
    let raw = if message.command_type() < 15 {
        message.cmif_data(alignment)?
    } else {
        message.raw_data()
    };
    let size_start = raw
        .len()
        .checked_sub((prepared.ranges.len() * 2).next_multiple_of(4))
        .ok_or(WireError::InvalidLayout)?;
    let mut address = pointer_address;
    for (index, range) in prepared.ranges.iter_mut().enumerate() {
        let offset = size_start + index * 2;
        let size = i16::from_le_bytes(raw[offset..offset + 2].try_into().unwrap()) as i64 as u64;
        *range = BufferRange { address, size };
        prepared.reply_pointers.push(ReplyPointer {
            address: address & ((1 << 39) - 1),
            size: size as u16,
            receive_index: index as u8,
        });
        address = address.wrapping_add(size);
    }
    Ok(prepared)
}

/// Select the descriptors consumed by native command handlers. `sizes` contains
/// the command's variable output pointer sizes in wire order.
pub fn prepare_buffers(
    message: &Message<'_>,
    arguments: &[BufferArgument],
    pointer_buffer: BufferRange,
    sizes: &[u16],
) -> Result<PreparedBuffers, u32> {
    let send: Vec<_> = message.buffers(BufferKind::Send).collect();
    let receive: Vec<_> = message.buffers(BufferKind::Receive).collect();
    let pointers: Vec<_> = message.pointers().collect();
    let mut send_index = 0;
    let mut receive_index = 0;
    let mut pointer_index = 0;
    let mut size_index = 0;
    let mut output_index = 0;
    let mut tail = pointer_buffer.address;
    let mut head = pointer_buffer
        .address
        .checked_add(pointer_buffer.size)
        .ok_or(hipc::INVALID_CMIF_REQUEST)?;
    let mut prepared = PreparedBuffers {
        ranges: Vec::with_capacity(arguments.len()),
        reply_pointers: Vec::new(),
    };
    for argument in arguments {
        let (map, mode, fixed) = match argument.transport {
            BufferTransport::MapAlias { mode } => (true, mode, None),
            BufferTransport::Pointer { fixed_size } => (false, 0, fixed_size),
            BufferTransport::Auto { mode, fixed_size } => {
                let descriptors = if argument.input { &send } else { &receive };
                let index = if argument.input {
                    send_index
                } else {
                    receive_index
                };
                let descriptor = descriptors.get(index).ok_or(hipc::INVALID_CMIF_REQUEST)?;
                (descriptor.address != 0, mode, fixed_size)
            }
        };
        let range = if map {
            let descriptor = if argument.input {
                let descriptor = send.get(send_index).ok_or(hipc::INVALID_CMIF_REQUEST)?;
                send_index += 1;
                descriptor
            } else {
                let descriptor = receive
                    .get(receive_index)
                    .ok_or(hipc::INVALID_CMIF_REQUEST)?;
                receive_index += 1;
                descriptor
            };
            if descriptor.mode != mode {
                return Err(hipc::INVALID_CMIF_REQUEST);
            }
            BufferRange {
                address: descriptor.address,
                size: descriptor.size,
            }
        } else if argument.input {
            let descriptor = pointers
                .get(pointer_index)
                .ok_or(hipc::INVALID_CMIF_REQUEST)?;
            pointer_index += 1;
            let range = BufferRange {
                address: descriptor.address,
                size: u64::from(descriptor.size),
            };
            if range.size != 0 {
                tail = tail.max(
                    range
                        .address
                        .checked_add(range.size)
                        .ok_or(hipc::INVALID_CMIF_REQUEST)?,
                );
            }
            range
        } else {
            let size = if let Some(size) = fixed {
                size
            } else {
                let size = *sizes.get(size_index).ok_or(hipc::INVALID_CMIF_REQUEST)?;
                size_index += 1;
                size
            };
            head = head
                .checked_sub(u64::from(size))
                .ok_or(hipc::POINTER_BUFFER_TOO_SMALL)?
                & !15;
            BufferRange {
                address: head,
                size: u64::from(size),
            }
        };
        if !argument.input {
            match argument.transport {
                BufferTransport::MapAlias { .. } => {}
                _ => prepared.reply_pointers.push(ReplyPointer {
                    address: if map { 0 } else { range.address },
                    size: if map { 0 } else { range.size as u16 },
                    receive_index: output_index,
                }),
            }
            output_index += 1;
        }
        prepared.ranges.push(range);
    }
    if !prepared.reply_pointers.is_empty() && tail > head {
        return Err(hipc::POINTER_BUFFER_TOO_SMALL);
    }
    Ok(prepared)
}
