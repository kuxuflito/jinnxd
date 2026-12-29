use crate::WireError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiveMode {
    None,
    Inline,
    Auto,
    Explicit(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceivePlacement {
    HeaderOffset,
    AfterRawData,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    Send,
    Receive,
    Exchange,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerDescriptor {
    /// The raw words, keeping the index and reserved bits.
    pub words: [u32; 2],
    pub address: u64,
    pub size: u16,
}
impl PointerDescriptor {
    pub fn from_words(words: [u32; 2]) -> Self {
        let w = u64::from(words[0]);
        Self {
            words,
            address: u64::from(words[1]) | ((w << 20) & 0xf00000000) | ((w << 30) & 0x7000000000),
            size: (w >> 16) as u16,
        }
    }
    pub fn receive_index(self) -> u8 {
        (self.words[0] & 15) as u8
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDescriptor {
    pub words: [u32; 3],
    pub address: u64,
    pub size: u64,
    pub mode: u8,
}
impl BufferDescriptor {
    pub fn from_words(words: [u32; 3]) -> Self {
        let w = u64::from(words[2]);
        Self {
            words,
            address: u64::from(words[1]) | ((w << 4) & 0xf00000000) | ((w << 34) & 0x7000000000),
            size: u64::from(words[0]) | ((w << 8) & 0xf00000000),
            mode: (w & 3) as u8,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiveEntry {
    pub address: u64,
    pub size: u16,
}

#[derive(Debug)]
pub struct Message<'a> {
    bytes: &'a [u8],
    header: [u32; 2],
    special: Option<u32>,
    pid: Option<u64>,
    copy: &'a [u8],
    move_: &'a [u8],
    pointers: &'a [u8],
    buffers: [&'a [u8]; 3],
    raw: &'a [u8],
    pub(crate) raw_offset: usize,
    end: usize,
}

pub(crate) fn checked_bytes(bytes: &[u8], offset: usize, len: usize) -> Result<&[u8], WireError> {
    let end = offset.checked_add(len).ok_or(WireError::InvalidLayout)?;
    bytes.get(offset..end).ok_or(WireError::Truncated {
        offset,
        required: len,
        available: bytes.len().saturating_sub(offset),
    })
}
// Callers establish the field extent before using these fixed-width reads.
pub(crate) fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}
fn u64_at(bytes: &[u8]) -> u64 {
    u64::from(u32_at(bytes, 0)) | (u64::from(u32_at(bytes, 4)) << 32)
}
fn take<'a>(bytes: &'a [u8], offset: &mut usize, len: usize) -> Result<&'a [u8], WireError> {
    let value = checked_bytes(bytes, *offset, len)?;
    *offset += len;
    Ok(value)
}
pub(crate) fn handles(bytes: &[u8]) -> impl ExactSizeIterator<Item = u32> + '_ {
    bytes.chunks_exact(4).map(|word| u32_at(word, 0))
}
impl<'a> Message<'a> {
    /// Check the declared header, handles, descriptors and raw extent.
    /// Receive entries and CMIF alignment are checked by their selected views.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, WireError> {
        checked_bytes(bytes, 0, 8)?;
        let header = [u32_at(bytes, 0), u32_at(bytes, 4)];
        let mut offset = 8;
        let special = if header[1] >> 31 != 0 {
            Some(u32_at(take(bytes, &mut offset, 4)?, 0))
        } else {
            None
        };
        let s = special.unwrap_or(0);
        let pid = if s & 1 != 0 {
            Some(u64_at(take(bytes, &mut offset, 8)?))
        } else {
            None
        };
        let copy = take(bytes, &mut offset, ((s >> 1) & 15) as usize * 4)?;
        let move_ = take(bytes, &mut offset, ((s >> 5) & 15) as usize * 4)?;
        let pointers = take(bytes, &mut offset, ((header[0] >> 16) & 15) as usize * 8)?;
        let mut buffers = [&[][..]; 3];
        for (index, buffer) in buffers.iter_mut().enumerate() {
            *buffer = take(
                bytes,
                &mut offset,
                ((header[0] >> (20 + index * 4)) & 15) as usize * 12,
            )?;
        }
        let raw_offset = offset;
        let raw = take(bytes, &mut offset, (header[1] & 0x3ff) as usize * 4)?;
        Ok(Self {
            bytes,
            header,
            special,
            pid,
            copy,
            move_,
            pointers,
            buffers,
            raw,
            raw_offset,
            end: offset,
        })
    }
    pub fn header_words(&self) -> [u32; 2] {
        self.header
    }
    pub fn wire_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    pub fn special_header_word(&self) -> Option<u32> {
        self.special
    }
    pub fn command_type(&self) -> u16 {
        self.header[0] as u16
    }
    pub fn pid(&self) -> Option<u64> {
        self.pid
    }
    pub fn copy_handles(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        handles(self.copy)
    }
    pub fn move_handles(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        handles(self.move_)
    }
    pub fn pointers(&self) -> impl ExactSizeIterator<Item = PointerDescriptor> + '_ {
        self.pointers.chunks_exact(8).map(|bytes| {
            let words = [u32_at(bytes, 0), u32_at(bytes, 4)];
            PointerDescriptor::from_words(words)
        })
    }
    pub fn buffers(
        &self,
        kind: BufferKind,
    ) -> impl ExactSizeIterator<Item = BufferDescriptor> + '_ {
        let index = match kind {
            BufferKind::Send => 0,
            BufferKind::Receive => 1,
            BufferKind::Exchange => 2,
        };
        self.buffers[index].chunks_exact(12).map(|bytes| {
            let words = [u32_at(bytes, 0), u32_at(bytes, 4), u32_at(bytes, 8)];
            BufferDescriptor::from_words(words)
        })
    }
    pub fn raw_data(&self) -> &'a [u8] {
        self.raw
    }
    /// End of the raw region, excluding receive entries.
    pub fn message_len(&self) -> usize {
        self.end
    }
    pub fn receive_mode(&self) -> ReceiveMode {
        match (self.header[1] >> 10) & 15 {
            0 => ReceiveMode::None,
            1 => ReceiveMode::Inline,
            2 => ReceiveMode::Auto,
            mode => ReceiveMode::Explicit((mode - 2) as u8),
        }
    }
    /// Select kernel header placement or the service tail after raw data.
    /// None and inline modes still validate the selected offset.
    pub fn receive_list(
        &self,
        placement: ReceivePlacement,
    ) -> Result<impl ExactSizeIterator<Item = ReceiveEntry> + '_, WireError> {
        let header_offset = ((self.header[1] >> 20) & 0x7ff) as usize * 4;
        let offset = match placement {
            ReceivePlacement::HeaderOffset if header_offset != 0 => header_offset,
            _ => self.end,
        };
        if offset < self.end {
            return Err(WireError::InvalidLayout);
        }
        let count = match self.receive_mode() {
            ReceiveMode::None | ReceiveMode::Inline => 0,
            ReceiveMode::Auto => 1,
            ReceiveMode::Explicit(count) => usize::from(count),
        };
        let bytes = checked_bytes(self.bytes, offset, count * 8)?;
        Ok(bytes.chunks_exact(8).map(|bytes| {
            let packed = u64_at(bytes);
            ReceiveEntry {
                address: packed & 0xffffffffffff,
                size: (packed >> 48) as u16,
            }
        }))
    }
}
