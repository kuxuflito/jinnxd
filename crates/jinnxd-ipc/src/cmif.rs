use crate::hipc::{checked_bytes, handles, u32_at};
use crate::{Message, WireError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmifAlignment {
    AbsoluteAddress(u64),
    MessageStart,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CmifHeader {
    pub magic: u32,
    pub version: u32,
    pub command_id: u32,
    pub token: u32,
}
#[derive(Debug)]
pub struct CmifRequest<'a> {
    pub header: CmifHeader,
    pub data: &'a [u8],
}
impl<'a> CmifRequest<'a> {
    pub fn decode(data: &'a [u8]) -> Result<Self, WireError> {
        checked_bytes(data, 0, 16)?;
        Ok(Self {
            header: CmifHeader {
                magic: u32_at(data, 0),
                version: u32_at(data, 4),
                command_id: u32_at(data, 8),
                token: u32_at(data, 12),
            },
            data: &data[16..],
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainHeader {
    pub command: u8,
    pub object_count: u8,
    pub data_size: u16,
    pub object_id: u32,
    pub padding: u32,
    pub token: u32,
}
impl DomainHeader {
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        checked_bytes(bytes, 0, 16)?;
        Ok(Self {
            command: bytes[0],
            object_count: bytes[1],
            data_size: u16::from_le_bytes([bytes[2], bytes[3]]),
            object_id: u32_at(bytes, 4),
            padding: u32_at(bytes, 8),
            token: u32_at(bytes, 12),
        })
    }
}
#[derive(Debug)]
pub struct DomainRequest<'a> {
    pub header: DomainHeader,
    data: &'a [u8],
    objects: &'a [u8],
}
impl<'a> DomainRequest<'a> {
    /// Bounds-check numeric domain fields without interpreting the command.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, WireError> {
        let header = DomainHeader::decode(bytes)?;
        let object_start = 16 + usize::from(header.data_size);
        let object_len = usize::from(header.object_count) * 4;
        checked_bytes(bytes, 16, usize::from(header.data_size))?;
        let objects = checked_bytes(bytes, object_start, object_len)?;
        Ok(Self {
            header,
            data: &bytes[16..object_start],
            objects,
        })
    }
    pub fn data(&self) -> &'a [u8] {
        self.data
    }
    pub fn object_ids(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        handles(self.objects)
    }
}
impl<'a> Message<'a> {
    /// Remove only leading alignment; retain tail padding and size tables.
    pub fn cmif_data(&self, alignment: CmifAlignment) -> Result<&'a [u8], WireError> {
        let raw = self.raw_data();
        if raw.is_empty() {
            return Ok(raw);
        }
        let address_low = match alignment {
            CmifAlignment::AbsoluteAddress(address) => (address & 15) as usize,
            CmifAlignment::MessageStart => 0,
        };
        let padding = (16 - ((address_low + (self.raw_offset & 15)) & 15)) & 15;
        raw.get(padding..).ok_or(WireError::InvalidLayout)
    }
}
