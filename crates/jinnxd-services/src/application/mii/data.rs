use super::tables::{DEFAULT_FIELDS, FIELDS, Field};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreData(pub [u8; 0x30]);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CharInfo(pub [u8; 0x58]);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreData(pub [u8; 0x44]);

pub(super) fn valid_id(id: &[u8]) -> bool {
    id.iter().any(|&x| x != 0) && id[8] & 0xc0 == 0x80
}
pub(super) fn same_id(left: &[u8], right: &[u8]) -> bool {
    valid_id(left) && left == right
}
pub(super) fn make_id() -> std::io::Result<[u8; 16]> {
    loop {
        let mut id = [0; 16];
        getrandom::getrandom(&mut id).map_err(std::io::Error::other)?;
        if let Some(id) = create_id_from_words(id) {
            return Ok(id);
        }
    }
}
pub(super) fn create_id_from_words(mut id: [u8; 16]) -> Option<[u8; 16]> {
    // Each random word excludes negative signed values and the signed maximum.
    id[7] &= 0x7f;
    id[15] &= 0x7f;
    if u64::from_le_bytes(id[..8].try_into().unwrap()) == i64::MAX as u64
        || u64::from_le_bytes(id[8..].try_into().unwrap()) == i64::MAX as u64
    {
        return None;
    }
    id[8] = (id[8] & !0xc0) | 0x80;
    Some(id)
}
fn valid_nickname(bytes: &[u8]) -> bool {
    char::decode_utf16(
        bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])),
    )
    .all(|c| c.is_ok())
}
pub(super) fn crc16(data: &[u8], mut crc: u16) -> u16 {
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}
impl CoreData {
    pub(super) fn value(&self, field: Field) -> u8 {
        let (offset, bit, width, min, _, _) = FIELDS[field as usize];
        ((self.0[offset] >> bit) & ((1u16 << width) - 1) as u8) + min
    }
    pub(super) fn set(&mut self, field: Field, value: u8) {
        let (offset, bit, width, min, _, _) = FIELDS[field as usize];
        let mask = ((1u16 << width) - 1) as u8;
        self.0[offset] =
            (self.0[offset] & !(mask << bit)) | ((value.wrapping_sub(min) & mask) << bit);
    }
    pub fn to_char_info(&self, id: [u8; 16]) -> CharInfo {
        let mut bytes = [0; 0x58];
        bytes[..16].copy_from_slice(&id);
        bytes[16..36].copy_from_slice(&self.0[28..]);
        for (index, &(_, _, _, _, _, offset)) in FIELDS.iter().enumerate() {
            let (byte, bit, width, min, _, _) = FIELDS[index];
            bytes[offset] = ((self.0[byte] >> bit) & ((1u16 << width) - 1) as u8) + min;
        }
        CharInfo(bytes)
    }
    pub fn is_valid(&self) -> bool {
        valid_nickname(&self.0[28..])
            && self.0[28..].iter().any(|&x| x != 0)
            && FIELDS.iter().all(|&(byte, bit, width, min, max, _)| {
                ((self.0[byte] >> bit) & ((1u16 << width) - 1) as u8) + min <= max
            })
    }
    pub(super) fn repair_nickname(&mut self) {
        if !valid_nickname(&self.0[28..]) {
            self.0[28..].fill(0);
            self.0[28..34].copy_from_slice(&[63, 0, 63, 0, 63, 0]);
        }
    }
    pub fn default_mii(index: usize) -> Self {
        let mut info = CharInfo([0; 0x58]);
        info.0[38..87].copy_from_slice(&DEFAULT_FIELDS[index]);
        for (i, c) in "no name".encode_utf16().enumerate() {
            info.0[16 + i * 2..18 + i * 2].copy_from_slice(&c.to_le_bytes());
        }
        info.to_core_data()
    }
    pub(super) fn same_fields(&self, other: &Self) -> bool {
        self.0[28..] == other.0[28..]
            && FIELDS.iter().all(|&(byte, bit, width, _, _, _)| {
                let mask = (((1u16 << width) - 1) as u8) << bit;
                self.0[byte] & mask == other.0[byte] & mask
            })
    }
}
impl CharInfo {
    pub fn to_core_data(&self) -> CoreData {
        let mut core = CoreData([0; 0x30]);
        core.0[28..].copy_from_slice(&self.0[16..36]);
        for &(byte, bit, width, min, _, offset) in &FIELDS {
            core.0[byte] |= (self.0[offset].wrapping_sub(min) & ((1u16 << width) - 1) as u8) << bit;
        }
        core
    }
    pub fn is_valid(&self) -> bool {
        // Empty nicknames and eyebrow Y values below 3 are accepted.
        valid_id(&self.0[..16])
            && valid_nickname(&self.0[16..38])
            && FIELDS
                .iter()
                .all(|&(_, _, _, _, max, offset)| self.0[offset] <= max)
    }
    pub(super) fn same_fields(&self, other: &Self) -> bool {
        other.is_valid() && self.0[..87] == other.0[..87]
    }
}
pub const MII_AUTHOR_ID: [u8; 16] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0x78, 0x4e, 0x69, 0x69, 0x4d, 0x75, 0x79, 0x52,
];
impl StoreData {
    pub fn new(core: CoreData, id: [u8; 16]) -> Self {
        let mut data = Self([0; 0x44]);
        data.0[..48].copy_from_slice(&core.0);
        data.0[48..64].copy_from_slice(&id);
        data.update_crc();
        data
    }
    pub fn core(&self) -> CoreData {
        CoreData(self.0[..48].try_into().unwrap())
    }
    pub fn id(&self) -> [u8; 16] {
        self.0[48..64].try_into().unwrap()
    }
    pub fn char_info(&self) -> CharInfo {
        self.core().to_char_info(self.id())
    }
    pub fn is_special(&self) -> bool {
        self.0[3] & 0x80 != 0
    }
    pub fn update_crc(&mut self) {
        let crc = crc16(&self.0[..64], 0);
        self.0[64..66].copy_from_slice(&crc.to_be_bytes());
        let crc = crc16(&self.0[..66], crc16(&MII_AUTHOR_ID, 0));
        self.0[66..68].copy_from_slice(&crc.to_be_bytes());
    }
    pub fn is_valid(&self) -> bool {
        self.core().is_valid()
            && self.data_crc_valid()
            && crc16(&self.0, crc16(&MII_AUTHOR_ID, 0)) == 0
    }
    pub fn data_crc_valid(&self) -> bool {
        crc16(&self.0[..66], 0) == 0
    }
    pub(super) fn same_fields(&self, other: &Self) -> bool {
        other.is_valid()
            && same_id(&self.id(), &other.id())
            && self.core().same_fields(&other.core())
            && self.0[64..] == other.0[64..]
    }
}
