use crate::*;
use std::cmp::Ordering;
#[derive(Clone, Copy, Debug)]
pub struct SaveAttribute(pub [u8; 64]);
impl SaveAttribute {
    pub fn new(
        program: u64,
        user: [u64; 2],
        static_id: u64,
        kind: u8,
        rank: u8,
        index: u16,
    ) -> Self {
        let mut out = Self([0; 64]);
        out.0[..8].copy_from_slice(&program.to_le_bytes());
        out.0[8..16].copy_from_slice(&user[0].to_le_bytes());
        out.0[16..24].copy_from_slice(&user[1].to_le_bytes());
        out.0[24..32].copy_from_slice(&static_id.to_le_bytes());
        out.0[32] = kind;
        out.0[33] = rank;
        out.0[34..36].copy_from_slice(&index.to_le_bytes());
        out
    }
    pub fn program_id(&self) -> u64 {
        u64::from_le_bytes(self.0[..8].try_into().unwrap())
    }
    /// The account user ID, High then Low; zero for saves without a user.
    pub fn user(&self) -> [u64; 2] {
        [
            u64::from_le_bytes(self.0[8..16].try_into().unwrap()),
            u64::from_le_bytes(self.0[16..24].try_into().unwrap()),
        ]
    }
    pub fn static_id(&self) -> u64 {
        u64::from_le_bytes(self.0[24..32].try_into().unwrap())
    }
    pub fn kind(&self) -> u8 {
        self.0[32]
    }
    pub fn index(&self) -> u16 {
        u16::from_le_bytes(self.0[34..36].try_into().unwrap())
    }
    fn key(&self) -> (u64, u8, u64, u64, u64, u16, u8) {
        let [high, low] = self.user();
        (
            self.program_id(),
            self.kind(),
            high,
            low,
            self.static_id(),
            self.index(),
            self.0[33],
        )
    }
}
impl PartialEq for SaveAttribute {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for SaveAttribute {}
impl PartialOrd for SaveAttribute {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for SaveAttribute {
    fn cmp(&self, o: &Self) -> Ordering {
        self.key().cmp(&o.key())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveValue(pub [u8; 64]);
impl SaveValue {
    pub fn new(id: u64, space: u8) -> Self {
        let mut v = Self([0; 64]);
        v.0[..8].copy_from_slice(&id.to_le_bytes());
        v.0[24] = space;
        v
    }
    pub fn save_id(&self) -> u64 {
        u64::from_le_bytes(self.0[..8].try_into().unwrap())
    }
    pub fn size(&self) -> i64 {
        i64::from_le_bytes(self.0[8..16].try_into().unwrap())
    }
    pub fn space(&self) -> u8 {
        self.0[24]
    }
    pub fn state(&self) -> u8 {
        self.0[25]
    }
}
/// The IMKV archive of the save index. Payloads preserve reserved bytes;
/// entries compare by their decoded attribute fields.
#[derive(Clone, Default)]
pub struct SaveIndex {
    entries: Vec<(SaveAttribute, SaveValue)>,
}
impl SaveIndex {
    pub fn entries(&self) -> &[(SaveAttribute, SaveValue)] {
        &self.entries
    }
    pub fn get(&self, key: &SaveAttribute) -> Result<SaveValue> {
        self.entries
            .binary_search_by_key(key, |e| e.0)
            .map(|i| self.entries[i].1)
            .map_err(|_| FsError::TARGET_NOT_FOUND)
    }
    pub fn insert(&mut self, key: SaveAttribute, value: SaveValue) -> Result<()> {
        match self.entries.binary_search_by_key(&key, |e| e.0) {
            Ok(_) => Err(FsError::fs(3003)),
            Err(i) => {
                if self.entries.len() >= 0x1080 {
                    return Err(FsError::Horizon(0x214));
                }
                self.entries.insert(i, (key, value));
                Ok(())
            }
        }
    }
    pub fn remove(&mut self, id: u64) -> Result<()> {
        let i = self
            .entries
            .iter()
            .position(|e| e.1.save_id() == id)
            .ok_or(FsError::TARGET_NOT_FOUND)?;
        self.entries.remove(i);
        Ok(())
    }
    pub fn value_mut(&mut self, id: u64) -> Result<&mut SaveValue> {
        self.entries
            .iter_mut()
            .find(|e| e.1.save_id() == id)
            .map(|e| &mut e.1)
            .ok_or(FsError::TARGET_NOT_FOUND)
    }
    pub fn decode(bytes: &[u8], capacity: usize) -> Result<Self> {
        let mut out = Self::default();
        out.decode_into(bytes, capacity)?;
        Ok(out)
    }
    pub(crate) fn decode_into(&mut self, bytes: &[u8], capacity: usize) -> Result<()> {
        self.entries.clear();
        let invalid = FsError::Horizon(0xa14);
        if bytes.len() < 12 || &bytes[..4] != b"IMKV" {
            return Err(invalid);
        }
        let count = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if count < 0 || count as usize > capacity.min(0x1080) {
            return Err(invalid);
        }
        let mut offset = 12usize;
        for _ in 0..count {
            let row = bytes.get(offset..offset + 140).ok_or(invalid)?;
            if &row[..4] != b"IMEN"
                || row[4..8] != 64i32.to_le_bytes()
                || row[8..12] != 64i32.to_le_bytes()
            {
                return Err(invalid);
            }
            let key = SaveAttribute(row[12..76].try_into().unwrap());
            let value = SaveValue(row[76..140].try_into().unwrap());
            if self.entries.last().is_some_and(|e| e.0 >= key) {
                return Err(invalid);
            }
            self.entries.push((key, value));
            offset += 140;
        }
        Ok(())
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(12 + 140 * self.entries.len());
        b.extend(b"IMKV");
        b.extend(0u32.to_le_bytes());
        b.extend((self.entries.len() as i32).to_le_bytes());
        for (k, v) in &self.entries {
            b.extend(b"IMEN");
            b.extend(64i32.to_le_bytes());
            b.extend(64i32.to_le_bytes());
            b.extend(k.0);
            b.extend(v.0);
        }
        b
    }
}
