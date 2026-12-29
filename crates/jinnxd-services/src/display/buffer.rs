use super::parcel::{fault, word};
use jinnxd_ipc::ServiceFault;

/// GraphicBuffer's flattened header and three NVIDIA surface records.
#[derive(Clone, Debug)]
pub(super) struct GraphicBuffer(pub [u8; 0x16c]);
impl GraphicBuffer {
    pub fn decode(bytes: &[u8]) -> Result<Self, ServiceFault> {
        let buffer = Self(
            bytes
                .try_into()
                .map_err(|_| fault("graphic buffer is truncated"))?,
        );
        if buffer.field(36) != 0x144 / 4 {
            return Err(fault("unexpected graphic buffer ints count"));
        }
        Ok(buffer)
    }
    pub fn field(&self, offset: usize) -> u32 {
        word(&self.0, offset).unwrap()
    }
    pub fn width(&self) -> u32 {
        self.field(4)
    }
    pub fn height(&self) -> u32 {
        self.field(8)
    }
    pub fn format(&self) -> u32 {
        self.field(16)
    }
    pub fn usage(&self) -> u32 {
        self.field(20)
    }
    pub fn surface_handle(&self) -> u32 {
        self.field(0x28 + 0x34 + 0x18)
    }
    pub fn handles(&self) -> [u32; 4] {
        [
            self.field(0x2c),
            self.surface_handle(),
            self.field(0x28 + 0x34 + 0x58 + 0x18),
            self.field(0x28 + 0x34 + 0xb0 + 0x18),
        ]
    }
    pub fn mask_usage(&mut self, usage: u32) {
        let offset = 0x28 + 0x18;
        let value = self.field(offset) & usage;
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AndroidFence {
    pub count: u32,
    pub points: [(u32, u32); 4],
}
impl Default for AndroidFence {
    fn default() -> Self {
        Self {
            count: 0,
            points: [(u32::MAX, 0), (0, 0), (0, 0), (0, 0)],
        }
    }
}
impl AndroidFence {
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, ServiceFault> {
        let count = word(bytes, 0)?;
        if count > 4 {
            return Err(fault("Android fence has too many points"));
        }
        let mut points = [(0, 0); 4];
        for (i, point) in points.iter_mut().enumerate() {
            *point = (word(bytes, 4 + i * 8)?, word(bytes, 8 + i * 8)?);
        }
        Ok(Self { count, points })
    }
    pub(super) fn encode(self) -> [u8; 36] {
        let mut bytes = [0; 36];
        bytes[..4].copy_from_slice(&self.count.to_le_bytes());
        for (i, (id, value)) in self.points.into_iter().enumerate() {
            bytes[4 + i * 8..8 + i * 8].copy_from_slice(&id.to_le_bytes());
            bytes[8 + i * 8..12 + i * 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct QueueInput {
    pub timestamp: i64,
    pub crop: [i32; 4],
    pub scaling: u32,
    pub transform: u32,
    pub sticky: u32,
    pub asynchronous: bool,
    pub swap_interval: i32,
    pub fence: AndroidFence,
}
impl QueueInput {
    pub fn decode(bytes: &[u8]) -> Result<Self, ServiceFault> {
        let _auto_timestamp = word(bytes, 8)?;
        Ok(Self {
            timestamp: i64::from_le_bytes(
                bytes
                    .get(..8)
                    .ok_or_else(|| fault("queue input is truncated"))?
                    .try_into()
                    .unwrap(),
            ),
            crop: [
                word(bytes, 12)? as i32,
                word(bytes, 16)? as i32,
                word(bytes, 20)? as i32,
                word(bytes, 24)? as i32,
            ],
            scaling: word(bytes, 28)?,
            transform: word(bytes, 32)?,
            sticky: word(bytes, 36)?,
            asynchronous: word(bytes, 40)? != 0,
            swap_interval: word(bytes, 44)? as i32,
            fence: AndroidFence::decode(
                bytes
                    .get(48..84)
                    .ok_or_else(|| fault("queue fence is truncated"))?,
            )?,
        })
    }
}
