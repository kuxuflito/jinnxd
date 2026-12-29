//! Ryu packet assembly retains a complete packet when its callback fails.
use super::native;
use jinnxd_ipc::ServiceFault;

const HEADER: usize = 12;
const MAX_PACKET: usize = 131072;
pub(super) struct Decoder {
    buffer: Box<[u8]>,
    end: usize,
}
impl Default for Decoder {
    fn default() -> Self {
        Self {
            buffer: vec![0; MAX_PACKET].into_boxed_slice(),
            end: 0,
        }
    }
}
impl Decoder {
    pub(super) fn read(
        &mut self,
        bytes: &[u8],
        mut handle: impl FnMut(u8, &[u8]) -> Result<(), ServiceFault>,
    ) -> Result<(), ServiceFault> {
        let mut position = 0;
        while position < bytes.len() {
            if self.end < HEADER {
                let count = (bytes.len() - position).min(HEADER - self.end);
                self.buffer[self.end..self.end + count]
                    .copy_from_slice(&bytes[position..position + count]);
                self.end += count;
                position += count;
            }
            if self.end >= HEADER {
                if &self.buffer[..4] != b"RLDN" {
                    return Err(native("invalid Ryu packet magic"));
                }
                if self.buffer[5] != 1 {
                    return Err(native("Ryu protocol version mismatch"));
                }
                let size = i32::from_le_bytes(self.buffer[8..12].try_into().unwrap());
                let size = usize::try_from(size).map_err(|_| native("negative Ryu packet size"))?;
                let final_size = HEADER + size;
                if final_size >= MAX_PACKET {
                    return Err(native("Ryu maximum packet size exceeded"));
                }
                if final_size < self.end {
                    return Err(native("Ryu packet assembly has negative copy length"));
                }
                let count = (bytes.len() - position).min(final_size - self.end);
                self.buffer[self.end..self.end + count]
                    .copy_from_slice(&bytes[position..position + count]);
                self.end += count;
                position += count;
                if self.end == final_size {
                    let kind = self.buffer[4];
                    let payload = &self.buffer[HEADER..final_size];
                    // Validate packet data even when there is no subscriber.
                    let required = match kind {
                        2 => 188,
                        3 => 316,
                        20 => 20,
                        _ => 0,
                    };
                    if payload.len() < required {
                        return Err(native("truncated Ryu variable packet"));
                    }
                    handle(kind, payload)?;
                    self.end = 0;
                }
            }
        }
        Ok(())
    }
}
pub(super) fn encode(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; HEADER + payload.len()];
    bytes[..4].copy_from_slice(b"RLDN");
    bytes[4] = kind;
    bytes[5] = 1;
    bytes[8..12].copy_from_slice(&(payload.len() as i32).to_le_bytes());
    bytes[HEADER..].copy_from_slice(payload);
    bytes
}
pub(super) fn fixed<const N: usize>(bytes: &[u8]) -> Result<[u8; N], ServiceFault> {
    bytes
        .get(..N)
        .ok_or_else(|| native("truncated Ryu fixed packet"))?
        .try_into()
        .map_err(|_| native("truncated Ryu fixed packet"))
}
