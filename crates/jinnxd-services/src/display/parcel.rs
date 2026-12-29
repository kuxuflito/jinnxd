//! Android parcel payloads use four-byte alignment, including one-byte booleans.
use jinnxd_ipc::ServiceFault;

pub(super) fn fault(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
pub(super) struct Reader<'a> {
    payload: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self, ServiceFault> {
        let size = word(data, 0)? as usize;
        let offset = word(data, 4)? as usize;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| fault("parcel payload overflow"))?;
        Ok(Self {
            payload: data
                .get(offset..end)
                .ok_or_else(|| fault("parcel payload is truncated"))?,
            position: 0,
        })
    }
    pub fn take(&mut self, size: usize) -> Result<&'a [u8], ServiceFault> {
        let end = self
            .position
            .checked_add(size)
            .ok_or_else(|| fault("parcel read overflow"))?;
        let bytes = self
            .payload
            .get(self.position..end)
            .ok_or_else(|| fault("parcel payload is truncated"))?;
        self.position = end
            .checked_add(3)
            .ok_or_else(|| fault("parcel alignment overflow"))?
            & !3;
        Ok(bytes)
    }
    pub fn u32(&mut self) -> Result<u32, ServiceFault> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn i32(&mut self) -> Result<i32, ServiceFault> {
        Ok(self.u32()? as i32)
    }
    pub fn u64(&mut self) -> Result<u64, ServiceFault> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn boolean(&mut self) -> Result<bool, ServiceFault> {
        Ok(self.u32()? != 0)
    }
    pub fn token(&mut self) -> Result<String, ServiceFault> {
        self.u32()?;
        let count = self.i32()?;
        if count < 0 {
            return Ok(String::new());
        }
        let count = count as usize;
        let bytes = self.take(
            count
                .checked_add(1)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| fault("parcel string overflow"))?,
        )?;
        Ok(String::from_utf16_lossy(
            &bytes[..count * 2]
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect::<Vec<_>>(),
        ))
    }
    pub fn flattened(&mut self, size: usize) -> Result<&'a [u8], ServiceFault> {
        // Consume the concrete wire type without validating the advertised size.
        self.u64()?;
        self.take(size)
    }
}
#[derive(Default)]
pub(super) struct Writer {
    payload: Vec<u8>,
    objects: Vec<u8>,
}
impl Writer {
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.payload.extend_from_slice(bytes);
        self.payload.resize((self.payload.len() + 3) & !3, 0);
    }
    pub fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
    pub fn i32(&mut self, value: i32) {
        self.u32(value as u32);
    }
    pub fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
    pub fn boolean(&mut self, value: bool) {
        self.bytes(&[u8::from(value)]);
    }
    pub fn flattened(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.bytes(bytes);
    }
    pub fn strong(&mut self, bytes: Option<&[u8]>) {
        self.boolean(bytes.is_some());
        if let Some(bytes) = bytes {
            self.flattened(bytes);
        }
    }
    pub fn binder(id: i32) -> Vec<u8> {
        let mut writer = Self::default();
        let mut object = [0; 0x28];
        // Binder object: type, flags, binder ID, cookie, then the
        // service name. The guest does not connect to a binder whose name is
        // missing.
        object[..0x4].copy_from_slice(&2u32.to_le_bytes());
        object[0x8..0x10].copy_from_slice(&(id as i64).to_le_bytes());
        object[0x18..0x20].copy_from_slice(b"dispdrv\0");
        writer.bytes(&object);
        writer.objects.extend([0; 4]);
        writer.finish()
    }
    pub fn finish(self) -> Vec<u8> {
        let mut data = Vec::with_capacity(16 + self.payload.len() + self.objects.len());
        data.extend((self.payload.len() as u32).to_le_bytes());
        data.extend(16u32.to_le_bytes());
        data.extend((self.objects.len() as u32).to_le_bytes());
        data.extend((16u32 + self.payload.len() as u32).to_le_bytes());
        data.extend(self.payload);
        data.extend(self.objects);
        data
    }
}
pub(super) fn word(bytes: &[u8], offset: usize) -> Result<u32, ServiceFault> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .ok_or_else(|| fault("display wire data is truncated"))?
            .try_into()
            .unwrap(),
    ))
}

/// Allocation failure is reported before guest memory is accessed.
pub(super) fn zeroed(size: usize) -> Result<Vec<u8>, ServiceFault> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    bytes.resize(size, 0);
    Ok(bytes)
}
pub(super) fn span_buffer(size: u64) -> Result<Vec<u8>, ServiceFault> {
    let size =
        usize::try_from(size as i32).map_err(|_| fault("display span length is negative"))?;
    zeroed(size)
}
pub(super) fn array_buffer(size: u64) -> Result<Vec<u8>, ServiceFault> {
    let size = i32::try_from(size).map_err(|_| fault("display array length overflow"))?;
    zeroed(size as usize)
}
