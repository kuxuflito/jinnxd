/// NVDEC's view of device memory.
///
/// In partially mapped ranges, bytes of unmapped pages read as zero and writes
/// to them are dropped. Neither operation fails.
pub trait DeviceMemory {
    fn read(&self, address: u64, data: &mut [u8]);
    fn write(&mut self, address: u64, data: &[u8]);

    /// Acquires the output region of a plane. Implementations with their own
    /// owners may skip the destination snapshot for direct backing; staging
    /// owners fill preserved bytes through `AcquiredWriter::read_initial`.
    fn acquire_output(
        &self,
        address: u64,
        size: usize,
    ) -> Result<WritableRegion, crate::NvdecError> {
        WritableRegion::acquire(self, address, size)
    }

    /// Acquires output bytes before conversion. A returned writer publishes to
    /// the acquired backing, or writes staging back when its region is
    /// dropped. Plain memories return none: the region is a copy read and
    /// written through this trait.
    fn acquire_writable(&self, address: u64, data: &mut [u8]) -> Option<Box<dyn AcquiredWriter>> {
        self.read(address, data);
        None
    }
}

/// Device address of an NVDEC register offset, which counts 256-byte units.
pub fn device_address(offset: u32) -> u64 {
    u64::from(offset) << 8
}

/// An acquired output owner independent of subsequent device mapping changes.
/// Direct regions publish immediately without another tracking notification;
/// staging writes back when its enclosing region is dropped.
pub trait AcquiredWriter {
    fn direct(&self) -> bool;
    fn write(&self, offset: usize, data: &[u8]);
    /// Returns false if staging acquisition failed. The memory owner records
    /// the fault; an unsuccessful owner must never write back an output.
    fn read_initial(&self, _data: &mut [u8]) -> bool {
        true
    }
    fn write_batch(&self, data: &[u8], spans: &[OutputSpan]) {
        for span in spans {
            self.write(span.offset, &data[span.source..span.source + span.size]);
        }
    }
}

/// A converted range borrowing bytes from one source buffer. Batches apply
/// entries in their supplied order.
#[derive(Clone, Copy)]
pub struct OutputSpan {
    pub offset: usize,
    pub source: usize,
    pub size: usize,
}

/// The output bytes of a plane, from acquisition until they are published or
/// the region is dropped.
pub struct WritableRegion {
    address: u64,
    size: usize,
    bytes: Vec<u8>,
    writer: Option<Box<dyn AcquiredWriter>>,
}
impl WritableRegion {
    pub fn acquire<M: DeviceMemory + ?Sized>(
        memory: &M,
        address: u64,
        size: usize,
    ) -> Result<Self, crate::NvdecError> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| crate::NvdecError::OutOfMemory)?;
        bytes.resize(size, 0);
        let writer = memory.acquire_writable(address, &mut bytes);
        Ok(Self {
            address,
            size,
            bytes,
            writer,
        })
    }
    /// Builds a surface region from an acquired owner. Direct conversion needs
    /// no destination snapshot; staging keeps preserved bytes until disposal.
    pub fn from_output(
        address: u64,
        size: usize,
        writer: Box<dyn AcquiredWriter>,
    ) -> Result<Self, crate::NvdecError> {
        let mut bytes = Vec::new();
        if !writer.direct() {
            bytes
                .try_reserve_exact(size)
                .map_err(|_| crate::NvdecError::OutOfMemory)?;
            bytes.resize(size, 0);
            if !writer.read_initial(&mut bytes) {
                bytes.fill(0);
                return Ok(Self {
                    address,
                    size,
                    bytes,
                    writer: None,
                });
            }
        }
        Ok(Self {
            address,
            size,
            bytes,
            writer: Some(writer),
        })
    }
    pub(crate) fn size(&self) -> usize {
        self.size
    }
    pub(crate) fn write_batch(&mut self, data: &[u8], spans: &[OutputSpan]) {
        if let Some(writer) = &self.writer
            && writer.direct()
        {
            writer.write_batch(data, spans);
        } else {
            for span in spans {
                self.bytes[span.offset..span.offset + span.size]
                    .copy_from_slice(&data[span.source..span.source + span.size]);
            }
        }
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
    /// Writes only the converted range to direct backing. This preserves live
    /// overlapping regions and avoids overwriting skipped bytes from snapshots.
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        self.bytes[offset..offset + data.len()].copy_from_slice(data);
        if let Some(writer) = &self.writer
            && writer.direct()
        {
            writer.write(offset, data);
        }
    }
    /// Without a writer the region is read again before conversion and written
    /// back after it, so a later overlapping plane sees the bytes an earlier
    /// one converted.
    pub(crate) fn refresh_copy<M: DeviceMemory + ?Sized>(&mut self, memory: &M) {
        if self.writer.is_none() {
            memory.read(self.address, &mut self.bytes);
        }
    }
    pub(crate) fn publish_copy<M: DeviceMemory + ?Sized>(&self, memory: &mut M) {
        if self.writer.is_none() {
            memory.write(self.address, &self.bytes);
        }
    }
    pub fn publish<M: DeviceMemory + ?Sized>(&self, memory: &mut M) {
        match &self.writer {
            Some(writer) if writer.direct() => writer.write(0, &self.bytes),
            Some(_) => {}
            None => memory.write(self.address, &self.bytes),
        }
    }
}
impl Drop for WritableRegion {
    fn drop(&mut self) {
        if let Some(writer) = &self.writer
            && !writer.direct()
        {
            writer.write(0, &self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc};

    struct StagedMemory(Rc<RefCell<Vec<u8>>>);
    struct StagedWriter(Rc<RefCell<Vec<u8>>>);
    impl AcquiredWriter for StagedWriter {
        fn direct(&self) -> bool {
            false
        }
        fn write(&self, offset: usize, bytes: &[u8]) {
            self.0.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
    }
    impl DeviceMemory for StagedMemory {
        fn read(&self, _: u64, bytes: &mut [u8]) {
            bytes.copy_from_slice(&self.0.borrow());
        }
        fn write(&mut self, _: u64, _: &[u8]) {
            panic!("retained staging must dispose through its acquired owner");
        }
        fn acquire_writable(&self, _: u64, bytes: &mut [u8]) -> Option<Box<dyn AcquiredWriter>> {
            self.read(0, bytes);
            Some(Box::new(StagedWriter(self.0.clone())))
        }
    }
    #[test]
    fn surface_acquisition_keeps_staging_owner_and_disposal_order() {
        let memory = StagedMemory(Rc::new(RefCell::new(vec![0xa7; 4])));
        let mut first = memory.acquire_output(0, 4).unwrap();
        let mut second = memory.acquire_output(0, 4).unwrap();
        first.write_batch(
            &[1, 2],
            &[OutputSpan {
                offset: 0,
                source: 0,
                size: 2,
            }],
        );
        second.write_batch(
            &[3, 4],
            &[OutputSpan {
                offset: 2,
                source: 0,
                size: 2,
            }],
        );
        assert_eq!(*memory.0.borrow(), [0xa7; 4]);
        drop(second);
        assert_eq!(*memory.0.borrow(), [0xa7, 0xa7, 3, 4]);
        drop(first);
        assert_eq!(*memory.0.borrow(), [1, 2, 0xa7, 0xa7]);
    }
    struct FailedWriter(Rc<RefCell<usize>>);
    impl AcquiredWriter for FailedWriter {
        fn direct(&self) -> bool {
            false
        }
        fn read_initial(&self, data: &mut [u8]) -> bool {
            data[0] = 0x5a;
            false
        }
        fn write(&self, _: usize, _: &[u8]) {
            *self.0.borrow_mut() += 1;
        }
    }
    #[test]
    fn failed_staged_acquisition_never_disposes_an_output() {
        let writes = Rc::new(RefCell::new(0));
        let region =
            WritableRegion::from_output(0, 4, Box::new(FailedWriter(writes.clone()))).unwrap();
        assert_eq!(region.bytes(), [0; 4]);
        drop(region);
        assert_eq!(*writes.borrow(), 0);
    }
}
