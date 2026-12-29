use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestBacking, GuestMemoryError, GuestPhysicalSegment};
use jinnxd_nvdec::OutputSpan;
use jinnxd_vic::MemoryFault;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, RwLock},
};

#[cfg(test)]
use crate::audio_receiver_fixture as receiver_fixture;

#[derive(Default)]
struct OutputState {
    fault: Option<MemoryFault>,
    // Empty between publications; capacity is retained across frames.
    spans: Vec<Vec<PhysicalSpan>>,
}

/// The 32-bit device page table, shared by NVDEC and VIC in one process.
#[derive(Clone)]
pub(super) struct DeviceMemory {
    process: RetainedProcessMemory,
    pages: Arc<RwLock<BTreeMap<u64, u64>>>,
    output: Arc<Mutex<OutputState>>,
}
impl DeviceMemory {
    pub fn new(process: RetainedProcessMemory) -> Self {
        Self {
            process,
            pages: Arc::default(),
            output: Arc::default(),
        }
    }
    pub fn map(&self, cpu: u64, device: u64, size: u64) {
        let mut pages = self.pages.write().unwrap();
        for offset in (0..size).step_by(4096) {
            // Mask both page-table indices; out-of-range mapping wraps.
            pages.insert(
                device.wrapping_add(offset) & 0xffff_f000,
                cpu.wrapping_add(offset),
            );
        }
    }
    fn ranges(&self, address: u64, size: usize) -> Vec<(usize, usize, Option<u64>)> {
        let pages = self.pages.read().unwrap();
        let mut ranges = Vec::new();
        let mut offset = 0;
        while offset < size {
            let va = address.wrapping_add(offset as u64);
            let count = (4096 - (va & 4095) as usize).min(size - offset);
            let cpu = (va < 1u64 << 32)
                .then(|| pages.get(&(va & !4095)).copied())
                .flatten()
                .map(|base| base.wrapping_add(va & 4095));
            ranges.push((offset, count, cpu));
            offset += count;
        }
        ranges
    }
    pub fn read(&self, address: u64, output: &mut [u8]) -> Result<(), MemoryFault> {
        self.read_impl(address, output, true)
    }
    pub fn read_span(&self, address: u64, output: &mut [u8]) -> Result<(), MemoryFault> {
        self.read_impl(address, output, false)
    }
    fn read_impl(&self, address: u64, output: &mut [u8], typed: bool) -> Result<(), MemoryFault> {
        output.fill(0);
        let ranges = self.ranges(address, output.len());
        let view = self.process.device_view();
        let fault = MemoryFault {
            address,
            size: output.len() as u64,
        };
        if let Some(first) = ranges.first().and_then(|r| r.2)
            && ranges
                .iter()
                .all(|&(offset, _, cpu)| cpu == Some(first.wrapping_add(offset as u64)))
        {
            return if typed {
                view.read_tracked(first, output)
            } else {
                view.read_untracked(first, output)
            }
            .map_err(|_| fault);
        }
        for (offset, count, cpu) in ranges {
            if let Some(cpu) = cpu
                && view.is_mapped(cpu)
            {
                view.read_untracked(cpu, &mut output[offset..offset + count])
                    .map_err(|_| MemoryFault {
                        address: address + offset as u64,
                        size: count as u64,
                    })?;
            }
        }
        Ok(())
    }
    pub fn write(&self, address: u64, input: &[u8]) -> Result<(), MemoryFault> {
        // Translation is captured before tracking invokes reentrant callbacks.
        let ranges = self.ranges(address, input.len());
        let view = self.process.device_view();
        if let Some(first) = ranges.first().and_then(|r| r.2)
            && ranges
                .iter()
                .all(|&(offset, _, cpu)| cpu == Some(first.wrapping_add(offset as u64)))
        {
            return view.write(first, input).map_err(|_| MemoryFault {
                address,
                size: input.len() as u64,
            });
        }
        for (offset, count, cpu) in ranges {
            if let Some(cpu) = cpu
                && view.is_mapped(cpu)
            {
                view.write(cpu, &input[offset..offset + count])
                    .map_err(|_| MemoryFault {
                        address: address + offset as u64,
                        size: count as u64,
                    })?;
            }
        }
        Ok(())
    }
    pub fn span(&self, address: u64, mut bytes: Vec<u8>) -> Result<ReadSpan, MemoryFault> {
        let ranges = self.ranges(address, bytes.len());
        let segments = if let Some(first) = ranges.first().and_then(|r| r.2)
            && ranges
                .iter()
                .all(|&(offset, _, cpu)| cpu == Some(first.wrapping_add(offset as u64)))
        {
            Some(
                self.process
                    .device_view()
                    .resolve_physical(first, bytes.len() as u64)
                    .map_err(|_| MemoryFault {
                        address,
                        size: bytes.len() as u64,
                    })?,
            )
        } else {
            self.read_span(address, &mut bytes)?;
            None
        };
        let mut span = ReadSpan {
            address,
            bytes,
            segments,
        };
        span.refresh()?;
        Ok(span)
    }
    fn capture_output(&self, address: u64, size: usize) -> Result<OutputWriter, MemoryFault> {
        // SMMU translation precedes notification; CPU backing capture follows it.
        let ranges = self.ranges(address, size);
        let direct = if let Some(first) = ranges.first().and_then(|r| r.2)
            && ranges
                .iter()
                .all(|&(offset, _, cpu)| cpu == Some(first.wrapping_add(offset as u64)))
        {
            Some(DirectOutput::new(
                first,
                self.process
                    .device_view()
                    .acquire_write_backing(first, size as u64)
                    .map_err(|_| MemoryFault {
                        address,
                        size: size as u64,
                    })?,
            ))
        } else {
            None
        };
        Ok(OutputWriter {
            memory: self.clone(),
            address,
            direct,
        })
    }
    fn acquire(&self, address: u64, data: &mut [u8]) -> Result<OutputWriter, MemoryFault> {
        let writer = self.capture_output(address, data.len())?;
        writer.read_initial_impl(data)?;
        Ok(writer)
    }
    pub fn check(&self) -> Result<(), MemoryFault> {
        self.output.lock().unwrap().fault.take().map_or(Ok(()), Err)
    }
}
/// Raw contiguous spans retain their acquired storage. Staging is a value
/// snapshot; a later output tracking callback must not retranslate either.
pub(super) struct ReadSpan {
    address: u64,
    bytes: Vec<u8>,
    segments: Option<Vec<GuestPhysicalSegment>>,
}
impl ReadSpan {
    pub fn refresh(&mut self) -> Result<&[u8], MemoryFault> {
        if let Some(segments) = &self.segments {
            let mut offset = 0;
            for segment in segments {
                let count = segment.size() as usize;
                segment
                    .backing()
                    .read(segment.offset(), &mut self.bytes[offset..offset + count])
                    .map_err(|_| MemoryFault {
                        address: self.address + offset as u64,
                        size: count as u64,
                    })?;
                offset += count;
            }
        }
        Ok(&self.bytes)
    }
}
impl std::ops::Deref for ReadSpan {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}
struct PhysicalSpan {
    offset: u64,
    source: usize,
    size: usize,
}
struct IndexedSegment {
    start: usize,
    end: usize,
    backing: usize,
    offset: u64,
}
struct DirectOutput {
    /// The process address of the output's first byte.
    cpu: u64,
    segments: Vec<IndexedSegment>,
    backings: Vec<GuestBacking>,
}
impl DirectOutput {
    fn new(cpu: u64, physical: Vec<GuestPhysicalSegment>) -> Self {
        let mut segments = Vec::with_capacity(physical.len());
        let mut backings: Vec<GuestBacking> = Vec::new();
        let mut start = 0;
        for segment in physical {
            let backing = backings
                .iter()
                .position(|backing| backing.shares_storage_with(segment.backing()))
                .unwrap_or_else(|| {
                    backings.push(segment.backing().clone());
                    backings.len() - 1
                });
            let end = start + segment.size() as usize;
            segments.push(IndexedSegment {
                start,
                end,
                backing,
                offset: segment.offset(),
            });
            start = end;
        }
        Self {
            cpu,
            segments,
            backings,
        }
    }
    fn publish(
        &self,
        data: &[u8],
        spans: &[OutputSpan],
        groups: &mut Vec<Vec<PhysicalSpan>>,
    ) -> Result<(), GuestMemoryError> {
        groups.resize_with(groups.len().max(self.backings.len()), Vec::new);
        for spans in groups.iter_mut() {
            spans.clear();
        }
        self.append(spans, groups);
        let result = self
            .backings
            .iter()
            .zip(groups.iter())
            .try_for_each(|(backing, spans)| {
                if spans.is_empty() {
                    return Ok(());
                }
                backing.write_spans_iter(
                    spans
                        .iter()
                        .map(|span| (span.offset, &data[span.source..span.source + span.size])),
                )
            });
        for spans in groups.iter_mut() {
            spans.clear();
        }
        result
    }
    fn append(&self, spans: &[OutputSpan], groups: &mut [Vec<PhysicalSpan>]) {
        for span in spans {
            let mut index = self
                .segments
                .partition_point(|segment| segment.end <= span.offset);
            let end = span.offset + span.size;
            while let Some(segment) = self.segments.get(index) {
                if segment.start >= end {
                    break;
                }
                let from = segment.start.max(span.offset);
                let to = segment.end.min(end);
                if from < to {
                    let source = span.source + from - span.offset;
                    groups[segment.backing].push(PhysicalSpan {
                        offset: segment.offset + (from - segment.start) as u64,
                        source,
                        size: to - from,
                    });
                }
                index += 1;
            }
        }
    }
}
struct OutputWriter {
    memory: DeviceMemory,
    address: u64,
    direct: Option<DirectOutput>,
}
impl OutputWriter {
    fn read_initial_impl(&self, data: &mut [u8]) -> Result<(), MemoryFault> {
        if let Some(direct) = &self.direct {
            for segment in &direct.segments {
                direct.backings[segment.backing]
                    .read(segment.offset, &mut data[segment.start..segment.end])
                    .map_err(|_| MemoryFault {
                        address: self.address + segment.start as u64,
                        size: (segment.end - segment.start) as u64,
                    })?;
            }
            Ok(())
        } else {
            self.memory.read_span(self.address, data)
        }
    }
}
impl jinnxd_nvdec::AcquiredWriter for OutputWriter {
    fn direct(&self) -> bool {
        self.direct.is_some()
    }
    fn read_initial(&self, data: &mut [u8]) -> bool {
        match self.read_initial_impl(data) {
            Ok(()) => true,
            Err(error) => {
                self.memory
                    .output
                    .lock()
                    .unwrap()
                    .fault
                    .get_or_insert(error);
                false
            }
        }
    }
    fn write_batch(&self, data: &[u8], spans: &[OutputSpan]) {
        let Some(direct) = &self.direct else {
            for span in spans {
                self.write(span.offset, &data[span.source..span.source + span.size]);
            }
            return;
        };
        // Backing copies do not invoke tracking callbacks. One fault admission
        // covers the plane, without holding this lock during acquisition.
        let mut state = self.memory.output.lock().unwrap();
        if state.fault.is_some() {
            return;
        }
        let fault = MemoryFault {
            address: self.address,
            size: data.len() as u64,
        };
        if direct.publish(data, spans, &mut state.spans).is_err() {
            state.fault.get_or_insert(fault);
            return;
        }
        drop(state);
        let start = spans.iter().map(|span| span.offset).min().unwrap_or(0);
        let end = spans
            .iter()
            .map(|span| span.offset + span.size)
            .max()
            .unwrap_or(0);
        if end > start
            && self
                .memory
                .process
                .device_view()
                .landed(direct.cpu + start as u64, (end - start) as u64)
                .is_err()
        {
            self.memory
                .output
                .lock()
                .unwrap()
                .fault
                .get_or_insert(fault);
        }
    }
    fn write(&self, start: usize, data: &[u8]) {
        if self.direct.is_some() {
            self.write_batch(
                data,
                &[OutputSpan {
                    offset: start,
                    source: 0,
                    size: data.len(),
                }],
            );
        } else {
            // Staging disposes through the current SMMU, even after a fault.
            if let Err(error) = self.memory.write(self.address + start as u64, data) {
                self.memory
                    .output
                    .lock()
                    .unwrap()
                    .fault
                    .get_or_insert(error);
            }
        }
    }
}
impl jinnxd_vic::DeviceMemory for DeviceMemory {
    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
        Self::read_span(self, address, data)
    }
    fn write(&mut self, address: u64, data: &[u8]) -> Result<(), MemoryFault> {
        Self::write(self, address, data)
    }
}
impl jinnxd_nvdec::DeviceMemory for DeviceMemory {
    fn acquire_output(
        &self,
        address: u64,
        size: usize,
    ) -> Result<jinnxd_nvdec::WritableRegion, jinnxd_nvdec::NvdecError> {
        if self.output.lock().unwrap().fault.is_some() {
            return jinnxd_nvdec::WritableRegion::acquire(self, address, size);
        }
        match self.capture_output(address, size) {
            Ok(writer) => {
                jinnxd_nvdec::WritableRegion::from_output(address, size, Box::new(writer))
            }
            Err(error) => {
                self.output.lock().unwrap().fault.get_or_insert(error);
                jinnxd_nvdec::WritableRegion::acquire(self, address, size)
            }
        }
    }
    fn acquire_writable(
        &self,
        address: u64,
        data: &mut [u8],
    ) -> Option<Box<dyn jinnxd_nvdec::AcquiredWriter>> {
        if self.output.lock().unwrap().fault.is_some() {
            data.fill(0);
            return None;
        }
        match self.acquire(address, data) {
            Ok(writer) => Some(Box::new(writer)),
            Err(error) => {
                self.output.lock().unwrap().fault.get_or_insert(error);
                data.fill(0);
                None
            }
        }
    }
    fn read(&self, address: u64, data: &mut [u8]) {
        if self.output.lock().unwrap().fault.is_some() {
            data.fill(0);
            return;
        }
        if let Err(error) = Self::read_span(self, address, data) {
            self.output.lock().unwrap().fault.get_or_insert(error);
        }
    }
    fn write(&mut self, address: u64, data: &[u8]) {
        if self.output.lock().unwrap().fault.is_some() {
            return;
        }
        if let Err(error) = Self::write(self, address, data) {
            self.output.lock().unwrap().fault.get_or_insert(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_memory::{GuestAddressSpace, PAGE_SIZE};

    #[test]
    fn plane_batches_group_retained_backings_and_keep_alias_order() {
        let p = PAGE_SIZE as usize;
        let first = GuestBacking::new(p).unwrap();
        let second = GuestBacking::new(p).unwrap();
        first.write(0, &vec![0xa7; p]).unwrap();
        second.write(0, &vec![0xa7; p]).unwrap();
        let mut space = GuestAddressSpace::new(first.clone(), 32).unwrap();
        space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        space
            .map_backing(2 * PAGE_SIZE, second.clone(), 0, PAGE_SIZE)
            .unwrap();
        space.map(3 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        let output = DirectOutput::new(
            PAGE_SIZE,
            space
                .physical_segments(PAGE_SIZE, 3 * PAGE_SIZE)
                .unwrap()
                .collect(),
        );
        let replacement = GuestBacking::new(p).unwrap();
        space
            .map_backing(PAGE_SIZE, replacement.clone(), 0, PAGE_SIZE)
            .unwrap();
        let data = [1, 2, 3, 4, 5, 6];
        let spans = [
            OutputSpan {
                offset: 0,
                source: 0,
                size: 3,
            },
            OutputSpan {
                offset: 2 * p + 1,
                source: 3,
                size: 2,
            },
            OutputSpan {
                offset: p - 1,
                source: 4,
                size: 2,
            },
        ];
        let mut groups = vec![Vec::new(), Vec::new()];
        output.append(&spans, &mut groups);
        assert_eq!(groups.iter().map(Vec::len).collect::<Vec<_>>(), [3, 1]);
        assert_eq!(
            output.backings.len(),
            2,
            "two backing admissions for three segments"
        );
        output.publish(&data, &spans, &mut groups).unwrap();
        assert!(groups.iter().all(Vec::is_empty));
        let capacities = groups.iter().map(Vec::capacity).collect::<Vec<_>>();
        output.publish(&data, &spans, &mut groups).unwrap();
        assert_eq!(
            groups.iter().map(Vec::capacity).collect::<Vec<_>>(),
            capacities
        );
        let mut bytes = vec![0; p];
        first.read(0, &mut bytes).unwrap();
        assert_eq!(&bytes[..3], [1, 4, 5]);
        assert!(bytes[3..p - 1].iter().all(|&byte| byte == 0xa7));
        assert_eq!(bytes[p - 1], 5);
        second.read(0, &mut bytes).unwrap();
        assert_eq!(bytes[0], 6);
        assert!(bytes[1..].iter().all(|&byte| byte == 0xa7));
        replacement.read(0, &mut bytes).unwrap();
        assert!(bytes.iter().all(|&byte| byte == 0));
    }
    #[test]
    fn failed_staged_read_disposes_only_admitted_staging() {
        use jinnxd_memory::GuestMemory;
        use jinnxd_nvdec::DeviceMemory as _;
        let receiver = receiver_fixture::Receiver::new();
        let first = receiver.heap;
        receiver
            .memory
            .write(first, &vec![0xa7; PAGE_SIZE as usize])
            .unwrap();
        let memory = DeviceMemory::new(receiver.memory.clone());
        memory.map(first, PAGE_SIZE, PAGE_SIZE);
        // The page's first byte is mapped, but the complete raw span crosses
        // the heap boundary. Noncontiguous CPU addresses select staging.
        memory.map(first + 0x200000 - 16, 2 * PAGE_SIZE, PAGE_SIZE);
        let mut failed = memory
            .acquire_output(PAGE_SIZE, 2 * PAGE_SIZE as usize)
            .unwrap();
        failed.bytes_mut()[0] = 1;
        drop(failed);
        assert!(memory.check().is_err());
        let mut byte = [0];
        receiver.memory.read(first, &mut byte).unwrap();
        assert_eq!(byte, [0xa7]);

        memory.map(first + 2 * PAGE_SIZE, 2 * PAGE_SIZE, PAGE_SIZE);
        let mut acquired = memory
            .acquire_output(PAGE_SIZE, 2 * PAGE_SIZE as usize)
            .unwrap();
        acquired.bytes_mut()[0] = 2;
        memory.map(first + 0x200000 - 16, 3 * PAGE_SIZE, PAGE_SIZE);
        jinnxd_nvdec::DeviceMemory::read(&memory, 3 * PAGE_SIZE, &mut vec![0; PAGE_SIZE as usize]);
        drop(acquired);
        assert!(memory.check().is_err());
        receiver.memory.read(first, &mut byte).unwrap();
        assert_eq!(
            byte,
            [2],
            "an earlier admitted staged owner still disposes after a later fault"
        );
    }
    #[test]
    fn surface_batches_reuse_backing_descriptors_at_1080p() {
        use jinnxd_kernel::SvcCall;
        let mut receiver = receiver_fixture::Receiver::new();
        assert_eq!(
            {
                let _callback = receiver.thread.enter_callback();
                receiver
                    .thread
                    .call(SvcCall::SetHeapSize { size: 0x400000 })
            }
            .unwrap()
            .result,
            0
        );
        let mut memory = DeviceMemory::new(receiver.memory.clone());
        memory.map(receiver.heap, 0, 0x400000);
        let surface = jinnxd_nvdec::NvdecSurface::vp9(1920, 1080).unwrap();
        let mut scratch = jinnxd_nvdec::SurfaceWriteScratch::default();
        jinnxd_nvdec::write_surface_with_scratch(&mut memory, &surface, 0, 0x2000, &mut scratch)
            .unwrap();
        memory.check().unwrap();
        let capacity = memory.output.lock().unwrap().spans[0].capacity();
        jinnxd_nvdec::write_surface_with_scratch(&mut memory, &surface, 0, 0x2000, &mut scratch)
            .unwrap();
        memory.check().unwrap();
        let state = memory.output.lock().unwrap();
        assert_eq!(state.spans.len(), 1);
        assert!(state.spans[0].is_empty());
        assert_eq!(state.spans[0].capacity(), capacity);
        println!(
            "1920x1080: retained backing descriptors {} bytes ({} entries)",
            capacity * std::mem::size_of::<PhysicalSpan>(),
            capacity
        );
    }
}
