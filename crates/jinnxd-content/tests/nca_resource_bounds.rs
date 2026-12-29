use jinnxd_content::nca::*;
use sha2::{Digest, Sha256};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    rc::Rc,
};

struct MeasuredAllocator;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static FAIL_ABOVE: Cell<usize> = const { Cell::new(usize::MAX) };
}
fn record(size: usize) -> bool {
    if !TRACK.try_with(Cell::get).unwrap_or(false) {
        return true;
    }
    ALLOCATED.with(|c| c.set(c.get() + size));
    LARGEST.with(|c| c.set(c.get().max(size)));
    FAIL_ABOVE.with(|c| size <= c.get())
}
// The wrapper changes only allocation admission/measurement, never pointer ownership.
unsafe impl GlobalAlloc for MeasuredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if record(layout.size()) {
            unsafe { System.alloc(layout) }
        } else {
            std::ptr::null_mut()
        }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if record(layout.size()) {
            unsafe { System.alloc_zeroed(layout) }
        } else {
            std::ptr::null_mut()
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if record(size) {
            unsafe { System.realloc(p, layout, size) }
        } else {
            std::ptr::null_mut()
        }
    }
}
#[global_allocator]
static ALLOCATOR: MeasuredAllocator = MeasuredAllocator;
fn measure<T>(fail_above: usize, f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOCATED.with(|c| c.set(0));
    LARGEST.with(|c| c.set(0));
    FAIL_ABOVE.with(|c| c.set(fail_above));
    TRACK.with(|c| c.set(true));
    let result = f();
    TRACK.with(|c| c.set(false));
    (result, ALLOCATED.with(Cell::get), LARGEST.with(Cell::get))
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
struct VirtualArchive {
    header: [u8; 0xc00],
    ranges: Vec<Range<u64>>,
    patterns: Vec<[u8; 32]>,
    position: u64,
    len: u64,
    stats: Rc<Cell<(u64, usize)>>,
}
impl Read for VirtualArchive {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        // Fail any payload-wide read, including an accidental whole-image allocation.
        if dst.len() > 1 << 20 {
            return Err(io::Error::other("virtual read exceeds work budget"));
        }
        let (total, max) = self.stats.get();
        self.stats
            .set((total + dst.len() as u64, max.max(dst.len())));
        let count = dst
            .len()
            .min(self.len.saturating_sub(self.position) as usize);
        for (i, byte) in dst[..count].iter_mut().enumerate() {
            let at = self.position + i as u64;
            *byte = if at < 0xc00 {
                self.header[at as usize]
            } else if let Some(level) = self.ranges.iter().position(|range| range.contains(&at)) {
                self.patterns[level][((at - self.ranges[level].start) % 32) as usize]
            } else {
                0
            };
        }
        self.position += count as u64;
        Ok(count)
    }
}
impl Seek for VirtualArchive {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = match from {
            SeekFrom::Start(v) => v,
            SeekFrom::End(v) => (self.len as i64 + v) as u64,
            SeekFrom::Current(v) => (self.position as i64 + v) as u64,
        };
        Ok(self.position)
    }
}
fn virtual_archive(ivfc: bool) -> VirtualArchive {
    let block = if ivfc { 4096 } else { 1 << 20 };
    let mut sizes = vec![8u64 << 30];
    if ivfc {
        while *sizes.last().unwrap() > block as u64 {
            sizes.push(sizes.last().unwrap().div_ceil(block as u64) * 32);
        }
    } else {
        sizes.push(sizes[0] / block as u64 * 32);
    }
    sizes.reverse();
    let mut patterns = vec![[0; 32]; sizes.len()];
    let mut bytes = vec![0; block];
    for i in (0..patterns.len() - 1).rev() {
        for chunk in bytes.chunks_exact_mut(32) {
            chunk.copy_from_slice(&patterns[i + 1]);
        }
        patterns[i] = Sha256::digest(&bytes).into();
    }
    let mut header = [0; 0xc00];
    header[0x200..0x204].copy_from_slice(b"NCA3");
    put32(&mut header, 0x240, 6);
    put32(
        &mut header,
        0x400,
        if ivfc { 0x03000002 } else { 0x02010002 },
    );
    header[0x404] = 1;
    let mut ranges = Vec::new();
    let mut offset = 0xc00;
    for (i, &size) in sizes.iter().enumerate() {
        ranges.push(offset..offset + size);
        let at = if ivfc { 0x418 + i * 24 } else { 0x430 + i * 16 };
        put64(&mut header, at, offset - 0xc00);
        put64(&mut header, at + 8, size);
        if ivfc {
            put32(&mut header, at + 16, 12);
        }
        offset += size.div_ceil(512) * 512;
    }
    let root_at = if ivfc {
        header[0x408..0x40c].copy_from_slice(b"IVFC");
        put32(&mut header, 0x40c, 0x20000);
        put32(&mut header, 0x410, 32);
        put32(&mut header, 0x414, (sizes.len() + 1) as u32);
        0x4c8
    } else {
        put32(&mut header, 0x428, block as u32);
        put32(&mut header, 0x42c, 2);
        0x408
    };
    let mut master_input = vec![0; if ivfc { block } else { sizes[0] as usize }];
    for chunk in master_input.chunks_exact_mut(32) {
        chunk.copy_from_slice(&patterns[0]);
    }
    header[root_at..root_at + 32].copy_from_slice(&Sha256::digest(master_input));
    put64(&mut header, 0x208, offset);
    put32(&mut header, 0x244, (offset / 512) as u32);
    let digest = Sha256::digest(&header[0x400..0x600]);
    header[0x280..0x2a0].copy_from_slice(&digest);
    VirtualArchive {
        header,
        ranges,
        patterns,
        position: 0,
        len: offset,
        stats: Rc::new(Cell::new((0, 0))),
    }
}
#[test]
fn eight_gib_sources_read_near_end_with_bounded_work() {
    for ivfc in [false, true] {
        let source = virtual_archive(ivfc);
        let stats = source.stats.clone();
        let limits = NcaLimits {
            max_working_bytes: 2 << 20,
            ..NcaLimits::default()
        };
        let (reader, allocated, largest) = measure(2 << 20, || {
            NcaArchive::open(source, NcaEncoding::Decrypted, None, limits)
                .unwrap()
                .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        });
        let mut reader = reader.unwrap();
        assert!(allocated < limits.max_working_bytes);
        assert!(largest <= limits.max_integrity_block_bytes);
        assert_eq!(stats.get().0, if ivfc { 0xc00 } else { 0xc00 + 262144 });
        let mut byte = [0xcc];
        reader.seek(SeekFrom::Start((8 << 30) - 1)).unwrap();
        let (result, allocated, _) = measure(0, || reader.read_exact(&mut byte));
        result.unwrap();
        assert_eq!(byte, [0]);
        assert_eq!(allocated, 0);
        assert!(stats.get().0 < 2 << 20);
        assert!(stats.get().1 <= 1 << 20);
    }
}
#[test]
fn allocation_errors_and_limits_precede_reservation() {
    let source = virtual_archive(false);
    let stats = source.stats.clone();
    let nca = NcaArchive::open(source, NcaEncoding::Decrypted, None, NcaLimits::default()).unwrap();
    let before = stats.get();
    let (result, _, _) = measure(512, || {
        nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
    });
    assert!(matches!(result, Err(NcaError::AllocationFailed)));
    assert_eq!(stats.get(), before);
    for limits in [
        NcaLimits {
            max_hash_table_bytes: 32,
            ..NcaLimits::default()
        },
        NcaLimits {
            max_working_bytes: 65536,
            ..NcaLimits::default()
        },
        NcaLimits {
            max_integrity_block_bytes: 512,
            ..NcaLimits::default()
        },
    ] {
        let source = virtual_archive(false);
        let stats = source.stats.clone();
        let nca = NcaArchive::open(source, NcaEncoding::Decrypted, None, limits).unwrap();
        let before = stats.get();
        let (result, allocated, _) = measure(0, || {
            nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        });
        assert!(matches!(result, Err(NcaError::ResourceLimit)));
        assert_eq!(allocated, 0);
        assert_eq!(stats.get(), before);
    }
}
#[test]
fn malformed_shifts_and_overflow_precede_allocations() {
    for (at, value) in [
        (0x428, 63u64),
        (0x428, u32::MAX as u64),
        (0x418, u64::MAX),
        (0x420, i64::MAX as u64),
    ] {
        let mut source = virtual_archive(true);
        put64(&mut source.header, at, value);
        let digest = Sha256::digest(&source.header[0x400..0x600]);
        source.header[0x280..0x2a0].copy_from_slice(&digest);
        let stats = source.stats.clone();
        let nca =
            NcaArchive::open(source, NcaEncoding::Decrypted, None, NcaLimits::default()).unwrap();
        let before = stats.get();
        let (result, allocated, _) = measure(0, || {
            nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked)
        });
        assert!(matches!(result, Err(NcaError::InvalidLayout)));
        assert_eq!(allocated, 0);
        assert_eq!(stats.get(), before);
    }
}

#[test]
fn large_stream_requests_clip_without_allocating() {
    for ivfc in [false, true] {
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let source = virtual_archive(ivfc);
            let stats = source.stats.clone();
            let mut reader =
                NcaArchive::open(source, NcaEncoding::Decrypted, None, NcaLimits::default())
                    .unwrap()
                    .open_section(0, NcaSectionKeys::None, policy)
                    .unwrap();
            let mut output = vec![0xcc; 2 << 20];
            let before = stats.get().0;
            let (result, allocated, _) = measure(0, || {
                reader.seek(SeekFrom::End(-513)).unwrap();
                reader.read(&mut output)
            });
            let count = result.unwrap();
            assert_eq!(count, 513);
            assert!(output[..count].iter().all(|&byte| byte == 0));
            assert!(output[count..].iter().all(|&byte| byte == 0xcc));
            assert_eq!(allocated, 0);
            assert!(stats.get().0 - before < 2 << 20);
            assert_eq!(
                reader.stream_position().unwrap(),
                (8 << 30) - 513 + count as u64
            );
        }
    }
}

#[test]
fn acquired_reads_reuse_decoded_blocks_without_allocation() {
    use jinnxd_content::read_into::{ReadBuffer, ReadInto, ReadTarget};
    struct Output {
        bytes: Vec<u8>,
        written: usize,
    }
    impl ReadTarget for Output {
        fn len(&self) -> usize {
            self.bytes.len()
        }
        fn read(&self, _: usize, _: &mut [u8]) -> io::Result<()> {
            panic!("NCA read snapshotted output")
        }
        fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()> {
            self.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
            self.written += bytes.len();
            Ok(())
        }
        fn fill(&mut self, offset: usize, length: usize, value: u8) -> io::Result<()> {
            self.bytes[offset..offset + length].fill(value);
            self.written += length;
            Ok(())
        }
        fn read_file(&mut self, _: usize, _: usize, _: &mut std::fs::File) -> io::Result<usize> {
            panic!("NCA decoded output unexpectedly read a host file")
        }
    }
    for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
        let mut reader = NcaArchive::open(
            virtual_archive(true),
            NcaEncoding::Decrypted,
            None,
            NcaLimits::default(),
        )
        .unwrap()
        .open_section(0, NcaSectionKeys::None, policy)
        .unwrap();
        let mut output = Output {
            bytes: vec![0xcc; 513],
            written: 0,
        };
        reader.seek(SeekFrom::End(-513)).unwrap();
        let (result, allocated, _) =
            measure(0, || reader.read_exact_into(ReadBuffer::new(&mut output)));
        result.unwrap();
        assert_eq!(allocated, 0);
        assert_eq!(output.written, 513);
        assert!(output.bytes.iter().all(|&byte| byte == 0));
    }
}
