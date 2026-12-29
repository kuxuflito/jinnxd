use super::*;
use crate::{
    HostSyncFlags, InlineEngine, MappingKind, NativeTransferSink, TransferError, TransferOrdering,
};
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance};

#[path = "../../../tests/common/mod.rs"]
mod common;
#[path = "../../../tests/common/gal.rs"]
mod gal;

const GPU: u64 = 0x10_0000;
/// Big pages, the granularity at which guest GPU mappings split.
const BIG: u64 = 0x1_0000;
/// A second mapping whose two big pages are the CPU big pages 1 and 0, in
/// that order.
const SPLIT: u64 = 0x20_0000;
const PAGES: u64 = 2 * BIG / PAGE_SIZE;

struct Fixture {
    resources: crate::test_support::Resources,
    cpu: u64,
    native: gal::Native,
    _memory: common::ProcessMemory,
    _instance: Arc<Instance>,
}
impl Fixture {
    fn new() -> Self {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(PAGES);
        let resources =
            crate::test_support::Resources::new(native.take_producer(), memory.retained_owner())
                .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(GPU, cpu, PAGES * PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(SPLIT, cpu + BIG, BIG, MappingKind::PITCH)
            .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(SPLIT + BIG, cpu, BIG, MappingKind::PITCH)
            .unwrap();
        Self {
            resources,
            cpu,
            native,
            _memory: memory,
            _instance: instance,
        }
    }

    fn cache(&self) -> &BufferCache {
        &self.resources.buffers
    }

    fn cache_mut(&mut self) -> &mut BufferCache {
        &mut self.resources.buffers
    }

    /// Creates the buffer of `size` bytes at `page` of the first mapping.
    fn create(&mut self, page: u64, size: u64) -> MultiRange {
        let maps = self.resources.read_view();
        self.resources
            .buffers
            .translate_and_create_buffer(
                &mut self.resources.renderer_resources.gal,
                &maps,
                GPU + page * PAGE_SIZE,
                size,
                BufferStage::default(),
                None,
            )
            .unwrap()
    }

    /// The buffer data of `range` as the next draw binds it.
    fn host_data(&mut self, range: &MultiRange) -> Vec<u8> {
        self.resources
            .sequence
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let range = self
            .resources
            .buffers
            .get_buffer_range(
                &mut self.resources.renderer_resources.gal,
                range,
                BufferStage::default(),
                false,
            )
            .unwrap();
        let mut bytes = vec![0; range.size as usize];
        self.native
            .renderer
            .get_buffer_data(&range.buffer, range.offset as u64, &mut bytes)
            .unwrap();
        bytes
    }

    fn selected_data(&mut self, range: &MultiRange, selection: &mut BufferSelection) -> Vec<u8> {
        self.resources
            .sequence
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.resources
            .buffers
            .synchronize_selected_buffer_range(
                &mut self.resources.renderer_resources.gal,
                range,
                Some(selection),
            )
            .unwrap();
        let range = self
            .resources
            .buffers
            .get_selected_buffer_range(
                &mut self.resources.renderer_resources.gal,
                range,
                BufferStage::VERTEX_BUFFER,
                false,
                Some(selection),
            )
            .unwrap();
        let mut bytes = vec![0; range.size as usize];
        self.native
            .renderer
            .get_buffer_data(&range.buffer, range.offset as u64, &mut bytes)
            .unwrap();
        bytes
    }

    /// A GPU write of `value` to every word of `range`, as a shader store.
    fn gpu_write(&mut self, range: &MultiRange, value: u32) {
        let range = self
            .resources
            .buffers
            .get_buffer_range(
                &mut self.resources.renderer_resources.gal,
                range,
                BufferStage::storage(false, true),
                true,
            )
            .unwrap();
        self.native
            .renderer
            .pipeline()
            .clear_buffer(range, value)
            .unwrap();
    }

    fn publish(&mut self) {
        let sync = self
            .resources
            .publish_host_sync(HostSyncFlags::FORCE)
            .unwrap()
            .unwrap();
        self.native.renderer.wait_sync(sync).unwrap();
    }

    /// A guest CPU read on a thread of its own, as guest threads are.
    fn read(&self, address: u64, size: usize) -> Vec<u8> {
        read_on_thread(self.resources.memory.clone(), address, size)
    }
}

fn read_on_thread(
    memory: jinnxd_kernel::RetainedProcessMemory,
    address: u64,
    size: usize,
) -> Vec<u8> {
    std::thread::spawn(move || {
        let mut bytes = vec![0; size];
        memory.cpu_view().read(address, &mut bytes).unwrap();
        bytes
    })
    .join()
    .unwrap()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

/// The channel's sequence, which the inline engine advances.
struct Ordering {
    sequence: Arc<std::sync::atomic::AtomicI32>,
}
impl TransferOrdering for Ordering {
    fn prepare_dma(&mut self) -> Result<(), TransferError> {
        Ok(())
    }
    fn advance_sequence(&mut self) {
        self.sequence
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    fn release_semaphore(&mut self, _: crate::TransferRelease) -> Result<(), TransferError> {
        Ok(())
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn inline_upload_reaches_a_cached_buffer() {
    let mut f = Fixture::new();
    let initial = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &initial)
        .unwrap();
    let range = f.create(0, 12);
    assert_eq!(f.host_data(&range), initial);

    let maps = f.resources.read_view();
    let mut ordering = Ordering {
        sequence: f.resources.sequence.clone(),
    };
    let mut inline = InlineEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = NativeTransferSink {
        memory: &f.resources.channel.memory,
        maps: &maps,
        buffers: &mut f.resources.buffers,
        gal: &mut f.resources.renderer_resources.gal,
        textures: &mut f.resources.textures,
        sync: &f.resources.channel.sync,
        ordering: &mut ordering,
        fast_2d_copy: true,
    };
    for (offset, value) in [(0x180, 4), (0x184, 1), (0x18c, GPU as u32 + 4), (0x1b0, 1)] {
        inline.write(offset, value, &mut sink).unwrap();
    }
    inline.load([0xaabbccdd][..].into(), &mut sink).unwrap();
    assert_eq!(
        f.host_data(&range),
        [1, 2, 3, 4, 0xdd, 0xcc, 0xbb, 0xaa, 9, 10, 11, 12]
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_write_to_a_buffer_reaches_a_cpu_read() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[7; 64])
        .unwrap();
    let range = f.create(0, 64);
    let written = MultiRange::new(range.base_address() + 16, 16);
    f.gpu_write(&written, 0x0102_0304);
    f.publish();
    let bytes = f.read(f.cpu, 64);
    assert_eq!(bytes[..16], [7; 16]);
    assert_eq!(words(&bytes[16..32]), [0x0102_0304; 4]);
    assert_eq!(bytes[32..], [7; 32]);
}

/// CPU reads stay correct when a read of one page flushes its neighbours:
/// pages the GPU wrote before the last sync read that data, and a page the GPU
/// wrote again in the current sync reads the newer data once that sync is
/// published.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_flush_neighbours_from_earlier_syncs() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[7; 3 * PAGE_SIZE as usize])
        .unwrap();
    let range = f.create(0, 3 * PAGE_SIZE);
    f.gpu_write(&range, 0x0a0a_0a0a);
    f.publish();
    f.gpu_write(
        &MultiRange::new(range.base_address() + PAGE_SIZE, PAGE_SIZE),
        0x0b0b_0b0b,
    );
    assert_eq!(words(&f.read(f.cpu, 16)), [0x0a0a_0a0a; 4]);
    assert_eq!(words(&f.read(f.cpu + 2 * PAGE_SIZE, 16)), [0x0a0a_0a0a; 4]);
    // Consume the reached page's action while its current-sync data cannot
    // flush; publication must arm the page again.
    f.read(f.cpu + PAGE_SIZE, 16);
    f.publish();
    assert_eq!(words(&f.read(f.cpu + PAGE_SIZE, 16)), [0x0b0b_0b0b; 4]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_retain_gpu_writes_across_syncs_and_growth() {
    let mut f = Fixture::new();
    let range = f.create(0, 3 * PAGE_SIZE);
    f.gpu_write(&range, 0x0a0a_0a0a);
    f.publish();
    let first_page = MultiRange::new(range.base_address(), PAGE_SIZE);
    for value in [0x0b0b_0b0b, 0x0c0c_0c0c] {
        f.gpu_write(&first_page, value);
        f.publish();
    }
    f.create(0, 4 * PAGE_SIZE);
    f.publish();
    assert_eq!(words(&f.read(f.cpu, 16)), [0x0c0c_0c0c; 4]);
    for page in [1, 2] {
        assert_eq!(
            words(&f.read(f.cpu + page * PAGE_SIZE, 16)),
            [0x0a0a_0a0a; 4]
        );
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_writes_racing_growth_do_not_revive_gpu_ownership() {
    let mut f = Fixture::new();
    for index in 0..PAGES / 2 {
        let page = 2 * index;
        let address = f.cpu + page * PAGE_SIZE;
        f.resources
            .memory
            .cpu_view()
            .write(address, &[7; 128])
            .unwrap();
        let small = f.create(page, 64);
        f.gpu_write(&small, 0x1111_1111);
        f.publish();
        let start = Arc::new(std::sync::Barrier::new(2));
        let writer = {
            let memory = f.resources.memory.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                let mut bytes = [0; 64];
                memory.cpu_view().read(address, &mut bytes).unwrap();
                assert_eq!(words(&bytes), [0x1111_1111; 16]);
                memory.cpu_view().write(address, &[9; 64]).unwrap();
            })
        };
        start.wait();
        f.create(page, 2 * PAGE_SIZE);
        writer.join().unwrap();
        f.publish();
        let bytes = f.read(address, 128);
        assert_eq!(bytes[..64], [9; 64], "growth lost CPU bytes at page {page}");
        assert_eq!(
            bytes[64..],
            [7; 64],
            "growth changed adjacent bytes at page {page}"
        );
    }
}

/// A counter report into a page the GPU wrote flushes that page under the
/// buffer's modified-range lock and then marks the flushed range in the
/// tracker; an inline load into the same page clears part of those ranges
/// through the buffer's precise action. Run against each other, they must
/// both finish, no flush may overwrite a loaded word, and guest memory and
/// the buffer must hold the GPU, report and last inline bytes.
#[test]
#[ignore = "requires headless Vulkan"]
fn counter_reports_racing_inline_loads_finish() {
    const ROUNDS: u32 = 64;
    const REPORT: u64 = 0x100;
    const INLINE: u64 = 4;
    let (finished, finish) = std::sync::mpsc::channel();
    let race = std::thread::spawn(move || {
        let mut f = Fixture::new();
        let range = f.create(0, PAGE_SIZE);
        let memory = f.resources.memory.clone();
        let mut inline = InlineEngine::new(crate::GpuArchitecture::Maxwell);
        let mut ordering = Ordering {
            sequence: f.resources.sequence.clone(),
        };
        for round in 1..=ROUNDS {
            f.gpu_write(&range, round);
            f.publish();
            let reporter = {
                let space = f.resources.read_view();
                let memory = memory.clone();
                std::thread::spawn(move || {
                    space
                        .write_if(&memory.device_view(), GPU + REPORT, &[0xee; 8], || true)
                        .unwrap()
                })
            };
            let maps = f.resources.read_view();
            let mut sink = NativeTransferSink {
                memory: &f.resources.channel.memory,
                maps: &maps,
                buffers: &mut f.resources.buffers,
                gal: &mut f.resources.renderer_resources.gal,
                textures: &mut f.resources.textures,
                sync: &f.resources.channel.sync,
                ordering: &mut ordering,
                fast_2d_copy: true,
            };
            for (offset, value) in [(0x180, 4), (0x184, 1), (0x18c, (GPU + INLINE) as u32)] {
                inline.write(offset, value, &mut sink).unwrap();
            }
            let mut loaded = round << 16;
            loop {
                loaded += 1;
                inline.write(0x1b0, 1, &mut sink).unwrap();
                inline.load([loaded][..].into(), &mut sink).unwrap();
                let mut word = [0; 4];
                memory
                    .device_view()
                    .read_untracked(f.cpu + INLINE, &mut word)
                    .unwrap();
                assert_eq!(u32::from_le_bytes(word), loaded, "round {round}");
                if reporter.is_finished() {
                    break;
                }
            }
            assert!(reporter.join().unwrap());
            let mut expected = vec![round; PAGE_SIZE as usize / 4];
            expected[INLINE as usize / 4] = loaded;
            expected[REPORT as usize / 4..][..2].fill(0xeeee_eeee);
            assert_eq!(words(&f.read(f.cpu, PAGE_SIZE as usize)), expected);
            assert_eq!(words(&f.host_data(&range)), expected, "round {round}");
        }
        finished.send(()).unwrap();
    });
    match finish.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => race.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("a counter report and an inline load deadlocked")
        }
    }
}

/// A buffer extended past its end is replaced by a grown one: lookups in the
/// old and the added range return the replacement, which holds the old data.
#[test]
#[ignore = "requires headless Vulkan"]
fn lookups_return_the_buffer_that_replaced_a_grown_one() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[5; 64])
        .unwrap();
    let range = f.create(0, 64);
    let first = Arc::clone(f.cache().find_existing_buffer(f.cpu, 64).unwrap());
    f.create(0, PAGE_SIZE + 64);
    let grown = Arc::clone(f.cache().find_existing_buffer(f.cpu, 64).unwrap());
    assert!(!Arc::ptr_eq(&first, &grown));
    assert!(Arc::ptr_eq(
        &grown,
        f.cache()
            .find_existing_buffer(f.cpu + PAGE_SIZE, 64)
            .unwrap()
    ));
    f.publish();
    assert_eq!(f.host_data(&range), [5; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn retained_binding_tracks_insertions_merges_and_guest_writes() {
    let mut f = Fixture::new();
    let mut selection = BufferSelection::default();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu + 2 * PAGE_SIZE, &[5; 64])
        .unwrap();
    let range = f.create(2, 64);
    assert_eq!(f.selected_data(&range, &mut selection), [5; 64]);
    f.create(0, 64);
    assert_eq!(f.selected_data(&range, &mut selection), [5; 64]);
    f.create(1, 64);
    assert_eq!(f.selected_data(&range, &mut selection), [5; 64]);
    // Growing across all three owners removes them and publishes their merged replacement.
    f.create(0, 2 * PAGE_SIZE + 64);
    f.publish();
    assert_eq!(f.selected_data(&range, &mut selection), [5; 64]);
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu + 2 * PAGE_SIZE, &[9; 64])
        .unwrap();
    assert_eq!(f.selected_data(&range, &mut selection), [9; 64]);
    assert_eq!(f.selected_data(&range, &mut selection), [9; 64]);
    let first = MultiRange::new(f.cpu, 64);
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[3; 64])
        .unwrap();
    assert_eq!(f.selected_data(&first, &mut selection), [3; 64]);
    assert_eq!(f.selected_data(&range, &mut selection), [9; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_write_through_a_multi_range_buffer_reaches_both_pages() {
    let mut f = Fixture::new();
    let maps = f.resources.read_view();
    let range = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SPLIT,
            2 * BIG,
            BufferStage::default(),
        )
        .unwrap();
    assert_eq!(range.count(), 2);
    f.gpu_write(&range, 0x5555_aaaa);
    f.publish();
    assert_eq!(words(&f.read(f.cpu + 2 * BIG - 8, 8)), [0x5555_aaaa; 2]);
    assert_eq!(words(&f.read(f.cpu, 8)), [0x5555_aaaa; 2]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn copyback_retries_callbacks_and_keeps_reentrant_writes() {
    const WRITES: [(u64, u8); 5] = [(8, 17), (32, 34), (48, 51), (BIG + 8, 68), (BIG + 32, 85)];
    let mut f = Fixture::new();
    let physical_range = f.create(0, 2 * BIG);
    f.gpu_write(&physical_range, 0);
    let physical = Arc::clone(f.cache().find_existing_buffer(f.cpu, 2 * BIG).unwrap());
    let range = MultiRange::from_ranges(vec![
        MemoryRange::new(f.cpu + BIG, BIG),
        MemoryRange::new(f.cpu, BIG),
    ]);
    let buffer = Arc::new(MultiRangeBuffer::new(f.cache().context.clone(), range).unwrap());
    buffer.add_physical_dependency(&BufferOwner::shared(&physical), f.cpu + BIG, 0, BIG);
    buffer.add_physical_dependency(&BufferOwner::shared(&physical), f.cpu, BIG, BIG);
    for (address, value) in WRITES {
        let selected = buffer
            .get_range(&MultiRange::new(f.cpu + address, 8))
            .unwrap();
        f.native
            .renderer
            .pipeline()
            .clear_buffer(selected, u32::from_ne_bytes([value; 4]))
            .unwrap();
    }
    f.publish();
    buffer.add_modified_region(
        &MultiRange::from_ranges(vec![
            MemoryRange::new(f.cpu + 8, 8),
            MemoryRange::new(f.cpu + 32, 8),
            MemoryRange::new(f.cpu + BIG + 8, 8),
        ]),
        1,
    );
    let copy = |address, size| -> Result<(), BufferCacheError> {
        f.native.renderer.pipeline().copy_buffer(
            buffer.get_range(&MultiRange::new(address, size))?,
            physical.get_range(address, size, false),
        )?;
        Ok(())
    };
    let mut visited = Vec::new();
    let result = buffer.consume_modified_region(f.cpu, 64, |address, size| {
        visited.push(address - f.cpu);
        if address == f.cpu + 32 {
            return Err(BufferCacheErrorKind::InvalidRange.into());
        }
        buffer.add_modified_region(&MultiRange::new(f.cpu + 48, 8), 2);
        buffer.consume_modified_region(f.cpu + BIG + 8, 8, |address, size| {
            buffer.add_modified_region(&MultiRange::new(f.cpu + BIG + 32, 8), 3);
            copy(address, size)
        })?;
        copy(address, size)
    });
    assert!(
        matches!(result.map_err(|error| error.0), Err(kind) if matches!(*kind, BufferCacheErrorKind::InvalidRange))
    );
    assert_eq!(visited, [8, 32]);

    physical.copy_from_dependant_virtual_buffers().unwrap();
    f.publish();
    let bytes = f.host_data(&physical_range);
    for (address, value) in WRITES {
        assert_eq!(&bytes[address as usize..address as usize + 8], [value; 8]);
    }
    buffer
        .consume_modified_region(f.cpu, 2 * BIG, |_, _| {
            panic!("successful copyback must consume its modified region")
        })
        .unwrap();
    assert_eq!(f.read(f.cpu + 32, 8), [34; 8]);
    buffer.dispose().unwrap();
}

#[test]
#[ignore = "requires headless Vulkan"]
fn split_ranges_follow_contiguous_fallback_after_remap() {
    let mut f = Fixture::new();
    let view = f.resources.memory.cpu_view();
    view.write(f.cpu, &vec![7; 2 * PAGE_SIZE as usize]).unwrap();
    view.write(f.cpu + 4 * PAGE_SIZE, &vec![9; 2 * PAGE_SIZE as usize])
        .unwrap();
    {
        let address_space = f.resources.address_space();
        let mut maps = address_space.lock().unwrap();
        maps.map(SPLIT, f.cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        maps.map(
            SPLIT + PAGE_SIZE,
            f.cpu + 3 * PAGE_SIZE,
            PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
    }
    let maps = f.resources.read_view();
    let range = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SPLIT,
            2 * PAGE_SIZE,
            BufferStage::default(),
        )
        .unwrap();
    assert_eq!(f.host_data(&range), vec![7; 2 * PAGE_SIZE as usize]);
    f.resources
        .address_space()
        .lock()
        .unwrap()
        .map(SPLIT, f.cpu + 4 * PAGE_SIZE, PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let remapped = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SPLIT,
            2 * PAGE_SIZE,
            BufferStage::default(),
        )
        .unwrap();
    assert_eq!(f.host_data(&remapped), vec![9; 2 * PAGE_SIZE as usize]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn buffers_are_released_with_the_cache() {
    let mut f = Fixture::new();
    let range = f.create(0, 2 * PAGE_SIZE);
    let maps = f.resources.read_view();
    let multi = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SPLIT,
            2 * BIG,
            BufferStage::default(),
        )
        .unwrap();
    // A GPU write registers sync actions and pre-flush state on the buffer.
    f.gpu_write(&range, 1);
    f.gpu_write(&multi, 2);
    f.publish();
    let buffer = Arc::downgrade(
        f.cache()
            .find_existing_buffer(range.base_address(), range.size())
            .unwrap(),
    );
    let multi_buffer = Arc::downgrade(&f.cache().find_multi_range_overlaps(&multi)[0]);
    let shared = Arc::downgrade(f.cache().shared());
    let Fixture {
        resources,
        native,
        _memory: memory,
        ..
    } = f;
    drop((maps, resources, native));
    assert!(shared.upgrade().is_none(), "the cache outlives its owner");
    assert!(buffer.upgrade().is_none(), "a buffer outlives the cache");
    assert!(
        multi_buffer.upgrade().is_none(),
        "a multi-range buffer outlives the cache"
    );
    drop(memory);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_racing_gpu_writes_see_whole_writes() {
    const WRITES: u32 = 64;
    let mut f = Fixture::new();
    let range = f.create(0, 256);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = {
        let memory = f.resources.memory.clone();
        let done = done.clone();
        let address = f.cpu;
        std::thread::spawn(move || {
            let mut last = 0;
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let mut bytes = [0; 256];
                memory.cpu_view().read(address, &mut bytes).unwrap();
                let words = words(&bytes);
                assert!(
                    words.iter().all(|&word| word == words[0]),
                    "a CPU read saw a partial GPU write: {words:?}"
                );
                assert!(words[0] >= last, "a CPU read went back in time");
                last = words[0];
            }
        })
    };
    for value in 1..=WRITES {
        f.gpu_write(&range, value);
        f.publish();
    }
    done.store(true, std::sync::atomic::Ordering::Release);
    reader.join().unwrap();
    assert_eq!(words(&f.read(f.cpu, 256)), [WRITES; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn an_unmap_on_another_thread_drops_unflushed_gpu_writes() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[7; 64])
        .unwrap();
    let range = f.create(0, 64);
    f.gpu_write(&range, 9);
    let space = f.resources.address_space();
    std::thread::spawn(move || space.lock().unwrap().unmap(GPU, PAGE_SIZE).unwrap())
        .join()
        .unwrap();
    f.publish();
    assert_eq!(f.read(f.cpu, 64), [7; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn unmaps_racing_gpu_writes_and_cpu_flushes_finish() {
    const WRITES: u32 = 64;
    let mut f = Fixture::new();
    let range = f.create(0, 256);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let remapper = {
        let space = f.resources.address_space();
        let done = done.clone();
        let cpu = f.cpu;
        std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let mut space = space.lock().unwrap();
                space.unmap(GPU, PAGE_SIZE).unwrap();
                space.map(GPU, cpu, PAGE_SIZE, MappingKind::PITCH).unwrap();
            }
        })
    };
    let reader = {
        let memory = f.resources.memory.clone();
        let done = done.clone();
        let address = f.cpu;
        std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let mut bytes = [0; 256];
                memory.cpu_view().read(address, &mut bytes).unwrap();
            }
        })
    };
    for value in 1..=WRITES {
        f.gpu_write(&range, value);
        f.publish();
    }
    done.store(true, std::sync::atomic::Ordering::Release);
    remapper.join().unwrap();
    reader.join().unwrap();
    f.gpu_write(&range, WRITES + 1);
    f.publish();
    assert_eq!(words(&f.read(f.cpu, 256)), [WRITES + 1; 64]);
}

/// A buffer merged into a larger one before the sync of its GPU write: the
/// larger buffer inherits the modified range, and the CPU read flushes it
/// through the migration from the old buffer.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_gpu_write_merged_before_its_sync_reaches_a_cpu_read() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[7; 64])
        .unwrap();
    let small = f.create(0, 64);
    f.gpu_write(&MultiRange::new(small.base_address() + 16, 16), 0x0102_0304);
    let large = f.create(0, 2 * PAGE_SIZE);
    assert_eq!(large.base_address(), small.base_address());
    f.publish();
    let bytes = f.read(f.cpu, 64);
    assert_eq!(bytes[..16], [7; 16]);
    assert_eq!(words(&bytes[16..32]), [0x0102_0304; 4]);
    assert_eq!(bytes[32..], [7; 32]);
}

/// A process that exits with a GPU write not yet synced leaves the buffer's
/// sync action with the GPU context; the next sync of another process skips
/// it, as the buffer was disposed with its process.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_later_sync_skips_the_actions_of_a_disposed_process() {
    let mut f = Fixture::new();
    let range = f.create(0, 64);
    f.gpu_write(&range, 1);
    let (memory, _) = common::process(1);
    let (runtime, _) = crate::GpuRuntime::new();
    let maps =
        runtime.create_address_space(&memory.retained_owner(), crate::GpuArchitecture::Maxwell);
    f.resources.unregister();
    let mut other = crate::test_support::Resources::with_runtime(
        f.resources.renderer_resources.gal,
        memory.retained_owner(),
        maps,
        runtime,
        f.resources.channel.sync.clone(),
    )
    .unwrap();
    let sync = other
        .publish_host_sync(HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    f.native.renderer.wait_sync(sync).unwrap();
    // Process retirement leaves the renderer able to run commands.
    let sync = other
        .publish_host_sync(HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    f.native.renderer.wait_sync(sync).unwrap();
    drop((other, memory));
}

/// Retiring process caches deletes their renderer buffers even while other
/// owners retain the caches.
#[test]
#[ignore = "requires headless Vulkan"]
fn retiring_processes_deletes_their_cached_buffers() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(PAGES);
    let owner = memory.retained_owner();
    let (runtime, queue) = crate::GpuRuntime::new();
    let space = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
    space
        .lock()
        .unwrap()
        .map(GPU, cpu, PAGES * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    {
        let mut resources = crate::test_support::Resources::with_runtime(
            native.take_producer(),
            owner.clone(),
            space,
            runtime.clone(),
            std::rc::Rc::default(),
        )
        .unwrap();
        let maps = resources.read_view();
        let range = resources
            .buffers
            .translate_and_create_buffer(
                &mut resources.renderer_resources.gal,
                &maps,
                GPU,
                64,
                BufferStage::default(),
                None,
            )
            .unwrap();
        let handle = resources
            .buffers
            .get_buffer_range(
                &mut resources.renderer_resources.gal,
                &range,
                BufferStage::default(),
                false,
            )
            .unwrap()
            .buffer;
        native
            .renderer
            .get_buffer_data(&handle, 0, &mut [0; 64])
            .unwrap();
        let mut executor = crate::NativeEngineExecutor::new_with_settings(
            queue,
            resources.renderer_resources.gal,
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap();
        executor.render_scale(owner.clone()).unwrap();
        let (front, mut back) = executor.split();
        front.retire();
        assert!(back.wait_for_retirement());
        back.retire().unwrap();
        assert!(
            native
                .renderer
                .get_buffer_data(&handle, 0, &mut [0; 64])
                .is_err()
        );
    }
    drop((native, memory));
}

/// Enables backing changes regardless of the headless device's memory type.
/// Set before the first buffer, which reads it at creation.
fn swapping_fixture() -> Fixture {
    let mut f = Fixture::new();
    Arc::get_mut(&mut f.cache_mut().context)
        .expect("no buffer holds the context yet")
        .can_swap = true;
    f
}

/// GPU writes from a storage store, until the buffer prefers device memory
/// and queues its backing change for the next sync.
fn queue_backing_change(f: &mut Fixture, range: &MultiRange, value: u32) {
    for _ in 0..50 {
        f.gpu_write(range, value);
    }
}

/// A flushed page of a device-memory buffer is copied to host memory ahead
/// of each sync, until enough copies pass without another flush of it. A
/// page that left the copies is flushed from the buffer, not from its last
/// copy.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_page_that_left_the_pre_flush_copies_flushes_the_buffer() {
    let mut f = swapping_fixture();
    let range = f.create(0, BIG);
    queue_backing_change(&mut f, &range, 1);
    f.publish();
    let buffer = Arc::clone(f.cache().find_existing_buffer(f.cpu, BIG).unwrap());
    let device_memory = buffer.handle();
    // The read requests every page, so the next syncs copy them.
    assert_eq!(words(&f.read(f.cpu, BIG as usize))[..4], [1; 4]);
    // The first sync after the read starts the copies, the threshold's
    // worth follow, and at the last write the pages leave them.
    let writes = 2 + crate::buffers::pre_flush::DEACTIVATE_COPY_THRESHOLD as u32;
    for value in 2..2 + writes {
        f.gpu_write(&range, value);
        f.publish();
    }
    // A buffer this small with a flush moves to host memory at its fiftieth
    // write and has no copies there: a threshold that large needs a larger
    // buffer here.
    assert!(
        buffer.handle() == device_memory,
        "the buffer left device memory before its pages left the copies"
    );
    let read = words(&f.read(f.cpu, BIG as usize));
    assert!(
        read.iter().all(|&word| word == 1 + writes),
        "a page holds {}, an earlier write",
        read.iter().find(|&&word| word != 1 + writes).unwrap()
    );
}

/// A sync pre-action replaces the backing handle, invalidates channel
/// bindings and recreates the multi-range buffer with the written data.
#[test]
#[ignore = "requires headless Vulkan"]
fn pre_action_backing_changes_recreate_multi_range_buffers() {
    let mut f = swapping_fixture();
    let modified = f.cache().buffers_modified();
    let maps = f.resources.read_view();
    let multi = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SPLIT,
            2 * BIG,
            BufferStage::default(),
        )
        .unwrap();
    assert_eq!(multi.count(), 2);
    let physical = MultiRange::new(f.cpu, BIG);
    let buffer = Arc::clone(f.cache().find_existing_buffer(f.cpu, BIG).unwrap());
    let old_handle = buffer.handle();
    let old_multi = Arc::clone(&f.cache().find_multi_range_overlaps(&multi)[0]);
    queue_backing_change(&mut f, &physical, 0x1234_5678);
    assert_eq!(f.cache().buffers_modified(), modified);

    f.publish();
    assert!(buffer.handle() != old_handle, "the backing did not change");
    assert_eq!(f.cache().buffers_modified(), modified + 1);
    let overlaps = f.cache().find_multi_range_overlaps(&multi);
    assert_eq!(overlaps.len(), 1);
    assert!(!Arc::ptr_eq(&overlaps[0], &old_multi));
    assert!(overlaps[0].range().contains(&multi));
    // The second part of the multi-range buffer is the physical buffer at
    // the CPU address.
    let data = f.host_data(&multi);
    assert_eq!(words(&data[BIG as usize..])[..4], [0x1234_5678; 4]);
}

/// Recreating a multi-range buffer can merge one of its physical buffers,
/// and that merge recreates multi-range buffers over its own range. Each
/// call recreates only its own overlaps, and every one exists afterwards.
#[test]
#[ignore = "requires headless Vulkan"]
fn reentrant_merge_recreates_every_buffer() {
    /// A big page from the second CPU page on, then the first CPU page.
    const SHIFTED: u64 = 0x30_0000;
    let mut f = Fixture::new();
    {
        let space = f.resources.address_space();
        let mut maps = space.lock().unwrap();
        maps.map(SHIFTED, f.cpu + PAGE_SIZE, BIG, MappingKind::PITCH)
            .unwrap();
        maps.map(SHIFTED + BIG, f.cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
    }
    let maps = f.resources.read_view();
    let multi = f
        .resources
        .buffers
        .translate_and_create_multi_buffers(
            &mut f.resources.renderer_resources.gal,
            &maps,
            SHIFTED,
            BIG + PAGE_SIZE,
            BufferStage::default(),
        )
        .unwrap();
    assert_eq!(multi.count(), 2);
    // The first part's buffer ends a page after the first big page; the
    // multi-range buffer covers both sparse-aligned big pages.
    assert_eq!(
        f.cache()
            .find_existing_buffer(f.cpu, PAGE_SIZE)
            .unwrap()
            .size(),
        BIG + PAGE_SIZE
    );
    let old = Arc::clone(&f.cache().find_multi_range_overlaps(&multi)[0]);
    // Recreating over the first big page creates the multi-range buffer
    // again, which grows the part's buffer to both big pages; that merge
    // recreates the multi-range buffers over both big pages, nested.
    let cpu = f.cpu;
    f.resources
        .buffers
        .recreate_multi_range_buffers(&mut f.resources.renderer_resources.gal, cpu, BIG)
        .unwrap();
    assert_eq!(
        f.cache()
            .find_existing_buffer(f.cpu, PAGE_SIZE)
            .unwrap()
            .size(),
        2 * BIG
    );
    let overlaps = f.cache().find_multi_range_overlaps(&multi);
    assert_eq!(overlaps.len(), 1);
    assert!(!Arc::ptr_eq(&overlaps[0], &old));
    assert_eq!(overlaps[0].range(), old.range());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn precise_writes_survive_sequence_skips_and_unrelated_queries() {
    for size in [PAGE_SIZE, 2 * PAGE_SIZE] {
        let mut f = Fixture::new();
        let full = f.create(0, size);
        assert_eq!(f.host_data(&full), vec![0; size as usize]);
        let sequence = f
            .resources
            .sequence
            .load(std::sync::atomic::Ordering::Acquire);
        for value in 1..=4 {
            f.cache()
                .resource_writer()
                .write_tracked_resource(f.cpu, &[value; 16], None)
                .unwrap();
            let nonoverlap = MultiRange::new(f.cpu + size - 16, 16);
            f.resources
                .buffers
                .get_buffer_range(
                    &mut f.resources.renderer_resources.gal,
                    &nonoverlap,
                    BufferStage::default(),
                    false,
                )
                .unwrap();
            let range = f
                .resources
                .buffers
                .get_buffer_range(
                    &mut f.resources.renderer_resources.gal,
                    &full,
                    BufferStage::default(),
                    false,
                )
                .unwrap();
            let mut bytes = [0; 16];
            f.native
                .renderer
                .get_buffer_data(&range.buffer, range.offset as u64, &mut bytes)
                .unwrap();
            assert_eq!(bytes, [value; 16]);
            assert_eq!(
                f.resources
                    .sequence
                    .load(std::sync::atomic::Ordering::Acquire),
                sequence
            );
        }
    }
}

/// A buffer whose backing changed is merged into a larger one before the
/// change's sync completes, so the larger buffer's migration reaches the
/// backing-change migration. Once that sync completes, the old backing is
/// deleted while the merge's migration is still pending; a CPU read of a GPU
/// write from before the change must flush from the new backing.
#[test]
#[ignore = "requires headless Vulkan"]
fn read_through_merge_after_completed_backing_change() {
    let mut f = swapping_fixture();
    let buffer = f.create(0, 2 * PAGE_SIZE);
    let first_page = MultiRange::new(buffer.base_address(), PAGE_SIZE);
    f.gpu_write(&first_page, 0x0102_0304);
    f.publish();
    let second_page = MultiRange::new(buffer.base_address() + PAGE_SIZE, PAGE_SIZE);
    queue_backing_change(&mut f, &second_page, 0x0506_0708);
    let old_handle = f.cache().find_existing_buffer(f.cpu, 64).unwrap().handle();
    let backing_change = f
        .resources
        .publish_host_sync(HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    let changed = f.cache().find_existing_buffer(f.cpu, 64).unwrap().handle();
    assert!(changed != old_handle, "the backing did not change");
    f.create(0, 3 * PAGE_SIZE);
    f.native.renderer.wait_sync(backing_change).unwrap();
    // This sync disposes the completed backing-change migration, deleting
    // the old backing, and keeps the merge's migration until it completes.
    f.publish();
    assert_eq!(words(&f.read(f.cpu, 16)), [0x0102_0304; 4]);
}
