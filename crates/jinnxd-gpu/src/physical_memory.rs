use crate::{GpuAddressSpace, image::TextureCacheShared, memory::UnmapEventArgs};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_vulkan::compute::ProgramCompileTicket;
use std::sync::{Arc, Mutex};

/// Shared memory and cache state for one process's GPU address spaces.
///
/// The caches need the renderer, which the GPU thread owns, so they are
/// created by the GPU thread when it first serves the process. Until then an
/// unmap has no cached object to notify. The GPU thread keeps the buffer
/// and texture caches itself; this holds the parts other threads use.
pub(crate) struct PhysicalMemory {
    memory: RetainedProcessMemory,
    caches: Mutex<Option<PhysicalCaches>>,
}

#[derive(Clone)]
pub(crate) struct PhysicalCaches {
    pub buffer_cache: Arc<crate::buffers::BufferCacheShared>,
    pub texture_cache: Arc<TextureCacheShared>,
}

/// Process programs indexed by stage addresses and guest code, pending disk
/// saves, and captured code and resources. The GPU thread owns these alongside
/// the process's buffer cache.
#[derive(Default)]
pub(crate) struct ShaderPrograms {
    pub(crate) graphics: crate::GraphicsPrograms,
    pub(crate) compute: crate::compute::ComputePrograms,
    /// The watches of the guest code that both tables' entries were
    /// compared with.
    pub(crate) code_watches: crate::code_watch::CodeWatches,
    pub(crate) graphics_shader_cache: crate::ShaderCacheHashTable,
    pub(crate) compute_shader_cache: crate::compute::ComputeShaderCacheHashTable,
    pub(crate) to_save: ProgramSaveQueue,
    pub(crate) snapshots: crate::shader_capture::ShaderSnapshotCache,
    /// Supplies prepared programs on a cache miss and records translation state.
    pub(crate) prewarmer: Option<Arc<crate::shader_prewarm::Prewarmer>>,
    /// Prepared-program uses and draw translations reported by prewarm logging.
    pub(crate) served_prepared: usize,
    pub(crate) draw_translations: usize,
}
impl ShaderPrograms {
    /// Adds programs loaded from the process's shader cache to its hash tables.
    pub(crate) fn new(
        prewarmer: Option<Arc<crate::shader_prewarm::Prewarmer>>,
        loaded: Vec<crate::shader_session::LoadedProgram>,
    ) -> Result<Self, crate::ThreedError> {
        let mut programs = Self {
            prewarmer,
            ..Default::default()
        };
        for program in loaded {
            if program.is_compute() {
                programs
                    .compute_shader_cache
                    .add(program.ticket, &program.source)?;
            } else {
                programs
                    .graphics_shader_cache
                    .add(program.ticket, &program.source);
            }
        }
        Ok(programs)
    }
    /// Attempts pending program saves without waiting for native compilation.
    pub(crate) fn process_shader_cache_queue(&mut self) {
        self.to_save.drain();
    }
}

/// Programs translated by the GPU thread, in creation order, pending disk saves.
#[derive(Default)]
pub(crate) struct ProgramSaveQueue(std::collections::VecDeque<ProgramCompileTicket>);
impl ProgramSaveQueue {
    pub(crate) fn enqueue(&mut self, program: ProgramCompileTicket) {
        self.0.push_back(program);
    }
    /// Stops at the first program that cannot yet be saved, without waiting.
    fn drain(&mut self) {
        while let Some(program) = self.0.front() {
            if !program.try_save() {
                break;
            }
            self.0.pop_front();
        }
    }
}

impl PhysicalMemory {
    pub(crate) fn new(memory: RetainedProcessMemory) -> Arc<Self> {
        Arc::new(Self {
            memory,
            caches: Mutex::new(None),
        })
    }

    pub(crate) fn memory(&self) -> &RetainedProcessMemory {
        &self.memory
    }

    /// Installs the process caches, which the GPU thread creates once.
    pub(crate) fn set_caches(&self, caches: PhysicalCaches) {
        let previous = self.caches.lock().unwrap().replace(caches);
        assert!(
            previous.is_none(),
            "a process's caches are created once, by the GPU thread serving it"
        );
    }

    fn caches(&self) -> Option<PhysicalCaches> {
        self.caches.lock().unwrap().clone()
    }

    pub(crate) fn queue_prune(&self) {
        if let Some(caches) = self.caches() {
            caches.buffer_cache.queue_prune();
        }
    }

    /// Notifies the texture cache, then the buffer cache, before requesting
    /// buffer-cache pruning.
    pub(crate) fn memory_unmapped(&self, sender: &GpuAddressSpace, e: &mut UnmapEventArgs) {
        if let Some(caches) = self.caches() {
            caches.texture_cache.memory_unmapped(sender, e);
            caches.buffer_cache.memory_unmapped(sender, e);
            caches.buffer_cache.queue_prune();
        }
    }

    /// Releases the buffer cache's host resources even when channels or address
    /// spaces retain the shared cache. The GPU thread disposes its texture
    /// cache separately.
    pub(crate) fn dispose(&self) {
        // The cache is disposed after the lock, as its disposal calls the
        // renderer.
        let caches = self.caches.lock().unwrap().take();
        if let Some(caches) = caches {
            caches.buffer_cache.dispose();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MappingKind;
    use jinnxd_memory::PAGE_SIZE;
    use std::time::{Duration, Instant};

    mod common {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
    }

    #[test]
    fn retained_ranges_reject_remaps_during_cache_callbacks() {
        let (memory, cpu) = common::process(2);
        let physical = PhysicalMemory::new(memory.retained_owner());
        let mut maps = GpuAddressSpace::new(physical.clone(), crate::GpuArchitecture::Maxwell);
        maps.map(PAGE_SIZE, cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        let live = maps.read_view();
        let before = live.buffer_mapping_generation().unwrap();
        let (_, range) = live.cached_buffer_range(PAGE_SIZE, PAGE_SIZE).unwrap();
        assert_eq!(range.base_address(), cpu);

        // The mapper waits inside the real pre-publication cache callback.
        let callbacks = physical.caches.lock().unwrap();
        let writer = std::thread::spawn(move || {
            maps.map(PAGE_SIZE, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind::PITCH)
                .unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while live.buffer_mapping_generation().is_some() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let during = live.buffer_mapping_generation();
        let during_address = live.translate(PAGE_SIZE).unwrap();
        drop(callbacks);
        writer.join().unwrap();

        assert_eq!(during, None);
        assert_eq!(during_address, cpu);
        assert_ne!(live.buffer_mapping_generation(), Some(before));
        let (_, range) = live.cached_buffer_range(PAGE_SIZE, PAGE_SIZE).unwrap();
        assert_eq!(range.base_address(), cpu + PAGE_SIZE);
    }

    #[test]
    fn interrupted_mapping_disables_retained_range_reuse() {
        let (memory, cpu) = common::process(2);
        let physical = PhysicalMemory::new(memory.retained_owner());
        let mut maps = GpuAddressSpace::new(physical.clone(), crate::GpuArchitecture::Maxwell);
        maps.map(PAGE_SIZE, cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        let live = maps.read_view();
        assert!(live.buffer_mapping_generation().is_some());

        // A failed cache callback interrupts publication before page-table writes.
        let cache_owner = physical.clone();
        assert!(
            std::thread::spawn(move || {
                let _caches = cache_owner.caches.lock().unwrap();
                panic!("cache callback interrupted");
            })
            .join()
            .is_err()
        );
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            maps.map(PAGE_SIZE, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind::PITCH)
                .unwrap();
        }));
        assert!(interrupted.is_err());
        assert_eq!(live.buffer_mapping_generation(), None);
        assert_eq!(live.translate(PAGE_SIZE).unwrap(), cpu);

        physical.caches.clear_poison();
        maps.map(PAGE_SIZE, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        assert_eq!(live.translate(PAGE_SIZE).unwrap(), cpu + PAGE_SIZE);
        assert_eq!(live.buffer_mapping_generation(), None);
    }
}
