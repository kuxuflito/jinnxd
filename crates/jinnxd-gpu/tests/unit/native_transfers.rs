#[path = "../common/mod.rs"]
mod common;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::command::Flow;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance, gal::ThreadedRenderer};
use std::sync::Arc;
/// The DMA class of a decoded command buffer; the other classes ignore
/// their methods.
struct DmaWrites<F>(F);
impl<F: FnMut(u32, u32)> ChannelClasses for DmaWrites<F> {
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        if engine == Engine::Dma {
            (self.0)(byte_offset, value);
        }
        Ok(())
    }
    fn call_macro(&mut self, _: MacroCall) -> Result<(), ChannelError> {
        Ok(())
    }
    fn load_inline_data(&mut self, _: Engine, _: CommandWords<'_>) -> Result<(), ChannelError> {
        Ok(())
    }
    fn constant_buffer_update(&mut self, _: CommandWords<'_>) -> Result<(), ChannelError> {
        Ok(())
    }
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        Ok(())
    }
}
impl<F: FnMut(u32, u32)> StreamClasses for DmaWrites<F> {
    fn write_fifo(&mut self, byte_offset: u32, value: u32) -> Result<Flow, ChannelError> {
        self.write(Engine::Fifo, byte_offset, value)
            .map(|()| Flow::Continue)
    }
}
#[derive(Default)]
struct Ordering {
    sequence: u32,
    semaphores: Vec<(u64, u64, crate::report_semaphore::Structure)>,
}
impl TransferOrdering for Ordering {
    fn prepare_dma(&mut self) -> Result<(), TransferError> {
        Ok(())
    }
    fn advance_sequence(&mut self) {
        self.sequence += 1;
    }
    fn release_semaphore(&mut self, release: crate::TransferRelease) -> Result<(), TransferError> {
        self.semaphores
            .push((release.address, release.payload, release.structure));
        Ok(())
    }
}
fn fixture(
    test: impl FnOnce(
        &jinnxd_kernel::RetainedProcessMemory,
        u64,
        &mut GpuAddressSpace,
        &mut test_support::Resources,
        &ThreadedRenderer,
    ),
) {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let (process, cpu) = common::process(4);
    let memory = process.retained_owner();
    let mut resources =
        test_support::Resources::new(native.take_producer(), memory.clone()).unwrap();
    let mut maps = GpuAddressSpace::new(
        resources
            .address_space()
            .lock()
            .unwrap()
            .physical()
            .unwrap()
            .clone(),
        crate::GpuArchitecture::Maxwell,
    );
    maps.map(PAGE_SIZE, cpu, PAGE_SIZE * 4, MappingKind::PITCH)
        .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(PAGE_SIZE, cpu, PAGE_SIZE * 4, MappingKind::PITCH)
        .unwrap();
    test(&memory, cpu, &mut maps, &mut resources, &native.renderer);
    drop((resources, memory, process, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
#[test]
#[ignore = "requires headless Vulkan"]
fn decoded_dma_copy_and_inline_upload_observe_remapping() {
    fixture(|memory, cpu, maps, resources, renderer| {
        memory
            .cpu_view()
            .write(cpu, &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        let mut ordering = Ordering::default();
        let mut dma = DmaEngine::new(crate::GpuArchitecture::Maxwell);
        let mut inline = InlineEngine::new(crate::GpuArchitecture::Maxwell);
        let words = [
            (1u32 << 29) | (4 << 13) | (8 << 16) | 0x100,
            0,
            PAGE_SIZE as u32,
            0,
            2 * PAGE_SIZE as u32,
            0,
            0,
            8,
            1,
            (4 << 29) | (4 << 13) | 0xc0,
        ];
        let mut dma_writes = DmaWrites(|byte_offset, value| {
            let mut sink = NativeTransferSink {
                memory,
                maps,
                buffers: &mut resources.buffers,
                gal: &mut resources.renderer_resources.gal,
                textures: &mut resources.textures,
                sync: &resources.channel.sync,
                ordering: &mut ordering,
                fast_2d_copy: true,
            };
            dma.write(byte_offset, value, &mut sink).unwrap();
        });
        CommandStream::new(crate::GpuArchitecture::Maxwell)
            .process(0x9000, words[..].into(), 0, &mut dma_writes)
            .unwrap();
        let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
            .unwrap()
            .unwrap();
        renderer.wait_sync(sync).unwrap();
        let reader = memory.clone();
        let copied = std::thread::spawn(move || {
            let mut bytes = [0; 8];
            reader.cpu_view().read(cpu + PAGE_SIZE, &mut bytes).unwrap();
            bytes
        })
        .join()
        .unwrap();
        assert_eq!(copied, [1, 2, 3, 4, 5, 6, 7, 8]);
        maps.unmap(PAGE_SIZE, PAGE_SIZE).unwrap();
        maps.map(
            PAGE_SIZE,
            cpu + 2 * PAGE_SIZE,
            PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
        {
            let mut sink = NativeTransferSink {
                memory,
                maps,
                buffers: &mut resources.buffers,
                gal: &mut resources.renderer_resources.gal,
                textures: &mut resources.textures,
                sync: &resources.channel.sync,
                ordering: &mut ordering,
                fast_2d_copy: true,
            };
            for (offset, value) in [
                (0x180, 4),
                (0x184, 1),
                (0x18c, PAGE_SIZE as u32),
                (0x1b0, 1),
            ] {
                inline.write(offset, value, &mut sink).unwrap();
            }
            inline.load([0xaabbccdd][..].into(), &mut sink).unwrap();
        }
        let mut bytes = [0; 4];
        memory
            .cpu_view()
            .read(cpu + 2 * PAGE_SIZE, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0xdd, 0xcc, 0xbb, 0xaa]);
        assert_eq!(ordering.sequence, 1);

        // Exercise the router's detached map bridge and shared-register launch.
        resources.bind_new_channel(Arc::new(std::sync::Mutex::new(std::mem::take(maps))));
        let live_maps = resources.address_space();
        let sync = resources.textures.context().sync.sync_number();
        let context = NativeTransferContext::new(true);
        let mut state = [0; 12];
        state[0] = 4;
        state[1] = 1;
        state[3] = PAGE_SIZE as u32;
        context.inline_launch(&mut inline, &state, 1).unwrap();
        context
            .with_sink(&mut resources.view(), &mut ordering, |sink| {
                assert!(
                    live_maps.try_lock().is_ok(),
                    "tracked effects hold the live map lock"
                );
                let mut previous = [0; 4];
                sink.read_untracked(PAGE_SIZE, &mut previous)?;
                assert_eq!(previous, [0xdd, 0xcc, 0xbb, 0xaa]);
                inline.load([0x10203040][..].into(), sink)
            })
            .unwrap();
        assert_eq!(ordering.sequence, 2);
        assert_eq!(resources.textures.context().sync.sync_number(), sync);
        memory
            .cpu_view()
            .read(cpu + 2 * PAGE_SIZE, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0x40, 0x30, 0x20, 0x10]);
    });
}
