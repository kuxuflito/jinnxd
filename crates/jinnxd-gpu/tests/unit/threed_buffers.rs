#[path = "../common/mod.rs"]
mod common;
#[path = "../common/gal.rs"]
mod gal;
use crate::threed_buffers::OrdinaryBuffers;
use crate::*;
use jinnxd_memory::PAGE_SIZE;
use jinnxd_vulkan::{Device, Instance};

const GPU: u64 = 0x10_0000;
const STRIDE: u32 = 16;

/// The engine state the buffer updates read, changed as the engine's
/// register writes change it.
struct DrawState {
    engine: ThreedEngine,
    registers: RegisterState,
    vertex_buffer_generation: u64,
    index_buffer_generation: u64,
    buffer_draw: BufferDrawState,
}
impl DrawState {
    fn new() -> Self {
        Self::of(crate::GpuArchitecture::Maxwell)
    }
    fn of(architecture: crate::GpuArchitecture) -> Self {
        let engine = ThreedEngine::new_initialized(architecture);
        Self {
            registers: engine.registers().clone(),
            engine,
            vertex_buffer_generation: 0,
            index_buffer_generation: 0,
            buffer_draw: BufferDrawState::default(),
        }
    }
    fn snapshot(&self) -> ThreedSnapshot<'_> {
        ThreedSnapshot {
            registers: &self.registers,
            vertex_buffer_generation: self.vertex_buffer_generation,
            index_buffer_generation: self.index_buffer_generation,
            buffer_draw: self.buffer_draw,
            ..self.engine.snapshot()
        }
    }
}

fn bind_vertex_buffer(state: &mut DrawState, address: u64) {
    let end = address + PAGE_SIZE - 1;
    for (offset, value) in [
        (0x1c00, STRIDE | 1 << 12),
        (0x1c04, (address >> 32) as u32),
        (0x1c08, address as u32),
        (0x1f00, (end >> 32) as u32),
        (0x1f04, end as u32),
    ] {
        state.registers.write(offset, value).unwrap();
    }
    state.vertex_buffer_generation += 1;
}

fn bind_index_buffer(state: &mut DrawState, address: u64) {
    for (offset, value) in [
        (0x17c8, (address >> 32) as u32),
        (0x17cc, address as u32),
        (0x17d8, 1),
    ] {
        state.registers.write(offset, value).unwrap();
    }
    state.index_buffer_generation += 1;
}

fn set_draw(state: &mut DrawState, indexed: bool) {
    state.buffer_draw = BufferDrawState {
        indexed,
        index_count: if indexed { 3 } else { 0 },
        vertex_count: 3,
        ..Default::default()
    };
}

/// The draw checks, the vertex buffer update and the index buffer update,
/// as a draw runs them; returns whether the buffers changed.
fn update(
    buffers: &mut OrdinaryBuffers,
    cache: &mut BufferCache,
    gal: &mut jinnxd_vulkan::gal::GalProducer,
    maps: &GpuAddressSpace,
    state: &DrawState,
) -> (bool, bool) {
    let state = state.snapshot();
    buffers.force_draw_changes(&state).unwrap();
    (
        buffers
            .update_vertices(cache, gal, maps, &state, state.buffer_draw)
            .unwrap(),
        buffers.update_index(cache, gal, maps, &state).unwrap(),
    )
}

/// The CPU addresses of the first vertex buffer and the index buffer.
fn selected(buffers: &mut OrdinaryBuffers) -> (u64, u64) {
    (
        buffers.vertices()[0]
            .as_ref()
            .unwrap()
            .bounds
            .range
            .sub_range(0)
            .address,
        buffers.index().unwrap().bounds.range.sub_range(0).address,
    )
}

/// Vertex and index buffer changes reach the selection in place, and only
/// when their state changed; a draw without indices keeps the index buffer.
#[test]
#[ignore = "requires headless Vulkan"]
fn buffer_state_changes_reach_the_selection() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(4);
    let mut resources =
        test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(GPU, cpu, 4 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let maps = resources.read_view();
    let cache = &mut resources.buffers;
    let gal = &mut resources.renderer_resources.gal;
    let mut state = DrawState::new();
    let mut buffers = OrdinaryBuffers::default();

    bind_vertex_buffer(&mut state, GPU);
    bind_index_buffer(&mut state, GPU + PAGE_SIZE);
    set_draw(&mut state, true);
    assert_eq!(
        update(&mut buffers, cache, gal, &maps, &state),
        (true, true)
    );
    assert_eq!(selected(&mut buffers), (cpu, cpu + PAGE_SIZE));
    assert_eq!(
        update(&mut buffers, cache, gal, &maps, &state),
        (false, false)
    );

    bind_vertex_buffer(&mut state, GPU + 2 * PAGE_SIZE);
    bind_index_buffer(&mut state, GPU + 3 * PAGE_SIZE);
    set_draw(&mut state, false);
    assert_eq!(
        update(&mut buffers, cache, gal, &maps, &state),
        (true, false)
    );
    assert_eq!(
        selected(&mut buffers),
        (cpu + 2 * PAGE_SIZE, cpu + PAGE_SIZE)
    );

    bind_index_buffer(&mut state, GPU + 3 * PAGE_SIZE);
    set_draw(&mut state, true);
    assert_eq!(
        update(&mut buffers, cache, gal, &maps, &state),
        (true, true)
    );
    assert_eq!(
        selected(&mut buffers),
        (cpu + 2 * PAGE_SIZE, cpu + 3 * PAGE_SIZE)
    );
}

/// Ampere gives vertex streams and the index buffer byte sizes (0x600 + 8 *
/// stream and 0x238), which bound the selected ranges where Maxwell uses
/// end addresses.
#[test]
#[ignore = "requires headless Vulkan"]
fn ampere_buffer_sizes_bound_the_selection() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(4);
    let mut resources =
        test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(GPU, cpu, 4 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let maps = resources.read_view();
    let cache = &mut resources.buffers;
    let gal = &mut resources.renderer_resources.gal;
    let mut state = DrawState::of(crate::GpuArchitecture::Ampere);
    let mut buffers = OrdinaryBuffers::default();
    bind_vertex_buffer(&mut state, GPU);
    bind_index_buffer(&mut state, GPU + PAGE_SIZE);
    for (offset, value) in [(0x600, 0), (0x604, 2 * STRIDE), (0x238, 0), (0x23c, 4)] {
        state.registers.write(offset, value).unwrap();
    }
    set_draw(&mut state, false);
    state.buffer_draw.vertex_count = 64;
    state.buffer_draw.index_count = 3;
    update(&mut buffers, cache, gal, &maps, &state);
    let vertex = buffers.vertices()[0]
        .as_ref()
        .unwrap()
        .bounds
        .range
        .sub_range(0);
    assert_eq!((vertex.address, vertex.size), (cpu, u64::from(2 * STRIDE)));
    let index = buffers.index().unwrap().bounds.range.sub_range(0);
    assert_eq!((index.address, index.size), (cpu + PAGE_SIZE, 4));
}
