use super::*;
use crate::{MappingKind, buffers::BufferStage};
use jinnxd_memory::GuestMemory;
use jinnxd_shader::{
    CompilationInput, CompileOptions, ComputeState, ResourceCapture, ShaderIsa, Stage,
    StageCapture, TransformFeedback, device_address::GlobalAddressUse,
};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{Priority, ProgramSource, ProgramStatus},
    gal::{Binding, DescriptorBinding},
};

#[path = "../../../tests/common/mod.rs"]
mod common;
#[expect(
    dead_code,
    reason = "the shared capture helpers serve tests that use only part of them"
)]
#[path = "../../../../jinnxd-shader/tests/common/constant_capture.rs"]
mod constant;
#[path = "../../../tests/common/gal.rs"]
mod gal;

/// The GPU address of the three mapped pages: the first held by a cache
/// buffer, the second only in guest DRAM, the third in guest DRAM that holds
/// no data.
const GPU: u64 = 0x40_0000;
/// A GPU address no mapping covers.
const UNMAPPED: u64 = 0x80_0000;

/// Each invocation loads a 64-bit pointer from constant bank 4 at an index
/// it computes, makes a strong load at the pointer and stores the value 4
/// bytes after it, as Ocarina of Time's pointer-table program does, then
/// stores the pointer's low word 8 bytes after it.
const PROGRAM: [[u64; 2]; 7] = [
    // S2R R0, SR_TID.X
    [0x0000_0000_0000_7919, 0x000e_2e00_0000_2100],
    // SHF.L.U32 R5, R0, 0x4, RZ
    [0x0000_0004_0005_7819, 0x000f_e200_0000_06ff],
    // LDC.64 R2, c[0x4][R5]
    [0x0100_0000_0502_7b82, 0x000e_2200_0000_0a00],
    // LDG.E.STRONG.GPU R4, [R2.64+URZ]
    [0x0000_003f_0204_7981, 0x000f_c800_0c1e_a900],
    // STG.E [R2.64+0x4], R4
    [0x0000_0404_0200_7986, 0x000f_c800_0c10_093f],
    // STG.E [R2.64+0x8], R2
    [0x0000_0802_0200_7986, 0x000f_c800_0c10_093f],
    // EXIT
    [0x794d, 0x000f_ea00_0380_0000],
];

/// The pointers the invocations load: into the cache buffer's page, into
/// the DRAM page, into no mapping, and into the page with no data.
const POINTERS: [u64; 4] = [
    GPU + 0x10,
    GPU + PAGE_SIZE + 0x20,
    UNMAPPED + 0x30,
    GPU + 2 * PAGE_SIZE + 0x40,
];

/// Each invocation loads the word at its pointer in the first half of
/// constant bank 4's table and stores it at its pointer in the second half.
const COPY_PROGRAM: [[u64; 2]; 7] = [
    PROGRAM[0],
    PROGRAM[1],
    PROGRAM[2],
    // LDC.64 R6, c[0x4][R5+0x40]
    [0x0100_1000_0506_7b82, 0x000e_2200_0000_0a00],
    // LDG.E.STRONG.GPU R4, [R2.64+URZ]
    [0x0000_003f_0204_7981, 0x000f_c800_0c1e_a900],
    // STG.E [R6.64+URZ], R4
    [0x0000_0004_0600_7986, 0x000f_c800_0c10_093f],
    // EXIT
    [0x794d, 0x000f_ea00_0380_0000],
];

fn program(host: jinnxd_shader::HostCapabilities, code: &[[u64; 2]]) -> ProgramSource {
    let words: Vec<u64> = code.iter().flatten().copied().collect();
    let mut lengths = [None; 18];
    lengths[4] = Some(0x100);
    let resources = ResourceCapture::capture(
        1 << 4,
        false,
        &lengths,
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    let state = ComputeState {
        local_size: [POINTERS.len() as u32, 1, 1],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let capture = StageCapture::compute(ShaderIsa::Ampere, &words, &[], state, resources).unwrap();
    let options = CompileOptions {
        analyze_vertex_inputs: false,
        pool_handles: None,
        buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
        address_translation: jinnxd_shader::AddressTranslation::Tables,
        task_stage: jinnxd_shader::TaskStage::Native,
    };
    ProgramSource::guest(
        CompilationInput::compute(capture, host, constant::policy(), options).unwrap(),
    )
    .unwrap()
}

fn udmabuf_unavailable(device: &Arc<Device>) -> bool {
    matches!(
        device.probe_guest_memory_bindings(),
        Err(jinnxd_vulkan::Error::Udmabuf(_))
    )
}

/// Catches a table entry that names the wrong copy of a page, which sends
/// loads and stores to memory the guest did not address, and a written page
/// or fault that never reaches the caches: each pointer's access lands in
/// the cache buffer, the imported DRAM page, the pool or the fault status,
/// and the publication applies and clears what the stores marked. The pool
/// copy merges only the words the stores wrote into a page the CPU wrote
/// after the command was recorded.
#[test]
#[ignore = "requires Vulkan device addresses, a guest memory import and Khronos validation"]
fn pointer_table_accesses_reach_each_page_copy() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    if udmabuf_unavailable(&device) {
        return;
    }
    let host = device.capabilities().shader_host();
    assert!(
        host.device_addresses,
        "{:?}",
        device.capabilities().device_addresses
    );
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(3);
    let mut resources =
        crate::test_support::Resources::ampere(native.take_producer(), memory.retained_owner())
            .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(GPU, cpu, 3 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    memory
        .write(cpu + 0x10, &0x1111_1111u32.to_le_bytes())
        .unwrap();
    memory
        .write(cpu + PAGE_SIZE + 0x20, &0x2222_2222u32.to_le_bytes())
        .unwrap();
    let maps = resources.read_view();
    let gal = &mut resources.renderer_resources.gal;
    // The command uploads the buffer's CPU writes before it runs.
    resources
        .buffers
        .translate_and_create_buffer(gal, &maps, GPU, PAGE_SIZE, BufferStage::default(), None)
        .unwrap();

    let (ticket, program) = linked(&native, &resources, host, &PROGRAM);
    let bank = bind_pointers(&resources, &program, &POINTERS);
    dispatch(&mut resources, &program);
    let hole = cpu + 2 * PAGE_SIZE;
    memory
        .write(hole + 0x100, &0x5555_5555u32.to_le_bytes())
        .unwrap();
    resources.view().apply_address_writes().unwrap();

    // The access to the unmapped page fails the channel; the store to the
    // DRAM page lands in guest memory and the one to the cache buffer's page
    // marks the buffer modified there. The records read are cleared.
    let fault = UNMAPPED + 0x30;
    assert!(matches!(
        *resources.errors.lock().unwrap(),
        Some(crate::ChannelError::Memory(crate::MapError::Unmapped { address })) if address == fault
    ));
    let gpu = &resources.buffers.device_tables.as_ref().unwrap().gpu[0];
    let mut summary = [0; GPU_LEAF_SUMMARY_BYTES as usize];
    gpu.summary.read(0, &mut summary).unwrap();
    let mut written = [0; WRITTEN_PAGES_BUFFER_BYTES as usize];
    gpu.leaves[0].written.read(0, &mut written).unwrap();
    assert!(summary.iter().chain(&written).all(|&byte| byte == 0));
    let mut word = [0; 4];
    memory.read(cpu + PAGE_SIZE + 0x24, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), 0x2222_2222);
    memory.read(cpu + PAGE_SIZE + 0x28, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), POINTERS[1] as u32);
    // The pool held the page with no data: its store reached guest DRAM
    // beside the CPU's, and the slot is cleared at the next update.
    let tables = resources.buffers.device_tables.as_ref().unwrap();
    assert_eq!(tables.claimed.len(), 1);
    memory.read(hole + 0x48, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), POINTERS[3] as u32);
    memory.read(hole + 0x100, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), 0x5555_5555);
    assert_eq!(
        resources
            .buffers
            .parts_modified(&maps, GPU, [PAGE_SIZE, PAGE_SIZE])
            .unwrap(),
        [true, false]
    );
    // The store to the cache buffer stays there until a CPU access flushes
    // it.
    memory.read(cpu + 0x14, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), 0);
    drop((program, ticket, bank, resources, native));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Catches an update that points a hole page the CPU wrote at its DRAM page
/// while the pool still holds an earlier command's store to it: the next
/// command must read that store, and the publication must not copy it over
/// the next command's stores.
#[test]
#[ignore = "requires Vulkan device addresses, a guest memory import and Khronos validation"]
fn later_command_reads_stores_the_pool_held() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    if udmabuf_unavailable(&device) {
        return;
    }
    let host = device.capabilities().shader_host();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(3);
    let mut resources =
        crate::test_support::Resources::ampere(native.take_producer(), memory.retained_owner())
            .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(GPU, cpu, 3 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let (ticket, program) = linked(&native, &resources, host, &PROGRAM);
    let hole = GPU + 2 * PAGE_SIZE;
    // The first command stores the pointer's low word at hole + 0x48, into
    // the pool; the second loads it there and stores it at hole + 0x4c.
    let first = bind_pointers(&resources, &program, &[hole + 0x40]);
    dispatch(&mut resources, &program);
    let cpu_hole = cpu + 2 * PAGE_SIZE;
    memory
        .write(cpu_hole + 0x100, &0x5555_5555u32.to_le_bytes())
        .unwrap();
    let second = bind_pointers(&resources, &program, &[hole + 0x48]);
    dispatch(&mut resources, &program);
    resources.view().apply_address_writes().unwrap();

    let word = |offset: u64| {
        let mut word = [0; 4];
        memory.read(cpu_hole + offset, &mut word).unwrap();
        u32::from_le_bytes(word)
    };
    assert_eq!(word(0x48), (hole + 0x40) as u32);
    assert_eq!(word(0x4c), (hole + 0x40) as u32);
    assert_eq!(word(0x50), (hole + 0x48) as u32);
    assert_eq!(word(0x100), 0x5555_5555);
    assert!(resources.errors.lock().unwrap().is_none());
    drop((program, ticket, first, second, resources, native));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Catches a translation that drops the low bits of a cache buffer's device
/// address, which reads and writes the bytes before the page's copy: the
/// renderer places buffers at alignments below a page.
#[test]
#[ignore = "requires Vulkan device addresses, a guest memory import and Khronos validation"]
fn load_reads_a_cache_buffer_not_page_aligned() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    if udmabuf_unavailable(&device) {
        return;
    }
    let host = device.capabilities().shader_host();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(3);
    let mut resources =
        crate::test_support::Resources::ampere(native.take_producer(), memory.retained_owner())
            .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(GPU, cpu, 3 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    memory
        .write(cpu + 0x10, &0x1111_1111u32.to_le_bytes())
        .unwrap();
    let maps = resources.read_view();
    let gal = &mut resources.renderer_resources.gal;
    // A small buffer placed first moves the cache buffer off a page
    // boundary.
    let before = gal
        .create_owned_buffer(0x100, BufferAccess::HOST_MEMORY)
        .unwrap();
    resources
        .buffers
        .translate_and_create_buffer(gal, &maps, GPU, PAGE_SIZE, BufferStage::default(), None)
        .unwrap();

    let (ticket, program) = linked(&native, &resources, host, &COPY_PROGRAM);
    let mut pointers = [GPU + 0x10; 8];
    pointers[POINTERS.len()..].fill(GPU + PAGE_SIZE + 0x20);
    let bank = bind_pointers(&resources, &program, &pointers);
    dispatch(&mut resources, &program);
    resources.view().apply_address_writes().unwrap();

    let mut word = [0; 4];
    memory.read(cpu + PAGE_SIZE + 0x20, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), 0x1111_1111);
    assert!(resources.errors.lock().unwrap().is_none());
    drop((program, ticket, bank, before, resources, native));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The compiled program, with the ticket that keeps it.
fn linked(
    native: &gal::Native,
    resources: &crate::test_support::Resources,
    host: jinnxd_shader::HostCapabilities,
    code: &[[u64; 2]],
) -> (
    jinnxd_vulkan::compute::ProgramCompileTicket,
    Arc<jinnxd_vulkan::compute::LinkedProgram>,
) {
    let ticket = native
        .compiler
        .try_prepare_program(program(host, code), Priority::Demand)
        .unwrap();
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(_) => break,
            ProgramStatus::Pending => std::thread::yield_now(),
            status => panic!("{status:?}"),
        }
    }
    let jinnxd_vulkan::compute::ProgramSelection::Linked(program) = resources
        .renderer_resources
        .gal
        .select_program(&ticket)
        .unwrap()
    else {
        panic!("the program failed");
    };
    (ticket, program)
}

/// Binds a constant bank 4 holding `pointers`, at least one per invocation,
/// and returns its buffer. Invocations past the last pointer take the last
/// pointer again, which repeats its accesses with the same values.
fn bind_pointers(
    resources: &crate::test_support::Resources,
    program: &jinnxd_vulkan::compute::LinkedProgram,
    pointers: &[u64],
) -> OwnedBuffer {
    let metadata = program.metadata().guest_metadata(Stage::Compute).unwrap();
    assert_eq!(metadata.global_addresses, GlobalAddressUse::Write);
    let last = *pointers.last().unwrap();
    let table: Vec<u8> = (0..pointers.len().max(POINTERS.len()))
        .map(|index| pointers.get(index).copied().unwrap_or(last))
        .flat_map(|pointer| [pointer, 0])
        .flat_map(u64::to_le_bytes)
        .collect();
    let gal = &resources.renderer_resources.gal;
    let bank = gal
        .create_owned_buffer(table.len() as i32, BufferAccess::DEVICE_MEMORY)
        .unwrap();
    gal.set_buffer_data(*bank, 0, &table).unwrap();
    for descriptor in &metadata.constant_buffers {
        assert_eq!(descriptor.slot, 4);
        gal.pipeline()
            .update_binding(DescriptorBinding {
                set: descriptor.binding.set,
                binding: descriptor.binding.binding,
                elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(
                    *bank,
                    0,
                    table.len() as i32
                ))],
            })
            .unwrap();
    }
    bank
}

/// Updates the tables and dispatches one workgroup of the program, whose
/// stores are then pending.
fn dispatch(
    resources: &mut crate::test_support::Resources,
    program: &jinnxd_vulkan::compute::LinkedProgram,
) {
    let mut view = resources.view();
    view.prepare_address_accesses(jinnxd_vulkan::gal::BindPoint::Graphics)
        .unwrap();
    let support = &mut view.renderer_resources.support_buffer;
    support.commit(&view.renderer_resources.gal).unwrap();
    view.submit(|gal| {
        gal.pipeline().set_program(program.program())?;
        gal.pipeline().dispatch_compute([1, 1, 1])
    })
    .unwrap();
    view.record_address_accesses(GlobalAddressUse::Write)
        .unwrap();
}
