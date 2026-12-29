use super::region_queries;
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use region_queries::RegionQueries;

mod executable {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/executable.rs"
    ));
}
use executable::{image, input};

#[test]
fn cpu_execution_flushes_reads_and_tracks_stores() {
    use jinnxd_cpu::{
        dispatch::lifecycle::{
            CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
        },
        guest::{GuestState, SystemRegisters},
    };
    use jinnxd_memory::PAGE_SIZE;
    for borrowed in [false, true] {
        let space = input(&[image(false, &[0xf9400020, 0xf9000040])])
            .create_address_space(None)
            .unwrap();
        let cpu_memory = space.cpu_memory();
        let mut initialization = space
            .initialize_memory_with_context_ids(None, &crate::KernelContextIds::new())
            .unwrap();
        initialization
            .initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap();
        let process = initialization.load_modules().unwrap();
        let owner = process.retained_owner();
        owner.set_heap_capacity(2 * PAGE_SIZE);
        let address = owner.set_heap_size(2 * PAGE_SIZE).unwrap();
        owner.write(address, &1u64.to_le_bytes()).unwrap();
        let read = owner
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let write = owner
            .begin_tracking(
                address + PAGE_SIZE,
                PAGE_SIZE,
                1,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        read.modified_ranges().unwrap();
        write.modified_ranges().unwrap();
        let pages = owner.resolve_pages(address, PAGE_SIZE).unwrap();
        read.register_action(Some(std::sync::Arc::new(move |_, _| {
            (pages
                .write(0, &7u64.to_le_bytes())
                .map_err(|_| GuestMemoryError::UnsupportedAccess))
            .expect("fixture readback failed");
        })))
        .unwrap();
        let engine = CpuEngine::native(
            cpu_memory,
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut context = ExecutionContext::with_control(
            Default::default(),
            GuestState {
                pc: process.entrypoint() + 0x80,
                ..Default::default()
            },
        );
        context.state.registers.x[1] = address;
        context.state.registers.x[2] = address + PAGE_SIZE;
        let outcome = if borrowed {
            engine.run_with_memory(
                &mut context,
                &owner.cpu_view(),
                2,
                SystemRegisters::default(),
            )
        } else {
            engine.run(&mut context, 2, SystemRegisters::default())
        };
        assert!(matches!(outcome.exit, ExecutionExit::Budget));
        assert_eq!(outcome.executed, 2);
        assert_eq!(context.state.registers.x[0], 7, "borrowed={borrowed}");
        let mut output = [0; 8];
        owner.read(address + PAGE_SIZE, &mut output).unwrap();
        assert_eq!(u64::from_le_bytes(output), 7);
        assert_eq!(
            write.modified_ranges().unwrap(),
            vec![jinnxd_memory::MemoryRange::new(
                address + PAGE_SIZE,
                PAGE_SIZE
            )]
        );
    }
}
