use super::*;
#[test]
fn ro_initialization_closes_received_handle_and_rejects_repeat() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    let identity = f.registry.kernel.process(f.pid).unwrap();
    let handle = f.host.0.export_process(identity.clone()).unwrap();
    assert_eq!(f.call(&mut ro, 4, &[0], &[handle]).result, 0);
    assert!(f.host.0.process_from_handle(handle).is_none());
    let second = f.host.0.export_process(identity).unwrap();
    assert_eq!(f.call(&mut ro, 4, &[0], &[second]).result, 527382);
    assert!(f.host.0.process_from_handle(second).is_some());
    f.host.0.close_handle(second).unwrap();
}

use jinnxd_memory::GuestMemory;
use sha2::{Digest, Sha256};
fn initialize(f: &mut Fixture, ro: &mut ServiceSession) {
    let handle = f
        .host
        .0
        .export_process(f.registry.kernel.process(f.pid).unwrap())
        .unwrap();
    assert_eq!(f.call(ro, 4, &[0], &[handle]).result, 0);
}
fn nro() -> Vec<u8> {
    let mut bytes = vec![0; 0x3000];
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    for (at, value) in [
        (0x18, 0x3000u32),
        (0x20, 0),
        (0x24, 0x1000),
        (0x28, 0x1000),
        (0x2c, 0x1000),
        (0x30, 0x2000),
        (0x34, 0x1000),
        (0x38, 0x1000),
    ] {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[0x1000..0x1004].copy_from_slice(b"read");
    bytes[0x2000..0x2004].copy_from_slice(b"data");
    bytes
}
fn nrr(bytes: &[u8]) -> Vec<u8> {
    nrr_at(bytes, 0x338)
}
/// An NRR whose size field is at `size_field`, its hash list fields after it
/// and its one hash after those.
fn nrr_at(bytes: &[u8], size_field: usize) -> Vec<u8> {
    let list = size_field as u32 + 0x18;
    let mut record = vec![0; 0x1000];
    record[..4].copy_from_slice(b"NRR0");
    for (at, value) in [
        (size_field, 0x1000),
        (size_field + 8, list),
        (size_field + 12, 1),
    ] {
        record[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    record[list as usize..list as usize + 32].copy_from_slice(&Sha256::digest(bytes));
    record
}
#[test]
fn ro_switch2_reads_the_nrr_after_its_larger_signatures() {
    let mut f = Fixture::switch2();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    let bytes = nro();
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
    let register = [0, heap + 0x4000, 0x1000];
    assert_eq!(f.call(&mut ro, 2, &register, &[]).result, 525334);
    let mut record = nrr_at(&bytes, 0x4b8);
    record[0x4c4..0x4c8].copy_from_slice(&0x7fu32.to_le_bytes());
    memory.write(heap + 0x4000, &record).unwrap();
    assert_eq!(f.call(&mut ro, 2, &register, &[]).result, 3094);
    memory.write(heap + 0x4000, &nrr_at(&bytes, 0x4b8)).unwrap();
    assert_eq!(f.call(&mut ro, 2, &register, &[]).result, 0);
    let load = [0, heap, 0x3000, heap + 0x3000, 0x1000];
    assert_eq!(f.call(&mut ro, 0, &load, &[]).result, 0);
}
/// Module addresses are random, so enough loads place one wherever the
/// address space allows; none may land in the Switch 2 remote region.
#[test]
fn ro_switch2_loads_avoid_the_remote_region() {
    const LOADS: usize = 200;
    let mut f = Fixture::switch2();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    assert!(!memory.layout().remote.is_empty());
    let heap = memory.layout().heap.start;
    let bytes = nro();
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr_at(&bytes, 0x4b8)).unwrap();
    assert_eq!(
        f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
        0
    );
    for _ in 0..LOADS {
        let reply = f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]);
        assert_eq!(reply.result, 0);
        let address = u64::from_le_bytes(reply.data.try_into().unwrap());
        assert_eq!(f.call(&mut ro, 1, &[0, address], &[]).result, 0);
    }
}
#[test]
fn ro_owner_retains_authorization_permissions_and_unload_state() {
    use jinnxd_kernel::{PageState, Permission};
    let mut f = Fixture::new();
    let mut ro = f.session("ro:1");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    let bytes = nro();
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
    memory.write(heap + 0x3000, &vec![0xa5; 0x1000]).unwrap();
    assert_eq!(
        f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[])
            .result,
        526870
    );
    assert_eq!(
        f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
        0
    );
    let reply = f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]);
    assert_eq!(reply.result, 0);
    let address = u64::from_le_bytes(reply.data.try_into().unwrap());
    for (offset, permission) in [
        (0, Permission::ReadExecute),
        (0x1000, Permission::Read),
        (0x2000, Permission::ReadWrite),
        (0x3000, Permission::ReadWrite),
    ] {
        assert_eq!(
            memory.query_memory(address + offset).unwrap().permission,
            permission
        );
    }
    let mut data = [0; 4];
    memory.read(address + 0x1000, &mut data).unwrap();
    assert_eq!(&data, b"read");
    memory.read(address + 0x2000, &mut data).unwrap();
    assert_eq!(&data, b"data");
    let mut bss = vec![1; 0x1000];
    memory.read(address + 0x3000, &mut bss).unwrap();
    assert_eq!(bss, vec![0; 0x1000]);
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::None
    );
    assert_eq!(
        f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[])
            .result,
        1558
    );
    assert_eq!(f.call(&mut ro, 1, &[0, address + 1], &[]).result, 524822);
    assert_eq!(f.call(&mut ro, 1, &[0, address], &[]).result, 0);
    assert_eq!(
        memory.query_memory(address).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::ReadWrite
    );
    assert_eq!(f.call(&mut ro, 1, &[0, address], &[]).result, 526358);
    let reply = f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]);
    assert_eq!(reply.result, 0);
    let address = u64::from_le_bytes(reply.data.try_into().unwrap());
    ro.close().unwrap();
    assert_eq!(
        memory.query_memory(address).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::ReadWrite
    );
}
#[test]
fn ro_reload_executes_own_code_after_text_unmap() {
    use jinnxd_cpu::{
        dispatch::lifecycle::{ExecutionContext, ExecutionExit},
        guest::{GuestState, SystemRegisters},
    };
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let engine = f.registry.process(f.pid).unwrap().cpu_engine().unwrap();
    let run = |text: u64| {
        let mut context = ExecutionContext::with_control(
            Default::default(),
            GuestState {
                pc: text + 0x100,
                ..Default::default()
            },
        );
        let outcome = engine.run(&mut context, 2, SystemRegisters::default());
        (outcome.exit, context.state.registers.x[0])
    };
    let heap = memory.layout().heap.start;
    // Each module's text runs MOVZ X0,#value; SVC #0 after its header.
    for (index, value) in [1u32, 2].into_iter().enumerate() {
        let mut bytes = nro();
        bytes[0x100..0x104].copy_from_slice(&(0xd2800000 | value << 5).to_le_bytes());
        bytes[0x104..0x108].copy_from_slice(&0xd4000001u32.to_le_bytes());
        let at = heap + 0x8000 + index as u64 * 0x4000;
        memory.write(at, &bytes).unwrap();
        memory
            .write(heap + 0x10000 + index as u64 * 0x1000, &nrr(&bytes))
            .unwrap();
        let nrr = heap + 0x10000 + index as u64 * 0x1000;
        assert_eq!(f.call(&mut ro, 2, &[0, nrr, 0x1000], &[]).result, 0);
    }
    fn load(f: &mut Fixture, ro: &mut ServiceSession, at: u64) -> u64 {
        let reply = f.call(ro, 0, &[0, at, 0x3000, at + 0x3000, 0x1000], &[]);
        assert_eq!(reply.result, 0);
        u64::from_le_bytes(reply.data.try_into().unwrap())
    }
    let first = load(&mut f, &mut ro, heap + 0x8000);
    assert!(matches!(run(first), (ExecutionExit::Event(_), 1)));
    assert_eq!(f.call(&mut ro, 1, &[0, first], &[]).result, 0);
    // Unloaded text is inaccessible to the next instruction fetch.
    assert!(
        matches!(run(first).0, ExecutionExit::Fetch { address, .. } if address == first + 0x100)
    );
    // The loader places modules at random addresses, so a
    // reload at the same address cannot be forced here; the kernel test
    // `remapped_code_executes_new_bytes_at_translated_address`
    // covers that through the same mapping calls.
    let second = load(&mut f, &mut ro, heap + 0xc000);
    assert!(matches!(run(second), (ExecutionExit::Event(_), 2)));
}
#[test]
fn ro_validation_preserves_order_and_nrr_duplicate_limit() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    memory.write(heap, &nrr(&nro())).unwrap();
    for (address, size, want) in [
        (heap + 1, 0, 525334),
        (heap + 1, 0x1000, 524822),
        (u64::MAX - 0xfff, 0x1000, 525334),
    ] {
        assert_eq!(f.call(&mut ro, 2, &[0, address, size], &[]).result, want);
    }
    for _ in 0..64 {
        assert_eq!(f.call(&mut ro, 2, &[0, heap, 0x1000], &[]).result, 0);
    }
    assert_eq!(f.call(&mut ro, 2, &[0, heap, 0x1000], &[]).result, 526358);
    assert_eq!(f.call(&mut ro, 3, &[0, heap], &[]).result, 0);
    assert_eq!(f.call(&mut ro, 2, &[0, heap, 0x1000], &[]).result, 0);
}
#[test]
fn ro_uninitialized_access_and_bad_handle_retain_native_faults() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    assert!(matches!(
        f.dispatch(&mut ro, 2, &[0, 0, 0], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(f.call(&mut ro, 4, &[0], &[99999]).result, 0);
    assert!(matches!(
        f.dispatch(&mut ro, 0, &[0, 0, 0, 0, 0], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}

#[test]
fn sm_process_handles_transfer_to_receiver_and_close() {
    use jinnxd_kernel::{CountedObject, SvcCall, service_host::HostedService};
    let runtime = crate::support::GuestRuntime::new();
    let kernel = runtime.processes.lock().unwrap().kernel.clone();
    let services = Arc::new(ProcessServices::new(kernel.clone(), GuestTarget::Nx1));
    for name in ["ldr:ro", "pm:shell", "pm:dmnt"] {
        let services = services.clone();
        runtime
            .services
            .register_factory(
                jinnxd_ipc::sm::ServiceName::decode(name.as_bytes()).unwrap(),
                Arc::new(move |_| {
                    Ok(HostedService {
                        object: services.service(name).unwrap(),
                        server: None,
                    })
                }),
            )
            .unwrap();
    }
    let (process, thread) = runtime.client();
    let pid = process.identity().id;
    runtime.execute(&process, thread, move |thread, sm| {
        let ro = sm.get_service(
            thread,
            jinnxd_ipc::sm::ServiceName::decode(b"ldr:ro").unwrap(),
        )?;
        let shell = sm.get_service(
            thread,
            jinnxd_ipc::sm::ServiceName::decode(b"pm:shell").unwrap(),
        )?;
        let dmnt = sm.get_service(
            thread,
            jinnxd_ipc::sm::ServiceName::decode(b"pm:dmnt").unwrap(),
        )?;
        let context = thread.ipc_context().clone();
        assert_eq!(
            thread
                .call(SvcCall::SetMemoryPermission {
                    address: context.process.memory.layout().heap.start,
                    size: 0,
                    permission: 1,
                })?
                .result,
            u64::from(jinnxd_kernel::KernelError::InvalidSize.result_code())
        );
        let identity = kernel.process(pid).unwrap();
        let references = identity.references().count();
        let handle = 0xffff8001u32;
        let bytes = request(4, &[999], &[handle]);
        context
            .process
            .memory
            .write(context.tls_address, &bytes)
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::SendSyncRequest { handle: ro as i32 })?
                .result,
            0
        );
        let mut response = [0; 0x100];
        context
            .process
            .memory
            .read(context.tls_address, &mut response)
            .unwrap();
        let message = Message::decode(&response).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
        assert_eq!(identity.references().count(), references);
        let bytes = crate::support::request(thread, shell, 6, &[], false)?;
        let message = Message::decode(&bytes).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        let receiver = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        assert_ne!(receiver, pid);
        assert!(kernel.process(receiver).is_some());
        let bytes = crate::support::request(thread, shell, 6, &[], true)?;
        let message = Message::decode(&bytes).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            receiver
        );
        let bytes = crate::support::request(thread, dmnt, 65000, &pid.to_le_bytes(), false)?;
        let message = Message::decode(&bytes).unwrap();
        let copied = message.copy_handles().next().unwrap();
        let queried = thread.call(SvcCall::GetProcessId {
            handle: copied as i32,
        })?;
        assert_eq!(queried.result, 0);
        assert_eq!(queried.outputs[0], pid);
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: copied as i32
                })?
                .result,
            0
        );
        for session in [ro, shell, dmnt] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: session as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}
#[test]
fn ro_nrr2_closes_extra_handle_before_validation() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let identity = f.registry.kernel.process(f.pid).unwrap();
    let memory = identity.resources.memory.clone();
    let heap = memory.layout().heap.start;
    memory.write(heap, &nrr(&nro())).unwrap();
    let handle = f.host.0.export_process(identity).unwrap();
    assert_eq!(
        f.call(&mut ro, 10, &[0, heap + 1, 0x1000], &[handle])
            .result,
        524822
    );
    assert!(f.host.0.process_from_handle(handle).is_none());
    f.registry.kernel.request_termination(f.pid).unwrap();
    assert_eq!(f.call(&mut ro, 2, &[0, heap, 0x1000], &[]).result, 0);
    assert_eq!(f.call(&mut ro, 3, &[0, heap], &[]).result, 0);
    assert_eq!(f.call(&mut ro, 3, &[0, heap], &[]).result, 526358);
}

#[test]
fn ro_noncontiguous_segments_fail_before_mapping() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    let mut bytes = nro();
    bytes[0x28..0x2c].copy_from_slice(&0u32.to_le_bytes());
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
    assert_eq!(
        f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
        0
    );
    let reply = f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]);
    assert_eq!(reply.result, 2070);
    assert_eq!(reply.data, 0u64.to_le_bytes());
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        jinnxd_kernel::Permission::ReadWrite
    );
}

#[test]
fn ro_patches_after_hash_checks_and_keeps_duplicate_hash() {
    let mut f = Fixture::new();
    f.services = ProcessServices::new(f.registry.kernel.clone(), GuestTarget::Nx1)
        .with_nro_patches(Arc::new(|image| {
            image.program_mut()[0x1000..0x1004].copy_from_slice(b"mods");
            Ok(())
        }));
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    let bytes = nro();
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
    assert_eq!(
        f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[])
            .result,
        526870
    );
    assert_eq!(
        f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
        0
    );
    let reply = f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]);
    assert_eq!(reply.result, 0);
    let address = u64::from_le_bytes(reply.data.try_into().unwrap());
    let mut actual = [0; 4];
    memory.read(address + 0x1000, &mut actual).unwrap();
    assert_eq!(&actual, b"mods");
    // Mapping patches alias source bytes, so replay the original content in a separate allocation.
    memory.write(heap + 0x8000, &bytes).unwrap();
    assert_eq!(
        f.call(
            &mut ro,
            0,
            &[0, heap + 0x8000, 0x3000, heap + 0xb000, 0x1000],
            &[]
        )
        .result,
        1558
    );
}
#[test]
fn ro_patch_failure_happens_after_authorization_before_mapping() {
    let mut f = Fixture::new();
    f.services = ProcessServices::new(f.registry.kernel.clone(), GuestTarget::Nx1)
        .with_nro_patches(Arc::new(|_| {
            Err(ServiceFault::Native(Box::new(std::io::Error::other(
                "patch failure",
            ))))
        }));
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let memory = f
        .registry
        .kernel
        .process(f.pid)
        .unwrap()
        .resources
        .memory
        .clone();
    let heap = memory.layout().heap.start;
    let bytes = nro();
    memory.write(heap, &bytes).unwrap();
    memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
    assert_eq!(
        f.call(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[])
            .result,
        526870
    );
    assert_eq!(
        f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
        0
    );
    assert!(matches!(
        f.dispatch(&mut ro, 0, &[0, heap, 0x3000, heap + 0x3000, 0x1000], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        jinnxd_kernel::Permission::ReadWrite
    );
}

#[test]
fn ro_clone_close_keeps_initialization_and_nrr_state() {
    let mut f = Fixture::new();
    let mut ro = f.session("ldr:ro");
    initialize(&mut f, &mut ro);
    let identity = f.registry.kernel.process(f.pid).unwrap();
    let memory = identity.resources.memory.clone();
    let heap = memory.layout().heap.start;
    memory.write(heap, &nrr(&nro())).unwrap();
    assert_eq!(f.call(&mut ro, 2, &[0, heap, 0x1000], &[]).result, 0);
    let mut clone = ro.clone();
    ro.close().unwrap();
    let handle = f.host.0.export_process(identity).unwrap();
    assert_eq!(f.call(&mut clone, 4, &[0], &[handle]).result, 527382);
    assert!(f.host.0.process_from_handle(handle).is_some());
    f.host.0.close_handle(handle).unwrap();
    assert_eq!(f.call(&mut clone, 3, &[0, heap], &[]).result, 0);
    assert_eq!(f.call(&mut clone, 3, &[0, heap], &[]).result, 526358);
    clone.close().unwrap();
}

#[test]
fn ro_closed_clone_uses_external_memory_without_retaining_it() {
    let mut f = Fixture::new();
    let target_id = f
        .registry
        .create_application(
            jinnxd_kernel::ProcessMemoryInput::application(
                &[executable::image(false, &[0xd503201f])],
                &jinnxd_content::npdm::homebrew_default(),
                b"execution",
                0x0100000000009876,
                jinnxd_kernel::PreparationLimits {
                    max_modules: 2,
                    max_code_bytes: 0x20000,
                    max_metadata_bytes: 0x40000,
                },
                jinnxd_kernel::PreparationOptions::default(),
            )
            .unwrap(),
            ProcessConfig {
                process_id: 0x92,
                main_thread_id: 1,
                memory_limit: 0x1000000,
                thread_limit: 8,
                tls_page_limit: 8,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
    let target = f.registry.remove(target_id).unwrap();
    target.set_execution_paused(true).unwrap();
    target.start().unwrap();
    let memory = target.identity().resources.memory.clone();
    let heap = memory.set_heap_size(0x10000).unwrap();
    memory.write(heap, &nrr(&nro())).unwrap();
    let mut ro = f.session("ldr:ro");
    let handle = f.host.0.export_process(target.identity()).unwrap();
    assert_eq!(f.call(&mut ro, 4, &[0], &[handle]).result, 0);
    let mut clone = ro.clone();
    ro.close().unwrap();
    drop(target);
    assert_eq!(f.call(&mut clone, 2, &[0, heap, 0x1000], &[]).result, 0);
    drop(memory);
    assert!(matches!(
        f.dispatch(&mut clone, 2, &[0, heap, 0x1000], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    // Argument checks precede the first memory access, even after disposal.
    assert_eq!(f.call(&mut clone, 2, &[0, heap + 1, 0], &[]).result, 525334);
    assert_eq!(
        f.call(&mut clone, 2, &[0, heap + 1, 0x1000], &[]).result,
        524822
    );
    assert_eq!(
        f.call(&mut clone, 0, &[0, heap, 0, 0, 0], &[]).result,
        525334
    );
    assert_eq!(f.call(&mut clone, 3, &[0, heap], &[]).result, 0);
}

// ro sets each segment's permission even when the segment is empty, and the
// kernel rejects the empty range, so the load fails with InvalidSize.
#[test]
fn ro_empty_segment_load_returns_invalid_size() {
    use jinnxd_kernel::KernelError;
    let empty_text = [(0x24, 0), (0x28, 0), (0x2c, 0x2000)];
    let empty_readonly = [(0x24, 0x2000), (0x28, 0x2000), (0x2c, 0)];
    let empty_writable = [(0x2c, 0x2000), (0x30, 0x3000), (0x34, 0)];
    for (header, bss) in [
        (&empty_text, 0x1000),
        (&empty_readonly, 0x1000),
        (&empty_writable, 0),
    ] {
        let mut f = Fixture::new();
        let mut ro = f.session("ldr:ro");
        initialize(&mut f, &mut ro);
        let memory = f
            .registry
            .kernel
            .process(f.pid)
            .unwrap()
            .resources
            .memory
            .clone();
        let heap = memory.layout().heap.start;
        let mut bytes = nro();
        for (offset, value) in header {
            bytes[*offset..*offset + 4].copy_from_slice(&(*value as u32).to_le_bytes());
        }
        if bss == 0 {
            bytes[0x38..0x3c].copy_from_slice(&0u32.to_le_bytes());
        }
        memory.write(heap, &bytes).unwrap();
        memory.write(heap + 0x4000, &nrr(&bytes)).unwrap();
        assert_eq!(
            f.call(&mut ro, 2, &[0, heap + 0x4000, 0x1000], &[]).result,
            0
        );
        let bss_address = if bss == 0 { 0 } else { heap + 0x3000 };
        assert_eq!(
            f.call(&mut ro, 0, &[0, heap, 0x3000, bss_address, bss], &[])
                .result,
            KernelError::InvalidSize.result_code()
        );
    }
}
