use jinnxd_catalog::{LaunchContent, ProgramMetadata};
use jinnxd_content::nacp::Nacp;
use jinnxd_kernel::ProcessConfig;
use jinnxd_services::filesystem::LoadedPrograms;
use std::sync::Arc;
#[path = "../../../jinnxd-kernel/tests/support/executable.rs"]
mod executable;

pub(super) fn launch(program_id: u64) -> Arc<LaunchContent> {
    Arc::new(LaunchContent {
        source: "homebrew.nro".into(),
        application_id: program_id,
        program_id,
        program_index: 0,
        metadata: ProgramMetadata::default(),
        control: Nacp::empty(),
        modules: Vec::new(),
        exefs: None,
        romfs: None,
        content_metadata: None,
        homebrew: true,
        program_name: "fixture".into(),
        display_version: String::new(),
        add_on_content: Default::default(),
    })
}
#[test]
fn strict_metadata_and_active_program_fallback_lifetimes_differ() {
    let mut registry = crate::registry::create(0x1000000).unwrap();
    let image = executable::image(true, &[0xd4000001]);
    let pid = registry
        .create_application(
            executable::input(&[image]),
            ProcessConfig {
                process_id: 1,
                main_thread_id: 1,
                memory_limit: 0x1000000,
                thread_limit: 16,
                tls_page_limit: 8,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
    let records = LoadedPrograms::new(registry.kernel.clone());
    records.register(pid, launch(0x1234), true);
    records.register(999, launch(0x5678), false);
    assert_eq!(records.try_get(999).unwrap().program_id, 0x5678);
    assert!(records.try_get(0).is_none());
    assert_eq!(records.get(0).unwrap().program_id, 0x1234);
    let process = registry.process(pid).unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    registry.kernel.request_termination(pid).unwrap();
    assert_eq!(records.try_get(pid).unwrap().program_id, 0x1234);
    assert!(records.get(0).is_none());
    assert!(records.try_get(pid).is_none());
    assert_eq!(records.get(999).unwrap().program_id, 0x5678);
    records.unregister(999);
    assert!(records.try_get(999).is_none());
}
