#[path = "../../../jinnxd-kernel/tests/support/process.rs"]
mod application;
use jinnxd_content::{npdm::parse_npdm, parse_nso};
use jinnxd_kernel::PreparationLimits;
pub struct ProcessMemory {
    memory: std::sync::Arc<jinnxd_kernel::PreparedProcessMemory>,
    _registry: jinnxd_kernel::ProcessRegistry,
}
impl std::ops::Deref for ProcessMemory {
    type Target = jinnxd_kernel::PreparedProcessMemory;
    fn deref(&self) -> &Self::Target {
        &self.memory
    }
}
pub fn process(pages: u64) -> (ProcessMemory, u64) {
    let mut bytes = vec![0; 0x10c];
    bytes[..4].copy_from_slice(b"NSO0");
    for (header, file, offset) in [
        (0x10, 0x100u32, 0u32),
        (0x20, 0x104, 0x1000),
        (0x30, 0x108, 0x2000),
    ] {
        for (at, value) in [(header, file), (header + 4, offset), (header + 8, 4)] {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes[0x100..0x104].copy_from_slice(&0xd503201fu32.to_le_bytes());
    let mut metadata = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    metadata[0xc] = 3;
    let input = jinnxd_kernel::ProcessMemoryInput::application(
        &[parse_nso(&bytes, 0x10000).unwrap()],
        &parse_npdm(&metadata).unwrap(),
        b"memory",
        1,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x10000,
            max_metadata_bytes: 0x10000,
        },
        jinnxd_kernel::PreparationOptions::default(),
    )
    .unwrap();
    let (registry, memory) = application::create(input);
    memory.set_heap_capacity(pages * jinnxd_memory::PAGE_SIZE);
    let address = memory
        .set_heap_size(pages * jinnxd_memory::PAGE_SIZE)
        .unwrap();
    (
        ProcessMemory {
            memory,
            _registry: registry,
        },
        address,
    )
}
