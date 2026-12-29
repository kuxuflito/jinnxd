use crate::PreparationLimits;
use crate::test_support as loading;
use jinnxd_content::{npdm::parse_npdm, parse_nso};
pub fn loaded() -> crate::PreparedProcessMemory {
    loaded_with_flags(3)
}
pub fn loaded_with_flags(flags: u8) -> crate::PreparedProcessMemory {
    loading::load(input_with_flags(flags)).unwrap()
}
pub fn input() -> crate::ProcessMemoryInput {
    input_with_flags(3)
}
pub fn input_with_flags(flags: u8) -> crate::ProcessMemoryInput {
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
    metadata[0xc] = flags;
    crate::ProcessMemoryInput::application(
        &[parse_nso(&bytes, 0x10000).unwrap()],
        &parse_npdm(&metadata).unwrap(),
        b"memory",
        1,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x10000,
            max_metadata_bytes: 0x10000,
        },
        crate::PreparationOptions::default(),
    )
    .unwrap()
}
pub fn loaded_in_pool(pools: std::sync::Arc<crate::MemoryPools>) -> crate::PreparedProcessMemory {
    loaded_with_owners(Some(pools), crate::MemoryBlockSlab::new(64))
}
pub fn loaded_with_owners(
    pools: Option<std::sync::Arc<crate::MemoryPools>>,
    slab: std::sync::Arc<crate::MemoryBlockSlab>,
) -> crate::PreparedProcessMemory {
    let mut initialization = input()
        .create_address_space(pools)
        .unwrap()
        .initialize_memory_with_context_ids(Some(slab), &crate::KernelContextIds::new())
        .unwrap();
    initialization
        .initialize_capabilities(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ))
        .unwrap();
    initialization.load_modules().unwrap()
}
