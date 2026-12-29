#[path = "../common/mod.rs"]
mod common;
use super::*;
use crate::MappingKind;
use crate::shader_capture::ProgramLayout;

fn code(seed: u8, length: usize) -> Arc<[u8]> {
    (0..length)
        .map(|index| seed.wrapping_add(index as u8))
        .collect()
}

/// Inserting a code whose partial exists keeps lookup directed to its longer owner.
#[test]
fn inserting_a_partial_keeps_longer_code_selection() {
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x10000, cpu, 8192, MappingKind::PITCH).unwrap();
    let long = code(1, 48);
    let prefix: Arc<[u8]> = long[..32].into();
    let short = code(100, 16);
    let middle = code(150, 24);
    let mut table = PartitionedHashTable::default();
    for (stored, item) in [(&short, 10), (&middle, 20), (&long, 48)] {
        assert_eq!(table.get_or_add(stored, || item).copied(), Some(item));
    }
    assert!(
        table
            .get_or_add(&prefix, || panic!("partial insertion creates no item"))
            .is_none()
    );
    let find = |guest: &[u8], offset: u64| {
        memory.write_untracked(cpu + offset, guest).unwrap();
        let mut accessor =
            ShaderCodeAccessor::new(&maps, &memory, 0x10000 + offset, ProgramLayout::Compute);
        table.try_find(&mut accessor).copied()
    };
    let followed = |stored: &[u8]| [stored, &[0xee; 80]].concat();
    assert_eq!(find(&followed(&long), 0), Some(48));
    assert_eq!(find(&followed(&prefix), 256), None);
    assert_eq!(find(&followed(&short), 512), Some(10));
    assert_eq!(find(&followed(&middle), 1024), Some(20));
    assert_eq!(find(&prefix, 8192 - 32), None);
}

/// A cached Ampere stage keeps the first 80 bytes of its 128-byte header
/// and its code; reuse compares them with guest memory at their own
/// offsets, so the reused program is found again.
#[test]
fn ampere_stage_code_matches_its_guest_program() {
    let (process, cpu) = common::process(1);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(0x10000, cpu, 4096, MappingKind::PITCH).unwrap();
    // A version 4 vertex header, then the two words of a NOP.
    let mut words = [0u64; 18];
    words[0] = 0x20c_0481;
    words[3] = 1;
    words[6] = 0xf000_0000_0000;
    words[9] = 0x1234_5678;
    words[16] = 0x0000_0000_0000_7918;
    words[17] = 0x000f_e200_0000_0000;
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write_untracked(cpu, &bytes).unwrap();
    let stage = jinnxd_shader::StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Ampere,
        &words,
        &[],
        crate::shader_prewarm::preparation::default_prewarm_state(),
        jinnxd_shader::ResourceCapture::static_prewarm(false),
    )
    .unwrap();
    let code = crate::program_reuse::StageCode::new(&stage);
    assert!(code.matches(0x10000, &maps, &memory));
    let mut table = PartitionedHashTable::default();
    table.get_or_add(code.bytes(), || 1);
    let layout = ProgramLayout::Graphics(jinnxd_shader::ShaderIsa::Ampere);
    let mut accessor = ShaderCodeAccessor::new(&maps, &memory, 0x10000, layout);
    assert_eq!(table.try_find(&mut accessor).copied(), Some(1));
    // Code that changed after the header is no longer reused.
    memory.write_untracked(cpu + 128, &[0xff]).unwrap();
    assert!(!code.matches(0x10000, &maps, &memory));
}
