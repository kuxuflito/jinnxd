use super::*;
use crate::MappingKind;
use jinnxd_shader::{GRAPHICS_HEADER_WORDS, ShaderIsa};
mod common {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
}

const GUEST: u64 = 0x1000;

/// A table entry whose code is one graphics header of `word`.
struct Entry {
    address: u64,
    code: StageCode,
    check: CodeCheck,
}
impl Entry {
    fn new(address: u64, word: u64) -> Self {
        Self {
            address,
            code: StageCode::pass_through_header(&[word; GRAPHICS_HEADER_WORDS], ShaderIsa::Ampere),
            check: CodeCheck::default(),
        }
    }
    fn matches(
        &mut self,
        watches: &mut CodeWatches,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
    ) -> bool {
        let code = std::iter::once((self.address, &self.code));
        watches
            .matches(&mut self.check, code, maps, memory)
            .unwrap()
    }
}

#[test]
fn write_to_a_shared_code_page_reaches_every_entry() {
    let (process, cpu) = common::process(1);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(GUEST, cpu, 4096, MappingKind::PITCH).unwrap();
    let mut watches = CodeWatches::default();
    let mut first = Entry::new(GUEST, 1);
    let mut second = Entry::new(GUEST + 0x800, 2);
    memory.write_untracked(cpu, first.code.bytes()).unwrap();
    memory
        .write_untracked(cpu + 0x800, second.code.bytes())
        .unwrap();
    assert!(first.matches(&mut watches, &maps, &memory));
    assert!(second.matches(&mut watches, &maps, &memory));

    memory.write(cpu + 0x800, &[3]).unwrap();
    // The first entry protects the page again; the second still compares.
    assert!(first.matches(&mut watches, &maps, &memory));
    assert!(!second.matches(&mut watches, &maps, &memory));
}

#[test]
fn flush_through_the_address_space_marks_watched_code() {
    let (process, cpu) = common::process(1);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(GUEST, cpu, 4096, MappingKind::PITCH).unwrap();
    let mut watches = CodeWatches::default();
    let mut entry = Entry::new(GUEST, 1);
    memory.write_untracked(cpu, entry.code.bytes()).unwrap();
    assert!(entry.matches(&mut watches, &maps, &memory));

    maps.write_untracked(&memory, GUEST, &[3]).unwrap();
    assert!(!entry.matches(&mut watches, &maps, &memory));
}

#[test]
fn code_address_mapped_to_another_page_compares_again() {
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(GUEST, cpu, 4096, MappingKind::PITCH).unwrap();
    let mut watches = CodeWatches::default();
    let mut entry = Entry::new(GUEST, 1);
    memory.write_untracked(cpu, entry.code.bytes()).unwrap();
    assert!(entry.matches(&mut watches, &maps, &memory));

    maps.map(GUEST, cpu + 4096, 4096, MappingKind::PITCH)
        .unwrap();
    assert!(!entry.matches(&mut watches, &maps, &memory));
}

#[test]
fn write_reported_after_its_page_gained_a_watch_marks_it() {
    let (process, cpu) = common::process(2);
    let owner = process.retained_owner();
    let memory = owner.device_view();
    let mut maps = GpuAddressSpace::default();
    maps.map(GUEST, cpu, 8192, MappingKind::PITCH).unwrap();
    let mut watches = CodeWatches::default();
    let mut first = Entry::new(GUEST, 1);
    memory.write_untracked(cpu, first.code.bytes()).unwrap();
    assert!(first.matches(&mut watches, &maps, &memory));
    // The second page has no watch yet.
    watches.written(cpu + 4096, 1);

    let mut second = Entry::new(GUEST + 4096, 2);
    memory
        .write_untracked(cpu + 4096, second.code.bytes())
        .unwrap();
    assert!(second.matches(&mut watches, &maps, &memory));
    memory.write_untracked(cpu + 4096, &[3]).unwrap();
    watches.written(cpu + 4096, 1);
    assert!(!second.matches(&mut watches, &maps, &memory));
}
