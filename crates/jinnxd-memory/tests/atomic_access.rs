use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use std::sync::Arc;

fn memory() -> GuestAddressSpace {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing, 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space.map(3 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space
}

#[test]
fn fetch_halfword_does_not_overread_the_last_mapped_bytes() {
    let memory = memory();
    memory.write(2 * PAGE_SIZE - 2, &[0x34, 0x12]).unwrap();
    assert_eq!(memory.fetch_halfword(2 * PAGE_SIZE - 2).unwrap(), 0x1234);
}

#[test]
fn compare_exchange_observes_aliases_and_all_supported_widths() {
    let memory = memory();
    for bytes in [1, 2, 4, 8, 16] {
        let value = if bytes == 16 {
            u128::MAX
        } else {
            (1u128 << (bytes * 8)) - 1
        };
        assert_eq!(
            memory.compare_exchange(PAGE_SIZE, bytes, 0, value).unwrap(),
            0
        );
        assert_eq!(memory.atomic_read(3 * PAGE_SIZE, bytes).unwrap(), value);
        assert_eq!(
            memory
                .compare_exchange(3 * PAGE_SIZE, bytes, 0, 11)
                .unwrap(),
            value
        );
        assert_eq!(memory.atomic_read(PAGE_SIZE, bytes).unwrap(), value);
        assert_eq!(
            memory.compare_exchange(PAGE_SIZE, bytes, value, 0).unwrap(),
            value
        );
    }
}

#[test]
fn concurrent_alias_compare_exchange_loses_no_updates() {
    let memory = Arc::new(memory());
    std::thread::scope(|scope| {
        for address in [PAGE_SIZE, 3 * PAGE_SIZE] {
            let memory = memory.clone();
            scope.spawn(move || {
                for _ in 0..1000 {
                    loop {
                        let value = memory.atomic_read(address, 16).unwrap();
                        if memory
                            .compare_exchange(address, 16, value, value + 1)
                            .unwrap()
                            == value
                        {
                            break;
                        }
                    }
                }
            });
        }
    });
    assert_eq!(memory.atomic_read(PAGE_SIZE, 16).unwrap(), 2000);
}

#[test]
fn scalar_atomics_admit_unaligned_and_cross_page_accesses() {
    let first = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let second = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let mut memory = GuestAddressSpace::new(first, 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    memory
        .map_backing(2 * PAGE_SIZE, second, 0, PAGE_SIZE)
        .unwrap();
    for bytes in [1, 2, 4, 8] {
        let address = 2 * PAGE_SIZE - 1;
        assert_eq!(memory.compare_exchange(address, bytes, 0, 7).unwrap(), 0);
        assert_eq!(memory.atomic_read(address, bytes).unwrap(), 7);
        assert_eq!(memory.compare_exchange(address, bytes, 7, 0).unwrap(), 7);
    }
}

#[test]
fn contended_alias_compare_exchange_loses_no_updates() {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let mut first = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    first.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let mut second = GuestAddressSpace::new(backing.clone(), 36).unwrap();
    second.map(8 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for bytes in [4, 8, 16] {
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (space, address) = if thread % 2 == 0 {
                    (&first, PAGE_SIZE)
                } else {
                    (&second, 8 * PAGE_SIZE)
                };
                scope.spawn(move || {
                    for _ in 0..1000 {
                        loop {
                            let value = space.atomic_read(address, bytes).unwrap();
                            if space
                                .compare_exchange(address, bytes, value, value + 1)
                                .unwrap()
                                == value
                            {
                                break;
                            }
                        }
                    }
                });
            }
        });
        let mut counter = [0; 16];
        backing.read(0, &mut counter).unwrap();
        assert_eq!(u128::from_le_bytes(counter), 4000, "{bytes} bytes");
        backing.write(0, &[0; 16]).unwrap();
    }
}
