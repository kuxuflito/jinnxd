use crate::test_support as loading;
use crate::{
    AddressSpaceMode, KernelError, PageState, Permission, PreparationError, PreparationLimits,
};
use jinnxd_content::{
    npdm::{homebrew_default, parse_npdm},
    parse_nso,
};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
fn word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn nso(text: u32, ro: u32, data: u32, bss: u32) -> jinnxd_content::ExecutableImage {
    let mut bytes = vec![0; 0x109];
    bytes[..4].copy_from_slice(b"NSO0");
    for (header, file, offset, size) in [
        (0x10, 0x100, text, 4),
        (0x20, 0x104, ro, 3),
        (0x30, 0x107, data, 2),
    ] {
        word(&mut bytes, header, file);
        word(&mut bytes, header + 4, offset);
        word(&mut bytes, header + 8, size);
    }
    word(&mut bytes, 0x3c, bss);
    bytes[0x40..0x60].fill(0x42);
    bytes[0x100..0x104].copy_from_slice(&0xd4002461u32.to_le_bytes());
    bytes[0x104..].copy_from_slice(b"RO!RW");
    parse_nso(&bytes, 0x100000).unwrap()
}
fn limits() -> PreparationLimits {
    PreparationLimits {
        max_modules: 13,
        max_code_bytes: 0x100000,
        max_metadata_bytes: 0x40000,
    }
}
fn metadata(flags: u8) -> Vec<u8> {
    let mut raw = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    raw[0xc] = flags;
    raw
}
fn caps(raw: &mut [u8], words: &[u32]) {
    let aci = u32::from_le_bytes(raw[0x70..0x74].try_into().unwrap()) as usize;
    let start = aci + u32::from_le_bytes(raw[aci + 0x30..aci + 0x34].try_into().unwrap()) as usize;
    for (index, &value) in words.iter().enumerate() {
        word(raw, start + index * 4, value);
    }
    word(raw, aci + 0x34, words.len() as u32 * 4);
}
#[test]
fn modules_load_at_expected_addresses_with_bss_and_permissions() {
    let images = [nso(0, 0x2000, 0x4000, 0x2000), nso(0, 0x1000, 0x2000, 4)];
    let process = crate::ProcessMemoryInput::application(
        &images,
        &homebrew_default(),
        b"raw\0name",
        0x1234,
        limits(),
        crate::PreparationOptions::default(),
    )
    .and_then(loading::load)
    .unwrap();
    let base = 0x8500000;
    assert_eq!(process.entrypoint(), base);
    assert_eq!(process.code_range(), base..base + 0xa000);
    assert_eq!(process.modules()[1].base_address, base + 0x7000);
    assert_eq!(process.modules()[0].build_id, [0x42; 32]);
    assert_eq!(process.fetch_word(base).unwrap(), 0xd4002461);
    let mut ro = [0; 3];
    process.read(base + 0x2000, &mut ro).unwrap();
    assert_eq!(&ro, b"RO!");
    let mut data = vec![0xcc; 0x2002];
    process.read(base + 0x4000, &mut data).unwrap();
    assert_eq!(&data[..2], b"RW");
    assert!(data[2..].iter().all(|byte| *byte == 0));
    assert_eq!(
        process.page_at(base).unwrap().permission,
        Permission::ReadExecute
    );
    assert_eq!(
        process.page_at(base + 0x1000).unwrap().permission,
        Permission::None
    );
    assert_eq!(
        process.page_at(base + 0x2000).unwrap().permission,
        Permission::Read
    );
    let last = process.page_at(base + 0x6001).unwrap();
    assert_eq!(last.permission, Permission::ReadWrite);
    assert_eq!(last.state, PageState::CodeMutable);
    assert_eq!(last.range, base + 0x6000..base + 0x7000);
    assert!(process.page_at(base - 1).is_none());
    assert_eq!(process.metadata().name, b"raw\0name");
    assert_eq!(process.metadata().program_id, 0x1234);
    assert_eq!(process.metadata().creation_flags, 0x43);
    assert_eq!(process.metadata().main_thread_stack_size, 0x100000);
    assert!(process.capabilities().permits_priority(44));
    assert!(process.capabilities().permits_core(0));
}
#[test]
fn host_access_rejects_holes_and_bounds_without_partial_copies() {
    let process = crate::ProcessMemoryInput::application(
        &[nso(0, 0x2000, 0x4000, 0)],
        &homebrew_default(),
        b"test",
        0,
        limits(),
        crate::PreparationOptions::default(),
    )
    .and_then(loading::load)
    .unwrap();
    let base = process.entrypoint();
    let boundary = process.code_range().end;
    assert!(matches!(
        process.retained_owner().device_view().validate_mapped_range(boundary, 1),
        Err(GuestMemoryError::Unmapped { address }) if address == boundary
    ));
    process.write(boundary - 4, b"tail").unwrap();
    let mut output = [0xcc; 8];
    assert!(matches!(
        process.read(boundary - 4, &mut output),
        Err(GuestMemoryError::Unmapped { address }) if address == boundary - 4
    ));
    assert_eq!(output, [0xcc; 8]);
    assert_eq!(process.fetch_word(base).unwrap(), 0xd4002461);
    process.write(base + 0x4000, b"OK").unwrap();
    let mut data = [0; 2];
    process.read(base + 0x4000, &mut data).unwrap();
    assert_eq!(&data, b"OK");
    assert!(
        matches!(process.read(base - 1, &mut data), Err(GuestMemoryError::Unmapped { address }) if address == base - 1)
    );
    assert!(matches!(
        process.read(u64::MAX, &mut data),
        Err(GuestMemoryError::Unmapped { address }) if address == u64::MAX
    ));
    assert_eq!(&data, b"OK");
    process
        .read(process.layout().address_space.end, &mut [])
        .unwrap();
}
#[test]
fn non_aslr_regions_and_instruction_width_are_independent() {
    let images = [nso(0, 0x1000, 0x2000, 0)];
    for (flags, mode, bits, entry) in [
        (0, AddressSpaceMode::Bit32, 32, 0x700000),
        (1, AddressSpaceMode::Bit32, 32, 0x8500000),
        (3, AddressSpaceMode::Bit36, 36, 0x8500000),
        (4, AddressSpaceMode::Bit32WithoutAlias, 32, 0x700000),
        (5, AddressSpaceMode::Bit32WithoutAlias, 32, 0x8500000),
        (7, AddressSpaceMode::Bit39, 39, 0x8500000),
    ] {
        let bytes = metadata(flags);
        let process = crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&bytes).unwrap(),
            b"layout",
            0,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load)
        .unwrap();
        let layout = process.layout();
        assert_eq!(layout.mode, mode);
        assert_eq!(layout.address_space, 0..1 << bits);
        assert_eq!(process.entrypoint(), entry);
        match mode {
            AddressSpaceMode::Bit32 => {
                assert_eq!(layout.alias, 0x40000000..0x80000000);
                assert_eq!(layout.heap, 0x80000000..0xc0000000);
                assert_eq!(layout.stack, 0x200000..0x40000000);
            }
            AddressSpaceMode::Bit32WithoutAlias => {
                assert_eq!(layout.alias, 0x40000000..0x40000000);
                assert_eq!(layout.heap, 0x40000000..0xc0000000);
            }
            AddressSpaceMode::Bit36 => {
                assert_eq!(layout.code, 0x8000000..0x80000000);
                assert_eq!(layout.alias, 0x80000000..0x200000000);
                assert_eq!(layout.heap, 0x200000000..0x380000000);
                assert_eq!(layout.tls_io, layout.stack);
            }
            AddressSpaceMode::Bit39 => {
                assert_eq!(
                    layout.code,
                    (entry & !0x1fffff)..((entry + 0x3000 + 0x1fffff) & !0x1fffff)
                );
                assert_eq!(layout.alias.start, layout.code.end + 0x1080000000);
                assert_eq!(layout.alias.end - layout.alias.start, 0x1000000000);
                assert_eq!(layout.stack.end - layout.stack.start, 0x80000000);
            }
        }
    }
}
#[test]
fn supported_effects_and_raw_segments_prepare_and_limits_fail() {
    // Segments that share a page cannot each get their own permission.
    assert!(matches!(
        crate::ProcessMemoryInput::application(
            &[nso(0, 8, 16, 0)],
            &homebrew_default(),
            b"overlap",
            0,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryState))
    ));
    let images = [nso(0, 0x1000, 0x2000, 0)];
    let raw = metadata(0x23);
    assert!(
        crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"test",
            0,
            limits(),
            crate::PreparationOptions::default()
        )
        .and_then(loading::load)
        .is_ok()
    );
    let mut raw = metadata(3);
    word(&mut raw, 0x14, 4096);
    assert_eq!(
        crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"test",
            0,
            limits(),
            crate::PreparationOptions::default()
        )
        .and_then(loading::load)
        .unwrap()
        .metadata()
        .system_resource_size,
        4096
    );
    for words in [&[0x7f][..], &[0x3ff], &[0x3f, 0xbf]] {
        let mut raw = metadata(3);
        caps(&mut raw, words);
        let process = crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"test",
            0,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load)
        .unwrap();
        assert!(process.page_at(0).is_none());
    }
    let mut raw = metadata(3);
    caps(&mut raw, &[0]);
    assert!(matches!(
        crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"test",
            0,
            limits(),
            crate::PreparationOptions::default()
        )
        .and_then(loading::load),
        Err(PreparationError::Kernel(KernelError::InvalidCapability))
    ));
    for restricted in [
        PreparationLimits {
            max_modules: 0,
            ..limits()
        },
        PreparationLimits {
            max_code_bytes: 0x2fff,
            ..limits()
        },
        PreparationLimits {
            max_metadata_bytes: 1,
            ..limits()
        },
    ] {
        assert!(matches!(
            crate::ProcessMemoryInput::application(
                &images,
                &homebrew_default(),
                b"test",
                0,
                restricted,
                crate::PreparationOptions::default()
            )
            .and_then(loading::load),
            Err(PreparationError::LimitExceeded)
        ));
    }
    assert!(matches!(
        crate::ProcessMemoryInput::application(
            &[],
            &homebrew_default(),
            b"test",
            0,
            limits(),
            crate::PreparationOptions::default()
        )
        .and_then(loading::load),
        Err(PreparationError::EmptyImages)
    ));
}
#[test]
fn metadata_outlives_input_and_keeps_the_handle_shift() {
    let images = [nso(0, 0x1000, 0x2000, 0)];
    let process = {
        let mut raw = metadata(3);
        caps(&mut raw, &[0x02007fff]);
        word(&mut raw, 0x18, 0xfffffff0);
        crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"owned",
            0xfeed,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load)
        .unwrap()
    };
    assert_eq!(process.metadata().version, -16);
    assert_eq!(process.capabilities().handle_table_size, 0);
    assert_eq!(
        process.metadata().access_control.kernel_capabilities,
        0x02007fffu32.to_le_bytes()
    );
    assert_eq!(
        process.fetch_word(process.entrypoint()).unwrap(),
        0xd4002461
    );
}

#[test]
fn nro_preparation_loads_segments_and_patched_padding() {
    let mut bytes = vec![0; 0x2002];
    word(&mut bytes, 0, 0xd503201f);
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    word(&mut bytes, 0x18, 0x2002);
    for (header, offset, size) in [(0x20, 0, 0x80), (0x28, 0x1000, 3), (0x30, 0x2000, 2)] {
        word(&mut bytes, header, offset);
        word(&mut bytes, header + 4, size);
    }
    word(&mut bytes, 0x38, 8);
    bytes[0x1000..0x1003].copy_from_slice(b"RO!");
    bytes[0x2000..].copy_from_slice(b"RW");
    let mut image = jinnxd_content::parse_nro(&bytes, 0x100000).unwrap();
    image.program_mut()[0x1003..0x2000].fill(0xa5);
    let process = crate::ProcessMemoryInput::application(
        &[image],
        &homebrew_default(),
        b"nro",
        0,
        limits(),
        crate::PreparationOptions::default(),
    )
    .and_then(loading::load)
    .unwrap();
    let base = process.entrypoint();
    assert_eq!(process.fetch_word(base).unwrap(), 0xd503201f);
    let mut ro = [0xcc; 16];
    process.read(base + 0x1000, &mut ro).unwrap();
    assert_eq!(&ro[..3], b"RO!");
    assert_eq!(&ro[3..], &[0xa5; 13]);
    assert_eq!(
        process.page_at(base + 0x1000).unwrap().permission,
        Permission::Read
    );
    let mut data = [0xcc; 10];
    process.read(base + 0x2000, &mut data).unwrap();
    assert_eq!(&data, b"RW\0\0\0\0\0\0\0\0");
    assert_eq!(process.modules()[0].bss, base + 0x2002..base + 0x200a);
}

#[test]
fn a32_loader_below_aslr_floor_fails_initial_code_mapping() {
    let images = [nso(0, 0x1000, 0x2000, 0)];
    for flags in [2, 6] {
        let raw = metadata(flags);
        let result = crate::ProcessMemoryInput::application(
            &images,
            &parse_npdm(&raw).unwrap(),
            b"a32",
            0,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load);
        assert!(matches!(
            result,
            Err(PreparationError::Kernel(error)) if error.result_code() == 0xdc01
        ));
    }
}

#[test]
fn loaded_bytes_bss_and_page_queries_match_the_recorded_loader() {
    for line in include_str!("../../tests/fixtures/load.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let number = |index: usize| fields[index].parse::<u32>().unwrap();
        let image = nso(number(2), number(3), number(4), number(5));
        let process = crate::ProcessMemoryInput::application(
            &[image],
            &homebrew_default(),
            b"reference-load",
            0,
            limits(),
            crate::PreparationOptions::default(),
        )
        .and_then(loading::load)
        .unwrap();
        assert_eq!(number(6), 0);
        let base = process.entrypoint();
        let pages: Vec<_> = fields[7].split(',').collect();
        let observed: Vec<_> = fields[8].split(',').collect();
        let count = (process.code_range().end - base) / 4096;
        for index in 0..count {
            let address = base + index * 4096;
            let info = process.page_at(address).unwrap();
            let state = if info.state == PageState::CodeStatic {
                3
            } else {
                4
            };
            assert_eq!(
                format!("{state}:{}", info.permission as u8),
                pages[index as usize],
                "{} page {index}",
                fields[1]
            );
            if info.permission != Permission::None {
                let mut bytes = [0; 8];
                process.read(address, &mut bytes).unwrap();
                let expected: Vec<_> = observed[index as usize]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                    .collect();
                assert_eq!(bytes.as_slice(), expected, "{} page {index}", fields[1]);
            }
        }
        let module = &process.modules()[0];
        assert_eq!(module.text.start - base, u64::from(number(9)));
        assert_eq!(
            (module.text.end - module.text.start + 4095) & !4095,
            u64::from(number(10))
        );
    }
}
