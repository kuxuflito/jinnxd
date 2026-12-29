use jinnxd_content::{ExecutableImage, npdm::homebrew_default, parse_nro, parse_nso};
use jinnxd_kernel::PreparationLimits;

fn word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
pub fn image(nro: bool, program: &[u32]) -> ExecutableImage {
    let mut text = vec![0; 0x1000];
    word(&mut text, 0, 0x14000020); // B to the program after the NRO header.
    for (index, &instruction) in program.iter().enumerate() {
        word(&mut text, 0x80 + index * 4, instruction);
    }
    text[0xff8..].copy_from_slice(&17u64.to_le_bytes());
    let mut ro = vec![0; 0x1000];
    ro[..8].copy_from_slice(&35u64.to_le_bytes());
    let data = vec![0; 0x1000];
    if nro {
        let mut bytes = vec![0; 0x4000];
        bytes[..0x1000].copy_from_slice(&text);
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        word(&mut bytes, 0x18, 0x4000);
        for (header, start) in [(0x20, 0), (0x28, 0x2000), (0x30, 0x3000)] {
            word(&mut bytes, header, start);
            word(&mut bytes, header + 4, 0x1000);
        }
        word(&mut bytes, 0x38, 0x1000);
        bytes[0x2000..0x3000].copy_from_slice(&ro);
        bytes[0x3000..].copy_from_slice(&data);
        parse_nro(&bytes, 0x10000).unwrap()
    } else {
        let mut bytes = vec![0; 0x3100];
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, start) in [
            (0x10, 0x100, 0),
            (0x20, 0x1100, 0x2000),
            (0x30, 0x2100, 0x3000),
        ] {
            word(&mut bytes, header, file);
            word(&mut bytes, header + 4, start);
            word(&mut bytes, header + 8, 0x1000);
        }
        word(&mut bytes, 0x3c, 0x1000);
        bytes[0x100..0x1100].copy_from_slice(&text);
        bytes[0x1100..0x2100].copy_from_slice(&ro);
        bytes[0x2100..].copy_from_slice(&data);
        parse_nso(&bytes, 0x10000).unwrap()
    }
}
pub fn input(images: &[ExecutableImage]) -> jinnxd_kernel::ProcessMemoryInput {
    jinnxd_kernel::ProcessMemoryInput::application(
        images,
        &homebrew_default(),
        b"execution",
        0,
        PreparationLimits {
            max_modules: 2,
            max_code_bytes: 0x20000,
            max_metadata_bytes: 0x40000,
        },
        jinnxd_kernel::PreparationOptions::default(),
    )
    .unwrap()
}
