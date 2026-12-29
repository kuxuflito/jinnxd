//! Vendor identification, driver descriptions and name-based hardware quirks.
use ash::vk;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    Amd,
    ImgTec,
    Intel,
    Nvidia,
    Arm,
    Broadcom,
    Qualcomm,
    Apple,
    Unknown,
}

impl Vendor {
    pub fn from_id(id: u32) -> Self {
        match id {
            0x1002 => Self::Amd,
            0x1010 => Self::ImgTec,
            0x106B => Self::Apple,
            0x10DE => Self::Nvidia,
            0x13B5 => Self::Arm,
            0x14E4 => Self::Broadcom,
            0x8086 => Self::Intel,
            0x5143 => Self::Qualcomm,
            _ => Self::Unknown,
        }
    }
}

/// The display name of a PCI or Khronos vendor id.
pub(crate) fn vendor_name(id: u32) -> String {
    match id {
        0x1002 => "AMD",
        0x1010 => "ImgTec",
        0x106B => "Apple",
        0x10DE => "NVIDIA",
        0x13B5 => "ARM",
        0x14E4 => "Broadcom",
        0x1AE0 => "Google",
        0x5143 => "Qualcomm",
        0x8086 => "Intel",
        0x10001 => "Vivante",
        0x10002 => "VeriSilicon",
        0x10003 => "Kazan",
        0x10004 => "Codeplay Software Ltd.",
        0x10005 => "Mesa",
        0x10006 => "PoCL",
        _ => return format!("0x{id:X}"),
    }
    .to_owned()
}

pub(crate) fn driver_name(id: vk::DriverId) -> String {
    const HONEYKRISP: vk::DriverId = vk::DriverId::from_raw(26);
    use vk::DriverId as D;
    let name = match id {
        D::AMD_PROPRIETARY => "AMD",
        D::AMD_OPEN_SOURCE => "AMD (Open)",
        D::MESA_RADV => "RADV",
        D::NVIDIA_PROPRIETARY => "NVIDIA",
        D::INTEL_PROPRIETARY_WINDOWS => "Intel",
        D::INTEL_OPEN_SOURCE_MESA => "Intel (Open)",
        D::IMAGINATION_PROPRIETARY => "Imagination",
        D::QUALCOMM_PROPRIETARY => "Qualcomm",
        D::ARM_PROPRIETARY => "ARM",
        D::GOOGLE_SWIFTSHADER => "SwiftShader",
        D::GGP_PROPRIETARY => "GGP",
        D::BROADCOM_PROPRIETARY => "Broadcom",
        D::MESA_LLVMPIPE => "LLVMpipe",
        D::MOLTENVK => "MoltenVK",
        D::COREAVI_PROPRIETARY => "CoreAVI",
        D::JUICE_PROPRIETARY => "Juice",
        D::VERISILICON_PROPRIETARY => "Verisilicon",
        D::MESA_TURNIP => "Turnip",
        D::MESA_V3DV => "V3DV",
        D::MESA_PANVK => "PanVK",
        D::SAMSUNG_PROPRIETARY => "Samsung",
        D::MESA_VENUS => "Venus",
        D::MESA_DOZEN => "Dozen",
        D::MESA_NVK => "NVK",
        D::IMAGINATION_OPEN_SOURCE_MESA => "Imagination (Open)",
        HONEYKRISP => "Honeykrisp",
        _ => return format!("{id:?}"),
    };
    name.to_owned()
}

/// Formats a packed Vulkan version as `major.minor.patch`.
pub(crate) fn standard_version(version: u32) -> String {
    format!(
        "{}.{}.{}",
        version >> 22,
        (version >> 12) & 0x3FF,
        version & 0xFFF
    )
}

/// Decodes `driverVersion`, whose packing NVIDIA and Intel's Windows driver
/// define differently from the Vulkan version layout.
pub(crate) fn driver_version(vendor_id: u32, raw: u32, windows: bool) -> String {
    if vendor_id == 0x10DE {
        return format!(
            "{}.{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 14) & 0xFF,
            (raw >> 6) & 0xFF,
            raw & 0x3F
        );
    }
    if vendor_id == 0x8086 && windows {
        return format!("{}.{}", raw >> 14, raw & 0x3FFF);
    }
    standard_version(raw)
}

/// Intel's Windows driver stores its four-part build version as the driver UUID text.
pub(crate) fn intel_windows_driver_version(uuid: &[u8; vk::UUID_SIZE]) -> Option<String> {
    let text = &uuid[..uuid.iter().position(|b| *b == 0).unwrap_or(uuid.len())];
    let text = std::str::from_utf8(text).ok()?;
    let parts: Vec<_> = text.split('.').collect();
    (parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())))
    .then(|| text.to_owned())
}

/// Every position following an occurrence of `prefix` in `name`.
fn after<'a>(name: &'a str, prefix: &'a str) -> impl Iterator<Item = &'a [u8]> + 'a {
    name.match_indices(prefix)
        .map(move |(i, _)| &name.as_bytes()[i + prefix.len()..])
}

fn digits(text: &[u8], count: usize) -> bool {
    text.len() >= count && text[..count].iter().all(u8::is_ascii_digit)
}

fn ends_number(text: &[u8], at: usize) -> bool {
    text.get(at).is_none_or(|b| !b.is_ascii_digit())
}

/// Device names that select GCN workarounds. The pattern also matches RDNA
/// models, including "Radeon RX 7900 XTX".
pub(crate) fn amd_gcn(name: &str) -> bool {
    fn three_digit(t: &[u8]) -> bool {
        t.first().is_some_and(|b| (b'2'..=b'6').contains(b))
            && digits(&t[1..], 2)
            && ends_number(t, 3)
    }
    fn model(t: &[u8]) -> bool {
        three_digit(t)
            || t.strip_prefix(b"M").is_some_and(three_digit)
            || t.first().is_some_and(|b| matches!(b, b'7' | b'8'))
                && digits(&t[1..], 3)
                && ends_number(t, 4)
            || t.starts_with(b"Fury")
            || t.starts_with(b"Nano")
    }
    name.contains("Pro Duo")
        || after(name, "Radeon ").any(|rest| {
            model(rest)
                || ["HD ", "R5 ", "R7 ", "R9 ", "RX "]
                    .iter()
                    .any(|p| rest.strip_prefix(p.as_bytes()).is_some_and(model))
        })
}

/// Device names of RDNA3-generation AMD hardware.
pub(crate) fn amd_rdna3(name: &str) -> bool {
    after(name, "Radeon ").any(|rest| {
        let integrated = rest.first().is_some_and(|b| matches!(b, b'7' | b'8'))
            && digits(&rest[1..], 2)
            && (rest.get(3).is_some_and(|b| matches!(b, b'M' | b'S'))
                || digits(&rest[1..], 3) && rest.get(4).is_some_and(|b| matches!(b, b'M' | b'S')));
        let workstation = ["PRO V7", "PRO W7"].iter().any(|p| {
            rest.strip_prefix(p.as_bytes())
                .is_some_and(|t| digits(t, 2))
        });
        let desktop = rest.strip_prefix(b"RX 7").is_some_and(|t| digits(t, 3));
        integrated || workstation || desktop
    })
}

/// The model number of an NVIDIA GeForce name such as "NVIDIA GeForce RTX 3060".
pub(crate) fn nvidia_model(name: &str) -> Option<u32> {
    after(name, "NVIDIA GeForce ").find_map(|rest| {
        let rest = rest
            .strip_prefix(b"R")
            .or_else(|| rest.strip_prefix(b"G"))
            .unwrap_or(rest);
        let rest = rest.strip_prefix(b"T")?;
        let rest = rest.strip_prefix(b"X").unwrap_or(rest);
        let rest = rest.strip_prefix(b" ")?;
        let len = if digits(rest, 4) {
            4
        } else if digits(rest, 3) {
            3
        } else {
            return None;
        };
        std::str::from_utf8(&rest[..len]).ok()?.parse().ok()
    })
}
