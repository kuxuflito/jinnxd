use super::wire::*;
use crate::nv::IoctlBuffer;
use jinnxd_common::host_time::HostInstant;
use jinnxd_ipc::ServiceFault;
use std::sync::OnceLock;
static START: OnceLock<HostInstant> = OnceLock::new();
pub(super) fn start_timer() {
    START.get_or_init(HostInstant::now);
}
/// The GPU a session's `nvhost-ctrl-gpu` reports.
#[derive(Clone, Copy)]
pub(super) enum GpuModel {
    /// The Switch's Maxwell GPU, chip 0x12B.
    Gm20b,
    /// The Switch 2's Ampere GPU, chip 0x17E. The Switch 2 SDK opens its
    /// `nvdrv` through the graphics supervisor and its graphics driver
    /// rejects the Maxwell chip.
    Ga10f,
}
impl GpuModel {
    /// Bytes of the characteristics block this GPU's driver fills in.
    fn characteristics_size(self) -> usize {
        match self {
            Self::Gm20b => GM20B_CHARACTERISTICS_SIZE,
            Self::Ga10f => GA10F_CHARACTERISTICS_SIZE,
        }
    }
    /// The architecture of the GPU's command and shader programs.
    pub(super) fn architecture(self) -> jinnxd_gpu::GpuArchitecture {
        match self {
            Self::Gm20b => jinnxd_gpu::GpuArchitecture::Maxwell,
            Self::Ga10f => jinnxd_gpu::GpuArchitecture::Ampere,
        }
    }
}
const GM20B_CHARACTERISTICS_SIZE: usize = 0xa0;
const GA10F_CHARACTERISTICS_SIZE: usize = 0xd0;
/// TSG flag (bit 8) and TSG subcontext flag (bit 22): the Switch 2 SDK sizes
/// each TSG's subcontext allocator from [`GA10F_MAX_SUBCONTEXTS`] only when
/// both are set.
const GA10F_TSG_FLAGS: u64 = 1 << 8 | 1 << 22;
/// Syncpoint address (bit 26), mapping modify (bit 34) and remap (bit 35).
const GA10F_MEMORY_FLAGS: u64 = 1 << 26 | 1 << 34 | 1 << 35;
/// 2D, 3D, compute, inline-to-memory and ZBC engines (bits 40 to 44).
const GA10F_ENGINE_FLAGS: u64 = 0x1f << 40;
/// The Switch 2 layout holds nine s16 interface versions at 0x70..=0x80
/// where the Switch layout has its FBP and LTC counts.
const GA10F_INTERFACE_VERSIONS: std::ops::RangeInclusive<usize> = 0x70..=0x80;
const GA10F_INTERFACE_VERSION: i16 = 0x40;
const GA10F_MAX_SUBCONTEXTS_OFFSET: usize = 0xb4;
/// Ampere VEIDs per TSG.
const GA10F_MAX_SUBCONTEXTS: u32 = 64;
/// The characteristics flags both GPU models report.
const BASE_FLAGS: u32 = 0x55;

/// The characteristics block of `model`, `model.characteristics_size()`
/// bytes long followed by zeroes.
fn characteristics(model: GpuModel) -> Result<[u8; GA10F_CHARACTERISTICS_SIZE], ServiceFault> {
    let mut chars = [0; GA10F_CHARACTERISTICS_SIZE];
    for (offset, value) in [
        (0, 0x120),
        (4, 0xb),
        (8, 0xa1),
        (12, 1),
        (32, 2),
        (36, 0x20),
        (40, 0x20000),
        (44, 0x20000),
        (48, 0x1b),
        (52, 0x30000),
        (56, 1),
        (60, 0x503),
        (64, 0x503),
        (68, 0x80),
        (72, 0x28),
        (80, BASE_FLAGS),
        (88, 0x902d),
        (92, 0xb197),
        (96, 0xb1c0),
        (100, 0xb06f),
        (104, 0xa140),
        (108, 0xb0b5),
        (112, 1),
        (120, 2),
        (124, 1),
        (132, 1),
        (136, 0x21d70),
    ] {
        put32(&mut chars, offset, value)?;
    }
    put64(&mut chars, 16, 0x40000)?;
    put64(&mut chars, 144, 0x6230326d67)?;
    if let GpuModel::Ga10f = model {
        for (offset, value) in [
            (0, 0x170),
            (4, 0xe),
            (32, 6),
            (60, 0x808),
            (64, 0x808),
            (92, 0xc797),
            (96, 0xc7c0),
            (100, 0xc56f),
            (108, 0xc7b5),
        ] {
            put32(&mut chars, offset, value)?;
        }
        put64(
            &mut chars,
            80,
            u64::from(BASE_FLAGS) | GA10F_TSG_FLAGS | GA10F_MEMORY_FLAGS | GA10F_ENGINE_FLAGS,
        )?;
        put64(&mut chars, 144, 0x6630316167)?;
        for offset in GA10F_INTERFACE_VERSIONS.step_by(2) {
            chars[offset..offset + 2].copy_from_slice(&GA10F_INTERFACE_VERSION.to_le_bytes());
        }
        put32(
            &mut chars,
            GA10F_MAX_SUBCONTEXTS_OFFSET,
            GA10F_MAX_SUBCONTEXTS,
        )?;
    }
    Ok(chars)
}
/// `{engine_id, engine_instance, runlist_id, reserved}` items of
/// `GET_ENGINE_INFO`: the graphics engine on runlist 0 and one asynchronous
/// copy engine on runlist 1. The Switch 2 SDK picks a channel's runlist from
/// this list.
const ENGINES: [[u32; 4]; 2] = [[ENGINE_GRAPHICS, 0, 0, 0], [ENGINE_ASYNC_COPY, 0, 1, 0]];
const ENGINE_GRAPHICS: u32 = 0;
const ENGINE_ASYNC_COPY: u32 = 2;
const ENGINE_ITEM_SIZE: usize = 16;
/// `GET_ENGINE_INFO {u32 buffer_size, u32 reserved, u64 buffer}`: a zero
/// size asks for the size of the whole list; otherwise as many items as fit
/// are written to the inline output and the size reports what was written.
fn get_engine_info(
    a: &mut IoctlBuffer<'_>,
    inline: &mut IoctlBuffer<'_>,
    variant: u32,
) -> Result<(), ServiceFault> {
    let requested = u32_at(a, 0)? as usize;
    let count = if requested == 0 {
        ENGINES.len()
    } else {
        let room = if variant == 12 { inline.len() } else { 0 };
        let count = (requested.min(room) / ENGINE_ITEM_SIZE).min(ENGINES.len());
        for (index, item) in ENGINES[..count].iter().enumerate() {
            for (field, value) in item.iter().enumerate() {
                put32(inline, index * ENGINE_ITEM_SIZE + field * 4, *value)?;
            }
        }
        count
    };
    put32(a, 0, (count * ENGINE_ITEM_SIZE) as u32)
}
pub(super) fn ioctl(
    command: Ioctl,
    a: &mut IoctlBuffer<'_>,
    inline: &mut IoctlBuffer<'_>,
    variant: u32,
    model: GpuModel,
) -> Result<u32, ServiceFault> {
    // `GetEngineInfo` (31) exists for the Switch 2 GPU only.
    if command.magic() != 0x47
        || (variant != 1 && !(variant == 12 && matches!(command.number(), 5 | 6 | 18 | 19 | 31)))
        || (command.number() == 31 && matches!(model, GpuModel::Gm20b))
    {
        return Err(fault("NV ioctl is not implemented"));
    }
    let size = match command.number() {
        1 => 4,
        2 => 40,
        3 => 44,
        6 => 24,
        18..=20 => 8,
        28 => 16,
        31 => 16,
        _ => 0,
    };
    require_size(a, size)?;
    if variant == 12 && command.number() == 6 {
        require_size(inline, 4)?;
    }
    match command.number() {
        1 => put32(a, 0, 1)?,
        2 => {
            for (i, value) in [0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10]
                .into_iter()
                .enumerate()
            {
                put32(a, i * 4, value)?
            }
        }
        3 => {
            if a.len() < 44 {
                return Err(fault("truncated NV argument"));
            }
            crate::stub!(class "ServiceNv", "ZbcSetTable");
        }
        5 => {
            let size = model.characteristics_size();
            require_size(a, 16 + size)?;
            if variant == 12 {
                require_size(inline, size)?;
            }
            let chars = characteristics(model)?;
            put64(a, 0, size as u64)?;
            if variant == 12 {
                inline.write(0, &chars[..size])?;
                a.copy_from(16, inline, 0, size)?;
            } else {
                a.write(16, &chars[..size])?;
            }
        }
        6 => {
            if u32_at(a, 0)? != 0 {
                let mask = if variant == 12 {
                    put32(inline, 0, 3)?;
                    u32_at(inline, 0)?
                } else {
                    3
                };
                put32(a, 16, mask)?;
            }
        }
        18 => {
            crate::stub!(class "ServiceNv", "NumVsms");
            put32(a, 0, 2)?
        }
        19 => {
            crate::stub!(class "ServiceNv", "VsmsMapping");
            a.write(0, &[0, 0, 0, 1])?;
        }
        20 => {
            crate::stub!(class "ServiceNv", "GetActiveSlotMask");
            put32(a, 0, 7)?;
            put32(a, 4, 1)?;
        }
        28 => {
            put64(
                a,
                0,
                START.get_or_init(HostInstant::now).elapsed().as_nanos() as u64
                    & 0x00ffffffffffffff,
            )?;
        }
        31 => get_engine_info(a, inline, variant)?,
        _ => return Err(fault("NV ioctl is not implemented")),
    }
    Ok(0)
}
