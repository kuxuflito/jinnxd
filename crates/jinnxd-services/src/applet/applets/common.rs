//! `CommonArguments`: the first normal input of the error and browser applets.
use crate::application::wire;
use jinnxd_ipc::ServiceFault;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CommonArguments {
    pub version: u32,
    pub structure_size: u32,
    pub applet_version: u32,
    pub theme_color: u32,
    pub play_startup_sound: bool,
    pub system_ticks: u64,
}
impl CommonArguments {
    /// Sequential layout with 8-byte packing: 32 bytes.
    pub(crate) const SIZE: usize = 32;
    /// Faults when the storage is shorter than the structure.
    pub(crate) fn parse(data: &[u8]) -> Result<Self, ServiceFault> {
        let data = read_struct(data, Self::SIZE)?;
        let word = |offset: usize| u32_at(data, offset);
        Ok(Self {
            version: word(0),
            structure_size: word(4),
            applet_version: word(8),
            theme_color: word(12),
            play_startup_sound: data[16] != 0,
            system_ticks: u64_at(data, 24),
        })
    }
}

/// The leading `size` bytes of an applet storage; shorter input is a host
/// fault.
pub(crate) fn read_struct(data: &[u8], size: usize) -> Result<&[u8], ServiceFault> {
    data.get(..size).ok_or_else(|| {
        wire::native(format!(
            "applet storage of {} bytes is shorter than its {size}-byte structure",
            data.len()
        ))
    })
}
pub(crate) fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
}
pub(crate) fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}
pub(crate) fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}
pub(crate) use super::super::am::log_bool;
/// An enum value as the logs print it: its name, or the number when it has none.
pub(crate) fn enum_name(names: &[(i64, &str)], value: i64) -> String {
    names
        .iter()
        .find(|(v, _)| *v == value)
        .map_or_else(|| value.to_string(), |(_, name)| (*name).to_owned())
}

#[cfg(test)]
mod tests {
    use super::CommonArguments;

    #[test]
    fn common_arguments_use_packed_layout_and_reject_short_storage() {
        let mut data = [0u8; 33];
        data[8..12].copy_from_slice(&0x50000u32.to_le_bytes());
        data[16] = 1;
        data[24..32].copy_from_slice(&77u64.to_le_bytes());
        let parsed = CommonArguments::parse(&data).unwrap();
        assert_eq!(parsed.applet_version, 0x50000);
        assert!(parsed.play_startup_sound);
        assert_eq!(parsed.system_ticks, 77);
        assert!(CommonArguments::parse(&data[..31]).is_err());
    }
}
