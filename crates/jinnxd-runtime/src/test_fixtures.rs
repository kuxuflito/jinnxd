/// The default homebrew metadata with the supplied program ID.
pub(super) fn program_npdm(program_id: u64) -> Vec<u8> {
    let mut bytes = include_bytes!("../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    let aci = u32::from_le_bytes(bytes[0x70..0x74].try_into().unwrap()) as usize;
    bytes[aci + 0x10..aci + 0x18].copy_from_slice(&program_id.to_le_bytes());
    bytes
}
