mod data;
mod database;
mod random;
mod tables;
#[cfg(test)]
mod tests;
pub use data::MII_AUTHOR_ID;
pub use database::MiiDatabase;
mod service;
pub use service::{MiiImageService, MiiStaticService};

/// Default character used by the NFP registration info, with a fresh Mii ID.
pub(crate) fn default_char_info(nickname: &str) -> std::io::Result<[u8; 0x58]> {
    let mut info = data::CoreData::default_mii(0)
        .to_char_info(data::make_id()?)
        .0;
    info[16..38].fill(0);
    for (i, unit) in nickname.encode_utf16().take(11).enumerate() {
        info[16 + i * 2..18 + i * 2].copy_from_slice(&unit.to_le_bytes());
    }
    Ok(info)
}
