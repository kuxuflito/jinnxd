//! Bounded encoded icons; image decoding belongs to the presentation owner.
use crate::{
    CatalogError, ContentFormat, ContentLoader, LaunchOptions, Result,
    archive::{self, Nca},
    metadata::content_metadata,
};
use jinnxd_content::cnmt::{ContentMetaType, ContentType};
use jinnxd_filesystem::{FileSystem, OpenMode};
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const MAX_ICON: u64 = 4 << 20;
const LANGUAGES: [&str; 18] = [
    "AmericanEnglish",
    "BritishEnglish",
    "Japanese",
    "French",
    "German",
    "LatinAmericanSpanish",
    "Spanish",
    "Italian",
    "Dutch",
    "CanadianFrench",
    "Portuguese",
    "Russian",
    "Korean",
    "TraditionalChinese",
    "SimplifiedChinese",
    "BrazilianPortuguese",
    "Polish",
    "Thai",
];

impl ContentLoader {
    /// Returns owned PNG/JPEG bytes, never executable or complete RomFS images.
    pub fn inspect_artwork(
        &mut self,
        path: &Path,
        application_id: u64,
        options: LaunchOptions,
    ) -> Result<Option<Vec<u8>>> {
        match ContentFormat::of(path) {
            Some(ContentFormat::Nro) => nro_icon(path),
            Some(ContentFormat::Nup) => self.nup_icon(path, application_id, options),
            Some(ContentFormat::Package(_)) => self.package_icon(path, application_id, options),
            _ => Ok(None),
        }
    }

    /// The selected update's icon takes precedence; the game's own is used when
    /// the update has none or its icon can't be read.
    fn package_icon(
        &mut self,
        path: &Path,
        application_id: u64,
        options: LaunchOptions,
    ) -> Result<Option<Vec<u8>>> {
        let package = self.open_package(path)?;
        archive::import_tickets(package.as_ref(), self.keys_mut())?;
        let applications = content_metadata(
            &package,
            self.keys(),
            ContentMetaType::APPLICATION,
            options.encoding,
            options.nca_limits,
            options.integrity,
        )?;
        let Some(application) = applications
            .into_iter()
            .find(|item| item.application_id == application_id)
        else {
            return Ok(None);
        };
        if let (_, Some(control), Some(update)) =
            self.selected_update(path, crate::application_base(application_id), options)?
        {
            match self.archive_icon(&control, options) {
                Ok(Some(icon)) => return Ok(Some(icon)),
                Ok(None) => {}
                Err(error) => log::warn!(
                    target: "Library",
                    "Couldn't read the icon in the update {}: {error}",
                    update.display()
                ),
            }
        }
        let control = application.nca_by_type(
            package.as_ref(),
            self.keys(),
            ContentType::CONTROL,
            0,
            options.encoding,
            options.nca_limits,
        )?;
        match control {
            Some(control) => self.archive_icon(&control, options),
            None => Ok(None),
        }
    }

    fn archive_icon(&self, control: &Nca, options: LaunchOptions) -> Result<Option<Vec<u8>>> {
        let filesystem =
            archive::data_fs(control, self.keys(), options.encoding, options.integrity)?;
        control_icon(filesystem.as_ref(), options.language)
    }
}
fn control_icon(filesystem: &dyn FileSystem, language: usize) -> Result<Option<Vec<u8>>> {
    let preferred = LANGUAGES.get(language).copied();
    for name in preferred.into_iter().chain(
        LANGUAGES
            .into_iter()
            .filter(|name| Some(*name) != preferred),
    ) {
        let path = format!("/icon_{name}.dat");
        let Ok(file) = filesystem.open_file(&path, OpenMode::READ) else {
            continue;
        };
        let size = file.size()?;
        if size == 0 {
            continue;
        }
        if size > MAX_ICON {
            return Err(CatalogError::ResourceLimit);
        }
        let mut bytes = vec![0; size as usize];
        let mut position = 0;
        while position < bytes.len() {
            let count = file.read(position as i64, &mut bytes[position..])?;
            if count == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
            }
            position += count;
        }
        return Ok(Some(bytes));
    }
    Ok(None)
}
fn nro_icon(path: &Path) -> Result<Option<Vec<u8>>> {
    let mut file = fs::File::open(path)?;
    let length = file.metadata()?.len();
    if length < 0x20 {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(0x18))?;
    let mut offset = [0; 4];
    file.read_exact(&mut offset)?;
    let assets = u32::from_le_bytes(offset) as u64;
    if assets.checked_add(0x18).is_none_or(|end| end > length) {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(assets))?;
    let mut header = [0; 0x18];
    file.read_exact(&mut header)?;
    if &header[..4] != b"ASET" {
        return Ok(None);
    }
    let offset = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let size = u64::from_le_bytes(header[16..24].try_into().unwrap());
    if size == 0 {
        return Ok(None);
    }
    if size > MAX_ICON {
        return Err(CatalogError::ResourceLimit);
    }
    let position = assets
        .checked_add(offset)
        .filter(|start| start.checked_add(size).is_some_and(|end| end <= length))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "NRO icon is outside the file",
            )
        })?;
    file.seek(SeekFrom::Start(position))?;
    let mut bytes = vec![0; size as usize];
    file.read_exact(&mut bytes)?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nro_icon_reads_only_descriptor_range_and_rejects_oversize() {
        let path = std::env::temp_dir().join(format!("catalog-artwork-{}.nro", std::process::id()));
        let mut bytes = vec![0; 0x83];
        bytes[0x18..0x1c].copy_from_slice(&0x40u32.to_le_bytes());
        bytes[0x40..0x44].copy_from_slice(b"ASET");
        bytes[0x48..0x50].copy_from_slice(&0x40u64.to_le_bytes());
        bytes[0x50..0x58].copy_from_slice(&3u64.to_le_bytes());
        bytes[0x80..].copy_from_slice(b"art");
        fs::write(&path, &bytes).unwrap();
        assert_eq!(nro_icon(&path).unwrap().unwrap(), b"art");
        bytes[0x50..0x58].copy_from_slice(&(MAX_ICON + 1).to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert!(matches!(nro_icon(&path), Err(CatalogError::ResourceLimit)));
        fs::remove_file(path).unwrap();
    }
}
