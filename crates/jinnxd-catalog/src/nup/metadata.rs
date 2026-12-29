use crate::{ApplicationInfo, ContentMetadata, Result};
use jinnxd_content::{
    GuestTarget,
    cnmt::ContentMetaType,
    nacp::Nacp,
    nup::{NupKind, NupMetadata, NupPackage},
};
use std::{collections::BTreeMap, path::Path};

const LANGUAGES: [&str; 18] = [
    "en-us", "en-gb", "ja", "fr", "de", "es-419", "es", "it", "nl", "fr-ca", "pt", "ru", "ko",
    "zh-hant", "zh-hans", "pt-br", "pl", "th",
];

fn localized<T>(values: &BTreeMap<String, T>, language: usize) -> Option<&T> {
    let tag = LANGUAGES.get(language)?;
    values
        .get(*tag)
        .or_else(|| values.get(tag.split('-').next().unwrap_or(tag)))
}
fn title(meta: &NupMetadata, language: usize) -> Option<&str> {
    localized(&meta.titles, language)
        .map(String::as_str)
        .or(meta.name.as_deref())
}

pub(super) fn control(package: &NupPackage) -> Result<Nacp> {
    match &package.metadata.control {
        Some(bytes) => Ok(Nacp::parse(bytes)?),
        // Empty control data preserves the runtime's unpacked-save fallback.
        None => Ok(Nacp::empty()),
    }
}

pub(super) fn info(
    path: &Path,
    package: &NupPackage,
    language: usize,
) -> Result<(ApplicationInfo, Nacp)> {
    let control = control(package)?;
    let mut info = ApplicationInfo {
        path: path.to_owned(),
        application_id: package.title_id & !0xf,
        name: String::new(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: std::fs::metadata(path)?.len(),
        control_present: false,
        own_update: false,
        target: GuestTarget::Nx1,
    };
    crate::library::apply_control(&mut info, &control, language)?;
    let meta = &package.metadata;
    if let Some(title) = title(meta, language) {
        info.name = title.to_owned();
    }
    if info.name.is_empty() {
        info.name = format!("{:016X}", info.application_id);
    }
    if let Some(publisher) = &meta.publisher {
        info.publisher = publisher.clone();
    }
    if let Some(version) = &meta.display_version {
        info.display_version = version.clone();
    }
    if info.display_version.is_empty() {
        info.display_version = package.version.to_string();
    }
    Ok((info, control))
}

pub(super) fn icon(package: &NupPackage, language: usize) -> Result<Option<Vec<u8>>> {
    let meta = &package.metadata;
    let icon = localized(&meta.icons, language).or(meta.icon.as_ref());
    if icon.is_some_and(|bytes| bytes.len() > 4 << 20) {
        return Err(crate::CatalogError::ResourceLimit);
    }
    Ok(icon.cloned())
}

pub(super) fn content(package: &NupPackage) -> ContentMetadata {
    let update = package.kind == NupKind::Update;
    ContentMetadata {
        title_id: package.title_id,
        application_id: package.title_id & !0xf,
        version: package.version,
        meta_type: if update {
            ContentMetaType::PATCH
        } else {
            ContentMetaType::APPLICATION
        },
        patch_id: 0,
        minimum_system_version: 0,
        minimum_application_version: 0,
        digest: [0; 32],
        content: Vec::new(),
        meta: Vec::new(),
    }
}
