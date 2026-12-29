use crate::{
    CatalogError, Result,
    archive::{Nca, entries, open_nca, read_file, section_fs},
};
use jinnxd_content::{
    cnmt::{Cnmt, ContentEntry, ContentMetaType, ContentType, MetaEntry},
    keys::KeySet,
    nca::{IntegrityPolicy, NcaEncoding, NcaLimits},
};
use jinnxd_filesystem::FileSystem;
use std::sync::Arc;
#[derive(Clone, Debug)]
pub struct ContentMetadata {
    pub title_id: u64,
    pub application_id: u64,
    pub version: u32,
    pub meta_type: ContentMetaType,
    pub patch_id: u64,
    pub minimum_system_version: u32,
    pub minimum_application_version: u32,
    pub digest: [u8; 32],
    pub content: Vec<ContentEntry>,
    pub meta: Vec<MetaEntry>,
}
impl ContentMetadata {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let cnmt = Cnmt::parse(bytes, 65536)?;
        Ok(Self {
            title_id: cnmt.title_id,
            application_id: cnmt.application_id,
            version: cnmt.version,
            meta_type: cnmt.meta_type,
            patch_id: cnmt.patch_id,
            minimum_system_version: cnmt.minimum_system_version,
            minimum_application_version: cnmt.minimum_application_version,
            digest: *cnmt.digest,
            content: cnmt.content_entries().collect(),
            meta: cnmt.meta_entries().collect(),
        })
    }
    /// Selects by the low nibble of the NCA header's title ID; the CNMT IdOffset
    /// is ignored.
    pub(crate) fn nca_by_type(
        &self,
        fs: &dyn FileSystem,
        keys: &KeySet,
        kind: ContentType,
        index: u8,
        encoding: NcaEncoding,
        limits: NcaLimits,
    ) -> Result<Option<Nca>> {
        Ok(self
            .content_by_type(fs, keys, kind, index, encoding, limits)?
            .map(|(nca, _)| nca))
    }
    /// [`Self::nca_by_type`] with the content ID of the NCA it selects.
    pub(crate) fn content_by_type(
        &self,
        fs: &dyn FileSystem,
        keys: &KeySet,
        kind: ContentType,
        index: u8,
        encoding: NcaEncoding,
        limits: NcaLimits,
    ) -> Result<Option<crate::launch::ChosenNca>> {
        for content in self.content.iter().filter(|e| e.content_type == kind) {
            let nca = open_nca(
                fs,
                &format!("/{}.nca", crate::archive::hex(&content.id)),
                keys,
                encoding,
                limits,
            )?;
            if nca.info().program_id & 0xf == index as u64 {
                return Ok(Some((nca, content.id)));
            }
        }
        Ok(None)
    }
}
pub(crate) fn content_metadata(
    fs: &Arc<dyn FileSystem>,
    keys: &KeySet,
    kind: ContentMetaType,
    encoding: NcaEncoding,
    limits: NcaLimits,
    integrity: IntegrityPolicy,
) -> Result<Vec<ContentMetadata>> {
    content_metadata_versions(fs, keys, kind, encoding, limits, integrity, Versions::First)
}

#[derive(Clone, Copy)]
pub(crate) enum Versions {
    First,
    All,
}

pub(crate) fn content_metadata_versions(
    fs: &Arc<dyn FileSystem>,
    keys: &KeySet,
    kind: ContentMetaType,
    encoding: NcaEncoding,
    limits: NcaLimits,
    integrity: IntegrityPolicy,
    versions: Versions,
) -> Result<Vec<ContentMetadata>> {
    let label = match kind {
        ContentMetaType::APPLICATION => "Application",
        ContentMetaType::PATCH => "Patch",
        ContentMetaType::ADD_ON_CONTENT => "AddOnContent",
        _ => return Ok(Vec::new()),
    };
    let mut results = Vec::<ContentMetadata>::new();
    for name in entries(fs.as_ref())?
        .into_iter()
        .filter(|n| n.ends_with(".cnmt.nca"))
    {
        let nca = open_nca(fs.as_ref(), &format!("/{name}"), keys, encoding, limits)?;
        let data = match section_fs(&nca, 0, keys, encoding, integrity) {
            Ok(data) => data,
            Err(error) if cnmt_unavailable(&error) => continue,
            Err(error) => return Err(error),
        };
        let path = format!("/{label}_{:016x}.cnmt", nca.info().program_id);
        let bytes = match read_file(data.as_ref(), &path, 16 << 20) {
            Ok(v) => v,
            Err(error) if cnmt_unavailable(&error) => continue,
            Err(e) => return Err(e),
        };
        let meta = ContentMetadata::parse(&bytes)?;
        if meta.meta_type == kind
            && !results.iter().any(|m| {
                m.application_id == meta.application_id
                    && (matches!(versions, Versions::First) || m.version == meta.version)
            })
        {
            results.push(meta)
        }
    }
    Ok(results)
}
// GetCnmt skips filesystem result failures, but exceptions such as missing keys,
// unsupported formats and malformed CNMT bytes still fail the caller.
fn cnmt_unavailable(error: &CatalogError) -> bool {
    use jinnxd_content::{nca::NcaError, partition::PartitionError, romfs::RomFsError};
    matches!(
        error,
        CatalogError::Fs(_)
            | CatalogError::Partition(
                PartitionError::Io(_)
                    | PartitionError::InvalidMagic
                    | PartitionError::InvalidLayout
                    | PartitionError::InvalidName
                    | PartitionError::InvalidEntry
                    | PartitionError::OutOfRange
                    | PartitionError::HashMismatch
            )
            | CatalogError::RomFs(
                RomFsError::Io(_)
                    | RomFsError::InvalidLayout
                    | RomFsError::InvalidGraph
                    | RomFsError::InvalidEntry
                    | RomFsError::InvalidPath
                    | RomFsError::OutOfRange
            )
            | CatalogError::Nca(
                NcaError::IntegrityMismatch { .. }
                    | NcaError::InvalidCompression
                    | NcaError::OutOfRange
            )
    )
}
