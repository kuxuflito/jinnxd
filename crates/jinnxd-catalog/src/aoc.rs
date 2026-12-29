use crate::{
    LaunchOptions, PackageFormat, Result, SelectionStore, archive,
    compressed_package::CompressedPackage,
};
use jinnxd_content::{keys::KeySet, nca::NcaSectionRole};
use jinnxd_filesystem::{ContentStream, Storage, StreamStorage};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddOnContent {
    pub container: PathBuf,
    pub nca_path: Option<String>,
}
#[derive(Clone, Default)]
pub struct AddOnContentCatalog {
    items: BTreeMap<u64, AddOnContent>,
    selections: Option<SelectionStore>,
}
impl AddOnContentCatalog {
    /// Uses the game's data directory for decompressed add-on content.
    pub fn with_selections(selections: SelectionStore) -> Self {
        Self {
            selections: Some(selections),
            ..Self::default()
        }
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn title_ids(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.items.keys().copied()
    }
    pub fn get(&self, title_id: u64) -> Option<&AddOnContent> {
        self.items.get(&title_id)
    }
    /// Duplicate title IDs retain their first item, whatever their versions. An
    /// insertion remains visible if opening its package then fails.
    pub fn add(
        &mut self,
        title_id: u64,
        container: PathBuf,
        nca_path: Option<String>,
        merged: bool,
        keys: &mut KeySet,
    ) -> Result<bool> {
        if self.items.contains_key(&title_id) {
            return Ok(false);
        }
        self.items.insert(
            title_id,
            AddOnContent {
                container: container.clone(),
                nca_path,
            },
        );
        if !merged && crate::ContentFormat::of(&container) != Some(crate::ContentFormat::Nup) {
            let fs = archive::open_package(&container)?;
            archive::import_tickets(fs.as_ref(), keys)?;
        }
        Ok(true)
    }
    pub fn open_data(
        &self,
        title_id: u64,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<Option<Arc<dyn Storage>>> {
        let Some(item) = self.items.get(&title_id) else {
            return Ok(None);
        };
        if crate::ContentFormat::of(&item.container) == Some(crate::ContentFormat::Nup) {
            return crate::nup::addon_storage(&item.container, title_id, item.nca_path.as_deref())
                .map(Some);
        }
        let Some(
            format @ (PackageFormat::Nsp
            | PackageFormat::Xci
            | PackageFormat::Nsz
            | PackageFormat::Xcz),
        ) = PackageFormat::of(&item.container)
        else {
            return Ok(None);
        };
        let fs = archive::open_package(&item.container)?;
        let fs = if format.is_compressed() {
            let selections = self
                .selections
                .as_ref()
                .ok_or(crate::CatalogError::UnsupportedInput)?;
            Arc::new(CompressedPackage::open(
                fs,
                selections,
                keys.key("header_key"),
            )?)
        } else {
            fs
        };
        let nca = archive::open_nca(
            fs.as_ref(),
            item.nca_path
                .as_deref()
                .ok_or(crate::CatalogError::NullDlcPath)?,
            keys,
            options.encoding,
            options.nca_limits,
        )?;
        let index = nca
            .section_index(NcaSectionRole::Data)
            .ok_or(crate::CatalogError::UnsupportedInput)?;
        let reader = nca.open_section(
            index,
            archive::section_keys(&nca, index, keys, options.encoding)?,
            options.integrity,
        )?;
        Ok(Some(Arc::new(StreamStorage::new(ContentStream::new(
            reader,
        ))?)))
    }
}
