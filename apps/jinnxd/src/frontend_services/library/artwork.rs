use super::{Stamp, cartridge_art};
use crate::frontend_services::Pending;
use jinnxd_catalog::{ContentLoader, LaunchOptions};
use jinnxd_host::frontend::services::Artwork;
use jinnxd_local::ObjectId;
use std::{
    cmp::Reverse,
    fs, io,
    path::{Path, PathBuf},
};

const MAX_THUMBNAIL_BYTES: u64 = 2 << 20;
const MAX_CACHED_THUMBNAILS: usize = 512;
const MAX_THUMBNAIL_CACHE_BYTES: u64 = 128 << 20;

pub(crate) struct ArtworkRequest {
    pub(crate) generation: u64,
    pub(crate) entries: Vec<(PathBuf, u64)>,
    pub(crate) loader: ContentLoader,
    pub(crate) options: LaunchOptions,
    pub(crate) cache: PathBuf,
}

#[derive(Default)]
pub(crate) struct ArtworkJobs {
    active: Option<Pending<(u64, Vec<Artwork>)>>,
    queued: Option<ArtworkRequest>,
    trimmed_cache: bool,
}

impl ArtworkJobs {
    pub(crate) fn request(&mut self, request: ArtworkRequest) {
        if !request.entries.is_empty() {
            self.queued = Some(request);
            self.start();
        }
    }

    pub(crate) fn poll(&mut self) -> Option<(u64, Vec<Artwork>)> {
        let completed = Pending::poll(&mut self.active);
        self.start();
        completed
    }

    fn start(&mut self) {
        if self.active.is_some() {
            return;
        }
        let Some(mut request) = self.queued.take() else {
            return;
        };
        let trim = !self.trimmed_cache;
        let worker = Pending::spawn("Library.Artwork", move || {
            let mut cached = false;
            let entries = std::mem::take(&mut request.entries)
                .into_iter()
                .filter_map(|(path, title)| request.thumbnail(path, title, &mut cached))
                .collect();
            if (trim || cached)
                && let Err(error) = trim_cache(&request.cache)
            {
                log::warn!(target: "Library", "Couldn't trim the thumbnail cache: {error}");
            }
            (request.generation, entries)
        });
        match worker {
            Ok(pending) => {
                self.trimmed_cache = true;
                self.active = Some(pending);
            }
            Err(error) => {
                log::warn!(target: "Library", "Couldn't start the artwork worker: {error}")
            }
        }
    }
}

impl ArtworkRequest {
    fn thumbnail(&mut self, path: PathBuf, title: u64, cached: &mut bool) -> Option<Artwork> {
        let key = self.thumbnail_path(&path, title);
        if let Some(cache) = &key {
            match read_thumbnail(cache) {
                Ok(Some(encoded)) => {
                    if let Some(art) = Artwork::decode(
                        crate::frontend_services::id(),
                        path.clone(),
                        title,
                        &encoded,
                    ) {
                        return Some(art);
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read a cached thumbnail: {error}")
                }
            }
        }
        let embedded = match self.loader.inspect_artwork(&path, title, self.options) {
            Ok(art) => art,
            Err(error) => {
                log::warn!(target: "Library", "Couldn't read the artwork of {}: {error}", path.display());
                None
            }
        };
        let id = crate::frontend_services::id();
        if let Some(embedded) = embedded
            && let Some(art) = Artwork::decode(id, path.clone(), title, &embedded)
        {
            if let Some(cache) = key
                && embedded.len() as u64 <= MAX_THUMBNAIL_BYTES
            {
                match jinnxd_catalog::write_file_atomically(&cache, &embedded) {
                    Ok(()) => *cached = true,
                    Err(error) => {
                        log::warn!(target: "Library", "Couldn't save a thumbnail: {error}")
                    }
                }
            }
            return Some(art);
        }
        let cartridge = cartridge_art(&path);
        Artwork::decode(id, path, title, cartridge)
    }

    fn thumbnail_path(&self, path: &Path, title: u64) -> Option<PathBuf> {
        let base = Stamp::read(path)?;
        let update = self
            .loader
            .selections()
            .saved_update(jinnxd_catalog::application_base(title), path)
            .ok()?
            .unwrap_or_default();
        let selected = Stamp::read(&update);
        let key =
            serde_json::to_vec(&(path, title, self.options.language, base, &update, selected))
                .ok()?;
        Some(self.cache.join(ObjectId::digest(&key).to_string()))
    }
}

fn trim_cache(directory: &Path) -> io::Result<()> {
    let files = match fs::read_dir(directory) {
        Ok(files) => files,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let mut thumbnails = Vec::new();
    for entry in files {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.parse::<ObjectId>().is_ok())
            && entry.file_type()?.is_file()
        {
            let metadata = entry.metadata()?;
            thumbnails.push((metadata.modified()?, metadata.len(), entry.path()));
        }
    }
    thumbnails.sort_unstable_by_key(|(modified, _, _)| Reverse(*modified));
    let mut bytes = 0u64;
    for (index, (_, length, path)) in thumbnails.into_iter().enumerate() {
        bytes = bytes.saturating_add(length);
        if (index >= MAX_CACHED_THUMBNAILS || bytes > MAX_THUMBNAIL_CACHE_BYTES)
            && let Err(error) = fs::remove_file(&path)
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!(target: "Library", "Couldn't remove cached thumbnail {}: {error}", path.display());
        }
    }
    Ok(())
}

fn read_thumbnail(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match fs::metadata(path) {
        Ok(meta) if meta.len() <= MAX_THUMBNAIL_BYTES => fs::read(path).map(Some),
        Ok(_) => Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}
