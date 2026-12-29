use super::{Cancellation, Cancelled};
use crate::config::Config;
use jinnxd_local::{
    CacheFile, CacheManifest, CacheTarget, Client, ClientError, ObjectError, ObjectId, Release,
    StagedObject,
};
use jinnxd_runtime::prepared_files;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io,
    path::{Path, StripPrefixError},
};

const MAX_RECORD_BYTES: u64 = 64 << 20;
const MAX_PROFILES: usize = 64;
const MAX_SHADER_RECORDS: usize = 8192;

#[derive(Debug, thiserror::Error)]
pub(super) enum Error {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error(transparent)]
    Path(#[from] StripPrefixError),
    #[error("Cache for {program:016x}: {source}")]
    Lock { program: u64, source: io::Error },
}

pub(super) fn publish(
    directory: &Path,
    config: &Config,
    release: &Release,
    client: &Client,
    target: &CacheTarget,
    cancel: &Cancellation,
) -> Result<(), Error> {
    cancel.check()?;
    let runtime = config.runtime_options().map_err(Error::Config)?;
    let profile = matches!(target, CacheTarget::CpuProfile { .. });
    if config.launch.romfs.is_some()
        || (profile && !runtime.cpu.persistent_cache)
        || (!profile && !runtime.gpu.shader_cache)
        || !client.may_contribute(target)?
    {
        return Ok(());
    }
    let data = &runtime.data_directory;
    let program = super::cache::release_program_id(release);
    if !super::cache::uses_release_cache(config, data, program) {
        return Ok(());
    }
    let staging = tempfile::tempdir_in(directory)?;
    let mut snapshot = Snapshot::new(staging.path(), client, &release.id, target, profile)?;
    let cache = super::cache::cache_root_for_release(data, release);
    {
        cancel.check()?;
        let _lock = prepared_files::lock_cache_for_installer(data, program)
            .map_err(|source| Error::Lock { program, source })?;
        snapshot.collect(&cache, program, cancel)?;
    }
    snapshot.upload(client, &release.id, cancel)
}

struct Snapshot<'a> {
    directory: &'a Path,
    target: &'a CacheTarget,
    known: BTreeSet<(u64, Vec<String>)>,
    files: Vec<CacheFile>,
    subdirectory: &'static str,
    limit: usize,
}

impl<'a> Snapshot<'a> {
    fn new(
        directory: &'a Path,
        client: &Client,
        release: &ObjectId,
        target: &'a CacheTarget,
        profile: bool,
    ) -> Result<Self, Error> {
        let known = if profile {
            BTreeSet::new()
        } else {
            match client.cache_manifest(release, target) {
                Ok(manifest) => manifest
                    .files
                    .into_iter()
                    .map(|file| (file.program_id, file.components))
                    .collect(),
                Err(ClientError::Status(404)) => BTreeSet::new(),
                Err(error) => return Err(error.into()),
            }
        };
        let (subdirectory, limit) = if profile {
            ("cpu/0", MAX_PROFILES)
        } else {
            ("shader", MAX_SHADER_RECORDS)
        };
        Ok(Self {
            directory,
            target,
            known,
            files: Vec::new(),
            subdirectory,
            limit,
        })
    }

    fn collect(&mut self, cache: &Path, program: u64, cancel: &Cancellation) -> Result<(), Error> {
        let mut pending = vec![cache.join(self.subdirectory)];
        while let Some(folder) = pending.pop() {
            let rows = match fs::read_dir(folder) {
                Ok(rows) => rows,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            for row in rows {
                cancel.check()?;
                if self.files.len() >= self.limit {
                    return Ok(());
                }
                let row = row?;
                let path = row.path();
                let kind = row.file_type()?;
                if kind.is_dir() {
                    pending.push(path);
                } else if kind.is_file() {
                    self.capture(cache, &path, program)?;
                }
            }
        }
        Ok(())
    }

    fn capture(&mut self, cache: &Path, path: &Path, program: u64) -> Result<(), Error> {
        let components = path
            .strip_prefix(cache)?
            .iter()
            .map(|part| part.to_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>();
        let Some(components) = components else {
            return Ok(());
        };
        if !self.target.accepts_contribution(program, &components)
            || self.known.contains(&(program, components.clone()))
        {
            return Ok(());
        }
        let source = File::open(path)?;
        let length = source.metadata()?.len();
        if length == 0 || length > MAX_RECORD_BYTES {
            return Ok(());
        }
        let object = if matches!(self.target, CacheTarget::ShaderCapture { .. }) {
            let Some(input) = prepared_files::export_shader_capture(path)? else {
                return Ok(());
            };
            StagedObject::copy(self.directory, "", input.as_slice(), input.len() as u64)
        } else {
            StagedObject::copy(self.directory, "", source, length)
        }?;
        let descriptor = object.object().clone();
        object.publish(&self.directory.join(descriptor.id.to_string()))?;
        self.files.push(CacheFile {
            program_id: program,
            components,
            object: descriptor,
        });
        Ok(())
    }

    fn upload(
        mut self,
        client: &Client,
        release: &ObjectId,
        cancel: &Cancellation,
    ) -> Result<(), Error> {
        if self.files.is_empty() {
            return Ok(());
        }
        self.files.sort_by(|left, right| {
            (left.program_id, &left.components).cmp(&(right.program_id, &right.components))
        });
        for file in &self.files {
            cancel.check()?;
            client.upload_contribution(
                self.target,
                release,
                &file.object,
                &self.directory.join(file.object.id.to_string()),
            )?;
        }
        cancel.check()?;
        let generation = CacheManifest::content_id(release, self.target, &self.files)?;
        Ok(client.publish_contribution(&CacheManifest {
            release: release.clone(),
            target: self.target.clone(),
            generation,
            files: self.files,
        })?)
    }
}
