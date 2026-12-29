use axum::{
    Json,
    extract::{Path as Route, State},
    http::StatusCode,
    response::Response,
};
use jinnxd_local::{
    CacheFile, CacheManifest, CacheTarget, ObjectError, ObjectId, PreparationJob, Release,
    StagedObject,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::Arc,
};
mod profiles;
mod uploads;

pub(crate) use uploads::{Contribution, Uploads};

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("preparation produced no cache files")]
    Empty,
    #[error("invalid CPU profile contribution")]
    Profile,
    #[error("invalid cache preparation output")]
    Invalid,
    #[error("pending cache contribution storage is full")]
    UploadsFull,
}

pub(crate) struct Artifacts {
    root: PathBuf,
}

impl Artifacts {
    pub(crate) fn new(data: &Path) -> Self {
        Self {
            root: data.join("prepared"),
        }
    }

    pub(crate) fn publish(
        &self,
        data: &Path,
        release: &ObjectId,
        target: CacheTarget,
    ) -> Result<(), Error> {
        let mut files = Vec::new();
        for game in fs::read_dir(data.join("games"))? {
            let game = game?;
            if !game.file_type()?.is_dir() {
                continue;
            }
            let Some(program_id) = game
                .file_name()
                .to_str()
                .and_then(|name| u64::from_str_radix(name, 16).ok())
            else {
                continue;
            };
            let cache = game.path().join("cache");
            let subdirectory = match target {
                CacheTarget::Cpu { .. } | CacheTarget::CpuProfile { .. } => cache.join("cpu/0"),
                CacheTarget::Shader { .. }
                | CacheTarget::ShaderCapture { .. }
                | CacheTarget::ShaderScan { .. }
                | CacheTarget::ShaderTranslation { .. } => cache.join("shader"),
            };
            self.collect(&cache, subdirectory, program_id, &target, &mut files)?;
        }
        let complete =
            self.complete_prewarm_groups(&files, release, &target, |id| self.object_path(id))?;
        files.retain(|file| {
            prewarm_group(file).is_none_or(|group| has_prewarm_group(&complete, group))
        });
        if files.is_empty() {
            return Err(Error::Empty);
        }
        files.sort_by(|left, right| {
            (left.program_id, &left.components).cmp(&(right.program_id, &right.components))
        });
        let manifest = CacheManifest {
            release: release.clone(),
            generation: CacheManifest::content_id(release, &target, &files)?,
            target,
            files,
        };
        self.publish_manifest(&manifest)
    }

    pub(crate) fn validate_worker(
        &self,
        job: &PreparationJob,
        release: &Release,
        manifest: &CacheManifest,
        uploaded: impl Fn(&ObjectId) -> io::Result<bool>,
    ) -> Result<(), Error> {
        self.validate_files(job, release, manifest, uploaded, |id| self.object_path(id))
    }

    fn validate_files(
        &self,
        job: &PreparationJob,
        release: &Release,
        manifest: &CacheManifest,
        uploaded: impl Fn(&ObjectId) -> io::Result<bool>,
        source: impl Fn(&ObjectId) -> PathBuf,
    ) -> Result<(), Error> {
        let mut paths = BTreeSet::new();
        if manifest.release != job.release
            || manifest.target != job.target
            || manifest.files.is_empty()
            || manifest.files.len() > 8192
            || CacheManifest::content_id(&job.release, &job.target, &manifest.files)?
                != manifest.generation
        {
            return Err(Error::Invalid);
        }
        let expected_program = release.application_id | u64::from(release.program_index);
        for file in &manifest.files {
            if file.program_id != expected_program
                || !job.target.accepts_path(file.program_id, &file.components)
                || !paths.insert((
                    file.program_id,
                    file.components.join("/").to_ascii_lowercase(),
                ))
                || !uploaded(&file.object.id)?
            {
                return Err(Error::Invalid);
            }
        }
        let complete =
            self.complete_prewarm_groups(&manifest.files, &job.release, &job.target, &source)?;
        if manifest.files.iter().any(|file| {
            prewarm_group(file).is_some_and(|group| !has_prewarm_group(&complete, group))
        }) {
            return Err(Error::Invalid);
        }
        for file in &manifest.files {
            let path = source(&file.object.id);
            let metadata = fs::metadata(&path)?;
            if !metadata.is_file() || metadata.len() != file.object.length {
                return Err(Error::Invalid);
            }
            let valid = cache_validation(validate_cache_file(
                &path,
                file.program_id,
                &file.components,
                &job.target,
            ))?;
            if !valid {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }

    pub(crate) fn publish_manifest(&self, manifest: &CacheManifest) -> Result<(), Error> {
        if matches!(
            manifest.target,
            CacheTarget::Shader { .. }
                | CacheTarget::ShaderTranslation { .. }
                | CacheTarget::ShaderCapture { .. }
        ) {
            let _lock = self.shader_lock(manifest)?;
            return self.write_manifest(&self.merge_shader(manifest)?);
        }
        self.write_manifest(manifest)
    }

    fn shader_lock(&self, manifest: &CacheManifest) -> Result<File, Error> {
        let directory = self.root.join("shader-locks");
        fs::create_dir_all(&directory)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join(format!("{}-{}", manifest.release, manifest.target.id()?)))?;
        lock.lock()?;
        Ok(lock)
    }

    fn complete_prewarm_groups(
        &self,
        files: &[CacheFile],
        release: &ObjectId,
        target: &CacheTarget,
        source: impl Fn(&ObjectId) -> PathBuf,
    ) -> Result<BTreeMap<u64, BTreeSet<Vec<String>>>, Error> {
        let CacheTarget::ShaderTranslation { generator, .. } = target else {
            return Ok(BTreeMap::new());
        };
        let mut groups = BTreeMap::<_, BTreeSet<&str>>::new();
        for file in files {
            if let Some(group) = prewarm_group(file) {
                groups.entry(group).or_default().insert(&file.components[4]);
            }
        }
        if groups.is_empty() {
            return Ok(BTreeMap::new());
        }
        let scans = self.published_shader_scans(release)?;
        let mut complete = BTreeMap::<u64, BTreeSet<Vec<String>>>::new();
        for file in files.iter().filter(|file| {
            file.components
                .last()
                .is_some_and(|name| name == "store.bin")
        }) {
            let Some(group) = prewarm_group(file) else {
                continue;
            };
            let path = source(&file.object.id);
            let validation = jinnxd_vulkan::compute::validate_shader_store(
                &path,
                &file.components[1],
                *generator,
                scans.get(&file.program_id).copied(),
                |name| groups[&group].contains(name),
            );
            if cache_validation(validation)? {
                complete
                    .entry(group.0)
                    .or_default()
                    .insert(group.1.to_vec());
            }
        }
        Ok(complete)
    }

    fn published_shader_scans(&self, release: &ObjectId) -> Result<BTreeMap<u64, u64>, Error> {
        use jinnxd_gpu::shader_prewarm::StaticProgramFile;
        let target = CacheTarget::ShaderScan {
            format: StaticProgramFile::FORMAT_VERSION,
        };
        let path = self.manifest_path(release, &target.id()?);
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(error) => return Err(error.into()),
        };
        let manifest = serde_json::from_reader::<_, CacheManifest>(file)?;
        manifest
            .files
            .iter()
            .map(|file| {
                let programs = StaticProgramFile::open(self.object_path(&file.object.id))?;
                Ok((file.program_id, programs.identity()))
            })
            .collect()
    }

    fn merge_shader(&self, manifest: &CacheManifest) -> Result<CacheManifest, Error> {
        let path = self.manifest_path(&manifest.release, &manifest.target.id()?);
        let previous = match File::open(path) {
            Ok(file) => serde_json::from_reader::<_, CacheManifest>(file)?.files,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error.into()),
        };
        let replaced = manifest
            .files
            .iter()
            .filter(|file| prewarm_group(file).is_some())
            .map(|file| file.program_id)
            .collect::<BTreeSet<_>>();
        let mut files = BTreeMap::new();
        for file in previous
            .into_iter()
            .filter(|file| prewarm_group(file).is_none() || !replaced.contains(&file.program_id))
            .chain(manifest.files.iter().cloned())
        {
            files
                .entry((file.program_id, file.components.clone()))
                .or_insert(file);
        }
        let files = files.into_values().collect::<Vec<_>>();
        Ok(CacheManifest {
            release: manifest.release.clone(),
            target: manifest.target.clone(),
            generation: CacheManifest::content_id(&manifest.release, &manifest.target, &files)?,
            files,
        })
    }

    fn write_manifest(&self, manifest: &CacheManifest) -> Result<(), Error> {
        let bytes = serde_json::to_vec(manifest)?;
        jinnxd_catalog::write_file_atomically(&self.generation_path(&manifest.generation), &bytes)?;
        jinnxd_catalog::write_file_atomically(
            &self.manifest_path(&manifest.release, &manifest.target.id()?),
            &bytes,
        )?;
        Ok(())
    }

    pub(crate) fn contribute_shaders(
        &self,
        release: &Release,
        manifest: &CacheManifest,
        uploads: &Uploads,
    ) -> Result<(), Error> {
        if !manifest.files.iter().all(|file| {
            manifest
                .target
                .accepts_contribution(file.program_id, &file.components)
        }) {
            return Err(Error::Invalid);
        }
        let job = PreparationJob {
            release: release.id.clone(),
            target: manifest.target.clone(),
        };
        let source = |id: &ObjectId| uploads.path(id);
        self.validate_files(
            &job,
            release,
            manifest,
            |id| source(id).try_exists(),
            source,
        )?;
        let _lock = self.shader_lock(manifest)?;
        let merged = self.merge_shader(manifest)?;
        for file in &merged.files {
            let destination = self.object_path(&file.object.id);
            if !destination.try_exists()? {
                let source = File::open(uploads.path(&file.object.id))?;
                let staged =
                    StagedObject::copy(&self.root.join("objects"), "", source, file.object.length)?;
                staged.verify(&file.object)?;
                staged.publish(&destination)?;
            }
        }
        self.write_manifest(&merged)?;
        uploads.remove(&manifest.files)
    }

    fn collect(
        &self,
        cache: &Path,
        subdirectory: PathBuf,
        program_id: u64,
        target: &CacheTarget,
        files: &mut Vec<CacheFile>,
    ) -> Result<(), Error> {
        let mut pending = vec![subdirectory];
        while let Some(folder) = pending.pop() {
            let entries = match fs::read_dir(folder) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            for entry in entries {
                let entry = entry?;
                let file_type = entry.file_type()?;
                let path = entry.path();
                if file_type.is_dir() {
                    pending.push(path);
                    continue;
                }
                if !file_type.is_file() {
                    continue;
                }
                let Some(components) = path
                    .strip_prefix(cache)
                    .map_err(io::Error::other)?
                    .iter()
                    .map(|component| component.to_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                if !target.accepts_path(program_id, &components) {
                    continue;
                }
                if matches!(
                    target,
                    CacheTarget::ShaderTranslation { .. } | CacheTarget::Shader { .. }
                ) && !validate_cache_file(&path, program_id, &components, target)?
                {
                    continue;
                }
                let source = File::open(&path)?;
                let staged = StagedObject::copy(
                    &self.root.join("objects"),
                    "",
                    &source,
                    source.metadata()?.len(),
                )?;
                let file = CacheFile {
                    program_id,
                    components,
                    object: staged.object().clone(),
                };
                staged.publish(&self.object_path(&file.object.id))?;
                files.push(file);
            }
        }
        Ok(())
    }

    fn manifest_path(&self, release: &ObjectId, target: &ObjectId) -> PathBuf {
        self.root
            .join("manifests")
            .join(release.to_string())
            .join(format!("{target}.json"))
    }

    pub(crate) fn object_path(&self, object: &ObjectId) -> PathBuf {
        self.root.join("objects").join(object.to_string())
    }

    pub(crate) fn completed(&self, job: &PreparationJob) -> Result<CacheManifest, Error> {
        let path = self.manifest_path(&job.release, &job.target.id()?);
        Ok(serde_json::from_reader(File::open(path)?)?)
    }

    fn generation_path(&self, generation: &ObjectId) -> PathBuf {
        self.root
            .join("generations")
            .join(format!("{generation}.json"))
    }

    pub(crate) fn seed_shader_captures(
        &self,
        release: &ObjectId,
        data: &Path,
    ) -> Result<(), Error> {
        let target = CacheTarget::ShaderCapture {
            format: jinnxd_vulkan::compute::SHADER_CAPTURE_FORMAT,
        };
        let manifest = match File::open(self.manifest_path(release, &target.id()?)) {
            Ok(file) => serde_json::from_reader::<_, CacheManifest>(file)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        for file in manifest.files {
            let mut path = data.join(format!("games/{:016x}/cache", file.program_id));
            path.extend(&file.components);
            fs::create_dir_all(path.parent().expect("shader capture parent"))?;
            fs::copy(self.object_path(&file.object.id), path)?;
        }
        Ok(())
    }

    async fn read(
        &self,
        release: &ObjectId,
        target: &ObjectId,
    ) -> Result<CacheManifest, StatusCode> {
        read_manifest(self.manifest_path(release, target)).await
    }
}

fn cache_validation(result: io::Result<bool>) -> io::Result<bool> {
    match result {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            ) =>
        {
            Ok(false)
        }
        result => result,
    }
}

fn has_prewarm_group(
    groups: &BTreeMap<u64, BTreeSet<Vec<String>>>,
    (program, path): (u64, &[String]),
) -> bool {
    groups
        .get(&program)
        .is_some_and(|paths| paths.contains(path))
}

fn prewarm_group(file: &CacheFile) -> Option<(u64, &[String])> {
    match file.components.as_slice() {
        [_, _, _, layer, _] if layer.starts_with("prewarm_") => {
            Some((file.program_id, &file.components[..4]))
        }
        _ => None,
    }
}

fn validate_cache_file(
    path: &Path,
    program: u64,
    components: &[String],
    target: &CacheTarget,
) -> io::Result<bool> {
    match target {
        CacheTarget::Cpu {
            compiler_targets, ..
        } => jinnxd_cpu::dispatch::persistent::validate_native_cache(path, compiler_targets),
        CacheTarget::ShaderScan { format } => {
            jinnxd_gpu::shader_prewarm::StaticProgramFile::validate(path, *format)
        }
        CacheTarget::ShaderCapture { format } => {
            if *format != jinnxd_vulkan::compute::SHADER_CAPTURE_FORMAT {
                return Ok(false);
            }
            jinnxd_vulkan::compute::validate_shader_capture(
                path,
                &components[1],
                &components[2],
                program,
                &components[4],
            )
        }
        CacheTarget::Shader { generator, .. } => {
            jinnxd_vulkan::compute::validate_shader_cache_file(
                path,
                &components[1],
                &components[5],
                *generator,
                jinnxd_vulkan::compute::ShaderCacheArtifact::Binary,
            )
        }
        CacheTarget::ShaderTranslation {
            generator,
            host_key,
            ..
        } => {
            if components[4] == "store.bin" {
                Ok(true)
            } else {
                jinnxd_vulkan::compute::validate_shader_cache_file(
                    path,
                    &components[1],
                    &components[4],
                    *generator,
                    jinnxd_vulkan::compute::ShaderCacheArtifact::Translation { host: host_key },
                )
            }
        }
        CacheTarget::CpuProfile { .. } => Ok(false),
    }
}

async fn read_manifest(path: PathBuf) -> Result<CacheManifest, StatusCode> {
    let contents = tokio::fs::read(path).await.map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            StatusCode::NOT_FOUND
        } else {
            crate::http::internal(error)
        }
    })?;
    serde_json::from_slice(&contents).map_err(crate::http::internal)
}

pub(crate) async fn manifest(
    State(server): State<Arc<crate::http::Server>>,
    Route((release, target)): Route<(ObjectId, ObjectId)>,
) -> Result<Json<CacheManifest>, StatusCode> {
    Ok(Json(server.artifacts.read(&release, &target).await?))
}

pub(crate) async fn object(
    State(server): State<Arc<crate::http::Server>>,
    Route((release, target, generation, id)): Route<(ObjectId, ObjectId, ObjectId, ObjectId)>,
) -> Result<Response, StatusCode> {
    let manifest = read_manifest(server.artifacts.generation_path(&generation)).await?;
    if manifest.release != release
        || manifest.generation != generation
        || manifest.target.id().map_err(crate::http::internal)? != target
    {
        return Err(StatusCode::NOT_FOUND);
    }
    let file = manifest
        .files
        .iter()
        .find(|file| file.object.id == id)
        .ok_or(StatusCode::NOT_FOUND)?;
    crate::http::file_response(
        server.artifacts.object_path(&id),
        file.object.length,
        "application/octet-stream",
    )
    .await
}
