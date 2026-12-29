use super::{Pairing, remove_if_present};
use crate::config::Config;
use jinnxd_local::{
    CacheDiagnostics, CacheTarget, Client, ClientError, CpuCacheDiagnostics, ObjectId,
    ShaderCacheDiagnostics, StaticShaderLookups,
};
use jinnxd_runtime::{CacheActivity, CacheActivitySink, TargetedShaderActivity};
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::mpsc::{Receiver, Sender, SyncSender, sync_channel},
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Random(#[from] getrandom::Error),
    #[error(transparent)]
    Client(#[from] ClientError),
}

pub(crate) struct Recorder {
    program_id: u64,
    path: PathBuf,
    release: ObjectId,
    cpu_target: ObjectId,
    report: SyncSender<CacheActivity>,
    activity: Receiver<CacheActivity>,
    worker: Option<Sender<PendingReport>>,
}

pub(crate) struct PendingReport {
    path: PathBuf,
    release: ObjectId,
    cpu_target: ObjectId,
    activity: CacheActivity,
}

impl PendingReport {
    pub(crate) fn persist(self) -> Result<ObjectId, Error> {
        record(&self.path, &self.cpu_target, self.activity)?;
        Ok(self.release)
    }
}

pub(crate) fn recorder(
    config: &Config,
    data: &Path,
    program_id: u64,
    worker: Option<Sender<PendingReport>>,
) -> Option<Recorder> {
    let release = config.launch.server_release.as_ref()?;
    let directory = data.join("remote");
    let pairing = match Pairing::open(&directory) {
        Ok(pairing) => pairing,
        Err(error) => {
            if !error.is_missing() {
                log::warn!(target: "Library", "Couldn't read the server pairing: {error}");
            }
            return None;
        }
    };
    let path = report_path(&directory, &pairing, release);
    let cpu_target = match super::cache::target(config, "cpu")
        .and_then(|target| target.id().map_err(super::cache::Error::from))
    {
        Ok(target) => target,
        Err(error) => {
            log::warn!(target: "Library", "Couldn't identify the CPU cache target: {error}");
            return None;
        }
    };
    let (report, activity) = sync_channel(1);
    Some(Recorder {
        program_id,
        path,
        release: release.clone(),
        cpu_target,
        report,
        activity,
        worker,
    })
}

impl Recorder {
    pub(crate) fn sink(&self) -> CacheActivitySink {
        CacheActivitySink {
            program_id: self.program_id,
            report: self.report.clone(),
        }
    }

    pub(crate) fn flush(&self) {
        let Ok(activity) = self.activity.try_recv() else {
            return;
        };
        if let Some(worker) = &self.worker {
            if worker
                .send(PendingReport {
                    path: self.path.clone(),
                    release: self.release.clone(),
                    cpu_target: self.cpu_target.clone(),
                    activity,
                })
                .is_err()
            {
                log::warn!(target: "Library", "The frontend worker closed before it received cache diagnostics.");
            }
        } else if let Err(error) = record(&self.path, &self.cpu_target, activity) {
            log::warn!(target: "Library", "Couldn't save cache diagnostics: {error}");
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.flush();
    }
}

fn record(path: &Path, cpu_target: &ObjectId, activity: CacheActivity) -> Result<(), Error> {
    let mut random = [0u8; 32];
    getrandom::getrandom(&mut random)?;
    let session = ObjectId::digest(&random);
    let cpu = activity.cpu.map(|cpu| CpuCacheDiagnostics {
        target: cpu_target.clone(),
        restored: cpu.restored,
        stale: cpu.stale,
        demand_misses: cpu.demand_misses,
        demand_compiles: cpu.demand_compiles,
        demand_acquisition_ns: cpu.demand_acquisition_ns,
        startup_compiles: cpu.startup_compiles,
        lookahead_compiles: cpu.lookahead_compiles,
        tier_promotions: cpu.tier_promotions,
    });
    let shaders = activity
        .shaders
        .map(
            |TargetedShaderActivity {
                 targets,
                 cache,
                 static_lookups,
             }| {
                let generator = jinnxd_runtime::prepared_files::SHADER_CODE_VERSION;
                let binary_target = CacheTarget::Shader {
                    generator,
                    binary_key: targets.binary_key,
                };
                let translation_target = CacheTarget::ShaderTranslation {
                    generator,
                    namespace: targets.translation_namespace,
                    host_key: targets.translation_key,
                };
                Ok::<_, serde_json::Error>(ShaderCacheDiagnostics {
                    binary_target: binary_target.id()?,
                    translation_target: translation_target.id()?,
                    translation_hits: cache.translation_hits,
                    translation_misses: cache.misses,
                    binary_reads: cache.binary_hits,
                    binary_misses: cache.binary_misses,
                    binary_rejections: cache.binary_rejections,
                    static_lookups: static_lookups.map(|lookups| StaticShaderLookups {
                        served: lookups.served,
                        compute: 0,
                        other_stages: lookups.other_stages,
                        not_prepared: lookups.not_prepared,
                        state: lookups.state,
                        resources: lookups.resources,
                    }),
                })
            },
        )
        .transpose()?;
    let report = CacheDiagnostics {
        session,
        cpu,
        shaders,
    };
    fs::create_dir_all(path.parent().expect("cache diagnostics directory"))?;
    let _lock = lock_report(path)?;
    jinnxd_catalog::write_file_atomically(path, &serde_json::to_vec(&report)?)?;
    Ok(())
}

pub(super) fn pending(directory: &Path, pairing: &Pairing) -> io::Result<Vec<ObjectId>> {
    let entries = match fs::read_dir(report_directory(directory, pairing)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut reports = Vec::new();
    for entry in entries {
        let name = entry?.file_name();
        if let Some(release) = name
            .to_str()
            .and_then(|name| name.strip_suffix(".json"))
            .and_then(|release| release.parse().ok())
        {
            reports.push(release);
        }
    }
    Ok(reports)
}

pub(super) fn upload(
    directory: &Path,
    pairing: &Pairing,
    release: &ObjectId,
    client: &Client,
) -> Result<(), Error> {
    let path = report_path(directory, pairing, release);
    let Some(report) = read(&path)? else {
        return Ok(());
    };
    match client.upload_cache_diagnostics(release, &report) {
        Ok(()) | Err(ClientError::Status(403 | 404)) => {}
        Err(error) => return Err(error.into()),
    }
    let _lock = lock_report(&path)?;
    if read(&path)?.is_some_and(|pending| pending.session == report.session) {
        remove_if_present(&path)?;
    }
    Ok(())
}

fn read(path: &Path) -> Result<Option<CacheDiagnostics>, Error> {
    match File::open(path) {
        Ok(file) => Ok(Some(serde_json::from_reader(file)?)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn lock_report(path: &Path) -> io::Result<File> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_extension("lock"))?;
    file.lock()?;
    Ok(file)
}

fn report_directory(directory: &Path, pairing: &Pairing) -> PathBuf {
    directory
        .join("cache-diagnostics")
        .join(pairing.identity().to_string())
}

fn report_path(directory: &Path, pairing: &Pairing, release: &ObjectId) -> PathBuf {
    report_directory(directory, pairing).join(format!("{release}.json"))
}
