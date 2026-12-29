use super::*;
use jinnxd_catalog::{ContentFormat, PackageFormat};
use jinnxd_diagnostics::game_tools::{CacheSizes, TrimInfo};

pub(super) struct Facts {
    pub(super) entry: Entry,
    pub(super) target: Result<Target>,
    pub(super) trim: TrimInfo,
    pub(super) cache: CacheSizes,
}
impl Facts {
    pub(super) fn read(entry: Entry, games: &std::path::Path, cache: bool) -> Self {
        let target = Target::new(entry.application_id, &entry.path);
        let disabled = || TrimInfo {
            can_trim: false,
            can_untrim: false,
            bytes_freed: 0,
            file_size: 0,
            read_only: false,
        };
        let trim = if file_kind(&entry.path) == GameFileKind::Cartridge {
            jinnxd_diagnostics::game_tools::inspect(&entry.path).unwrap_or_else(|error| {
                log::warn!(target: "Application", "Couldn't inspect cartridge {}: {error}", entry.path.display());
                disabled()
            })
        } else {
            disabled()
        };
        let cache = if cache {
            jinnxd_diagnostics::game_tools::cache_sizes(games, base_title(entry.application_id))
        } else {
            CacheSizes::default()
        };
        Self {
            entry,
            target,
            trim,
            cache,
        }
    }
    pub(super) fn running(&self, resources: &Resources) -> bool {
        self.target
            .as_ref()
            .map_or(true, |target| resources.playing(target))
    }
}

/// The kind of the game file at `path`: trimming takes uncompressed game
/// card images only.
pub(super) fn file_kind(path: &std::path::Path) -> GameFileKind {
    match ContentFormat::of(path) {
        Some(ContentFormat::Package(PackageFormat::Xci)) => GameFileKind::Cartridge,
        Some(ContentFormat::Nup) => GameFileKind::Nup,
        _ => GameFileKind::Other,
    }
}

pub(super) enum Page {
    Failed {
        game: String,
        file: GameFileKind,
    },
    Game {
        facts: Facts,
        notice: Option<String>,
        error: Option<String>,
    },
    Batch {
        facts: Vec<Facts>,
        rows: Vec<TrimGame>,
        result: Option<TrimGamesResult>,
    },
}
impl Page {
    pub(super) fn document(&self, owner: &GameTools) -> GameToolsDocument {
        match self {
            Self::Failed { game, file } => {
                let unavailable = GameToolsRow {
                    enabled: false,
                    reason: None,
                };
                GameToolsDocument::Game(GameToolsView {
                    game: game.clone(),
                    file: *file,
                    cpu_bytes: 0,
                    shader_bytes: 0,
                    decompressed_bytes: 0,
                    bytes_freed: 0,
                    clear_cpu: unavailable.clone(),
                    clear_shaders: unavailable.clone(),
                    clear_decompressed: unavailable.clone(),
                    trim: unavailable.clone(),
                    untrim: unavailable.clone(),
                    verify: unavailable,
                    progress: None,
                    notice: None,
                    error: Some("Couldn't read file.".into()),
                })
            }
            Self::Game {
                facts,
                notice,
                error,
            } => {
                let info = &facts.trim;
                let file = file_kind(&facts.entry.path);
                let nup = file == GameFileKind::Nup;
                let work = owner.jobs().find(|job| !job.batch && job.matches(facts));
                let block = if facts.running(&owner.resources) {
                    Some(GameToolsReason::Running)
                } else if work.is_none() && owner.busy(facts, false) {
                    Some(GameToolsReason::Working)
                } else {
                    None
                };
                let row = |available, reason| GameToolsRow {
                    enabled: block.is_none() && available,
                    reason: block.or((!available).then_some(reason)),
                };
                let progress = work.map(|job| GameToolsProgress {
                    task: job.task,
                    fraction: job.fraction,
                    job: (job.task == GameToolsTask::VerifyPackage).then_some(job.id),
                    stopping: job.stop.load(Ordering::Acquire),
                });
                GameToolsDocument::Game(GameToolsView {
                    game: facts.entry.name.clone(),
                    cpu_bytes: facts.cache.cpu,
                    shader_bytes: facts.cache.shader,
                    decompressed_bytes: facts.cache.decompressed,
                    file,
                    bytes_freed: info.bytes_freed,
                    clear_cpu: row(facts.cache.cpu > 0, GameToolsReason::NothingToClear),
                    clear_shaders: row(facts.cache.shader > 0, GameToolsReason::NothingToClear),
                    clear_decompressed: row(
                        facts.cache.decompressed > 0,
                        GameToolsReason::NothingToClear,
                    ),
                    trim: if (info.can_trim && info.read_only) && block.is_none() {
                        disabled(GameToolsReason::ReadOnly)
                    } else {
                        row(
                            info.can_trim,
                            if info.can_untrim {
                                GameToolsReason::AlreadyTrimmed
                            } else {
                                GameToolsReason::CannotTrim
                            },
                        )
                    },
                    untrim: if (info.can_untrim && info.read_only) && block.is_none() {
                        disabled(GameToolsReason::ReadOnly)
                    } else {
                        row(info.can_untrim, GameToolsReason::NotTrimmed)
                    },
                    verify: GameToolsRow {
                        enabled: nup && block.is_none(),
                        reason: block.filter(|_| nup),
                    },
                    progress,
                    notice: notice.clone(),
                    error: error.clone(),
                })
            }
            Self::Batch {
                facts,
                rows,
                result,
            } => {
                let mut rows = rows.clone();
                for (row, fact) in rows.iter_mut().zip(facts) {
                    row.reason = owner.batch_reason(fact);
                    if row.reason.is_some() {
                        row.on = false;
                    }
                }
                let progress = owner
                    .jobs()
                    .find(|job| job.batch)
                    .map(|job| TrimGamesProgress {
                        job: job.id,
                        index: job.index,
                        count: job.files.len(),
                        game: job.files.get(job.index).map(|entry| entry.name.clone()),
                        fraction: (job.index as f64 + job.fraction) / job.files.len().max(1) as f64,
                        stopping: job.stop.load(Ordering::Acquire),
                    });
                GameToolsDocument::Batch(TrimGamesView {
                    games: rows,
                    progress,
                    result: result.clone(),
                })
            }
        }
    }
}
fn disabled(reason: GameToolsReason) -> GameToolsRow {
    GameToolsRow {
        enabled: false,
        reason: Some(reason),
    }
}
