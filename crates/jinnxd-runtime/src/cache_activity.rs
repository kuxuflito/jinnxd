use crate::prepared_files::{ShaderTargets, shader_targets_for};
use jinnxd_cpu::dispatch::lifecycle::{CpuCacheActivity, CpuEngine};
use jinnxd_gpu::shader_prewarm::PrewarmLookupActivity;
use jinnxd_gpu::shader_session::{ShaderCacheActivity, ShaderSessionStatus};
use jinnxd_vulkan::compute::ShaderCacheStats;
use std::sync::{Arc, mpsc::SyncSender};

/// Cache activity from the application process of one play session.
#[derive(Debug)]
pub struct CacheActivity {
    pub cpu: Option<CpuCacheActivity>,
    pub shaders: Option<TargetedShaderActivity>,
}

#[derive(Debug)]
pub struct TargetedShaderActivity {
    pub targets: ShaderTargets,
    pub cache: ShaderCacheStats,
    pub static_lookups: Option<PrewarmLookupActivity>,
}

/// Receives diagnostic totals for the selected program after teardown.
pub struct CacheActivitySink {
    pub program_id: u64,
    pub report: SyncSender<CacheActivity>,
}

#[derive(Default)]
pub(super) struct SessionCacheActivity {
    cpu: Option<Arc<CpuEngine>>,
    cpu_activity: Option<CpuCacheActivity>,
    shader_targets: Option<ShaderTargets>,
}

impl SessionCacheActivity {
    pub(super) fn observe_cpu(&mut self, engine: Arc<CpuEngine>) {
        if engine.enable_cache_activity() {
            self.cpu = Some(engine);
        }
    }

    pub(super) fn stop_cpu(&mut self) {
        self.cpu_activity = self.cpu.take().and_then(|engine| engine.cache_activity());
    }

    pub(super) fn observe_shaders(&mut self, device: &jinnxd_vulkan::Device) {
        match shader_targets_for(device) {
            Ok(targets) => self.shader_targets = Some(targets),
            Err(error) => {
                log::warn!(target: "Gpu", "Couldn't identify shader cache targets: {error}")
            }
        }
    }

    pub(super) fn report(
        &mut self,
        sink: &CacheActivitySink,
        shader_status: Option<&ShaderSessionStatus>,
    ) {
        let cpu = self
            .cpu_activity
            .take()
            .filter(|stats| *stats != CpuCacheActivity::default());
        let shaders = self.shader_targets.take().and_then(|targets| {
            let ShaderCacheActivity {
                cache,
                static_lookups,
            } = shader_status.and_then(ShaderSessionStatus::cache_activity)?;
            (cache != ShaderCacheStats::default()
                || static_lookups.is_some_and(|stats| stats != PrewarmLookupActivity::default()))
            .then_some(TargetedShaderActivity {
                targets,
                cache,
                static_lookups,
            })
        });
        if (cpu.is_some() || shaders.is_some())
            && let Err(error) = sink.report.try_send(CacheActivity { cpu, shaders })
        {
            log::warn!(target: "Library", "Couldn't collect cache diagnostics: {error}");
        }
    }
}
