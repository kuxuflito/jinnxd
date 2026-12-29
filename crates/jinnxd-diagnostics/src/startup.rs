//! Host information for startup logs.
use crate::logging::{Level, LogHandle};
use std::path::Path;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, System};

pub struct StartupOptions<'a> {
    pub application_name: &'a str,
    pub version: &'a str,
    pub data_directory: &'a Path,
    pub custom_data_directory: bool,
}

pub fn log_startup(log: &LogHandle, options: StartupOptions<'_>) {
    if !log.enabled(Level::Notice, "Application") {
        return;
    }
    let mut system = System::new();
    system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
    system.refresh_cpu_list(CpuRefreshKind::nothing());
    let os = System::long_os_version()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| std::env::consts::OS.into());
    let kernel = System::kernel_version().unwrap_or_default();
    let cpu = system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim())
        .filter(|name| !name.is_empty())
        .unwrap_or("Unknown");
    let logical = std::thread::available_parallelism().map_or(system.cpus().len(), usize::from);
    let levels = log
        .enabled_levels()
        .into_iter()
        .map(|level| format!("{level:?}"))
        .collect::<Vec<_>>();
    let levels = if levels.is_empty() {
        "<None>".into()
    } else {
        levels.join(", ")
    };
    let mode = if options.custom_data_directory {
        format!("Custom Path {}", options.data_directory.display())
    } else {
        "UserProfile".into()
    };
    for message in [
        format!("{} Version: {}", options.application_name, options.version),
        format!(
            "Operating System: {os} {kernel} ({})",
            std::env::consts::ARCH
        ),
        format!("CPU: {cpu} ; {logical} logical"),
        format!(
            "RAM: Total {} ; Available {}",
            gibibytes(system.total_memory()),
            gibibytes(system.available_memory())
        ),
        format!("Logs Enabled: {levels}"),
        format!("Launch Mode: {mode}"),
        format!("Data Directory: {}", options.data_directory.display()),
    ] {
        log.log(Level::Notice, "Application", "PrintSystemInfo", &message);
    }
}
/// The launch check: warns when the host limits guest mappings below the
/// recommended `vm.max_map_count`. Offering to raise the limit belongs to the
/// UI and is not part of this log.
pub fn check_launch_state(log: &LogHandle) {
    if let Some(message) = jinnxd_memory::max_map_count().and_then(max_map_count_warning) {
        log.log(Level::Warning, "Application", "CheckLaunchState", &message);
    }
}
fn max_map_count_warning(limit: u64) -> Option<String> {
    let recommended = jinnxd_memory::RECOMMENDED_MAX_MAP_COUNT;
    (limit < recommended)
        .then(|| format!("The value of vm.max_map_count is lower than {recommended}. ({limit})"))
}
fn gibibytes(bytes: u64) -> String {
    if bytes == 0 {
        "Unknown".into()
    } else {
        format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mapping_limit_warning_applies_below_the_recommended_value() {
        let recommended = jinnxd_memory::RECOMMENDED_MAX_MAP_COUNT;
        assert!(super::max_map_count_warning(65530).is_some());
        assert!(super::max_map_count_warning(recommended - 1).is_some());
        assert!(super::max_map_count_warning(recommended).is_none());
    }
}
