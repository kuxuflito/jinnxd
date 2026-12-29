use jinnxd_catalog::LaunchContent;
use jinnxd_kernel::{KernelRegistry, ProcessStatus};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

#[derive(Default)]
struct Records {
    by_pid: BTreeMap<u64, Arc<LaunchContent>>,
    latest_pid: u64,
}
/// Loader metadata survives an exact lookup after process exit. The active
/// fallback checks the kernel before returning or retaining a stale record.
pub struct LoadedPrograms {
    kernel: Arc<KernelRegistry>,
    records: Mutex<Records>,
}
impl LoadedPrograms {
    pub fn new(kernel: Arc<KernelRegistry>) -> Self {
        Self {
            kernel,
            records: Mutex::new(Records::default()),
        }
    }
    pub fn register(&self, pid: u64, content: Arc<LaunchContent>, active: bool) {
        let mut records = self.records.lock().unwrap();
        records.by_pid.insert(pid, content);
        if active {
            records.latest_pid = pid;
        }
    }
    pub fn unregister(&self, pid: u64) {
        self.records.lock().unwrap().by_pid.remove(&pid);
    }
    pub fn try_get(&self, pid: u64) -> Option<Arc<LaunchContent>> {
        self.records.lock().unwrap().by_pid.get(&pid).cloned()
    }
    /// An unknown PID falls back to the active application and logs a warning.
    pub fn get(&self, pid: u64) -> Option<Arc<LaunchContent>> {
        self.try_get(pid).or_else(|| {
            log::warn!(
                target: "Loader",
                "GetProcess: Process metadata for pid {pid} was not found. Falling back to active application metadata."
            );
            self.active()
        })
    }
    pub fn active(&self) -> Option<Arc<LaunchContent>> {
        let mut records = self.records.lock().unwrap();
        let pid = records.latest_pid;
        if pid == 0 {
            return None;
        }
        let process = self.kernel.process(pid);
        if process.is_none_or(|process| {
            matches!(
                process.status(),
                ProcessStatus::Exited | ProcessStatus::Exiting
            )
        }) {
            records.by_pid.remove(&pid);
            records.latest_pid = 0;
            return None;
        }
        match records.by_pid.get(&pid).cloned() {
            Some(content) => Some(content),
            None => {
                records.latest_pid = 0;
                None
            }
        }
    }
}
