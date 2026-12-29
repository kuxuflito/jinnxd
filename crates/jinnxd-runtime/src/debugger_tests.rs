use super::*;

pub(crate) fn access_created_process<T>(
    control: SessionControl,
    process_id: u64,
    operation: impl FnOnce(&Process) -> io::Result<T>,
) -> io::Result<T> {
    Target {
        control,
        process_id,
        is32: false,
        monitor: Mutex::new(Monitor::default()),
    }
    .with_process(operation)
}
