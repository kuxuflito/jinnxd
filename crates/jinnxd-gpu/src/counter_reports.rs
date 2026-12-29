use crate::report_semaphore::{Structure, report_bytes};
use crate::{ChannelContext, ChannelError, CounterOrdering, CounterReportId, GpuAddressSpace};
use jinnxd_vulkan::{
    gal::CounterEvent as GalCounterEvent,
    graphics::{CounterKind, CounterResult, CounterStatus},
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

struct Report {
    binding: Arc<crate::channel::ChannelBinding>,
    id: CounterReportId,
    kind: CounterKind,
    epoch: u64,
    address: u64,
    structure: Structure,
    timestamp: u64,
    divisor: f32,
    event: jinnxd_vulkan::gal::CounterConsumer<CounterEvent>,
}
use jinnxd_vulkan::gal::HostCounterAccess;
pub(crate) struct CounterEvent {
    kind: CounterKind,
    clear: bool,
    disposed: AtomicBool,
    read: jinnxd_vulkan::graphics::CounterRead,
    invalid: AtomicBool,
}
impl jinnxd_vulkan::gal::CounterView for CounterEvent {
    fn counter_read(&self) -> &jinnxd_vulkan::graphics::CounterRead {
        &self.read
    }
}
impl CounterEvent {
    /// Host conditional rendering accepts a cleared samples-passed event
    /// compared with zero. `reserve` can decline an eligible event when its
    /// value is available or the event was disposed.
    pub(crate) fn host_eligible(&self, compare: u64) -> bool {
        compare == 0 && self.kind == CounterKind::SamplesPassed && self.clear
    }
    /// Whether the report may still write guest memory: it is not disposed.
    pub(crate) fn pending(&self) -> bool {
        !self.disposed.load(Ordering::Acquire)
    }
    pub(crate) fn reserve(
        self: Arc<Self>,
        compare: u64,
        reports: &GuestCounterReports,
    ) -> Result<Option<HostCounterAccess>, ChannelError> {
        if !self.host_eligible(compare) {
            return Ok(None);
        }
        let reserved = self.read.reserve_host(|| {
            if self.disposed.load(Ordering::Acquire) {
                return Ok(true);
            }
            let available = reports.native_context()?.available_for_host(&self.read);
            if self.disposed.load(Ordering::Acquire) {
                return Ok(true);
            }
            available.map_err(|error| ChannelError::Backend(Box::new(error)))
        })?;
        Ok(reserved.then(|| HostCounterAccess::new(self)))
    }
}
struct Registration {
    event: Option<Arc<CounterEvent>>,
    address: u64,
}
/// The latest report at each address written in one GPU address space,
/// sorted by address. Completed reports keep their entry for conditional
/// rendering until an unmap or a later report replaces it.
struct SpaceRegistrations {
    space: Weak<Mutex<GpuAddressSpace>>,
    entries: Vec<Registration>,
}
impl SpaceRegistrations {
    fn position(&self, address: u64) -> Result<usize, usize> {
        self.entries
            .binary_search_by_key(&address, |entry| entry.address)
    }
    fn get(&self, address: u64) -> Option<&Registration> {
        self.position(address)
            .ok()
            .map(|index| &self.entries[index])
    }
    /// The registrations whose report may write one of the `bytes` bytes at
    /// `address`.
    fn overlapping(&self, address: u64, bytes: u64) -> &[Registration] {
        let start = address.saturating_sub(LARGEST_REPORT_BYTES - 1);
        let end = address.saturating_add(bytes);
        let first = self.entries.partition_point(|entry| entry.address < start);
        let last = self.entries.partition_point(|entry| entry.address < end);
        &self.entries[first..last]
    }
}
/// Bytes of the largest report structure, the four-word one.
const LARGEST_REPORT_BYTES: u64 = 16;
/// No completion can recover a failed host allocation.
fn allocation_failed(error: std::collections::TryReserveError) -> ChannelError {
    ChannelError::Backend(Box::new(error))
}
struct State {
    spaces: Vec<SpaceRegistrations>,
    epochs: [u64; CounterKind::QUEUES],
    sample_clear: bool,
}
impl State {
    fn space(&self, space: &Arc<Mutex<GpuAddressSpace>>) -> Option<&SpaceRegistrations> {
        self.spaces
            .iter()
            .find(|entry| std::ptr::eq(entry.space.as_ptr(), Arc::as_ptr(space)))
    }
    fn registration(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
    ) -> Option<&Registration> {
        self.space(space)?.get(address)
    }
    /// Prepare storage for one more registration in `space`, pruning dropped
    /// address spaces. `register` then cannot fail.
    fn reserve(&mut self, space: &Arc<Mutex<GpuAddressSpace>>) -> Result<usize, ChannelError> {
        self.spaces.retain(|entry| entry.space.strong_count() != 0);
        let index = match self
            .spaces
            .iter()
            .position(|entry| std::ptr::eq(entry.space.as_ptr(), Arc::as_ptr(space)))
        {
            Some(index) => index,
            None => {
                self.spaces.try_reserve(1).map_err(allocation_failed)?;
                self.spaces.push(SpaceRegistrations {
                    space: Arc::downgrade(space),
                    entries: Vec::new(),
                });
                self.spaces.len() - 1
            }
        };
        self.spaces[index]
            .entries
            .try_reserve(1)
            .map_err(allocation_failed)?;
        Ok(index)
    }
    /// Replace or insert the latest registration at an address in the space
    /// that `reserve` returned.
    fn register(&mut self, space: usize, registration: Registration) {
        let entries = &mut self.spaces[space];
        match entries.position(registration.address) {
            Ok(index) => entries.entries[index] = registration,
            Err(index) => entries.entries.insert(index, registration),
        }
    }
}
struct Shared {
    ordering: CounterOrdering,
    errors: Arc<Mutex<Option<ChannelError>>>,
    renderer: OnceLock<jinnxd_vulkan::gal::CounterContext>,
    state: Mutex<State>,
    pending: [Mutex<VecDeque<Report>>; CounterKind::QUEUES],
    closed: AtomicBool,
    events: Arc<jinnxd_vulkan::gal::CounterQueueEvents>,
    waiters: [AtomicUsize; CounterKind::QUEUES],
}
impl Shared {
    fn notify_consumed(&self, queue: usize) {
        if self.waiters[queue].load(Ordering::Acquire) > 0 {
            self.events.consumed(queue).set();
        }
    }
    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        self.closed.store(true, Ordering::Release);
        state.spaces.clear();
        for queue in &self.pending {
            for report in queue.lock().unwrap().iter() {
                report.event.disposed.store(true, Ordering::Release);
            }
        }
        self.events.close();
    }
}
pub(crate) struct CounterConsumers {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}
impl CounterConsumers {
    pub(crate) fn join(&mut self) {
        self.shared.close();
        for thread in self.threads.drain(..) {
            thread.join().expect("counter consumer panicked");
        }
        for queue in &self.shared.pending {
            queue.lock().unwrap().clear();
        }
    }
}
impl Drop for CounterConsumers {
    fn drop(&mut self) {
        self.join();
    }
}
/// Per-kind report consumers retain guest mappings until writeback completes.
#[derive(Clone)]
pub struct GuestCounterReports {
    shared: Arc<Shared>,
}
impl GuestCounterReports {
    pub(crate) fn new(
        ordering: CounterOrdering,
        errors: Arc<Mutex<Option<ChannelError>>>,
    ) -> (Self, CounterConsumers) {
        let events = Arc::new(jinnxd_vulkan::gal::CounterQueueEvents::default());
        let shared = Arc::new(Shared {
            ordering,
            errors,
            renderer: OnceLock::new(),
            state: Mutex::new(State {
                spaces: Vec::new(),
                epochs: [0; CounterKind::QUEUES],
                sample_clear: false,
            }),
            pending: std::array::from_fn(|_| Mutex::new(VecDeque::new())),
            closed: AtomicBool::new(false),
            events,
            waiters: std::array::from_fn(|_| AtomicUsize::new(0)),
        });
        let mut consumers = CounterConsumers {
            shared: shared.clone(),
            threads: Vec::new(),
        };
        for queue in 0..CounterKind::QUEUES {
            let shared = shared.clone();
            let thread = std::thread::Builder::new()
                .name(format!("CPU.CounterQueue.{queue}"))
                .spawn(move || consume(shared, queue))
                .expect("counter consumer thread");
            consumers.threads.push(thread);
        }
        (Self { shared }, consumers)
    }
    pub(crate) fn events(&self) -> Arc<jinnxd_vulkan::gal::CounterQueueEvents> {
        self.shared.events.clone()
    }
    pub(crate) fn bind_renderer(&self, renderer: jinnxd_vulkan::gal::CounterContext) {
        assert!(
            self.shared.renderer.set(renderer).is_ok(),
            "counter renderer bound twice"
        );
    }
    fn native_context(&self) -> Result<&jinnxd_vulkan::gal::CounterContext, ChannelError> {
        self.shared
            .renderer
            .get()
            .ok_or_else(|| ChannelError::Engine("counter renderer is not bound"))
    }
    pub(crate) fn enqueue(
        &self,
        context: &ChannelContext,
        kind: CounterKind,
        address: u64,
        structure: Structure,
        timestamp: u64,
        divisor: f32,
    ) -> Result<GalCounterEvent<CounterEvent>, ChannelError> {
        let mut state = self.shared.state.lock().unwrap();
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(ChannelError::Closed);
        }
        let mut pending = self.shared.pending[kind.queue()].lock().unwrap();
        pending.try_reserve(1).map_err(allocation_failed)?;
        let space = state.reserve(&context.current_address_space())?;
        let (native, event) = GalCounterEvent::new(CounterEvent {
            kind,
            clear: state.sample_clear,
            disposed: AtomicBool::new(false),
            read: Default::default(),
            invalid: AtomicBool::new(false),
        });
        let cached = event.view().clone();
        let report = Report {
            event,
            binding: context.live_binding(),
            id: self.shared.ordering.report(),
            kind,
            epoch: state.epochs[kind.queue()],
            address,
            structure,
            timestamp,
            divisor,
        };
        if kind == CounterKind::SamplesPassed {
            state.sample_clear = false;
        }
        state.register(
            space,
            Registration {
                event: Some(cached),
                address,
            },
        );
        pending.push_back(report);
        Ok(native)
    }
    pub fn record_payload(
        &self,
        context: &ChannelContext,
        address: u64,
    ) -> Result<(), ChannelError> {
        let mut state = self.shared.state.lock().unwrap();
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(ChannelError::Closed);
        }
        let space = state.reserve(&context.current_address_space())?;
        state.register(
            space,
            Registration {
                event: None,
                address,
            },
        );
        Ok(())
    }
    /// Invalidates the latest event at each report address in the unmapped range.
    pub fn invalidate_for_space(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
        size: u64,
    ) {
        let mut state = self.shared.state.lock().unwrap();
        let end = address.saturating_add(size);
        let Some(entries) = state
            .spaces
            .iter_mut()
            .find(|entry| std::ptr::eq(entry.space.as_ptr(), Arc::as_ptr(space)))
        else {
            return;
        };
        let first = entries
            .entries
            .partition_point(|entry| entry.address < address);
        let last = entries.entries.partition_point(|entry| entry.address < end);
        for entry in entries.entries.drain(first..last) {
            if let Some(event) = entry.event {
                event.invalid.store(true, Ordering::Release);
            }
        }
    }
    pub fn reset(&self, kind: CounterKind) {
        let mut state = self.shared.state.lock().unwrap();
        let epoch = &mut state.epochs[kind.queue()];
        *epoch = epoch.wrapping_add(1);
        state.sample_clear = true;
    }
    /// The events registered at `addresses` in `space`, looked up together.
    pub(crate) fn events_at<const N: usize>(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        addresses: [u64; N],
    ) -> [Option<Arc<CounterEvent>>; N] {
        let state = self.shared.state.lock().unwrap();
        let registrations = state.space(space);
        addresses.map(|address| {
            registrations
                .and_then(|registrations| registrations.get(address))
                .and_then(|registration| registration.event.clone())
        })
    }
    /// Waits for the registered report to finish writing guest memory.
    pub(crate) fn flush(
        &self,
        context: &ChannelContext,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
    ) -> Result<(), ChannelError> {
        let shared = &self.shared;
        let state = shared.state.lock().unwrap();
        let event = state
            .registration(space, address)
            .and_then(|r| r.event.as_ref())
            .filter(|event| !shared.closed.load(Ordering::Acquire) && event.pending())
            .cloned();
        drop(state);
        if let Some(event) = event {
            wait_for_report(shared, &event);
        }
        take_recorded_error(context)
    }
    /// Whether a registered report that may still write guest memory
    /// covers one of the `bytes` bytes at `address`.
    pub(crate) fn pending_in(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
    ) -> bool {
        self.pending_overlapping(space, address, bytes).is_some()
    }
    /// The first registered report that may still write one of the
    /// `bytes` bytes at `address`.
    fn pending_overlapping(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
    ) -> Option<Arc<CounterEvent>> {
        let shared = &self.shared;
        let state = shared.state.lock().unwrap();
        state
            .space(space)
            .and_then(|registrations| {
                registrations
                    .overlapping(address, bytes)
                    .iter()
                    .filter_map(|registration| registration.event.as_ref())
                    .find(|event| !shared.closed.load(Ordering::Acquire) && event.pending())
            })
            .cloned()
    }
    /// Waits for every registered report that may write one of the `bytes`
    /// bytes at `address` to finish writing guest memory.
    pub(crate) fn flush_range(
        &self,
        context: &ChannelContext,
        space: &Arc<Mutex<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
    ) -> Result<(), ChannelError> {
        // A waited report is disposed, so each pass finds a later one.
        while let Some(event) = self.pending_overlapping(space, address, bytes) {
            wait_for_report(&self.shared, &event);
        }
        take_recorded_error(context)
    }
    pub fn cancel_all(&self) {
        self.shared.close();
    }
}
/// The error an asynchronous write recorded for the channel, such as a
/// failed report write.
fn take_recorded_error(context: &ChannelContext) -> Result<(), ChannelError> {
    match context.errors.lock().unwrap().take() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}
/// Waits until `event`'s report is written to guest memory or disposed.
fn wait_for_report(shared: &Shared, event: &CounterEvent) {
    if !event.disposed.load(Ordering::Acquire) {
        jinnxd_common::blocked_time::while_blocked(|| block_on_report(shared, event));
    }
}
fn block_on_report(shared: &Shared, event: &CounterEvent) {
    // Wait for native publication before registering an active result
    // waiter; disposal can end the wait without a native result.
    if !event.read.is_published() && !event.disposed.load(Ordering::Acquire) {
        let mut spin = jinnxd_common::precise_sleep::SpinWait::default();
        loop {
            spin.spin_once();
            if event.read.is_published() || event.disposed.load(Ordering::Acquire) {
                break;
            }
        }
    }
    if event.disposed.load(Ordering::Acquire) {
        return;
    }
    let queue = event.kind.queue();
    shared.waiters[queue].fetch_add(1, Ordering::AcqRel);
    shared.events.wake(queue).set();
    while !event.disposed.load(Ordering::Acquire) {
        shared
            .events
            .consumed(queue)
            .wait_timeout(std::time::Duration::from_millis(1));
    }
    shared.waiters[queue].fetch_sub(1, Ordering::AcqRel);
}
fn consume(shared: Arc<Shared>, queue: usize) {
    let mut epoch = 0;
    let mut accumulated = 0u64;
    loop {
        let mut report = {
            let mut pending = shared.pending[queue].lock().unwrap();
            if shared.closed.load(Ordering::Acquire) {
                return;
            }
            match pending.pop_front() {
                Some(report) => report,
                None => {
                    drop(pending);
                    shared.events.queued(queue).wait();
                    shared.notify_consumed(queue);
                    continue;
                }
            }
        };
        let raw = match result(&mut report, &shared, queue) {
            Ok(Some(raw)) => Ok(raw),
            Ok(None) => {
                report.event.disposed.store(true, Ordering::Release);
                shared.notify_consumed(queue);
                return;
            }
            Err(error) => Err(error),
        };
        let written = match raw {
            // A byte count is a position, written as read.
            Ok(raw) if matches!(report.kind, CounterKind::StreamingByteCount { .. }) => {
                write_report(&report, byte_count_value(raw, report.structure))
            }
            Ok(raw) => {
                if epoch != report.epoch {
                    epoch = report.epoch;
                    accumulated = 0;
                }
                accumulated = accumulated.wrapping_add(scale_interval(raw, report.divisor));
                write_report(&report, accumulated)
            }
            Err(error) => Err(error),
        };
        finish_report(&report, &shared, written);
    }
}

const MAX_QUERY_RETRIES: usize = 5000;
#[derive(Clone, Copy)]
enum WaitMode {
    Wake,
    Spin,
}
fn snapshot(status: CounterStatus) -> (CounterResult, bool) {
    match status {
        CounterStatus::Unavailable(result) => (result, false),
        CounterStatus::Ready(result) => (result, true),
    }
}
fn await_result(
    consumer: &mut jinnxd_vulkan::gal::CounterConsumer<CounterEvent>,
    context: &jinnxd_vulkan::gal::CounterContext,
    shared: &Shared,
    queue: usize,
) -> Result<Option<CounterResult>, ChannelError> {
    loop {
        if shared.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        if let Some(result) = consumer
            .with_reader(context, |mut reader| {
                await_published(&mut reader, shared, queue)
            })
            .map_err(|error| ChannelError::Backend(Box::new(error)))?
        {
            return result;
        }
        shared.events.queued(queue).wait();
    }
}
fn await_published(
    reader: &mut jinnxd_vulkan::gal::CounterReader<'_>,
    shared: &Shared,
    queue: usize,
) -> Result<Option<CounterResult>, ChannelError> {
    let mode = if shared.waiters[queue].load(Ordering::Acquire) == 0 {
        WaitMode::Wake
    } else {
        WaitMode::Spin
    };
    let mut status = reader
        .poll()
        .map_err(|error| ChannelError::Backend(Box::new(error)))?;
    match mode {
        WaitMode::Wake => {
            for attempt in 1..=MAX_QUERY_RETRIES {
                let (result, ready) = snapshot(status);
                if !ready {
                    shared
                        .events
                        .wake(queue)
                        .wait_timeout(std::time::Duration::from_millis(1));
                }
                if attempt == MAX_QUERY_RETRIES {
                    if shared.closed.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    log::error!(target: "Gpu", "Error: Query result {:?} timed out. Took more than {MAX_QUERY_RETRIES} tries.", result.kind);
                    return Ok(Some(result));
                }
                if ready {
                    return Ok(Some(result));
                }
                if shared.closed.load(Ordering::Acquire) {
                    return Ok(None);
                }
                status = reader
                    .poll()
                    .map_err(|error| ChannelError::Backend(Box::new(error)))?;
            }
            unreachable!("bounded query wait did not return its final snapshot")
        }
        WaitMode::Spin => loop {
            let (result, ready) = snapshot(status);
            if ready {
                return Ok(Some(result));
            }
            if shared.closed.load(Ordering::Acquire) {
                return Ok(None);
            }
            status = reader
                .poll()
                .map_err(|error| ChannelError::Backend(Box::new(error)))?;
        },
    }
}
fn result(report: &mut Report, shared: &Shared, queue: usize) -> Result<Option<u64>, ChannelError> {
    let context = shared
        .renderer
        .get()
        .ok_or_else(|| ChannelError::Engine("counter renderer is not bound"))?;
    Ok(await_result(&mut report.event, context, shared, queue)?.map(|result| result.value))
}
fn finish_report(report: &Report, shared: &Shared, written: Result<(), ChannelError>) {
    if let Err(error) = written {
        *shared.errors.lock().unwrap() = Some(error);
    }
    shared.ordering.complete(report.id);
    report.event.disposed.store(true, Ordering::Release);
    shared.notify_consumed(report.kind.queue());
}

fn write_report(report: &Report, value: u64) -> Result<(), ChannelError> {
    if !report.binding.is_destroyed() && !report.event.invalid.load(Ordering::Acquire) {
        let space = report.binding.read_view();
        let bytes = report_bytes(value, report.timestamp);
        space.write_if(
            &report.binding.memory.device_view(),
            report.address,
            &bytes[..report.structure.bytes()],
            || !report.event.invalid.load(Ordering::Acquire) && !report.binding.is_destroyed(),
        )?;
    }
    if report.binding.is_destroyed() && !report.event.invalid.load(Ordering::Acquire) {
        return Err(ChannelError::Closed);
    }
    Ok(())
}

/// The report value of byte position `position`. The console's four-word
/// report holds zero in its first word and the position in its second, then
/// the timestamp, so the two- and four-word values carry the position in
/// their high half. Its one-word report holds the position.
fn byte_count_value(position: u64, structure: Structure) -> u64 {
    match structure {
        Structure::FourWords | Structure::TwoWords => position << 32,
        Structure::OneWord => position,
    }
}
fn scale_interval(value: u64, divisor: f32) -> u64 {
    if divisor == 1.0 {
        value
    } else {
        (value as i64 as f64 / f64::from(divisor)).ceil() as u64
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    mod common {
        include!("../tests/common/mod.rs");
    }
    pub(crate) fn enqueue(
        reports: &GuestCounterReports,
        context: &ChannelContext,
        kind: CounterKind,
        raw: u64,
        address: u64,
        timestamp: u64,
        divisor: f32,
    ) -> Result<(), ChannelError> {
        let mut state = reports.shared.state.lock().unwrap();
        let index = state.reserve(&context.current_address_space())?;
        let (_native, event) = GalCounterEvent::new(CounterEvent {
            kind,
            clear: state.sample_clear,
            disposed: AtomicBool::new(false),
            read: Default::default(),
            invalid: AtomicBool::new(false),
        });
        let cached = event.view().clone();
        let report = Report {
            event,
            binding: context.live_binding(),
            id: reports.shared.ordering.report(),
            kind,
            epoch: state.epochs[kind.queue()],
            address,
            structure: Structure::FourWords,
            timestamp,
            divisor,
        };
        if kind == CounterKind::SamplesPassed {
            state.sample_clear = false;
        }
        state.register(
            index,
            Registration {
                event: Some(cached),
                address,
            },
        );
        drop(state);
        let shared = reports.shared.clone();
        std::thread::spawn(move || {
            let written = write_report(&report, scale_interval(raw, divisor));
            finish_report(&report, &shared, written);
        });
        Ok(())
    }
    /// Completed reports keep their addresses for conditional lookups.
    #[test]
    fn completed_reports_keep_registrations_for_conditional_lookups() {
        let (memory, cpu) = common::process(16);
        let (runtime, _queue) = crate::GpuRuntime::new();
        let channel = runtime
            .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(channel).unwrap();
        context
            .address_space
            .lock()
            .unwrap()
            .map(0x10000, cpu, 16 * 4096, crate::MappingKind::PITCH)
            .unwrap();
        let (reports, _consumers) =
            GuestCounterReports::new(context.counters.clone(), context.errors.clone());
        let address = |index: u64| 0x10000 + index * 16;
        let enqueue = |index: u64| {
            enqueue(
                &reports,
                &context,
                CounterKind::SamplesPassed,
                index,
                address(index),
                index,
                1.0,
            )
        };
        for index in 0..64 {
            if index % 2 == 0 {
                reports.record_payload(&context, address(index)).unwrap();
            } else {
                enqueue(index).unwrap();
                reports
                    .flush(&context, &context.current_address_space(), address(index))
                    .unwrap();
            }
        }
        let space = &context.address_space;
        let [flushed, payload] = reports.events_at(space, [address(1), address(0)]);
        assert!(payload.is_none());
        assert!(
            reports
                .shared
                .state
                .lock()
                .unwrap()
                .registration(space, address(0))
                .is_some()
        );
        assert!(!flushed.expect("a report registers its event").pending());
        // An unmap invalidates only the addresses inside it.
        reports.invalidate_for_space(space, address(0), 32 * 16);
        assert!(
            reports
                .shared
                .state
                .lock()
                .unwrap()
                .registration(space, address(31))
                .is_none()
        );
        assert!(
            reports
                .shared
                .state
                .lock()
                .unwrap()
                .registration(space, address(32))
                .is_some()
        );
        assert!(reports.events_at(space, [address(33)])[0].is_some());
    }
    #[test]
    fn scaled_report_rounds_up_the_interval_before_accumulation() {
        assert_eq!(scale_interval(5, 4.0), 2);
        assert_eq!(scale_interval(4, 4.0), 1);
        assert_eq!(scale_interval(5, 1.0), 5);
        assert_eq!(
            scale_interval(0xffff_fffe_ffff_fffe, 1.0),
            0xffff_fffe_ffff_fffe
        );
        assert_eq!(scale_interval(0xffff_fffe_ffff_fffe, 2.0), 0);
        assert_eq!(scale_interval(0xffff_fffe_ffff_fffe, 4.0), 0);
        assert_eq!(scale_interval(0x0000_0000_ffff_fffe, 4.0), 1_073_741_824);
    }

    /// Failed allocation leaves no registered report.
    #[test]
    fn allocation_failure_leaves_no_report() {
        let (memory, cpu) = common::process(1);
        let (runtime, _queue) = crate::GpuRuntime::new();
        let channel = runtime
            .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(channel).unwrap();
        context
            .address_space
            .lock()
            .unwrap()
            .map(0x10000, cpu, 4096, crate::MappingKind::PITCH)
            .unwrap();
        let (reports, _consumers) =
            GuestCounterReports::new(context.counters.clone(), context.errors.clone());
        let enqueue = || {
            reports.enqueue(
                &context,
                CounterKind::SamplesPassed,
                0x10000,
                Structure::FourWords,
                1,
                1.0,
            )
        };
        // Native report storage is reserved before any cache/order publication.
        crate::test_allocations::fail_next_allocation();
        let error = enqueue().err().expect("report allocation must fail");
        assert!(matches!(error, ChannelError::Backend(_)), "{error}");
        let native = enqueue().unwrap();
        assert!(reports.events_at(&context.current_address_space(), [0x10000])[0].is_some());
        reports.cancel_all();
        drop(native);
    }
}
