use super::stream::Shared;
use crate::graphics::{CounterKind, CounterStatus};
use std::sync::Arc;

#[derive(Default)]
pub struct CounterQueueEvents {
    queued: [jinnxd_common::precise_sleep::AutoResetEvent; CounterKind::QUEUES],
    wake: [jinnxd_common::precise_sleep::AutoResetEvent; CounterKind::QUEUES],
    consumed: [jinnxd_common::precise_sleep::AutoResetEvent; CounterKind::QUEUES],
}
impl CounterQueueEvents {
    /// Set when a report of report queue `queue` is queued.
    pub fn queued(&self, queue: usize) -> &jinnxd_common::precise_sleep::AutoResetEvent {
        &self.queued[queue]
    }
    pub fn wake(&self, queue: usize) -> &jinnxd_common::precise_sleep::AutoResetEvent {
        &self.wake[queue]
    }
    pub fn consumed(&self, queue: usize) -> &jinnxd_common::precise_sleep::AutoResetEvent {
        &self.consumed[queue]
    }
    pub(super) fn update(&self) {
        for wake in &self.wake {
            wake.set();
        }
    }
    pub fn close(&self) {
        for event in self.queued.iter().chain(&self.wake).chain(&self.consumed) {
            event.set();
        }
    }
}

/// A cached read view outlives its query lease without keeping slots reserved.
pub trait CounterView: Send + Sync + 'static {
    /// Returns this event's single immutable native read state.
    fn counter_read(&self) -> &crate::graphics::CounterRead;
}
/// Native publication owns the submission obligation, independently of host access.
pub struct CounterEvent<V: CounterView>(Arc<V>);
impl<V: CounterView> CounterEvent<V> {
    pub fn new(view: V) -> (Self, CounterConsumer<V>) {
        let view = Arc::new(view);
        (Self(view.clone()), CounterConsumer(view))
    }
    fn view(&self) -> &V {
        &self.0
    }
    pub(crate) fn into_native(self) -> NativeCounterReport {
        NativeCounterReport(self.0)
    }
}
/// The queue's unique query reference, retained through callback disposal.
pub struct CounterConsumer<V: CounterView>(Arc<V>);
impl<V: CounterView> CounterConsumer<V> {
    pub fn view(&self) -> &Arc<V> {
        &self.0
    }
    pub fn with_reader<R>(
        &mut self,
        context: &CounterContext,
        consume: impl FnOnce(CounterReader<'_>) -> R,
    ) -> super::Result<Option<R>> {
        match self
            .0
            .counter_read()
            .bind_consumer()
            .map_err(|()| discarded())?
        {
            Some(native) => Ok(Some(consume(CounterReader { native, context }))),
            None if context.0.is_closed() => Err(discarded()),
            None => Ok(None),
        }
    }
}
impl<V: CounterView> std::ops::Deref for CounterConsumer<V> {
    type Target = V;
    fn deref(&self) -> &V {
        &self.0
    }
}
impl<V: CounterView> Drop for CounterConsumer<V> {
    fn drop(&mut self) {
        self.0.counter_read().release_consumer();
    }
}
/// A mapped read bound once while its exclusive consumer keeps the query live.
pub struct CounterReader<'a> {
    native: crate::graphics::counter::CounterReader<'a>,
    context: &'a CounterContext,
}
impl CounterReader<'_> {
    pub fn poll(&mut self) -> super::Result<CounterStatus> {
        let status = self.native.poll();
        if !matches!(status, CounterStatus::Ready(_)) && self.context.0.is_closed() {
            return Err(discarded());
        }
        Ok(status)
    }
}
fn discarded() -> Arc<crate::Error> {
    Arc::new(crate::Error::Unsupported("GAL counter event discarded"))
}
pub(crate) struct NativeCounterReport(Arc<dyn CounterView>);
impl NativeCounterReport {
    pub(crate) fn read(&self) -> &crate::graphics::CounterRead {
        self.0.counter_read()
    }
}
pub(crate) struct NativeCounterRetention(pub(crate) NativeCounterReport);
impl Drop for NativeCounterRetention {
    fn drop(&mut self) {
        self.0.read().complete_native();
    }
}
/// Conditional commands retain event identity; the reservation is shared state.
pub struct HostCounterAccess(Arc<dyn CounterView>);
impl HostCounterAccess {
    pub fn new<V: CounterView>(view: Arc<V>) -> Self {
        Self(view)
    }
    pub(super) fn eligible(&self) -> bool {
        self.0.counter_read().host_eligible()
    }
    pub(super) fn reserve(&self) -> bool {
        let read = self.0.counter_read();
        read.reserve_native(|| {
            Ok::<_, std::convert::Infallible>(read.available_for_host().unwrap_or(true))
        })
        .unwrap()
    }
    pub(super) fn release(self) {
        self.0.counter_read().release_host();
    }
}

/// Registers the guest report before its native publication can wake a consumer.
pub struct PendingCounterReport<'a, V: CounterView> {
    pub(super) renderer: &'a super::ThreadedRenderer,
    pub(super) kind: CounterKind,
    pub(super) event: Option<CounterEvent<V>>,
}
impl<V: CounterView> PendingCounterReport<'_, V> {
    pub fn submit(mut self) -> crate::Result<()> {
        let result = self
            .renderer
            .shared
            .send_cold(super::command::ColdCommand::CounterReport {
                kind: self.kind,
                result: self.event.take().unwrap().into_native(),
            });
        if result.is_err() {
            self.renderer
                .shared
                .counter_events()
                .queued(self.kind.queue())
                .set();
        }
        result
    }
}
impl<V: CounterView> Drop for PendingCounterReport<'_, V> {
    fn drop(&mut self) {
        if let Some(event) = &self.event {
            event.view().counter_read().discard();
            self.renderer
                .shared
                .counter_events()
                .queued(self.kind.queue())
                .set();
        }
    }
}

/// The renderer retained once by its GPU runtime's counter consumers.
pub struct CounterContext(Arc<Shared>);
impl CounterContext {
    pub(super) fn new(renderer: &Arc<Shared>) -> Self {
        Self(renderer.clone())
    }
    pub fn available_for_host(&self, read: &crate::graphics::CounterRead) -> super::Result<bool> {
        match read.available_for_host() {
            Ok(available) if available || !self.0.is_closed() => Ok(available),
            _ => Err(discarded()),
        }
    }
}

pub(super) struct PendingSubmission {
    pub(super) native: crate::graphics::RenderSubmission,
    /// The queues of the channels whose work the submission holds.
    pub(super) queues: crate::GpuQueues,
}
impl PendingSubmission {
    /// A submission that a sync waits for whichever channels it waits for.
    pub(super) fn new(native: crate::graphics::RenderSubmission) -> Self {
        Self {
            native,
            queues: crate::GpuQueues::ALL,
        }
    }
    pub(super) fn try_complete(&mut self, queue: &mut crate::Queue) -> crate::Result<bool> {
        let Some(mut results) = self.native.try_complete()? else {
            return Ok(false);
        };
        if let Some(storage) = results.query_storage.take() {
            queue.query_storage.push(storage);
        }
        Ok(true)
    }
    pub(super) fn finish(self, queue: &mut crate::Queue) -> crate::Result<()> {
        let mut results = self.native.wait()?;
        if let Some(storage) = results.query_storage.take() {
            queue.query_storage.push(storage);
        }
        Ok(())
    }
}
