use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Pre,
    Post,
}
type Events = Arc<Mutex<Vec<(usize, Phase, bool)>>>;
struct Handler {
    events: Events,
    id: usize,
    call: Box<dyn Fn(Phase, bool) -> Result<bool, SyncActionError> + Send + Sync>,
}
// SAFETY: events and callback are Send + Sync, supporting transfer, later calls and destruction on any thread.
unsafe impl SyncActionHandler for Handler {
    fn sync_pre_action(
        &self,
        syncpoint: bool,
        _context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError> {
        self.run(Phase::Pre, syncpoint)
    }
    fn sync_action(
        self: Arc<Self>,
        syncpoint: bool,
        _context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError> {
        self.run(Phase::Post, syncpoint)
    }
}
impl Handler {
    fn run(&self, phase: Phase, syncpoint: bool) -> Result<bool, SyncActionError> {
        self.events
            .lock()
            .unwrap()
            .push((self.id, phase, syncpoint));
        (self.call)(phase, syncpoint)
    }
}

fn handler(
    events: &Events,
    id: usize,
    call: impl Fn(Phase, bool) -> Result<bool, SyncActionError> + Send + Sync + 'static,
) -> Arc<Handler> {
    Arc::new(Handler {
        events: events.clone(),
        id,
        call: Box::new(call),
    })
}
/// The handlers here are not buffers, so they reach no cache and publish
/// nothing.
struct NoCaches;
impl SyncContext for NoCaches {
    fn buffer_backing_changed(&mut self, _buffer: &Buffer) -> Result<(), BufferCacheError> {
        unreachable!("no buffer handlers")
    }
    fn texture_cache(
        &mut self,
        _context: &crate::image::TextureContext,
    ) -> Option<&mut crate::TextureCache> {
        unreachable!("no texture handlers")
    }
    fn gal(&mut self) -> &mut GalProducer {
        unreachable!("no buffer handlers")
    }
}

#[test]
fn sync_handlers_obey_registration_order_and_flags() {
    let registry = std::rc::Rc::new(SyncRegistry::default());
    let events = Events::default();
    registry.register_sync_action(handler(&events, 0, |_, _| Ok(true)), false);
    registry.register_sync_action(
        handler(&events, 1, |phase, _| Ok(phase == Phase::Post)),
        false,
    );
    registry.register_sync_action(
        handler(&events, 2, |phase, syncpoint| {
            Ok(phase == Phase::Pre || syncpoint)
        }),
        true,
    );
    registry.pre_actions(false, &mut NoCaches).unwrap();
    registry.post_actions(false, &mut NoCaches).unwrap();
    assert!(!registry.needed(HostSyncFlags::NONE));
    assert!(registry.needed(HostSyncFlags::SYNCPOINT));
    registry.pre_actions(true, &mut NoCaches).unwrap();
    registry.post_actions(true, &mut NoCaches).unwrap();
    assert!(!registry.needed(HostSyncFlags::SYNCPOINT));
    assert_eq!(
        *events.lock().unwrap(),
        [
            (0, Phase::Pre, false),
            (1, Phase::Pre, false),
            (2, Phase::Pre, false),
            (1, Phase::Post, false),
            (2, Phase::Post, false),
            (2, Phase::Pre, true),
            (2, Phase::Post, true),
        ]
    );
}
