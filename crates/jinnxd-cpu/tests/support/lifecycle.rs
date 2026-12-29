use super::*;

pub(super) fn memory(words: &[u32]) -> Arc<GuestAddressSpace> {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing, 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space.map(3 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in words.iter().enumerate() {
        space
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    Arc::new(space)
}
pub(super) fn context() -> ExecutionContext {
    context_on(Arc::default())
}
pub(super) fn context_on(control: Arc<ExecutionControl>) -> ExecutionContext {
    ExecutionContext::with_control(
        control,
        GuestState {
            pc: PAGE_SIZE,
            ..Default::default()
        },
    )
}
#[derive(Default)]
pub(super) struct Gate {
    pub(super) state: Mutex<(bool, bool)>,
    pub(super) changed: Condvar,
}
impl Gate {
    pub(super) fn enter(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        self.changed.notify_all();
        while !state.1 {
            state = self.changed.wait(state).unwrap();
        }
    }
    pub(super) fn entered(&self) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut state = self.state.lock().unwrap();
        while !state.0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                drop(state);
                panic!("background compiler did not reach its gate");
            }
            state = self.changed.wait_timeout(state, remaining).unwrap().0;
        }
    }
    pub(super) fn release(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }
}
