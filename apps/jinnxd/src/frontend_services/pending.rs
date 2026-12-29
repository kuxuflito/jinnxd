use std::{
    io,
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

pub(crate) struct Pending<T> {
    name: &'static str,
    result: Receiver<T>,
}

impl<T: Send + 'static> Pending<T> {
    pub(crate) fn spawn(
        name: &'static str,
        task: impl FnOnce() -> T + Send + 'static,
    ) -> io::Result<Self> {
        let (sender, result) = mpsc::channel();
        thread::Builder::new().name(name.into()).spawn(move || {
            drop(sender.send(task()));
        })?;
        Ok(Self { name, result })
    }

    pub(crate) fn poll(slot: &mut Option<Self>) -> Option<T> {
        let pending = slot.as_ref()?;
        let result = match pending.result.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                log::warn!(target: "Application", "The {} worker exited without a result.", pending.name);
                None
            }
        };
        *slot = None;
        result
    }
}
