use crate::{Error, Result};
use std::sync::{Arc, Condvar, Mutex};

struct State<T> {
    result: Mutex<Option<Result<T>>>,
    completed: Condvar,
}
pub(super) struct Sender<T>(Option<Arc<State<T>>>);
pub(super) struct Receiver<T>(Arc<State<T>>);
pub(super) fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let state = Arc::new(State {
        result: Mutex::new(None),
        completed: Condvar::new(),
    });
    (Sender(Some(state.clone())), Receiver(state))
}
impl<T> Sender<T> {
    pub(super) fn complete(mut self, result: Result<T>) {
        let state = self.0.take().unwrap();
        *state.result.lock().unwrap() = Some(result);
        state.completed.notify_one();
    }
}
impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        if let Some(state) = self.0.take() {
            *state.result.lock().unwrap() = Some(Err(Error::Unsupported("GAL command discarded")));
            state.completed.notify_one();
        }
    }
}
impl<T> Receiver<T> {
    pub(super) fn wait(self) -> Result<T> {
        let state = &*self.0;
        let mut result = state.result.lock().unwrap();
        if let Some(result) = result.take() {
            return result;
        }
        jinnxd_common::blocked_time::while_blocked(move || {
            loop {
                result = state.completed.wait(result).unwrap();
                if let Some(result) = result.take() {
                    return result;
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invocation_returns_its_actual_consumer_result() {
        let (send, receive) = channel();
        let consumer = std::thread::spawn(move || send.complete(Ok(73)));
        let result = receive.wait();
        consumer.join().unwrap();
        assert_eq!(result.unwrap(), 73);
    }

    #[test]
    fn discarded_invocation_releases_waiter_with_error() {
        let (send, receive) = channel::<u32>();
        let consumer = std::thread::spawn(move || drop(send));
        let result = receive.wait();
        consumer.join().unwrap();
        assert!(matches!(
            result,
            Err(Error::Unsupported("GAL command discarded"))
        ));
    }
}
