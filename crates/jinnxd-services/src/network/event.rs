//! BSD event descriptors always use nonblocking operations.
use super::{
    descriptor_wait::Waiters,
    error::{BsdError, BsdResult},
    sockets::{POLL_IN, POLL_OUT, POLL_READ_NORMAL, POLL_URGENT},
};
use polling::Poller;
use std::sync::{Arc, Mutex};

struct State {
    value: u64,
    closed: bool,
    waiters: Waiters,
}

pub struct EventDescriptor {
    state: Mutex<State>,
    semaphore: bool,
}
impl EventDescriptor {
    pub fn new(value: u64, flags: u32) -> Self {
        Self {
            state: Mutex::new(State {
                value,
                closed: false,
                waiters: Waiters::default(),
            }),
            semaphore: flags & 1 != 0,
        }
    }
    pub fn read(&self, buffer: &mut [u8]) -> BsdResult<usize> {
        if buffer.len() < 8 {
            return Err(22.into());
        }
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(BsdError::Disposed("event descriptor"));
        }
        let value = &mut state.value;
        if *value == 0 {
            return Err(11.into());
        }
        let count = if self.semaphore {
            *value -= 1;
            1
        } else {
            let count = *value;
            *value = 0;
            count
        };
        state.waiters.notify();
        buffer[..8].copy_from_slice(&count.to_le_bytes());
        Ok(8)
    }
    pub fn write(&self, buffer: &[u8]) -> BsdResult<usize> {
        let count = u64::from_le_bytes(
            buffer
                .get(..8)
                .ok_or(BsdError::Errno(22))?
                .try_into()
                .unwrap(),
        );
        if count == u64::MAX {
            return Err(22.into());
        }
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(BsdError::Disposed("event descriptor"));
        }
        state.value = state.value.checked_add(count).ok_or(BsdError::Errno(11))?;
        state.waiters.notify();
        Ok(8)
    }
    pub(crate) fn dispose(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.waiters.notify();
    }
    pub(super) fn add_waiter(&self, poller: &Arc<Poller>) {
        self.state.lock().unwrap().waiters.add(poller);
    }
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }
    pub fn ready(&self, events: u16) -> BsdResult<u16> {
        let state = self.state.lock().unwrap();
        if state.closed {
            return Err(BsdError::Disposed("event descriptor"));
        }
        let value = state.value;
        let readable = if value > 0 {
            events & (POLL_IN | POLL_URGENT | POLL_READ_NORMAL)
        } else {
            0
        };
        // Writability uses the 32-bit threshold even though the counter is u64.
        Ok(readable
            | if value != u64::from(u32::MAX - 1) {
                events & POLL_OUT
            } else {
                0
            })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semaphore_reads_one_and_empty_returns_again() {
        let event = EventDescriptor::new(2, 1);
        let mut buffer = [0; 8];
        assert_eq!(event.read(&mut buffer), Ok(8));
        assert_eq!(u64::from_le_bytes(buffer), 1);
        assert_eq!(event.read(&mut buffer), Ok(8));
        assert_eq!(event.read(&mut buffer), Err(11.into()));
    }
    #[test]
    fn writes_accumulate_and_overflow_keeps_counter() {
        let event = EventDescriptor::new(u64::MAX - 2, 0);
        assert_eq!(event.write(&3u64.to_le_bytes()), Err(11.into()));
        let mut buffer = [0; 8];
        assert_eq!(event.read(&mut buffer), Ok(8));
        assert_eq!(u64::from_le_bytes(buffer), u64::MAX - 2);
        assert_eq!(event.write(&u64::MAX.to_le_bytes()), Err(22.into()));
        assert_eq!(event.write(&2u64.to_le_bytes()), Ok(8));
        assert_eq!(event.read(&mut buffer), Ok(8));
        assert_eq!(u64::from_le_bytes(buffer), 2);
    }
    #[test]
    fn readiness_uses_u32_threshold_and_request_mask() {
        let event = EventDescriptor::new(u64::from(u32::MAX - 1), 0);
        assert_eq!(event.ready(7), Ok(3));
        assert_eq!(event.read(&mut [0; 7]), Err(22.into()));
        assert_eq!(event.write(&[0; 7]), Err(22.into()));
        assert_eq!(event.read(&mut [0; 8]), Ok(8));
        assert_eq!(event.ready(7), Ok(4));
    }
}
