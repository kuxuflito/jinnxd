use crate::PreparationError;
use std::sync::{Arc, Mutex};

/// Process creation is the sole ID caller. Every attempt advances the hint; releasing an ID does
/// not make it reachable again. The next attempt after ID 255 faults instead of searching for a
/// freed ID; a session creates far fewer processes than that.
pub struct KernelContextIds {
    next: Mutex<u32>,
}
impl KernelContextIds {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            next: Mutex::new(0),
        })
    }
    pub(crate) fn acquire(&self) -> Result<u32, PreparationError> {
        let mut next = self.next.lock().unwrap();
        if *next == 256 {
            return Err(PreparationError::ContextIdBounds {
                hint: *next as usize,
            });
        }
        let id = *next;
        *next += 1;
        Ok(id)
    }
    #[cfg(test)]
    pub(crate) fn attempts(&self) -> u32 {
        *self.next.lock().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_next_attempt_after_256_ids_faults() {
        let ids = KernelContextIds::new();
        for expected in 0..256 {
            assert_eq!(ids.acquire().unwrap(), expected);
        }
        assert!(matches!(
            ids.acquire(),
            Err(PreparationError::ContextIdBounds { hint: 256 })
        ));
        assert_eq!(ids.attempts(), 256);
    }
}
