//! Waits until one of several descriptors may have become ready.
//!
//! The host reports native socket readiness. A local-wireless packet, an event descriptor's
//! counter and a close notify the waiting poller. All BSD sessions share one service thread, so
//! no guest write reaches an event descriptor while a wait holds that thread; its close does.
use super::{
    error::{BsdError, BsdResult},
    native_socket::Registration,
    socket_owner::SocketOwner,
    sockets::{Descriptor, errno},
};
use polling::{Event, Events, Poller};
use std::{
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

/// How often a wait looks again at sockets whose next change the host cannot report.
const RECHECK_INTERVAL: Duration = Duration::from_millis(10);

/// The pollers waiting on a descriptor, kept in the descriptor's own locked state.
#[derive(Default)]
pub(super) struct Waiters(Vec<Weak<Poller>>);
impl Waiters {
    pub(super) fn add(&mut self, poller: &Arc<Poller>) {
        self.0.retain(|waiter| waiter.strong_count() > 0);
        self.0.push(Arc::downgrade(poller));
    }
    pub(super) fn notify(&self) {
        for poller in self.0.iter().filter_map(Weak::upgrade) {
            if let Err(error) = poller.notify() {
                log::error!(target: "ServiceBsd", "Waking a descriptor wait failed: {error}");
            }
        }
    }
    #[cfg(test)]
    pub(super) fn is_waiting(&self) -> bool {
        self.0.iter().any(|waiter| waiter.strong_count() != 0)
    }
}

/// The readiness one request asks of a descriptor.
#[derive(Clone, Copy, Default)]
pub(super) struct Interest {
    pub(super) readable: bool,
    pub(super) writable: bool,
    /// Urgent data. The host reports an error to every request that is registered with it.
    pub(super) exceptional: bool,
}

struct Watched<'a> {
    descriptor: &'a Arc<Descriptor>,
    interest: Interest,
    /// Native sockets only; the other descriptors notify the poller.
    registration: Option<Registration<'a>>,
}

/// Descriptors registered for one wait. A change after `watch` ends the next `wait`, so callers
/// check readiness between the two.
pub(super) struct DescriptorWait<'a> {
    poller: Arc<Poller>,
    watched: Vec<Watched<'a>>,
    /// Set when the host cannot report every awaited change; the wait then ends at intervals.
    recheck: bool,
}
impl<'a> DescriptorWait<'a> {
    fn new() -> BsdResult<Self> {
        Ok(Self {
            poller: Arc::new(Poller::new().map_err(errno)?),
            watched: Vec::new(),
            recheck: false,
        })
    }
    /// Adds a descriptor; naming one again widens its interest.
    pub(super) fn watch(
        &mut self,
        descriptor: &'a Arc<Descriptor>,
        interest: Interest,
    ) -> BsdResult<()> {
        let known = self
            .watched
            .iter()
            .position(|watched| Arc::ptr_eq(watched.descriptor, descriptor));
        let key = known.unwrap_or(self.watched.len());
        if known.is_none() {
            self.watched.push(Watched {
                descriptor,
                interest,
                registration: None,
            });
        }
        let watched = &mut self.watched[key];
        watched.interest.readable |= interest.readable;
        watched.interest.writable |= interest.writable;
        watched.interest.exceptional |= interest.exceptional;
        match descriptor.as_ref() {
            Descriptor::Socket(SocketOwner::Native(socket)) => {
                let Interest {
                    readable,
                    writable,
                    exceptional,
                } = watched.interest;
                let mut event = Event::new(key, readable, writable);
                event.set_priority(exceptional);
                if !readable && !writable {
                    // Windows reports no error to a registration without either.
                    self.recheck = true;
                } else if let Some(registration) = &watched.registration {
                    registration.rearm(event)?;
                } else {
                    watched.registration = Some(socket.register(&self.poller, event)?);
                }
                if watched.registration.is_none() {
                    socket.add_waiter(&self.poller);
                }
            }
            Descriptor::Socket(SocketOwner::Ldn(socket)) => socket.add_waiter(&self.poller),
            Descriptor::Event(event) => event.add_waiter(&self.poller),
        }
        // A close before the poller was added did not notify it.
        check_open(descriptor)
    }
    /// Waits for a change, for the deadline if there is one, or for the next recheck.
    /// Returns `ECONNABORTED` if a descriptor closes.
    fn wait(&mut self, deadline: Option<Instant>) -> BsdResult<()> {
        let recheck = self.recheck.then(|| Instant::now() + RECHECK_INTERVAL);
        let mut events = Events::new();
        match [deadline, recheck].into_iter().flatten().min() {
            Some(end) => self.poller.wait_deadline(&mut events, end),
            None => self.poller.wait(&mut events, None),
        }
        .map_err(errno)?;
        // A registration reports once and stays off. If the caller does not count what it
        // reported as ready, such as urgent data on a read, the host would report the same
        // state again at once, so rechecks take its place.
        self.recheck |= !events.is_empty();
        self.watched
            .iter()
            .try_for_each(|watched| check_open(watched.descriptor))
    }
}

fn check_open(descriptor: &Descriptor) -> BsdResult<()> {
    if descriptor.is_closed() {
        Err(BsdError::Errno(103))
    } else {
        Ok(())
    }
}

/// Runs `check` until it reports a ready descriptor or the deadline passes, without limit if
/// there is no deadline, and returns its last answer. `watch` names the descriptors to wait on.
pub(super) fn wait_until<'a, T>(
    deadline: Option<Instant>,
    watch: impl Fn(&mut DescriptorWait<'a>) -> BsdResult<()>,
    check: impl Fn() -> BsdResult<(bool, T)>,
) -> BsdResult<T> {
    let mut wait = None;
    loop {
        // Sampled before the check, so the last check follows the deadline.
        let expired = deadline.is_some_and(|deadline| Instant::now() >= deadline);
        let (ready, answer) = check()?;
        if ready || expired {
            return Ok(answer);
        }
        match &mut wait {
            None => watch(wait.insert(DescriptorWait::new()?))?,
            Some(wait) => wait.wait(deadline)?,
        }
    }
}
