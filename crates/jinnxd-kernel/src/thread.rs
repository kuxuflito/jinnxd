#[expect(
    unsafe_code,
    reason = "single-cell access requires native ownership or scheduler-held pause acknowledgement"
)]
mod context;
mod scheduling;
pub(crate) use scheduling::SchedulingContext;

use crate::{ProcessResources, resources::ResourceReservation, synchronization::SyncObject};
use jinnxd_cpu::{
    dispatch::lifecycle::{ExecutionContext, ExecutionControl},
    guest::{ExecutionMode, GuestState},
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadId(pub u64);

enum ThreadReservation {
    Pending(Arc<ResourceReservation>),
    SlotOwned,
}

/// Shared controls and backing metadata; the slot owns the thread charge.
pub struct ThreadIdentity {
    pub id: ThreadId,
    pub process_id: u64,
    pub control: Arc<ExecutionControl>,
    pub termination_requested: Arc<AtomicBool>,
    synchronization: crate::synchronization::SourceState,
    has_exited: AtomicBool,
    pub resources: Arc<ProcessResources>,
    pub(crate) scheduling: Arc<SchedulingContext>,
    reservation: Mutex<ThreadReservation>,
}

impl ThreadIdentity {
    pub(crate) fn new(
        id: ThreadId,
        process_id: u64,
        resources: Arc<ProcessResources>,
        reservation: ResourceReservation,
        wake: &crate::SchedulerWake,
    ) -> Arc<Self> {
        Arc::new(Self {
            id,
            process_id,
            control: Arc::new(ExecutionControl::default()),
            termination_requested: Arc::new(AtomicBool::new(false)),
            synchronization: crate::synchronization::SourceState::new(wake),
            has_exited: AtomicBool::new(false),
            resources,
            scheduling: Arc::new(SchedulingContext::default()),
            reservation: Mutex::new(ThreadReservation::Pending(Arc::new(reservation))),
        })
    }
    pub fn exited(self: &Arc<Self>) -> Arc<SyncObject> {
        self.clone()
    }
    pub(crate) fn has_exited(&self) -> bool {
        self.has_exited.load(Ordering::Acquire)
    }
    fn mark_initialized(&self) {
        if let ThreadReservation::Pending(reservation) = &*self.reservation.lock().unwrap() {
            reservation.preserve_admission_on_drop();
        }
    }

    pub(crate) fn take_reservation(&self) -> Arc<ResourceReservation> {
        let mut owner = self.reservation.lock().unwrap();
        let ThreadReservation::Pending(reservation) = &*owner else {
            panic!("thread reservation already belongs to its slot")
        };
        let reservation = reservation.clone();
        *owner = ThreadReservation::SlotOwned;
        reservation
    }
    pub fn request_termination(&self) {
        self.termination_requested.store(true, Ordering::Release);
        self.control.request_interrupt();
    }

    pub fn release_available(&self) {
        self.resources
            .resource_limit
            .release_available_raw(crate::Resource::Thread, 1);
    }
    pub(crate) fn exit(&self, scheduler: &mut crate::Scheduler) -> bool {
        self.termination_requested.store(true, Ordering::Release);
        self.control.stop();
        let first_exit = !self.has_exited.swap(true, Ordering::AcqRel);
        scheduler.signal_object(self);
        first_exit
    }
}

impl crate::synchronization::WaitSource for ThreadIdentity {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        self.has_exited()
    }
}

/// Architectural state stays on this thread while its native continuation parks.
pub struct Thread {
    pub id: ThreadId,
    pub(crate) context: context::ArchitecturalContext,
    pub identity: Arc<ThreadIdentity>,
    pub(crate) context_cache: Mutex<crate::svc::ThreadContextCache>,
    pub(crate) tls_address: u64,
    /// Physical memory of the TLS at `tpidrro_el0`.
    pub(crate) tls_frame: crate::runtime::TlsFrame,
}

impl Thread {
    pub(crate) fn new(
        identity: Arc<ThreadIdentity>,
        mode: ExecutionMode,
        pc: u64,
        args: u64,
        stack_top: u64,
        (tls, tls_frame): (u64, crate::runtime::TlsFrame),
        main_handle: u32,
    ) -> Self {
        let mut state = GuestState {
            mode,
            pc,
            ..GuestState::default()
        };
        state.registers.x[0] = args;
        state.registers.x[1] = u64::from(main_handle);
        state.registers.tpidrro_el0 = tls;
        match mode {
            ExecutionMode::A64 => {
                state.registers.sp = stack_top;
                state.registers.x[18] = crate::random::generate_random() | 1;
            }
            ExecutionMode::Arm | ExecutionMode::Thumb => {
                state.registers.x[13] = u64::from(stack_top as u32);
            }
        }
        identity.mark_initialized();
        Self {
            id: identity.id,
            context: context::ArchitecturalContext::new(ExecutionContext::with_control(
                identity.control.clone(),
                state,
            )),
            identity,
            context_cache: Mutex::new(crate::svc::ThreadContextCache::default()),
            tls_address: tls,
            tls_frame,
        }
    }
}
