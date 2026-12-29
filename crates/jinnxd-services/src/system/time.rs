use jinnxd_kernel::{ReadableEvent, SharedMemory, WritableEvent, event_pair};
use std::sync::{Arc, Mutex};
mod manager;
pub use manager::TimeManagerService;

pub const TIME_MISMATCH: u32 = (102 << 9) | 116;
pub const UNINITIALIZED_CLOCK: u32 = (103 << 9) | 116;
pub const OVERFLOW: u32 = (201 << 9) | 116;
pub const PERMISSION_DENIED: u32 = (1 << 9) | 116;
pub const NOT_IMPLEMENTED: u32 = (990 << 9) | 116;
pub const DEFAULT_SOURCE_ID: [u8; 16] = [
    0x84, 0x32, 0x33, 0x02, 0xba, 0xea, 0x08, 0x16, 0xc1, 0x8b, 0xce, 0x02, 0x87, 0x32, 0xa0, 0x36,
];
const SECOND: i64 = 1_000_000_000;
pub type TickSource = Arc<dyn Fn() -> (u64, u64) + Send + Sync>;
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct SteadyClockTimePoint {
    pub seconds: i64,
    pub source_id: [u8; 16],
}
impl SteadyClockTimePoint {
    pub fn encode(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[..8].copy_from_slice(&self.seconds.to_le_bytes());
        bytes[8..].copy_from_slice(&self.source_id);
        bytes
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, u32> {
        Ok(Self {
            seconds: read_i64(bytes, 0)?,
            source_id: bytes
                .get(8..24)
                .ok_or(jinnxd_ipc::result::sf::INVALID_HEADER_SIZE)?
                .try_into()
                .unwrap(),
        })
    }
    pub fn span_to(self, other: Self) -> Result<i64, u32> {
        if self.source_id != other.source_id {
            return Err(OVERFLOW);
        }
        other.seconds.checked_sub(self.seconds).ok_or(OVERFLOW)
    }
}
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct SystemClockContext {
    pub offset: i64,
    pub steady: SteadyClockTimePoint,
}
impl SystemClockContext {
    pub fn encode(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[..8].copy_from_slice(&self.offset.to_le_bytes());
        bytes[8..].copy_from_slice(&self.steady.encode());
        bytes
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, u32> {
        Ok(Self {
            offset: read_i64(bytes, 0)?,
            steady: SteadyClockTimePoint::decode(
                bytes
                    .get(8..)
                    .ok_or(jinnxd_ipc::result::sf::INVALID_HEADER_SIZE)?,
            )?,
        })
    }
    pub fn current_time(self, point: SteadyClockTimePoint) -> Result<i64, u32> {
        if point.source_id != self.steady.source_id {
            return Err(TIME_MISMATCH);
        }
        Ok(self.offset.wrapping_add(point.seconds))
    }
}
fn read_i64(bytes: &[u8], offset: usize) -> Result<i64, u32> {
    Ok(i64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or(jinnxd_ipc::result::sf::INVALID_HEADER_SIZE)?
            .try_into()
            .unwrap(),
    ))
}
#[derive(Clone, Copy)]
pub enum ClockKind {
    Local,
    Network,
    User,
}
#[derive(Default)]
struct Clock {
    context: SystemClockContext,
    published: Option<SystemClockContext>,
    initialized: bool,
    operation_events: Vec<WritableEvent>,
}
struct Clocks {
    source_id: [u8; 16],
    setup_ns: i64,
    test_ns: i64,
    internal_ns: i64,
    cached_ns: i64,
    steady_initialized: bool,
    rtc_reset: bool,
    local: Clock,
    network: Clock,
    user_initialized: bool,
    auto_correction: bool,
    auto_updated: SteadyClockTimePoint,
    accuracy_ns: i64,
}
pub struct TimeState {
    pub shared_memory: Arc<SharedMemory>,
    ticks: TickSource,
    /// The Unix time at a tick count of zero: the real-time clock is this plus
    /// the ticks in seconds.
    rtc_base: i64,
    clocks: Mutex<Clocks>,
    automatic_event: (ReadableEvent, WritableEvent),
}
impl TimeState {
    /// `shared_memory` is the kernel's boot time block. Tick sampling belongs to
    /// the same runtime caller that supplies the CPU counter. The system clocks
    /// and the real-time clock read `posix_time` at this call.
    pub fn new(
        wake: &jinnxd_kernel::SchedulerWake,
        shared_memory: Arc<SharedMemory>,
        ticks: TickSource,
        posix_time: i64,
    ) -> Result<Self, jinnxd_kernel::PreparationError> {
        shared_memory.write(0, &[0; 0x1000])?;
        let mut time = Self {
            shared_memory,
            ticks,
            rtc_base: 0,
            clocks: Mutex::new(Clocks {
                source_id: DEFAULT_SOURCE_ID,
                setup_ns: 0,
                test_ns: 0,
                internal_ns: 0,
                cached_ns: 0,
                steady_initialized: true,
                rtc_reset: false,
                local: Clock::default(),
                network: Clock::default(),
                user_initialized: false,
                auto_correction: false,
                auto_updated: SteadyClockTimePoint::default(),
                accuracy_ns: 0,
            }),
            automatic_event: event_pair(wake),
        };
        let mut clocks = time.clocks.lock().unwrap();
        let raw_ns = time.raw_ns(&mut clocks);
        time.publish_steady(&clocks, raw_ns)?;
        // Sample the steady point to compare the supplied context, then
        // sample again if the clock source IDs differ.
        let checked_point = time.point(&mut clocks);
        let point = if checked_point.source_id == [0; 16] {
            checked_point
        } else {
            time.point(&mut clocks)
        };
        let context = SystemClockContext {
            offset: posix_time.wrapping_sub(point.seconds),
            steady: point,
        };
        // The steady clock has no offsets yet, so its seconds are the ticks.
        let rtc_base = context.offset;
        time.set_context(&mut clocks, ClockKind::Local, context, true)?;
        time.set_context(&mut clocks, ClockKind::Network, context, true)?;
        clocks.accuracy_ns = 43_200i64 * 60 * SECOND;
        let correction_point = time.point(&mut clocks);
        if clocks.network.context.steady.source_id == correction_point.source_id {
            clocks.local.context = clocks.network.context;
        }
        clocks.auto_correction = true;
        clocks.user_initialized = true;
        clocks.auto_updated = point;
        time.publish(0xc8, 0, &[1])?;
        drop(clocks);
        time.rtc_base = rtc_base;
        Ok(time)
    }
    fn tick_ns(&self) -> i64 {
        tick_seconds(&self.ticks).wrapping_mul(SECOND)
    }
    /// The real-time clock in Unix seconds. It follows the ticks and ignores
    /// changes to the system clocks and the steady clock offsets.
    pub(crate) fn rtc_seconds(&self) -> i64 {
        self.rtc_base.wrapping_add(tick_seconds(&self.ticks))
    }
    fn raw_ns(&self, clocks: &mut Clocks) -> i64 {
        let raw = clocks
            .setup_ns
            .wrapping_add(self.tick_ns())
            .max(clocks.cached_ns);
        clocks.cached_ns = raw;
        raw
    }
    fn point(&self, clocks: &mut Clocks) -> SteadyClockTimePoint {
        let raw = self.raw_ns(clocks);
        SteadyClockTimePoint {
            seconds: (raw / SECOND)
                .wrapping_add(clocks.test_ns / SECOND)
                .wrapping_add(clocks.internal_ns / SECOND),
            source_id: clocks.source_id,
        }
    }
    pub fn steady_point(&self) -> SteadyClockTimePoint {
        self.point(&mut self.clocks.lock().unwrap())
    }
    pub fn network_time(&self) -> Result<i64, u32> {
        self.current_time(ClockKind::Network)
    }
    pub fn network_context(&self) -> SystemClockContext {
        self.clocks.lock().unwrap().network.context
    }
    pub fn network_accuracy_sufficient(&self) -> bool {
        let mut clocks = self.clocks.lock().unwrap();
        let point = self.point(&mut clocks);
        clocks
            .network
            .context
            .steady
            .span_to(point)
            .is_ok_and(|span| span.wrapping_mul(SECOND) < clocks.accuracy_ns)
    }
    fn clock(clocks: &Clocks, kind: ClockKind) -> &Clock {
        match kind {
            ClockKind::Network => &clocks.network,
            ClockKind::Local | ClockKind::User => &clocks.local,
        }
    }
    fn clock_mut(clocks: &mut Clocks, kind: ClockKind) -> &mut Clock {
        match kind {
            ClockKind::Network => &mut clocks.network,
            ClockKind::Local | ClockKind::User => &mut clocks.local,
        }
    }
    fn current_context(&self, clocks: &mut Clocks, kind: ClockKind) -> SystemClockContext {
        if matches!(kind, ClockKind::User) && clocks.auto_correction {
            let point = self.point(clocks);
            if clocks.network.context.steady.source_id == point.source_id {
                clocks.local.context = clocks.network.context;
            }
        }
        Self::clock(clocks, kind).context
    }
    pub fn current_time(&self, kind: ClockKind) -> Result<i64, u32> {
        let mut clocks = self.clocks.lock().unwrap();
        let point = self.point(&mut clocks);
        self.current_context(&mut clocks, kind).current_time(point)
    }
    fn publish(
        &self,
        offset: u64,
        padding: u64,
        value: &[u8],
    ) -> Result<(), jinnxd_kernel::PreparationError> {
        let mut old = [0; 4];
        self.shared_memory.pages().read(offset, &mut old)?;
        let index = u32::from_le_bytes(old).wrapping_add(1);
        self.shared_memory.write(
            offset + 4 + padding + u64::from(index & 1) * value.len() as u64,
            value,
        )?;
        // MemoryPages writes through the same locked storage observed by guest mappings.
        self.shared_memory
            .pages()
            .write(offset, &index.to_le_bytes())
    }
    fn publish_steady(
        &self,
        clocks: &Clocks,
        raw_ns: i64,
    ) -> Result<(), jinnxd_kernel::PreparationError> {
        let ticks = self.tick_ns();
        let mut adjustment = [0; 56];
        adjustment[..8].copy_from_slice(&(ticks as u64).to_le_bytes());
        adjustment[8..16].copy_from_slice(&1u64.to_le_bytes());
        adjustment[40..56].copy_from_slice(&clocks.source_id);
        self.publish(0xd0, 4, &adjustment)?;
        let mut steady = [0; 24];
        steady[..8].copy_from_slice(&raw_ns.wrapping_sub(ticks).to_le_bytes());
        steady[8..].copy_from_slice(&clocks.source_id);
        self.publish(0, 4, &steady)
    }
    fn set_context(
        &self,
        clocks: &mut Clocks,
        kind: ClockKind,
        context: SystemClockContext,
        initialize: bool,
    ) -> Result<(), jinnxd_kernel::PreparationError> {
        let clock = Self::clock_mut(clocks, kind);
        clock.context = context;
        if initialize {
            clock.initialized = true;
        }
        if clock.published.is_none_or(|old| {
            old.offset != context.offset || old.steady.source_id != context.steady.source_id
        }) {
            clock.published = Some(context);
            self.publish(
                if matches!(kind, ClockKind::Network) {
                    0x80
                } else {
                    0x38
                },
                4,
                &context.encode(),
            )?;
            for event in &clock.operation_events {
                event.signal();
            }
        }
        Ok(())
    }
}
fn tick_seconds(ticks: &TickSource) -> i64 {
    let (counter, frequency) = ticks();
    counter as i64 / (frequency as i64)
}
/// Offset correction uses the host zone at both instants,
/// independently of the configured guest time zone.
pub fn compensate_time_offset(
    rtc_seconds: i64,
    offset: i64,
    is_dst: impl Fn(i64) -> bool,
) -> Option<i64> {
    let shifted = rtc_seconds.checked_add(offset)?;
    match (is_dst(rtc_seconds), is_dst(shifted)) {
        (true, false) => offset.checked_add(3600),
        (false, true) => offset.checked_sub(3600),
        _ => Some(offset),
    }
}

/// Host local-zone daylight saving time flag.
#[cfg(target_os = "linux")]
pub fn host_is_daylight_saving_time(unix_seconds: i64) -> bool {
    static INITIALIZE: std::sync::Once = std::sync::Once::new();
    unsafe extern "C" {
        fn tzset();
    }
    // SAFETY: tzset takes no pointers; startup reads the existing process zone.
    // Tests select their zone before process creation, never by mutating TZ here.
    INITIALIZE.call_once(|| unsafe { tzset() });
    let seconds = unix_seconds as libc::time_t;
    if seconds as i64 != unix_seconds {
        return false;
    }
    let mut local = std::mem::MaybeUninit::<libc::tm>::uninit();
    // SAFETY: seconds and the writable tm storage live across the call. A
    // non-null result means localtime_r initialized tm; failure is not read.
    unsafe {
        if libc::localtime_r(&seconds, local.as_mut_ptr()).is_null() {
            return false;
        }
        local.assume_init().tm_isdst > 0
    }
}

/// Query the current Windows host zone's rule for the instant's year.
#[cfg(target_os = "windows")]
pub fn host_is_daylight_saving_time(unix_seconds: i64) -> bool {
    use chrono::{Datelike, Timelike};
    use windows_sys::Win32::{
        Foundation::SYSTEMTIME,
        System::Time::{
            DYNAMIC_TIME_ZONE_INFORMATION, GetDynamicTimeZoneInformation,
            GetTimeZoneInformationForYear, SystemTimeToTzSpecificLocalTime, TIME_ZONE_ID_INVALID,
            TIME_ZONE_INFORMATION,
        },
    };
    let Some(instant) = chrono::DateTime::from_timestamp(unix_seconds, 0) else {
        return false;
    };
    let Ok(year) = u16::try_from(instant.year()) else {
        return false;
    };
    let utc = SYSTEMTIME {
        wYear: year,
        wMonth: instant.month() as u16,
        wDay: instant.day() as u16,
        wHour: instant.hour() as u16,
        wMinute: instant.minute() as u16,
        wSecond: instant.second() as u16,
        ..Default::default()
    };
    let mut dynamic = DYNAMIC_TIME_ZONE_INFORMATION::default();
    let mut zone = TIME_ZONE_INFORMATION::default();
    let mut local = SYSTEMTIME::default();
    // SAFETY: all API pointers reference live initialized structures of the
    // declared Windows ABI. Each output is consumed only after API success.
    let valid = unsafe {
        GetDynamicTimeZoneInformation(&mut dynamic) != TIME_ZONE_ID_INVALID
            && !dynamic.DynamicDaylightTimeDisabled
            && GetTimeZoneInformationForYear(year, &dynamic, &mut zone) != 0
            && SystemTimeToTzSpecificLocalTime(&zone, &utc, &mut local) != 0
    };
    if !valid || zone.DaylightDate.wMonth == 0 || zone.DaylightBias == zone.StandardBias {
        return false;
    }
    let Some(local) = chrono::NaiveDate::from_ymd_opt(
        i32::from(local.wYear),
        u32::from(local.wMonth),
        u32::from(local.wDay),
    )
    .and_then(|date| {
        date.and_hms_opt(
            u32::from(local.wHour),
            u32::from(local.wMinute),
            u32::from(local.wSecond),
        )
    }) else {
        return false;
    };
    let daylight_offset = -(i64::from(zone.Bias) + i64::from(zone.DaylightBias)) * 60;
    local.and_utc().timestamp() - unix_seconds == daylight_offset
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn host_is_daylight_saving_time(_unix_seconds: i64) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_kernel::{MemoryPages, Permission};
    use std::sync::atomic::{AtomicU64, Ordering};
    #[test]
    fn dst_compensation_keeps_host_wall_time_in_both_directions() {
        let starts = |time| time >= 10_000;
        let ends = |time| time < 10_000;
        assert_eq!(compensate_time_offset(9_000, 2_000, starts), Some(-1_600));
        assert_eq!(compensate_time_offset(9_000, 2_000, ends), Some(5_600));
        assert_eq!(compensate_time_offset(11_000, -2_000, starts), Some(1_600));
        assert_eq!(compensate_time_offset(11_000, -2_000, ends), Some(-5_600));
        assert_eq!(compensate_time_offset(0, 100, |_| true), Some(100));
        assert_eq!(compensate_time_offset(0, 100, |_| false), Some(100));
        assert_eq!(compensate_time_offset(i64::MAX, 0, |_| true), Some(0));
        assert_eq!(compensate_time_offset(i64::MIN, 0, |_| false), Some(0));
    }
    #[test]
    fn offset_compensation_rejects_shift_and_correction_overflow() {
        assert_eq!(compensate_time_offset(i64::MAX, 1, |_| false), None);
        assert_eq!(compensate_time_offset(i64::MIN, -1, |_| false), None);
        assert_eq!(compensate_time_offset(0, i64::MAX, |time| time == 0), None);
        assert_eq!(compensate_time_offset(0, i64::MIN, |time| time != 0), None);
    }
    #[test]
    fn network_clock_requires_source_match_and_strict_accuracy() {
        let memory = Arc::new(SharedMemory::new(
            MemoryPages::new(0x1000).unwrap(),
            0,
            Permission::None,
            Permission::Read,
        ));
        let counter = Arc::new(AtomicU64::new(0));
        let input = counter.clone();
        let time = TimeState::new(
            &crate::tests::fixture_wake(),
            memory,
            Arc::new(move || (input.load(Ordering::Acquire), 1)),
            100,
        )
        .unwrap();
        counter.store(5, Ordering::Release);
        assert_eq!(time.network_time(), Ok(105));
        assert!(time.network_accuracy_sufficient());
        counter.store(43_200 * 60, Ordering::Release);
        assert!(!time.network_accuracy_sufficient());
        let mut clocks = time.clocks.lock().unwrap();
        clocks.network.context.steady.source_id = [9; 16];
        drop(clocks);
        assert_eq!(time.network_time(), Err(TIME_MISMATCH));
        assert!(!time.network_accuracy_sufficient());
    }
    #[test]
    fn boot_clock_samples_offsets_and_context_at_distinct_ticks() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let counter = Arc::new(AtomicU64::new(1));
        let input = counter.clone();
        let memory = Arc::new(SharedMemory::new(
            MemoryPages::new(0x1000).unwrap(),
            0,
            Permission::None,
            Permission::Read,
        ));
        let time = TimeState::new(
            &crate::tests::fixture_wake(),
            memory,
            Arc::new(move || (input.fetch_add(1, Ordering::AcqRel), 1)),
            100,
        )
        .unwrap();
        let mut steady = [0; 24];
        time.shared_memory.pages().read(0x20, &mut steady).unwrap();
        assert_eq!(
            i64::from_le_bytes(steady[..8].try_into().unwrap()),
            -1_000_000_000
        );
        let mut local = [0; 32];
        time.shared_memory.pages().read(0x60, &mut local).unwrap();
        let local = SystemClockContext::decode(&local).unwrap();
        assert_eq!(local.offset, 96);
        assert_eq!(local.steady.seconds, 4);
        assert_eq!(time.network_context(), local);
    }
}

use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
pub struct SystemClockService {
    pub time: Arc<TimeState>,
    pub kind: ClockKind,
    pub writable: bool,
    pub bypass: bool,
    pub operation_handle: Mutex<Option<u32>>,
}
impl Service for SystemClockService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 4).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            if context.command_id == 4 {
                let mut handle = self.operation_handle.lock().unwrap();
                if handle.is_none() {
                    let (readable, writable) =
                        event_pair(&crate::receiving_host(context.host)?.scheduler_wake());
                    if !matches!(self.kind, ClockKind::User) {
                        TimeState::clock_mut(&mut self.time.clocks.lock().unwrap(), self.kind)
                            .operation_events
                            .push(writable);
                    }
                    *handle = Some(
                        crate::receiving_host(context.host)?
                            .export_readable_event(&readable)
                            .map_err(|error| {
                                jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::other(
                                    format!("handle allocation failed: {error:?}"),
                                )))
                            })?,
                    );
                }
                reply.copy_handles.push(handle.unwrap());
                return Ok(());
            }
            let mut clocks = self.time.clocks.lock().unwrap();
            if matches!(context.command_id, 1 | 3) && !self.writable {
                reply.result = PERMISSION_DENIED;
                return Ok(());
            }
            let initialized = if matches!(self.kind, ClockKind::User) {
                clocks.user_initialized
            } else {
                TimeState::clock(&clocks, self.kind).initialized
            };
            if !self.bypass && !initialized {
                reply.result = UNINITIALIZED_CLOCK;
                return Ok(());
            }
            match context.command_id {
                0 => {
                    let point = self.time.point(&mut clocks);
                    match self
                        .time
                        .current_context(&mut clocks, self.kind)
                        .current_time(point)
                    {
                        Ok(time) => reply.data.extend(time.to_le_bytes()),
                        Err(error) => reply.result = error,
                    }
                }
                2 => reply
                    .data
                    .extend(self.time.current_context(&mut clocks, self.kind).encode()),
                1 | 3 => {
                    let new_context = if context.command_id == 1 {
                        let value = read_i64(context.data, 0).map_err(|_| short_clock_input())?;
                        let point = self.time.point(&mut clocks);
                        SystemClockContext {
                            offset: value.wrapping_sub(point.seconds),
                            steady: point,
                        }
                    } else {
                        SystemClockContext::decode(context.data).map_err(|_| short_clock_input())?
                    };
                    if matches!(self.kind, ClockKind::User) {
                        reply.result = NOT_IMPLEMENTED;
                    } else {
                        self.time
                            .set_context(&mut clocks, self.kind, new_context, false)
                            .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))?;
                    }
                }
                _ => unreachable!(),
            }
            Ok(())
        })();
        if let Err(error) = result {
            reply.fault = Some(error);
        }
        reply
    }
}
fn short_clock_input() -> jinnxd_ipc::ServiceFault {
    jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "clock request ended early",
    )))
}
#[cfg(test)]
mod ipc_tests {
    use super::*;
    use crate::system::settings::tests::call;
    use jinnxd_kernel::{MemoryPages, Permission};
    pub(super) fn state() -> Arc<TimeState> {
        Arc::new(
            TimeState::new(
                &crate::tests::fixture_wake(),
                Arc::new(SharedMemory::new(
                    MemoryPages::new(0x1000).unwrap(),
                    0,
                    Permission::None,
                    Permission::Read,
                )),
                Arc::new(|| (0, 1)),
                100,
            )
            .unwrap(),
        )
    }
    #[test]
    fn clock_permission_precedes_initialization_and_user_set() {
        let time = state();
        time.clocks.lock().unwrap().local.initialized = false;
        let service = Arc::new(SystemClockService {
            time: time.clone(),
            kind: ClockKind::Local,
            writable: false,
            bypass: false,
            operation_handle: Mutex::new(None),
        });
        assert_eq!(call(service.clone(), 1, &[]).result, PERMISSION_DENIED);
        assert_eq!(call(service, 0, &[]).result, UNINITIALIZED_CLOCK);
        let service = Arc::new(SystemClockService {
            time,
            kind: ClockKind::User,
            writable: true,
            bypass: true,
            operation_handle: Mutex::new(None),
        });
        assert_eq!(
            call(service, 1, &150i64.to_le_bytes()).result,
            NOT_IMPLEMENTED
        );
    }
    #[test]
    fn clock_set_updates_context_and_double_buffered_memory() {
        let time = state();
        let service = Arc::new(SystemClockService {
            time: time.clone(),
            kind: ClockKind::Network,
            writable: true,
            bypass: false,
            operation_handle: Mutex::new(None),
        });
        assert_eq!(call(service.clone(), 1, &200i64.to_le_bytes()).result, 0);
        assert_eq!(call(service.clone(), 0, &[]).data, 200i64.to_le_bytes());
        let response = call(service, 2, &[]);
        assert_eq!(&response.data[..8], &200i64.to_le_bytes());
        let mut index = [0; 4];
        time.shared_memory.pages().read(0x80, &mut index).unwrap();
        assert_eq!(u32::from_le_bytes(index), 2);
        let mut published = [0; 32];
        time.shared_memory
            .pages()
            .read(0x88, &mut published)
            .unwrap();
        assert_eq!(&published[..8], &200i64.to_le_bytes());
    }
}

pub struct SteadyClockService {
    pub time: Arc<TimeState>,
    pub writable: bool,
    pub bypass: bool,
}
impl Service for SteadyClockService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 2 | 3 | 100 | 101 | 102 | 200 | 201))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let mut clocks = self.time.clocks.lock().unwrap();
        if matches!(c.command_id, 3 | 201) && !self.writable {
            r.result = PERMISSION_DENIED;
            return r;
        }
        if !self.bypass && !clocks.steady_initialized {
            r.result = UNINITIALIZED_CLOCK;
            return r;
        }
        match c.command_id {
            0 => r.data.extend(self.time.point(&mut clocks).encode()),
            2 => r.data.extend(clocks.test_ns.to_le_bytes()),
            200 => r.data.extend(clocks.internal_ns.to_le_bytes()),
            3 | 201 => match read_i64(c.data, 0) {
                Ok(value) => {
                    if c.command_id == 3 {
                        clocks.test_ns = value;
                    } else {
                        clocks.internal_ns = value;
                    }
                }
                Err(_) => r.fault = Some(short_clock_input()),
            },
            100 => r.result = NOT_IMPLEMENTED,
            101 => r.data.push(u8::from(clocks.rtc_reset)),
            102 => r.data.extend(0u32.to_le_bytes()),
            _ => unreachable!(),
        }
        r
    }
}
pub struct StaticTimeService {
    pub time: Arc<TimeState>,
    pub timezone: Arc<super::timezone_service::TimeZoneState>,
    pub permissions: u32,
    pub glue: bool,
    pub shared_handle: Mutex<Option<u32>>,
}
mod snapshot;
#[cfg(test)]
mod snapshot_tests;
impl Service for StaticTimeService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && matches!(
                id,
                0 | 1
                    | 2
                    | 3
                    | 4
                    | 5
                    | 20
                    | 50
                    | 51
                    | 100
                    | 101
                    | 102
                    | 200
                    | 201
                    | 300
                    | 400
                    | 401
                    | 500
                    | 501
            ))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            match c.command_id {
                400 | 401 | 500 | 501 => {
                    r = self.snapshot_request(c)?;
                    return Ok(());
                }
                0 | 1 | 4 | 5 => {
                    let (kind, mask) = match c.command_id {
                        0 => (ClockKind::User, 2),
                        4 => (ClockKind::Local, 1),
                        _ => (ClockKind::Network, 4),
                    };
                    r.objects.push(Some(Arc::new(SystemClockService {
                        time: self.time.clone(),
                        kind,
                        writable: self.permissions & mask != 0,
                        bypass: self.permissions & 0x20 != 0,
                        operation_handle: Mutex::new(None),
                    })));
                    return Ok(());
                }
                2 => {
                    r.objects.push(Some(Arc::new(SteadyClockService {
                        time: self.time.clone(),
                        writable: self.permissions & 0x10 != 0,
                        bypass: self.permissions & 0x20 != 0,
                    })));
                    return Ok(());
                }
                3 => {
                    r.objects
                        .push(Some(Arc::new(super::timezone_service::TimeZoneService {
                            state: self.timezone.clone(),
                            writable: self.permissions & 8 != 0,
                            glue: self.glue,
                        })));
                    return Ok(());
                }
                20 => {
                    let mut handle = self.shared_handle.lock().unwrap();
                    if handle.is_none() {
                        *handle = Some(
                            crate::receiving_host(c.host)?
                                .export_shared_memory(self.time.shared_memory.clone())
                                .map_err(|error| {
                                    jinnxd_ipc::ServiceFault::Native(Box::new(
                                        std::io::Error::other(format!(
                                            "handle allocation failed: {error:?}"
                                        )),
                                    ))
                                })?,
                        );
                    }
                    r.copy_handles.push(handle.unwrap());
                    return Ok(());
                }
                50 => {
                    if !self.glue {
                        r.result = NOT_IMPLEMENTED;
                        return Ok(());
                    }
                    if self.permissions & 0x10 == 0 {
                        r.result = PERMISSION_DENIED;
                        return Ok(());
                    }
                    let _internal_offset = read_i64(c.data, 0).map_err(|_| short_clock_input())?;
                    return Ok(()); // External offset propagation is unimplemented.
                }
                51 => {
                    if self.glue {
                        r.data.extend(self.time.rtc_seconds().to_le_bytes());
                    } else {
                        r.result = NOT_IMPLEMENTED;
                    }
                    return Ok(());
                }
                102 => {
                    if !self.glue {
                        r.result = NOT_IMPLEMENTED;
                        return Ok(());
                    }
                    let Some(super::settings::SettingValue::Int(year)) =
                        super::settings::setting("time", "standard_user_clock_initial_year")
                    else {
                        return Err(super::settings::settings_fault(
                            "standard_user_clock_initial_year isn't defined in system settings",
                        ));
                    };
                    r.data.extend(year.to_le_bytes());
                    return Ok(());
                }
                200 => {
                    r.data
                        .push(u8::from(self.time.network_accuracy_sufficient()));
                    return Ok(());
                }
                _ => {}
            }
            let mut clocks = self.time.clocks.lock().unwrap();
            match c.command_id {
                100 => {
                    if !clocks.user_initialized {
                        r.result = UNINITIALIZED_CLOCK;
                    } else {
                        r.data.push(u8::from(clocks.auto_correction));
                    }
                }
                101 => {
                    if !clocks.user_initialized || !clocks.steady_initialized {
                        r.result = UNINITIALIZED_CLOCK;
                        return Ok(());
                    }
                    if self.permissions & 2 == 0 {
                        r.result = PERMISSION_DENIED;
                        return Ok(());
                    }
                    let enabled = *c.data.first().ok_or_else(short_clock_input)? != 0;
                    if clocks.auto_correction != enabled {
                        let point = self.time.point(&mut clocks);
                        if clocks.network.context.steady.source_id == point.source_id {
                            clocks.local.context = clocks.network.context;
                        }
                    }
                    clocks.auto_correction = enabled;
                    self.time
                        .publish(0xc8, 0, &[u8::from(enabled)])
                        .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))?;
                    clocks.auto_updated = self.time.point(&mut clocks);
                    self.time.automatic_event.1.signal();
                }
                201 => {
                    if !clocks.user_initialized {
                        r.result = UNINITIALIZED_CLOCK;
                    } else {
                        r.data.extend(clocks.auto_updated.encode());
                    }
                }
                300 => {
                    if !clocks.steady_initialized {
                        r.result = UNINITIALIZED_CLOCK;
                        return Ok(());
                    }
                    let context =
                        SystemClockContext::decode(c.data).map_err(|_| short_clock_input())?;
                    let point = self.time.point(&mut clocks);
                    if point.source_id != context.steady.source_id {
                        r.result = TIME_MISMATCH;
                    } else {
                        let ticks = self.time.tick_ns() / SECOND;
                        r.data.extend(
                            context
                                .offset
                                .wrapping_add(point.seconds)
                                .wrapping_sub(ticks)
                                .to_le_bytes(),
                        );
                    }
                }
                _ => unreachable!(),
            }
            Ok(())
        })();
        if let Err(error) = result {
            r.fault = Some(error);
        }
        r
    }
}
#[cfg(test)]
mod root_tests {
    use super::*;
    use crate::system::settings::tests::call;
    fn state() -> Arc<TimeState> {
        super::ipc_tests::state()
    }
    fn timezone() -> Arc<super::super::timezone_service::TimeZoneState> {
        Arc::new(
            super::super::timezone_service::TimeZoneState::new(
                crate::system::settings::tests::content(),
            )
            .unwrap(),
        )
    }
    #[test]
    fn steady_offsets_use_seconds_without_boot_republication() {
        let time = state();
        let service = Arc::new(SteadyClockService {
            time: time.clone(),
            writable: true,
            bypass: false,
        });
        let mut before = [0; 24];
        time.shared_memory.pages().read(0x20, &mut before).unwrap();
        assert_eq!(
            call(service.clone(), 3, &1_900_000_000i64.to_le_bytes()).result,
            0
        );
        assert_eq!(
            call(service.clone(), 201, &(-2_900_000_000i64).to_le_bytes()).result,
            0
        );
        let response = call(service.clone(), 0, &[]);
        assert_eq!(
            SteadyClockTimePoint::decode(&response.data)
                .unwrap()
                .seconds,
            -1
        );
        assert_eq!(
            call(service.clone(), 2, &[]).data,
            1_900_000_000i64.to_le_bytes()
        );
        assert_eq!(
            call(service.clone(), 200, &[]).data,
            (-2_900_000_000i64).to_le_bytes()
        );
        assert_eq!(call(service, 100, &[]).result, NOT_IMPLEMENTED);
        let mut after = [0; 24];
        time.shared_memory.pages().read(0x20, &mut after).unwrap();
        assert_eq!(before, after);
    }
    #[test]
    fn glue_offset_has_no_effect_and_psc_is_unimplemented() {
        let time = state();
        let glue = Arc::new(StaticTimeService {
            time: time.clone(),
            timezone: timezone(),
            permissions: 0x10,
            glue: true,
            shared_handle: Mutex::new(None),
        });
        assert_eq!(
            call(glue.clone(), 50, &20_000_000_000i64.to_le_bytes()).result,
            0
        );
        assert_eq!(time.steady_point().seconds, 0);
        assert_eq!(call(glue, 102, &[]).data, 2019i32.to_le_bytes());
        let psc = Arc::new(StaticTimeService {
            time,
            timezone: timezone(),
            permissions: 0x10,
            glue: false,
            shared_handle: Mutex::new(None),
        });
        assert_eq!(call(psc.clone(), 50, &[]).result, NOT_IMPLEMENTED);
        assert_eq!(call(psc, 102, &[]).result, NOT_IMPLEMENTED);
    }
    #[test]
    fn auto_correction_publishes_and_signals_unchanged_values() {
        let time = state();
        let service = Arc::new(StaticTimeService {
            time: time.clone(),
            timezone: timezone(),
            permissions: 2,
            glue: false,
            shared_handle: Mutex::new(None),
        });
        assert_eq!(call(service.clone(), 100, &[]).data, vec![1]);
        assert!(!time.automatic_event.0.is_signaled());
        assert_eq!(call(service.clone(), 101, &[1]).result, 0);
        assert!(time.automatic_event.0.is_signaled());
        let mut index = [0; 4];
        time.shared_memory.pages().read(0xc8, &mut index).unwrap();
        assert_eq!(u32::from_le_bytes(index), 2);
        time.automatic_event.0.clear();
        assert_eq!(call(service.clone(), 101, &[0]).result, 0);
        assert_eq!(call(service, 100, &[]).data, vec![0]);
        assert!(time.automatic_event.0.is_signaled());
    }
}
