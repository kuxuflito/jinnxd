use super::*;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};

pub struct TimeManagerService {
    time: Arc<TimeState>,
    timezone: Arc<crate::system::timezone_service::TimeZoneState>,
    automatic_handle: Mutex<u32>,
}
impl TimeManagerService {
    pub fn new(
        time: Arc<TimeState>,
        timezone: Arc<crate::system::timezone_service::TimeZoneState>,
    ) -> Self {
        Self {
            time,
            timezone,
            automatic_handle: Mutex::new(0),
        }
    }
}
impl Service for TimeManagerService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id,0|5|6|9|10..=15|50..=52|60|100|200..=202))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            match c.command_id {
                0 | 5 | 6 | 9 => reply.objects.push(Some(Arc::new(StaticTimeService {
                    time: self.time.clone(),
                    timezone: self.timezone.clone(),
                    permissions: match c.command_id {
                        0 => 0,
                        5 => 0xb,
                        6 => 0x10,
                        _ => 0x1f,
                    },
                    glue: false,
                    shared_handle: Mutex::new(None),
                }))),
                10 => {
                    let source_id = c
                        .data
                        .get(..16)
                        .ok_or_else(short_clock_input)?
                        .try_into()
                        .unwrap();
                    let setup = read_i64(c.data, 16).map_err(|_| short_clock_input())?;
                    let internal = read_i64(c.data, 24).map_err(|_| short_clock_input())?;
                    let test = read_i64(c.data, 32).map_err(|_| short_clock_input())?;
                    let rtc_reset = *c.data.get(40).ok_or_else(short_clock_input)? != 0;
                    let mut clocks = self.time.clocks.lock().unwrap();
                    clocks.source_id = source_id;
                    clocks.setup_ns = setup;
                    clocks.internal_ns = internal;
                    clocks.test_ns = test;
                    clocks.rtc_reset |= rtc_reset;
                    clocks.steady_initialized = true;
                    let raw = self.time.raw_ns(&mut clocks);
                    self.time
                        .publish_steady(&clocks, raw)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                }
                11 | 12 => {
                    let context =
                        SystemClockContext::decode(c.data).map_err(|_| short_clock_input())?;
                    let extra = read_i64(c.data, 32).map_err(|_| short_clock_input())?;
                    let mut clocks = self.time.clocks.lock().unwrap();
                    let kind = if c.command_id == 11 {
                        ClockKind::Local
                    } else {
                        ClockKind::Network
                    };
                    let context = if c.command_id == 11
                        && self.time.point(&mut clocks).source_id != context.steady.source_id
                    {
                        let point = self.time.point(&mut clocks);
                        SystemClockContext {
                            offset: extra.wrapping_sub(point.seconds),
                            steady: point,
                        }
                    } else {
                        context
                    };
                    self.time
                        .set_context(&mut clocks, kind, context, false)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    if c.command_id == 12 {
                        clocks.accuracy_ns = extra;
                    }
                    TimeState::clock_mut(&mut clocks, kind).initialized = true;
                }
                13 => {
                    let enabled = *c.data.first().ok_or_else(short_clock_input)? != 0;
                    let point = SteadyClockTimePoint::decode(
                        c.data.get(8..).ok_or_else(short_clock_input)?,
                    )
                    .map_err(|_| short_clock_input())?;
                    let mut clocks = self.time.clocks.lock().unwrap();
                    if clocks.auto_correction != enabled {
                        let now = self.time.point(&mut clocks);
                        if now.source_id == clocks.network.context.steady.source_id {
                            clocks.local.context = clocks.network.context;
                        }
                    }
                    clocks.auto_correction = enabled;
                    clocks.auto_updated = point;
                    clocks.user_initialized = true;
                    self.time
                        .publish(0xc8, 0, &[u8::from(enabled)])
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                }
                14 => {
                    let name = c.data.get(..36).ok_or_else(short_clock_input)?;
                    let end = name.iter().position(|b| *b == 0).unwrap_or(name.len());
                    let name: String = name[..end]
                        .iter()
                        .map(|b| if *b < 128 { char::from(*b) } else { '?' })
                        .collect();
                    let point = SteadyClockTimePoint::decode(
                        c.data.get(36..).ok_or_else(short_clock_input)?,
                    )
                    .map_err(|_| short_clock_input())?;
                    let count = c.u32(60).map_err(|_| short_clock_input())?;
                    let version = c
                        .data
                        .get(64..80)
                        .ok_or_else(short_clock_input)?
                        .try_into()
                        .unwrap();
                    let range = c.input_buffer(0);
                    let size = usize::try_from(range.size).map_err(|_| {
                        super::super::settings::settings_fault(
                            "TimeZoneBinary length exceeds host memory",
                        )
                    })?;
                    let mut binary = Vec::new();
                    binary
                        .try_reserve_exact(size)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    binary.resize(size, 0);
                    c.host
                        .read(range.address, &mut binary)
                        .map_err(ServiceFault::Host)?;
                    self.timezone
                        .setup(&name, point, count, version, &binary)
                        .map_err(|error| match error {
                            super::super::timezone_service::TimeZoneFailure::Fault(fault) => fault,
                            super::super::timezone_service::TimeZoneFailure::Result(_) => {
                                super::super::settings::settings_fault(
                                    "Cannot set DeviceLocationName with a given TimeZoneBinary",
                                )
                            }
                        })?;
                }
                15 => {
                    // The ephemeral clock has no exposed state; static service
                    // command 5 returns the standard network clock.
                }
                60 => {
                    let mut handle = self.automatic_handle.lock().unwrap();
                    if *handle == 0 {
                        *handle = crate::receiving_host(c.host)?
                            .export_readable_event(&self.time.automatic_event.0)
                            .map_err(|_| {
                                super::super::settings::settings_fault("handle allocation failed")
                            })?;
                    }
                    reply.copy_handles.push(*handle);
                }
                50..=52 | 200..=202 => {
                    return Err(super::super::settings::settings_fault(
                        "TimeManager service command is not implemented",
                    ));
                }
                100 => {
                    let offset = read_i64(c.data, 0).map_err(|_| short_clock_input())?;
                    let mut clocks = self.time.clocks.lock().unwrap();
                    clocks.setup_ns = offset;
                    self.time.raw_ns(&mut clocks);
                    // Shared-memory index publication is unsupported. Retain the
                    // setup offset and sampled clock before returning the fault.
                    return Err(super::super::settings::settings_fault(
                        "Time shared-memory index publication is not implemented",
                    ));
                }
                _ => unreachable!(),
            }
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::{call, content, descriptor_call};
    use jinnxd_ipc::{DispatchOutcome, ServiceFault};
    fn manager() -> Arc<TimeManagerService> {
        let pages = jinnxd_kernel::MemoryPages::new(0x1000).unwrap();
        let shared = Arc::new(SharedMemory::new(
            pages,
            0,
            jinnxd_kernel::Permission::ReadWrite,
            jinnxd_kernel::Permission::Read,
        ));
        Arc::new(TimeManagerService::new(
            Arc::new(
                TimeState::new(
                    &crate::tests::fixture_wake(),
                    shared,
                    Arc::new(|| (3, 1)),
                    100,
                )
                .unwrap(),
            ),
            Arc::new(crate::system::timezone_service::TimeZoneState::new(content()).unwrap()),
        ))
    }
    #[test]
    fn steady_setup_updates_source_offsets_and_sticky_rtc_reset() {
        let service = manager();
        let mut setup = [5; 16].to_vec();
        setup.extend(5_500_000_000i64.to_le_bytes());
        setup.extend(2_900_000_000i64.to_le_bytes());
        setup.extend((-4_900_000_000i64).to_le_bytes());
        setup.push(1);
        assert_eq!(call(service.clone(), 10, &setup).result, 0);
        assert_eq!(
            service.time.steady_point(),
            SteadyClockTimePoint {
                seconds: 6,
                source_id: [5; 16]
            }
        );
        assert!(service.time.clocks.lock().unwrap().rtc_reset);
        let mut bytes = [0; 56];
        service
            .time
            .shared_memory
            .pages()
            .read(0, &mut bytes)
            .unwrap();
        let slot = 8 + ((u32::from_le_bytes(bytes[..4].try_into().unwrap()) & 1) as usize) * 24;
        assert_eq!(&bytes[slot..slot + 8], &5_500_000_000i64.to_le_bytes());
        assert_eq!(&bytes[slot + 8..slot + 24], &[5; 16]);
        setup[40] = 0;
        call(service.clone(), 10, &setup);
        assert!(service.time.clocks.lock().unwrap().rtc_reset);
    }
    #[test]
    fn local_setup_uses_context_or_posix_and_network_sets_accuracy() {
        let service = manager();
        let context = SystemClockContext {
            offset: 200,
            steady: SteadyClockTimePoint {
                seconds: 55,
                source_id: DEFAULT_SOURCE_ID,
            },
        };
        let mut input = context.encode().to_vec();
        input.extend(900i64.to_le_bytes());
        call(service.clone(), 11, &input);
        assert_eq!(service.time.clocks.lock().unwrap().local.context, context);
        input[16] = 0;
        call(service.clone(), 11, &input);
        assert_eq!(service.time.current_time(ClockKind::Local).unwrap(), 900);
        input = context.encode().to_vec();
        input.extend(1_000_000_000i64.to_le_bytes());
        call(service.clone(), 12, &input);
        assert_eq!(service.time.network_context(), context);
        assert_eq!(
            service.time.clocks.lock().unwrap().accuracy_ns,
            1_000_000_000
        );
    }
    #[test]
    fn user_setup_publishes_flag_and_update_point_without_signal() {
        let service = manager();
        let point = SteadyClockTimePoint {
            seconds: 77,
            source_id: [9; 16],
        };
        let mut input = vec![0; 8];
        input.extend(point.encode());
        call(service.clone(), 13, &input);
        let clocks = service.time.clocks.lock().unwrap();
        assert!(!clocks.auto_correction);
        assert_eq!(clocks.auto_updated, point);
        drop(clocks);
        let mut bytes = [0; 6];
        service
            .time
            .shared_memory
            .pages()
            .read(0xc8, &mut bytes)
            .unwrap();
        let slot = 4 + (u32::from_le_bytes(bytes[..4].try_into().unwrap()) & 1) as usize;
        assert_eq!(bytes[slot], 0);
        assert!(!service.time.automatic_event.0.is_signaled());
    }
    #[test]
    fn manager_alarm_and_power_commands_fault() {
        for command in [50, 51, 52, 200, 201, 202] {
            assert!(matches!(
                descriptor_call(manager(), command, &[], &[], &[], &[], &[]).0,
                DispatchOutcome::Fault(ServiceFault::Native(_))
            ));
        }
    }
    fn timezone_input() -> Vec<u8> {
        let mut input = vec![0; 36];
        input[..4].copy_from_slice(b"Test");
        input.extend(
            SteadyClockTimePoint {
                seconds: 77,
                source_id: [9; 16],
            }
            .encode(),
        );
        input.extend(5u32.to_le_bytes());
        input.extend([3; 16]);
        input
    }
    #[test]
    fn timezone_setup_reads_pointer_and_publishes_metadata() {
        let service = manager();
        let mut binary = vec![0; 44];
        binary[..4].copy_from_slice(b"TZif");
        binary[36..40].copy_from_slice(&1i32.to_be_bytes());
        binary[40..44].copy_from_slice(&4i32.to_be_bytes());
        binary.extend([0; 6]);
        binary.extend(b"UTC\0");
        let (outcome, _) = descriptor_call(
            service.clone(),
            14,
            &timezone_input(),
            &[(0x100, binary.len() as u16)],
            &[(0x200, 1)],
            &[],
            &[(0x100, &binary), (0x200, &[0])],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("valid rule setup must succeed")
        };
        assert_eq!(response.reply.result, 0);
        assert_eq!(service.timezone.device_location(), Ok("Test".into()));
        assert_eq!(service.timezone.location_count(), Ok(5));
        assert_eq!(service.timezone.version(), Ok([3; 16]));
        assert_eq!(
            service.timezone.updated_time(),
            Ok(SteadyClockTimePoint {
                seconds: 77,
                source_id: [9; 16]
            })
        );
    }
    #[test]
    fn timezone_setup_parse_failure_keeps_uninitialized_state() {
        let service = manager();
        let (outcome, _) = descriptor_call(
            service.clone(),
            14,
            &timezone_input(),
            &[],
            &[(0x200, 1)],
            &[],
            &[(0x200, &[0])],
        );
        assert!(matches!(
            outcome,
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert_eq!(service.timezone.device_location(), Err(UNINITIALIZED_CLOCK));
    }

    #[test]
    fn rtc_offset_fault_keeps_mutations_without_publication() {
        let service = manager();
        let mut setup = [5; 16].to_vec();
        setup.extend(5_500_000_000i64.to_le_bytes());
        setup.extend(2_900_000_000i64.to_le_bytes());
        setup.extend((-4_900_000_000i64).to_le_bytes());
        setup.push(1);
        call(service.clone(), 10, &setup);
        let mut before = [0; 0x1000];
        service
            .time
            .shared_memory
            .pages()
            .read(0, &mut before)
            .unwrap();
        let (outcome, _) = descriptor_call(
            service.clone(),
            100,
            &(-10_000_000_000i64).to_le_bytes(),
            &[],
            &[],
            &[],
            &[],
        );
        assert!(matches!(
            outcome,
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert_eq!(
            service.time.clocks.lock().unwrap().setup_ns,
            -10_000_000_000
        );
        assert_eq!(service.time.steady_point().seconds, 6);
        let mut after = [0; 0x1000];
        service
            .time
            .shared_memory
            .pages()
            .read(0, &mut after)
            .unwrap();
        assert_eq!(after, before);
    }
}
