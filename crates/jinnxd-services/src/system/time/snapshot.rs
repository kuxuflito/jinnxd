use super::*;
use crate::system::timezone::TimeZoneError;
use jinnxd_ipc::ServiceFault;
const SIZE: usize = 0xd0;

fn native(message: &str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message.to_owned())))
}
fn read_snapshot(c: &mut RequestContext<'_>, index: usize) -> Result<[u8; SIZE], ServiceFault> {
    let pointer = c
        .message
        .pointers()
        .nth(index)
        .ok_or_else(|| native("missing clock snapshot pointer"))?;
    let mut bytes = vec![0; usize::from(pointer.size)];
    c.host
        .read(pointer.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    bytes
        .get(..SIZE)
        .ok_or_else(|| native("short clock snapshot"))?
        .try_into()
        .map_err(|_| native("short clock snapshot"))
}
fn word(bytes: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
impl StaticTimeService {
    fn snapshot(
        &self,
        user: SystemClockContext,
        network: SystemClockContext,
        kind: u8,
    ) -> Result<[u8; SIZE], TimeZoneError> {
        let (point, automatic) = {
            let mut clocks = self.time.clocks.lock().unwrap();
            (self.time.point(&mut clocks), clocks.auto_correction)
        };
        let mut bytes = [0; SIZE];
        bytes[..32].copy_from_slice(&user.encode());
        bytes[32..64].copy_from_slice(&network.encode());
        bytes[144..168].copy_from_slice(&point.encode());
        bytes[204] = u8::from(automatic);
        let location = self
            .timezone
            .device_location()
            .map_err(TimeZoneError::Result)?;
        let name: Vec<u8> = location
            .encode_utf16()
            .map(|u| if u < 128 { u as u8 } else { b'?' })
            .collect();
        if name.len() > 36 {
            return Err(TimeZoneError::Native(
                "clock snapshot location exceeds 36 bytes",
            ));
        }
        bytes[168..168 + name.len()].copy_from_slice(&name);
        let user_time = user.current_time(point).map_err(TimeZoneError::Result)?;
        bytes[64..72].copy_from_slice(&user_time.to_le_bytes());
        let user_calendar = self.timezone.calendar(user_time)?;
        bytes[80..88].copy_from_slice(&user_calendar[..8]);
        bytes[96..120].copy_from_slice(&user_calendar[8..]);
        let network_time = network.current_time(point).unwrap_or(0);
        bytes[72..80].copy_from_slice(&network_time.to_le_bytes());
        let network_calendar = self.timezone.calendar(network_time)?;
        bytes[88..96].copy_from_slice(&network_calendar[..8]);
        bytes[120..144].copy_from_slice(&network_calendar[8..]);
        bytes[205] = kind;
        Ok(bytes)
    }
    pub(super) fn snapshot_request(
        &self,
        c: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        if matches!(c.command_id, 400 | 401) {
            let kind = *c.data.first().ok_or_else(short_clock_input)?;
            c.require_hle_reply_pointer(0)?;
            reply.pointer_sizes.push((0, SIZE as u16));
            let (user, network) = if c.command_id == 400 {
                let mut clocks = self.time.clocks.lock().unwrap();
                let user = self.time.current_context(&mut clocks, ClockKind::User);
                (user, clocks.network.context)
            } else {
                (
                    SystemClockContext::decode(c.data.get(8..).ok_or_else(short_clock_input)?)
                        .map_err(|_| short_clock_input())?,
                    SystemClockContext::decode(c.data.get(40..).ok_or_else(short_clock_input)?)
                        .map_err(|_| short_clock_input())?,
                )
            };
            match self.snapshot(user, network, kind) {
                Ok(bytes) => {
                    let output = c
                        .receive_buffers
                        .first()
                        .ok_or_else(|| native("missing clock snapshot receive-list"))?;
                    c.host
                        .write(output.address, &bytes)
                        .map_err(ServiceFault::Host)?;
                }
                Err(TimeZoneError::Result(result)) => reply.result = result,
                Err(TimeZoneError::Native(message)) => return Err(native(message)),
            }
            return Ok(reply);
        }
        let a = read_snapshot(c, 0)?;
        let b = read_snapshot(c, 1)?;
        let seconds = if c.command_id == 500 {
            if a[16..32] != b[16..32] || (a[204] != 0 && b[204] != 0) {
                0
            } else {
                word(&b, 0).wrapping_sub(word(&a, 0))
            }
        } else {
            let first = SteadyClockTimePoint::decode(&a[144..168]).unwrap();
            let second = SteadyClockTimePoint::decode(&b[144..168]).unwrap();
            match first.span_to(second) {
                Ok(span) => span,
                Err(_) if word(&a, 72) != 0 && word(&b, 72) != 0 => {
                    word(&b, 72).wrapping_sub(word(&a, 72))
                }
                Err(_) => {
                    reply.result = (200 << 9) | 116;
                    return Ok(reply);
                }
            }
        };
        reply
            .data
            .extend(seconds.wrapping_mul(SECOND).to_le_bytes());
        Ok(reply)
    }
}
