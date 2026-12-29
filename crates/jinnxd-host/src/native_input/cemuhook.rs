use super::{motion::Motion, profile::MotionConfig};
use std::{
    collections::HashMap,
    io,
    net::{SocketAddr, UdpSocket},
    time::{Duration, Instant},
};

struct Client {
    socket: UdpSocket,
}
/// Nonblocking sockets are polled by the existing host input tick. Dropping the
/// owner closes every socket; there are no receiver tasks that outlive a reload.
pub(super) struct CemuHook {
    clients: [Option<Client>; 9],
    motion: [HashMap<u8, Motion>; 9],
    retry: [Option<Instant>; 9],
}
impl Default for CemuHook {
    fn default() -> Self {
        Self {
            clients: std::array::from_fn(|_| None),
            motion: std::array::from_fn(|_| HashMap::new()),
            retry: [None; 9],
        }
    }
}
impl CemuHook {
    pub fn register(&mut self, player: usize, endpoint: SocketAddr) -> io::Result<()> {
        if self.clients[player].is_some()
            || self.retry[player].is_some_and(|time| time.elapsed() <= Duration::from_secs(5))
        {
            return Ok(());
        }
        let result = (|| {
            let socket = UdpSocket::bind(if endpoint.is_ipv4() {
                "0.0.0.0:0"
            } else {
                "[::]:0"
            })?;
            socket.connect(endpoint)?;
            socket.set_nonblocking(true)?;
            Ok(Client { socket })
        })();
        match result {
            Ok(client) => self.clients[player] = Some(client),
            Err(error) => {
                self.retry[player] = Some(Instant::now());
                return Err(error);
            }
        }
        Ok(())
    }
    pub fn request_data(&mut self, player: usize, slot: i32) -> io::Result<()> {
        let packet = request(player as u32, 0x100002, slot as u8);
        if let Some(client) = &self.clients[player]
            && let Err(error) = client.socket.send(&packet)
        {
            self.failed(player);
            return Err(error);
        }
        Ok(())
    }
    pub(super) fn poll(&mut self, player: usize, config: &MotionConfig) -> io::Result<()> {
        let Some(client) = &mut self.clients[player] else {
            return Ok(());
        };
        let mut bytes = [0; 65535];
        // Keep the event owner responsive. Unread datagrams remain in the same
        // socket for the next input tick, rather than entering an owned queue.
        for _ in 0..64 {
            match client.socket.recv(&mut bytes) {
                Ok(size) => {
                    self.retry[player] = None;
                    if let Some((slot, timestamp, accel, gyro)) = decode(&bytes[..size])? {
                        if !self.motion[player].contains_key(&slot) {
                            self.motion[player]
                                .try_reserve(1)
                                .map_err(io::Error::other)?;
                        }
                        self.motion[player]
                            .entry(slot)
                            .or_default()
                            .update(accel, gyro, timestamp, config);
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) => {
                    self.failed(player);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
    pub fn data(&self, player: usize, slot: i32) -> Option<&Motion> {
        u8::try_from(slot)
            .ok()
            .and_then(|slot| self.motion[player].get(&slot))
    }
    /// Pauses every motion state and closes the sockets, so the readings that
    /// servers send meanwhile do not queue up in them. `register` subscribes
    /// again.
    pub(super) fn pause(&mut self) {
        self.clients.fill_with(|| None);
        for motion in self.motion.iter_mut().flat_map(HashMap::values_mut) {
            motion.pause();
        }
    }
    fn failed(&mut self, player: usize) {
        self.clients[player] = None;
        self.retry[player] = Some(Instant::now());
    }
}
fn request(player: u32, kind: u32, slot: u8) -> [u8; 28] {
    let mut bytes = [0; 28];
    bytes[..4].copy_from_slice(&0x43555344u32.to_le_bytes());
    bytes[4..6].copy_from_slice(&1001u16.to_le_bytes());
    bytes[6..8].copy_from_slice(&12u16.to_le_bytes());
    bytes[12..16].copy_from_slice(&player.to_le_bytes());
    bytes[16..20].copy_from_slice(&kind.to_le_bytes());
    if kind == 0x100001 {
        bytes[20..24].copy_from_slice(&4u32.to_le_bytes());
        bytes[24] = slot;
    } else {
        bytes[20] = 1;
        bytes[21] = slot;
    }
    let checksum = crc32fast::hash(&bytes);
    bytes[8..12].copy_from_slice(&checksum.to_le_bytes());
    bytes
}
type Decoded = (u8, u64, [f32; 3], [f32; 3]);
fn decode(bytes: &[u8]) -> io::Result<Option<Decoded>> {
    if bytes.len() < 20 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short CemuHook response",
        ));
    }
    let kind = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    if kind != 0x100002 {
        return Ok(None);
    }
    if bytes.len() < 100 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short CemuHook controller response",
        ));
    }
    let value = |offset| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    // Only packet length and message kind are validated; magic, checksum
    // and connection-state fields are not checked.
    Ok(Some((
        bytes[20],
        u64::from_le_bytes(bytes[68..76].try_into().unwrap()),
        [-value(76), value(84), -value(80)],
        [value(88), value(96), -value(92)],
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn udp_motion_subscription_closes_when_owner_drops() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let mut owner = CemuHook::default();
        owner.register(0, server.local_addr().unwrap()).unwrap();
        owner.request_data(0, 2).unwrap();
        let mut packet = [0; 128];
        let (size, peer) = server.recv_from(&mut packet).unwrap();
        assert_eq!(size, 28);
        assert_eq!(&packet[20..22], &[1, 2]);
        let checksum = u32::from_le_bytes(packet[8..12].try_into().unwrap());
        packet[8..12].fill(0);
        assert_eq!(crc32fast::hash(&packet[..size]), checksum);
        owner.request_data(0, 2).unwrap();
        server.recv_from(&mut packet).unwrap();
        assert_eq!(&packet[20..22], &[1, 2]);
        let mut response = [0; 100];
        response[16..20].copy_from_slice(&0x100002u32.to_le_bytes());
        response[20] = 2;
        for timestamp in [1_000_000u64, 1_010_000] {
            response[68..76].copy_from_slice(&timestamp.to_le_bytes());
            response[84..88].copy_from_slice(&1f32.to_le_bytes());
            response[88..92].copy_from_slice(&50f32.to_le_bytes());
            server.send_to(&response, peer).unwrap();
        }
        let config = MotionConfig {
            sensitivity: 100,
            gyro_deadzone: 1.,
            ..Default::default()
        };
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            owner.poll(0, &config).unwrap();
            if owner
                .data(0, 2)
                .is_some_and(|m| m.sample(0).angular_velocity[0] == 0.135)
            {
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(
            owner.data(0, 2).unwrap().sample(0).acceleration,
            [0., -1., 0.]
        );
        drop(owner);
        let rebound = UdpSocket::bind(peer).unwrap();
        assert_eq!(rebound.local_addr().unwrap(), peer);
    }
}
