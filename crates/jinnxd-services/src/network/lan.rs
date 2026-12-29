//! LAN discovery framing shared by UDP discovery and TCP session transports.
#[derive(Debug, PartialEq, Eq)]
pub struct Packet {
    pub kind: u8,
    pub data: Vec<u8>,
}
#[derive(Default)]
pub struct Decoder {
    bytes: Vec<u8>,
}
#[derive(Debug, PartialEq, Eq)]
pub struct DecodeFailure {
    pub packets: Vec<Packet>,
    pub error: &'static str,
}
impl Decoder {
    pub fn read(&mut self, bytes: &[u8]) -> Result<Vec<Packet>, DecodeFailure> {
        self.read_from(bytes, None)
    }
    /// Decode packets, naming the UDP sender or TCP peer in invalid-magic warnings.
    pub fn read_from(
        &mut self,
        bytes: &[u8],
        endpoint: Option<std::net::SocketAddr>,
    ) -> Result<Vec<Packet>, DecodeFailure> {
        self.bytes.extend_from_slice(bytes);
        let mut packets = Vec::new();
        while self.bytes.len() >= 12 {
            let magic = u32::from_le_bytes(crate::data_at(&self.bytes, 0));
            if magic != 0x11451400 {
                log::warn!(
                    target: "Msg::ServiceLdn",
                    "Invalid magic number in received packet. [magic: {magic}] [EP: {}]",
                    endpoint.map_or_else(String::new, |endpoint| endpoint.to_string())
                );
                self.bytes.clear();
                return Err(DecodeFailure {
                    packets,
                    error: "magic",
                });
            }
            let length = usize::from(u16::from_le_bytes(self.bytes[6..8].try_into().unwrap()));
            if 12 + length > 2048 {
                log::error!(target: "Msg::ServiceLdn", "Max packet size 2048 exceeded.");
                self.bytes.clear();
                return Err(DecodeFailure {
                    packets,
                    error: "size",
                });
            }
            if self.bytes.len() < 12 + length {
                break;
            }
            let kind = self.bytes[4];
            let mut data = self.bytes[12..12 + length].to_vec();
            if self.bytes[5] == 1 {
                let expected =
                    usize::from(u16::from_le_bytes(self.bytes[8..10].try_into().unwrap()));
                data = match decompress(&data) {
                    Some(data) => data,
                    None => {
                        log::error!(
                            target: "Msg::ServiceLdn",
                            "LAN decompression failed for a {}-byte payload",
                            data.len()
                        );
                        return Err(DecodeFailure {
                            packets,
                            error: "compression",
                        });
                    }
                };
                if data.len() != expected {
                    log::error!(
                        target: "Msg::ServiceLdn",
                        "Decompress error: length does not match. ({} != {expected})",
                        data.len()
                    );
                    log::error!(
                        target: "Msg::ServiceLdn",
                        "Decompress error data: '{}'",
                        data.iter().map(u8::to_string).collect::<String>()
                    );
                    return Err(DecodeFailure {
                        packets,
                        error: "compression",
                    });
                }
            }
            self.bytes.drain(..12 + length);
            packets.push(Packet { kind, data });
        }
        Ok(packets)
    }
}
pub fn encode(kind: u8, data: &[u8]) -> Vec<u8> {
    let mut wire = 0x11451400u32.to_le_bytes().to_vec();
    wire.extend([kind, u8::from(!data.is_empty())]);
    let mut compressed = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let value = data[offset];
        offset += 1;
        compressed.push(value);
        if value == 0 {
            let mut count = 0;
            while offset < data.len() && data[offset] == 0 && count < 255 {
                count += 1;
                offset += 1;
            }
            compressed.push(count);
        }
    }
    wire.extend((compressed.len() as u16).to_le_bytes());
    wire.extend((data.len() as u16).to_le_bytes());
    wire.extend([0; 2]);
    wire.extend(compressed);
    wire
}
fn decompress(data: &[u8]) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    let mut offset = 0;
    while offset < data.len() && output.len() < 2048 {
        let byte = data[offset];
        offset += 1;
        output.push(byte);
        if byte == 0 {
            let count = usize::from(*data.get(offset)?);
            offset += 1;
            output.resize((output.len() + count).min(2048), 0);
        }
    }
    (offset == data.len()).then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::{TcpListener, TcpStream, UdpSocket},
    };
    #[test]
    fn valid_packet_is_delivered_before_malformed_coalesced_suffix() {
        let mut wire = encode(1, &[1, 0, 2]);
        wire.extend([0; 12]);
        let failure = Decoder::default().read(&wire).unwrap_err();
        assert_eq!(failure.error, "magic");
        assert_eq!(
            failure.packets,
            vec![Packet {
                kind: 1,
                data: vec![1, 0, 2]
            }]
        );
    }
    #[test]
    fn tcp_fragmentation_and_coalescing_preserve_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut sender = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut receiver, _) = listener.accept().unwrap();
        receiver
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let mut wire = encode(2, &[0, 0, 4, 0, 0, 0]);
        wire.extend(encode(3, &[5; 16]));
        assert!(!wire.is_empty());
        sender.write_all(&wire).unwrap();
        let mut decoder = Decoder::default();
        let mut output = Vec::new();
        let mut read = 0;
        while read < wire.len() {
            let mut fragment = [0; 3];
            let count = receiver.read(&mut fragment).unwrap();
            assert!(count > 0);
            read += count;
            output.extend(decoder.read(&fragment[..count]).unwrap());
        }
        assert_eq!(
            output,
            vec![
                Packet {
                    kind: 2,
                    data: vec![0, 0, 4, 0, 0, 0]
                },
                Packet {
                    kind: 3,
                    data: vec![5; 16]
                }
            ]
        );
    }
    #[test]
    fn udp_scan_packet_and_compressed_response_round_trip() {
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        sender
            .send_to(&encode(0, &[]), receiver.local_addr().unwrap())
            .unwrap();
        let mut buffer = [0; 2048];
        let (count, peer) = receiver.recv_from(&mut buffer).unwrap();
        let packets = Decoder::default().read(&buffer[..count]).unwrap();
        assert_eq!(
            packets,
            vec![Packet {
                kind: 0,
                data: vec![]
            }]
        );
        assert_eq!(peer, sender.local_addr().unwrap());
        let network = vec![0; 0x480];
        let encoded = encode(1, &network);
        assert!(encoded.len() < network.len());
        assert_eq!(Decoder::default().read(&encoded).unwrap()[0].data, network);
    }
    #[test]
    fn malformed_lan_packets_clear_decoder_before_next_message() {
        let mut decoder = Decoder::default();
        assert_eq!(decoder.read(&[0; 12]).unwrap_err().error, "magic");
        let valid = encode(0, &[]);
        assert_eq!(decoder.read(&valid).unwrap().len(), 1);
        let mut oversized = valid.clone();
        oversized[6..8].copy_from_slice(&2048u16.to_le_bytes());
        assert_eq!(decoder.read(&oversized).unwrap_err().error, "size");
        assert_eq!(decoder.read(&valid).unwrap().len(), 1);
        let mut bad = valid;
        bad[5] = 1;
        bad[6..8].copy_from_slice(&1u16.to_le_bytes());
        bad[8..10].copy_from_slice(&1u16.to_le_bytes());
        bad.push(0);
        assert_eq!(decoder.read(&bad).unwrap_err().error, "compression");
    }
}
