use crate::debugger::{
    DebugTarget, DebugThread, GdbServer, GdbSession, StopNotification, read_register,
    write_register,
};
use jinnxd_cpu::guest::GuestState;
use std::{
    io,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
#[derive(Default)]
struct State {
    cpu: GuestState,
    memory: Vec<u8>,
    paused: bool,
    invalidated: Vec<(u64, usize)>,
    steps: u64,
}
struct Target(Mutex<State>);
impl Target {
    fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(State {
            memory: vec![0xaa; 64],
            ..State::default()
        })))
    }
}
impl DebugTarget for Target {
    fn is_32_bit(&self) -> bool {
        false
    }
    fn threads(&self) -> io::Result<Vec<DebugThread>> {
        Ok(vec![DebugThread {
            id: 42,
            name: "guest <main>".into(),
            paused: self.0.lock().unwrap().paused,
        }])
    }
    fn stop(&self) -> io::Result<()> {
        self.0.lock().unwrap().paused = true;
        Ok(())
    }
    fn resume(&self, _: Option<u64>) -> io::Result<()> {
        self.0.lock().unwrap().paused = false;
        Ok(())
    }
    fn step(&self, _: u64) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.steps += 1;
        state.cpu.pc += 4;
        state.paused = true;
        Ok(())
    }
    fn read_register(&self, _: u64, id: u32) -> io::Result<Vec<u8>> {
        read_register(&self.0.lock().unwrap().cpu, false, id)
    }
    fn write_register(&self, _: u64, id: u32, b: &[u8]) -> io::Result<()> {
        write_register(&mut self.0.lock().unwrap().cpu, false, id, b)
    }
    fn read_memory(&self, a: u64, b: &mut [u8]) -> io::Result<()> {
        let state = self.0.lock().unwrap();
        b.copy_from_slice(
            state
                .memory
                .get(a as usize..a as usize + b.len())
                .ok_or(io::ErrorKind::InvalidInput)?,
        );
        Ok(())
    }
    fn write_memory(&self, a: u64, b: &[u8]) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state
            .memory
            .get_mut(a as usize..a as usize + b.len())
            .ok_or(io::ErrorKind::InvalidInput)?
            .copy_from_slice(b);
        state.invalidated.push((a, b.len()));
        Ok(())
    }
    fn monitor(&self, c: &str, _: Option<u64>) -> io::Result<String> {
        Ok(format!("{c}\n"))
    }
}
fn one(session: &mut GdbSession, command: &str) -> String {
    session.process(command).packets[0].clone()
}
#[test]
fn commands_change_stopped_registers_memory_and_breakpoints() {
    let target = Target::new();
    let mut session = GdbSession::new(target.clone());
    assert_eq!(one(&mut session, "?"), "T05thread:2a;");
    assert_eq!(one(&mut session, "P0=8877665544332211"), "OK");
    assert_eq!(one(&mut session, "p0"), "8877665544332211");
    assert_eq!(one(&mut session, "M8,4:01020304"), "OK");
    assert_eq!(one(&mut session, "m8,4"), "01020304");
    assert_eq!(one(&mut session, "Z0,8,4"), "OK");
    assert_eq!(&target.0.lock().unwrap().memory[8..12], &[0, 0, 0x20, 0xd4]);
    assert_eq!(one(&mut session, "Z0,8,4"), "E01");
    assert_eq!(one(&mut session, "Z1,8,4"), "E01");
    assert_eq!(one(&mut session, "s"), "T05thread:2a;");
    assert_eq!(target.0.lock().unwrap().steps, 1);
    assert_eq!(one(&mut session, "m0,ffffffffffffffff"), "E01");
    session.disconnect().unwrap();
    let state = target.0.lock().unwrap();
    assert_eq!(&state.memory[8..12], &[1, 2, 3, 4]);
    assert_eq!(state.invalidated.len(), 3);
}
#[test]
fn feature_and_thread_transfers_preserve_chunk_contracts() {
    let mut session = GdbSession::new(Target::new());
    assert!(
        one(&mut session, "qXfer:features:read:target.xml:0,1000")
            .contains("<architecture>aarch64</architecture>")
    );
    assert!(one(&mut session, "qXfer:threads:read::0,1000").contains("guest &lt;main&gt;"));
    assert_eq!(one(&mut session, "qXfer:features:read:unknown:0,10"), "E00");
    assert_eq!(one(&mut session, "qXfer:threads:read::ffff,10"), "l");
    assert_eq!(one(&mut session, "QStartNoAckMode"), "");
}
/// Sends one acknowledged command and returns its reply payload.
fn exchange(client: &mut TcpStream, command: &str) -> String {
    let sum = command.bytes().fold(0u8, u8::wrapping_add);
    client
        .write_all(format!("${command}#{sum:02x}").as_bytes())
        .unwrap();
    let mut ack = [0];
    client.read_exact(&mut ack).unwrap();
    assert_eq!(&ack, b"+");
    let mut reply = Vec::new();
    let mut byte = [0];
    loop {
        client.read_exact(&mut byte).unwrap();
        match byte[0] {
            b'$' => {}
            b'#' => break,
            other => reply.push(other),
        }
    }
    client.read_exact(&mut [0; 2]).unwrap();
    String::from_utf8(reply).unwrap()
}
#[test]
fn tcp_lost_client_resumes_and_next_client_gets_held_stop() {
    let target = Target::new();
    let (mut server, address) = (0..8)
        .find_map(|_| {
            let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = reservation.local_addr().unwrap();
            drop(reservation);
            match GdbServer::bind(address, target.clone()) {
                Ok(server) => Some((server, address)),
                Err(error) if error.kind() == io::ErrorKind::AddrInUse => None,
                Err(error) => panic!("GDB server bind failed: {error}"),
            }
        })
        .expect("could not bind the test GDB address");
    let mut client = TcpStream::connect(address).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    client.write_all(b"$?#00").unwrap();
    let mut nack = [0];
    client.read_exact(&mut nack).unwrap();
    assert_eq!(&nack, b"-");
    assert_eq!(exchange(&mut client, "?"), "T05thread:2a;");
    assert_eq!(exchange(&mut client, "Z0,8,4"), "OK");
    assert!(target.0.lock().unwrap().paused);
    // The client goes away without a detach request.
    drop(client);
    let deadline = Instant::now() + Duration::from_secs(2);
    let detached = || {
        let state = target.0.lock().unwrap();
        state.memory[8] != 0 && !state.paused
    };
    while !detached() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let state = target.0.lock().unwrap();
    assert_eq!(&state.memory[8..12], &[0xaa; 4]);
    assert!(!state.paused);
    drop(state);
    // The runtime stops the guest while no client is connected; the stop is
    // held for the next client instead of resumed.
    target.0.lock().unwrap().paused = true;
    server
        .notify_stop(StopNotification {
            thread: 0x99,
            signal: 5,
        })
        .unwrap();
    thread::sleep(Duration::from_millis(50));
    assert!(target.0.lock().unwrap().paused);
    let mut client = TcpStream::connect(address).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_eq!(exchange(&mut client, "?"), "T05thread:99;");
    drop(client);
    server.shutdown().unwrap();
    assert!(TcpStream::connect(address).is_err());
}
#[test]
fn a32_aliases_and_fp_register_roundtrip() {
    let mut state = GuestState::default();
    write_register(&mut state, true, 17, &[0x34; 16]).unwrap();
    assert_eq!(read_register(&state, true, 33).unwrap(), vec![0x34; 8]);
    write_register(&mut state, true, 34, &[0x56; 8]).unwrap();
    assert_eq!(
        read_register(&state, true, 17).unwrap(),
        [vec![0x34; 8], vec![0x56; 8]].concat()
    );
    write_register(&mut state, true, 65, &0xa7000040u32.to_le_bytes()).unwrap();
    assert_eq!(
        read_register(&state, true, 65).unwrap(),
        0xa7000040u32.to_le_bytes()
    );
    assert!(write_register(&mut state, true, 0, &[0; 8]).is_err());
}
