use super::*;
use crate::gal::{
    BufferHandle,
    ids::{IdAllocator, kind},
    span_pool::SPAN_POOL_BYTES,
};
use std::{
    sync::{atomic::AtomicUsize, mpsc},
    time::{Duration, Instant},
};

fn marker(value: u32) -> Command {
    Command::Dispatch([value, 0, 0])
}

fn buffer() -> BufferHandle {
    IdAllocator::<kind::Buffer>::default().allocate()
}

/// What the render thread received: a marker, the bytes of a span command
/// (all one value) and whether they were in the arena, or a cold payload.
#[derive(Debug, PartialEq)]
enum Seen {
    Marker(u32),
    Span { value: u8, len: usize, arena: bool },
    Cold,
}

fn seen(command: &Command, spans: Spans<'_>, arena: bool) -> Seen {
    match *command {
        Command::Dispatch([value, ..]) => Seen::Marker(value),
        Command::SetBufferData { bytes, .. } => {
            let bytes = spans.get(bytes);
            assert!(bytes.iter().all(|byte| *byte == bytes[0]));
            Seen::Span {
                value: bytes[0],
                len: bytes.len(),
                arena,
            }
        }
        _ => unreachable!("tests send markers and buffer data"),
    }
}

fn collect(stream: &Stream, reader: &mut Reader) -> Vec<Seen> {
    let mut received = Vec::new();
    assert!(
        stream
            .drain(reader, |item| {
                received.push(match item {
                    Item::Command(command, spans) => seen(command, spans, true),
                    Item::Cold(ColdCommand::Spilled { command, spans }) => {
                        seen(&command, spans.spans(), false)
                    }
                    Item::Cold(_) => Seen::Cold,
                });
                ControlFlow::Continue(())
            })
            .is_continue()
    );
    received
}

fn send_bytes(stream: &Stream, buffer: BufferHandle, value: u8, len: usize) {
    let fill = |bytes: &mut [MaybeUninit<u8>]| {
        for byte in bytes {
            byte.write(value);
        }
        Ok::<_, crate::Error>(())
    };
    let build = |bytes| Command::SetBufferData {
        buffer,
        offset: 0,
        bytes,
    };
    // SAFETY: `fill` writes every byte.
    unsafe { stream.send_span(len, fill, build) }.unwrap();
}

fn send_from_another_thread(stream: &Arc<Stream>, command: Command) -> crate::Result<()> {
    let stream = stream.clone();
    thread::spawn(move || stream.send(command)).join().unwrap()
}

#[test]
fn foreign_commands_precede_ring_position_at_send_time() {
    let stream = Arc::new(Stream::new(500));
    let mut reader = stream.reader();
    send_from_another_thread(&stream, marker(100)).unwrap();
    stream.bind_producer();
    stream.send(marker(0)).unwrap();
    stream.send(marker(1)).unwrap();
    send_from_another_thread(&stream, marker(101)).unwrap();
    stream.send(marker(2)).unwrap();
    assert_eq!(
        collect(&stream, &mut reader),
        [100, 0, 1, 101, 2].map(Seen::Marker)
    );

    // A send made while a command is being built cannot use the ring; it
    // runs before the command whose construction made it.
    let build = |bytes| Command::SetBufferData {
        buffer: buffer(),
        offset: 0,
        bytes,
    };
    let fill = |bytes: &mut [MaybeUninit<u8>]| {
        stream.send(marker(3)).unwrap();
        for byte in bytes {
            byte.write(7);
        }
        Ok::<_, crate::Error>(())
    };
    // SAFETY: `fill` writes every byte.
    unsafe { stream.send_span(2, fill, build) }.unwrap();
    stream.send(marker(4)).unwrap();
    assert_eq!(
        collect(&stream, &mut reader),
        [
            Seen::Marker(3),
            Seen::Span {
                value: 7,
                len: 2,
                arena: true
            },
            Seen::Marker(4),
        ]
    );
}

#[test]
fn full_arena_spills_spans_and_reuses_space_after_release() {
    let stream = Arc::new(Stream::new(500));
    let mut reader = stream.reader();
    stream.bind_producer();
    let buffer = buffer();
    let len = SPAN_POOL_BYTES * 3 / 8;
    let span = |value, arena| Seen::Span { value, len, arena };
    for value in 1..=3 {
        send_bytes(&stream, buffer, value, len);
    }
    // The third does not fit beside the two live spans.
    assert_eq!(
        collect(&stream, &mut reader),
        [span(1, true), span(2, true), span(3, false)]
    );
    // Released, the arena wraps to its start; a span reaching the live one
    // spills, and fits again once that one is released.
    send_bytes(&stream, buffer, 4, len);
    send_bytes(&stream, buffer, 5, len);
    assert_eq!(
        collect(&stream, &mut reader),
        [span(4, true), span(5, false)]
    );
    send_bytes(&stream, buffer, 6, len);
    assert_eq!(collect(&stream, &mut reader), [span(6, true)]);
    // Spans of other threads always travel with their command.
    let foreign = stream.clone();
    thread::spawn(move || send_bytes(&foreign, buffer, 8, 16))
        .join()
        .unwrap();
    assert_eq!(
        collect(&stream, &mut reader),
        [Seen::Span {
            value: 8,
            len: 16,
            arena: false
        }]
    );
}

struct Counted(Arc<AtomicUsize>);
impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}
fn payload(dropped: &Arc<AtomicUsize>) -> ColdCommand {
    let counted = Counted(dropped.clone());
    ColdCommand::TextureAction(Box::new(move |_| drop(counted)))
}

#[test]
fn close_runs_earlier_commands_and_drops_each_cold_payload_once() {
    let stream = Arc::new(Stream::new(500));
    let mut reader = stream.reader();
    stream.bind_producer();
    let dropped = Arc::new(AtomicUsize::new(0));
    stream.send_cold(payload(&dropped)).unwrap();
    assert_eq!(dropped.load(Ordering::Relaxed), 0);
    assert_eq!(collect(&stream, &mut reader), [Seen::Cold]);
    assert_eq!(dropped.load(Ordering::Relaxed), 1);

    stream.send_cold(payload(&dropped)).unwrap();
    let foreign = stream.clone();
    let foreign_dropped = dropped.clone();
    thread::spawn(move || foreign.send_cold(payload(&foreign_dropped)).unwrap())
        .join()
        .unwrap();
    stream.close();
    // The first send after the close lands behind it and is taken back; the
    // next ones are refused before they reach the ring.
    assert!(stream.send_cold(payload(&dropped)).is_err());
    assert!(stream.send_cold(payload(&dropped)).is_err());
    assert!(stream.send(marker(0)).is_err());
    let foreign = stream.clone();
    let foreign_dropped = dropped.clone();
    assert!(
        thread::spawn(move || foreign.send_cold(payload(&foreign_dropped)))
            .join()
            .unwrap()
            .is_err()
    );
    assert_eq!(dropped.load(Ordering::Relaxed), 4);
    assert!(!stream.finished(&reader));
    assert_eq!(collect(&stream, &mut reader), [Seen::Cold, Seen::Cold]);
    assert!(stream.finished(&reader));
    assert_eq!(dropped.load(Ordering::Relaxed), 6);
}

/// The render thread spins and then parks whenever it runs dry while a GPU
/// thread and a foreign thread send and kick; a lost wake-up leaves it parked.
#[test]
fn sleeping_render_thread_wakes_for_sends_kicks_and_close() {
    const RING: u32 = 50_000;
    const FOREIGN: u32 = 2_000;
    // With a cap the GPU thread also waits for the render thread; without
    // one, the default, the queue bound stops it.
    for cap in [500, 0] {
        let stream = Arc::new(Stream::new(cap));
        let mut reader = stream.reader();
        let (done, finished) = mpsc::channel();
        let consumer = {
            let stream = stream.clone();
            thread::spawn(move || {
                stream.begin_poll();
                let mut next = [0; 2];
                let mut parks = 0;
                loop {
                    assert!(
                        stream
                            .drain(&mut reader, |item| {
                                let Item::Command(&Command::Dispatch([value, source, _]), _) = item
                                else {
                                    unreachable!("tests send markers")
                                };
                                assert_eq!(value, next[source as usize]);
                                next[source as usize] += 1;
                                ControlFlow::Continue(())
                            })
                            .is_continue()
                    );
                    if stream.finished(&reader) {
                        break;
                    }
                    if !stream.spin_for_work(&reader) && stream.try_sleep(&reader) {
                        thread::park();
                        parks += 1;
                    }
                }
                done.send((next, parks)).unwrap();
            })
        };
        let gpu = {
            let stream = stream.clone();
            thread::spawn(move || {
                stream.bind_producer();
                for value in 0..RING {
                    stream.send(Command::Dispatch([value, 0, 0])).unwrap();
                    if value % 512 == 0 {
                        thread::sleep(Duration::from_micros(50));
                    }
                }
            })
        };
        let foreign = {
            let stream = stream.clone();
            thread::spawn(move || {
                for value in 0..FOREIGN {
                    stream.send(Command::Dispatch([value, 1, 0])).unwrap();
                    stream.kick();
                    if value % 64 == 0 {
                        thread::sleep(Duration::from_micros(50));
                    }
                }
            })
        };
        gpu.join().unwrap();
        foreign.join().unwrap();
        // The close must find the render thread parked, past its spin.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !stream.ring.is_sleeping() {
            assert!(Instant::now() < deadline, "the render thread never slept");
            thread::sleep(Duration::from_millis(1));
        }
        stream.close();
        let (next, parks) = finished
            .recv_timeout(Duration::from_secs(60))
            .expect("the render thread missed a wake-up");
        consumer.join().unwrap();
        assert_eq!(next, [RING, FOREIGN]);
        assert!(parks > 0, "the render thread never slept");
    }
}

#[test]
fn yielding_keeps_command_order_and_payload_lifetimes() {
    let stream = Arc::new(Stream::new(500));
    let mut reader = stream.reader();
    let dropped = Arc::new(AtomicUsize::new(0));
    stream.send(marker(10)).unwrap();
    stream.send_cold(payload(&dropped)).unwrap();
    let expected = [
        Seen::Marker(10),
        Seen::Cold,
        Seen::Span {
            value: 7,
            len: 16,
            arena: true,
        },
        Seen::Marker(20),
    ];
    for (index, expected) in expected.into_iter().enumerate() {
        let mut received = None;
        assert!(
            stream
                .drain(&mut reader, |item| {
                    received = Some(match item {
                        Item::Command(command, spans) => seen(command, spans, true),
                        Item::Cold(_) => Seen::Cold,
                    });
                    ControlFlow::Break(())
                })
                .is_break()
        );
        assert_eq!(received, Some(expected));
        assert_eq!(dropped.load(Ordering::Relaxed), usize::from(index > 0));
        if index == 1 {
            stream.bind_producer();
            send_bytes(&stream, buffer(), 7, 16);
            stream.send(marker(20)).unwrap();
        }
        if index < 3 {
            assert!(stream.has_work(&reader));
            assert!(!stream.try_sleep(&reader));
        }
    }
    assert!(collect(&stream, &mut reader).is_empty());
    assert!(stream.try_sleep(&reader));
    stream.close();
    assert!(collect(&stream, &mut reader).is_empty());
    assert!(stream.finished(&reader));
}
