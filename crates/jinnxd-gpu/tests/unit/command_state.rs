use super::PacketState;
use crate::{
    ChannelClasses, ChannelError, CommandStream, CommandWords, Engine, MacroCall, MacroOperation,
    StreamClasses, command::Flow, test_support::command_words,
};

fn header(op: u32, method: u32, subchannel: u32, count: u32) -> u32 {
    op << 29 | count << 16 | subchannel << 13 | method
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Seen {
    Write(Engine, u32, u32),
    Macro(MacroCall),
    Inline(Engine, Vec<u32>),
    Uniform(Vec<u32>),
    Flush,
}

/// Class methods in order.
#[derive(Default)]
struct Recorder {
    seen: Vec<Seen>,
}
impl Recorder {
    fn method(&mut self, method: Seen) -> Result<(), ChannelError> {
        self.seen.push(method);
        Ok(())
    }
}
impl ChannelClasses for Recorder {
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        self.method(Seen::Write(engine, byte_offset, value))
    }
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        self.method(Seen::Macro(call))
    }
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        self.method(Seen::Inline(engine, command_words(words)))
    }
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        self.method(Seen::Uniform(command_words(words)))
    }
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.method(Seen::Flush)
    }
}
impl StreamClasses for Recorder {
    fn write_fifo(&mut self, byte_offset: u32, value: u32) -> Result<Flow, ChannelError> {
        self.write(Engine::Fifo, byte_offset, value)
            .map(|()| Flow::Continue)
    }
}

fn process(stream: &mut CommandStream, base: u64, words: &[u32], recorder: &mut Recorder) {
    assert_eq!(
        stream.process(base, words.into(), 0, recorder).unwrap(),
        None
    );
}

#[test]
fn increment_once_continues_inline_data_across_buffers() {
    let mut stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
    let first = [header(5, 0x6c, 2, 4), 7, 8];
    let mut recorder = Recorder::default();
    // After the increment-once write, the packet turns into an inline data
    // load of the words left in this buffer.
    process(&mut stream, 0x100, &first, &mut recorder);
    assert_eq!(stream.state.remaining, 2);
    assert_eq!(
        recorder.seen,
        [
            Seen::Write(Engine::InlineToMemory, 0x1b0, 7),
            Seen::Inline(Engine::InlineToMemory, vec![8]),
            Seen::Flush
        ]
    );
    // The packet continues in the next buffer.
    let second = [9, 10];
    let mut recorder = Recorder::default();
    process(&mut stream, 0x900, &second, &mut recorder);
    assert_eq!(
        recorder.seen,
        [
            Seen::Inline(Engine::InlineToMemory, vec![9, 10]),
            Seen::Flush
        ]
    );
    assert_eq!(stream.state.remaining, 0);
}

#[test]
fn headers_without_methods_and_empty_buffers_only_flush() {
    let mut stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
    let headers = [
        header(0, 0x123, 7, 0x1fff),
        header(1, 0x8e4, 1, 0),
        header(3, 0x60, 4, 3),
    ];
    let mut recorder = Recorder::default();
    process(&mut stream, 0x20, &headers, &mut recorder);
    assert_eq!(recorder.seen, [Seen::Flush]);
    assert_eq!(
        stream.state,
        PacketState {
            method: 0x60,
            subchannel: 4,
            remaining: 3,
            non_incrementing: true,
            increment_once: false
        }
    );
    // An empty buffer only flushes and keeps the packet state.
    let state = stream.state;
    let mut recorder = Recorder::default();
    process(&mut stream, u64::MAX, &[], &mut recorder);
    assert_eq!(recorder.seen, [Seen::Flush]);
    assert_eq!(stream.state, state);
}

#[test]
fn uniform_uploads_follow_the_bound_engine() {
    let mut stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
    let input = [
        header(1, 0, 7, 1),
        0xb197,
        header(3, 0x8e4, 7, 2),
        0x80000000,
        0xffffffff,
        header(3, 0x8e4, 1, 1),
        42,
    ];
    let mut recorder = Recorder::default();
    process(&mut stream, 4, &input, &mut recorder);
    assert_eq!(
        recorder.seen,
        [
            Seen::Uniform(vec![0x80000000, 0xffffffff]),
            Seen::Write(Engine::Compute, 0x2390, 42),
            Seen::Flush
        ]
    );
    // A split packet retains the binding and uses ordinary register writes.
    let header_only = [header(3, 0x8e4, 7, 2)];
    let mut recorder = Recorder::default();
    process(&mut stream, 0, &header_only, &mut recorder);
    assert_eq!(stream.state.remaining, 2);
    let data = [1, 2];
    process(&mut stream, 8, &data, &mut recorder);
    assert_eq!(
        recorder.seen,
        [
            Seen::Flush,
            Seen::Write(Engine::Threed, 0x2390, 1),
            Seen::Write(Engine::Threed, 0x2390, 2),
            Seen::Flush,
        ]
    );
    assert_eq!(stream.state.remaining, 0);
}

#[test]
fn macro_methods_keep_last_call_and_wrapping_addresses() {
    let mut stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
    let first = [header(5, 0xeff, 3, 2), 0x80000001];
    let mut recorder = Recorder::default();
    process(&mut stream, u64::MAX, &first, &mut recorder);
    assert_eq!(
        recorder.seen[0],
        Seen::Macro(MacroCall {
            engine: Engine::Twod,
            index: 127,
            operation: MacroOperation::Argument,
            gpu_va: 3,
            value: 0x80000001,
            last_call: false,
            unread: false,
        })
    );
    assert_eq!(stream.state.method, 0xf00);
    assert_eq!(stream.state.remaining, 1);
    let second = [42];
    let mut recorder = Recorder::default();
    process(&mut stream, 0xfffffff0, &second, &mut recorder);
    assert_eq!(
        recorder.seen[0],
        Seen::Macro(MacroCall {
            engine: Engine::Twod,
            index: 0,
            operation: MacroOperation::Start,
            gpu_va: 0xfffffff0,
            value: 42,
            last_call: true,
            unread: false,
        })
    );
    assert_eq!(stream.state.remaining, 0);
}
