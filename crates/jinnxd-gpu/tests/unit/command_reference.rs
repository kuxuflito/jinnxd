use crate::{
    ChannelClasses, ChannelError, CommandStream, CommandWords, Engine, MacroCall, MacroOperation,
    StreamClasses, command::Flow, test_support::command_words,
};

fn words(value: &str) -> Vec<u32> {
    if value.is_empty() {
        return Vec::new();
    }
    value
        .split(':')
        .map(|word| u32::from_str_radix(word, 16).unwrap())
        .collect()
}

fn encoded(words: &[u32]) -> String {
    words
        .iter()
        .map(|word| format!("{word:08x}"))
        .collect::<Vec<_>>()
        .join(":")
}

fn engine(engine: Engine) -> &'static str {
    match engine {
        Engine::Fifo => "fifo",
        Engine::Threed => "3d",
        Engine::Compute => "compute",
        Engine::InlineToMemory => "inline",
        Engine::Twod => "2d",
        Engine::Dma => "dma",
    }
}

/// Records each class method's effect.
struct Effects {
    events: Vec<String>,
}
impl Effects {
    fn method(&mut self, events: Vec<String>) -> Result<(), ChannelError> {
        self.events.extend(events);
        Ok(())
    }
}
impl ChannelClasses for Effects {
    fn write(&mut self, target: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        self.method(vec![format!(
            "W,{},{byte_offset:x},{value:08x}",
            engine(target)
        )])
    }
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        let MacroCall {
            engine: target,
            index,
            operation,
            gpu_va,
            value,
            last_call,
            unread: _,
        } = call;
        let mut events = vec![match operation {
            MacroOperation::Start => format!("S,{index},{value:08x}"),
            MacroOperation::Argument => format!("A,{index},{gpu_va:016x},{value:08x}"),
        }];
        if last_call {
            events.push(format!("X,{index},{}", engine(target)));
            events.push("D".into());
        }
        self.method(events)
    }
    fn load_inline_data(
        &mut self,
        target: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        let words = command_words(words);
        self.method(vec![format!("I,{},{}", engine(target), encoded(&words))])
    }
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        self.method(vec![format!("U,{}", encoded(&command_words(words)))])
    }
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.method(vec!["F".into()])
    }
}
impl StreamClasses for Effects {
    fn write_fifo(&mut self, byte_offset: u32, value: u32) -> Result<Flow, ChannelError> {
        self.write(Engine::Fifo, byte_offset, value)
            .map(|()| Flow::Continue)
    }
}

#[test]
fn processor_dispatch_effects_match_the_recording() {
    let mut stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
    let mut previous = "";
    let mut count = 0;
    for line in include_str!("../../../../tests/fixtures/gpu-command-stream.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let name = fields[0];
        if name != previous {
            stream = CommandStream::new(crate::GpuArchitecture::Maxwell);
            previous = name;
        }
        let base = u64::from_str_radix(fields[2], 16).unwrap();
        let input = words(fields[3]);
        let mut effects = Effects { events: Vec::new() };
        stream
            .process(base, input[..].into(), 0, &mut effects)
            .unwrap();
        let state = stream.state;
        assert_eq!(
            format!(
                "{},{},{},{},{}",
                state.method,
                state.subchannel,
                state.remaining,
                u8::from(state.non_incrementing),
                u8::from(state.increment_once)
            ),
            fields[5],
            "{name}, buffer {} packet state",
            fields[1]
        );
        assert_eq!(
            effects.events.join(";"),
            fields[4],
            "{name}, buffer {}",
            fields[1]
        );
        count += 1;
    }
    assert!(count != 0, "the command recording must not be empty");
}
