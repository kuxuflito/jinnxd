use jinnxd_cpu::guest::{ExecutionMode, GuestState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueKind {
    U64,
    I64,
    Pointer,
    U32,
    I32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReturnKind {
    Void,
    Result,
    Value(ValueKind),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Signature {
    pub(crate) result: ReturnKind,
    pub(crate) outputs: &'static [ValueKind],
}

impl Signature {
    pub(crate) fn native_reply(self, reply: SvcReply) -> SvcReply {
        match self.result {
            ReturnKind::Void => SvcReply::default(),
            _ => reply,
        }
    }
}

pub(crate) struct Arguments<'a> {
    state: &'a GuestState,
    linear: usize,
    used: u32,
}
impl<'a> Arguments<'a> {
    pub(crate) fn new(state: &'a GuestState) -> Self {
        Self {
            state,
            linear: 0,
            used: 0,
        }
    }

    fn allocate(&mut self) -> usize {
        let index = if self.state.mode == ExecutionMode::A64 || self.linear < 4 {
            let index = self.linear;
            self.linear += 1;
            index
        } else {
            (!self.used).trailing_zeros() as usize
        };
        self.used |= 1 << index;
        index
    }

    fn single(&mut self, skipped: usize) -> u64 {
        self.linear += skipped;
        let index = self.allocate();
        self.state.registers.x[index]
    }

    fn wide(&mut self, skipped: usize) -> u64 {
        self.linear += skipped;
        if self.state.mode == ExecutionMode::A64 {
            let index = self.allocate();
            self.state.registers.x[index]
        } else {
            self.linear += self.linear & 1;
            let low = self.allocate();
            let high = self.allocate();
            u64::from(self.state.registers.x[low] as u32)
                | (u64::from(self.state.registers.x[high] as u32) << 32)
        }
    }

    pub(crate) fn pointer(&mut self, skipped: usize) -> u64 {
        let value = self.single(skipped);
        if self.state.mode == ExecutionMode::A64 {
            value
        } else {
            u64::from(value as u32)
        }
    }
    pub(crate) fn u64(&mut self, skipped: usize) -> u64 {
        self.wide(skipped)
    }
    pub(crate) fn i64(&mut self, skipped: usize) -> i64 {
        self.wide(skipped) as i64
    }
    pub(crate) fn u32(&mut self, skipped: usize) -> u32 {
        self.single(skipped) as u32
    }
    pub(crate) fn i32(&mut self, skipped: usize) -> i32 {
        self.single(skipped) as i32
    }
    pub(crate) fn u8(&mut self, skipped: usize) -> u8 {
        self.single(skipped) as u8
    }
    pub(crate) fn boolean(&mut self, skipped: usize) -> bool {
        self.single(skipped) & 1 != 0
    }
}

/// Values returned by the operation owner, in the SVC's output-parameter order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SvcReply {
    pub result: u64,
    pub outputs: [u64; 2],
}
impl SvcReply {
    pub(crate) fn success(outputs: &[u64]) -> Self {
        assert!(outputs.len() <= 2);
        let mut reply = Self::default();
        reply.outputs[..outputs.len()].copy_from_slice(outputs);
        reply
    }
    pub(crate) fn failure(error: crate::KernelError, outputs: &[u64]) -> Self {
        Self {
            result: u64::from(error.result_code()),
            ..Self::success(outputs)
        }
    }
    pub(crate) fn error(error: crate::KernelError) -> Self {
        Self {
            result: u64::from(error.result_code()),
            ..Self::default()
        }
    }
}

pub(crate) fn complete(state: &mut GuestState, signature: Signature, reply: SvcReply) {
    let a32 = state.mode != ExecutionMode::A64;
    let mut index = 0;
    if signature.result != ReturnKind::Void {
        let kind = match signature.result {
            ReturnKind::Result => ValueKind::U32,
            ReturnKind::Value(kind) => kind,
            ReturnKind::Void => unreachable!(),
        };
        write_value(state, &mut index, kind, reply.result, a32);
    }
    for (&kind, &value) in signature.outputs.iter().zip(&reply.outputs) {
        write_value(state, &mut index, kind, value, a32);
    }
    let cleared = if a32 { 4 } else { 8 };
    state.registers.x[index..cleared].fill(0);
}

fn write_value(state: &mut GuestState, index: &mut usize, kind: ValueKind, value: u64, a32: bool) {
    let value = match kind {
        ValueKind::I32 => (value as i32 as i64) as u64,
        ValueKind::U32 => u64::from(value as u32),
        _ => value,
    };
    state.registers.x[*index] = if a32 { u64::from(value as u32) } else { value };
    *index += 1;
    if a32 && matches!(kind, ValueKind::U64 | ValueKind::I64) {
        state.registers.x[*index] = value >> 32;
        *index += 1;
    }
}
