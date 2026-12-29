use super::{GuestState, Operation, Traversal, VectorInteger, VectorOperand, read_lane};
use crate::guest::{ExecutionMode, decode::Entry};

pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<VectorInteger> {
    let (subtract, round) = match entry.emitter {
        "Addhn_V" => (false, false),
        "Subhn_V" => (true, false),
        "Raddhn_V" => (false, true),
        "Rsubhn_V" => (true, true),
        _ => return None,
    };
    debug_assert_eq!(mode, ExecutionMode::A64);
    let upper = word & (1 << 30) != 0;
    Some(VectorInteger {
        operation: Operation::HighNarrow { subtract, round },
        destination: VectorOperand {
            register: (word & 31) as u8,
            offset: if upper { 8 } else { 0 },
            bytes: 8,
        },
        n: VectorOperand {
            register: ((word >> 5) & 31) as u8,
            offset: 0,
            bytes: 16,
        },
        m: VectorOperand {
            register: ((word >> 16) & 31) as u8,
            offset: 0,
            bytes: 16,
        },
        element_bytes: 1 << ((word >> 22) & 3),
        m_element: None,
        traversal: Traversal::Parallel,
        signed: false,
        zero: false,
        a64: true,
    })
}

impl VectorInteger {
    pub(super) fn execute_high_narrow(self, state: &mut GuestState, subtract: bool, round: bool) {
        let n = self.n.read(state);
        let m = self.m.read(state);
        let width = usize::from(self.element_bytes);
        let bits = width * 8;
        let mut result = [0; 16];
        for lane in 0..8 / width {
            let a = read_lane(n, lane, width * 2);
            let b = read_lane(m, lane, width * 2);
            let value = if subtract {
                a.wrapping_sub(b)
            } else {
                a.wrapping_add(b)
            };
            let value = value.wrapping_add(if round { 1 << (bits - 1) } else { 0 }) >> bits;
            result[lane * width..(lane + 1) * width].copy_from_slice(&value.to_le_bytes()[..width]);
        }
        if self.destination.offset == 0 {
            state.registers.v[usize::from(self.destination.register)] = [0; 2];
        }
        self.destination.write(state, result);
    }
}
