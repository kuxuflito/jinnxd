use super::{A64State, UnsupportedInstruction};

/// The runtime-owned, read-only thread pointer. Other system registers retain
/// their existing FP handling or remain unsupported.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TlsRead {
    pub(crate) destination: u8,
}

impl TlsRead {
    pub(crate) fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        if word & 0xffff_ffe0 != 0xd53b_d060 {
            return Err(UnsupportedInstruction(word));
        }
        Ok(Self {
            destination: (word & 31) as u8,
        })
    }

    pub(crate) fn execute(self, state: &mut A64State) {
        if self.destination != 31 {
            state.x[usize::from(self.destination)] = state.tpidrro_el0;
        }
    }
}
