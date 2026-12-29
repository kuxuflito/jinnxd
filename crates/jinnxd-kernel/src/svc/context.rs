use jinnxd_cpu::guest::{ExecutionMode, GuestState};

/// A thread-context snapshot is reused for 800,000 units of 100 ns (80 ms).
#[derive(Default)]
pub(crate) struct ThreadContextCache {
    snapshot: Option<(u64, [u8; 800])>,
}
impl ThreadContextCache {
    pub(crate) fn capture(&mut self, state: &GuestState, now_ns: u64) -> [u8; 800] {
        if let Some((last, snapshot)) = &self.snapshot
            && now_ns.saturating_sub(*last) < 80_000_000
        {
            return *snapshot;
        }
        let snapshot = encode(state);
        self.snapshot = Some((now_ns, snapshot));
        snapshot
    }
}

fn encode(state: &GuestState) -> [u8; 800] {
    let a64 = state.mode == ExecutionMode::A64;
    let mut bytes = [0; 800];
    for (index, &value) in state.registers.x[..if a64 { 29 } else { 15 }]
        .iter()
        .enumerate()
    {
        let value = if a64 { value } else { u64::from(value as u32) };
        bytes[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
    }
    if a64 {
        bytes[232..240].copy_from_slice(&state.registers.x[29].to_le_bytes());
        bytes[240..248].copy_from_slice(&state.registers.x[30].to_le_bytes());
        bytes[248..256].copy_from_slice(&state.registers.sp.to_le_bytes());
    }
    let pc = if a64 {
        state.pc
    } else {
        u64::from(state.pc as u32)
    };
    bytes[256..264].copy_from_slice(&pc.to_le_bytes());
    bytes[264..268].copy_from_slice(&(state.pstate() & 0xff0f_fe20).to_le_bytes());
    for (index, vector) in state.registers.v[..if a64 { 32 } else { 16 }]
        .iter()
        .enumerate()
    {
        let offset = 272 + index * 16;
        bytes[offset..offset + 8].copy_from_slice(&vector[0].to_le_bytes());
        bytes[offset + 8..offset + 16].copy_from_slice(&vector[1].to_le_bytes());
    }
    bytes[784..788].copy_from_slice(&state.registers.fpcr().to_le_bytes());
    bytes[788..792].copy_from_slice(&state.registers.fpsr.to_le_bytes());
    let tls = state.registers.tpidrro_el0;
    let tls = if a64 { tls } else { u64::from(tls as u32) };
    bytes[792..800].copy_from_slice(&tls.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(bytes: &[u8; 800], offset: usize) -> u64 {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    }

    #[test]
    fn snapshots_capture_mode_specific_registers_and_cache_interval() {
        let mut state = GuestState {
            pc: 0xfedc_ba98_7654_3210,
            ..GuestState::default()
        };
        state.registers.x.fill(u64::MAX);
        state.registers.sp = 0xabcdef;
        state.registers.v[31] = [1, 2];
        state.registers.v[15] = [3, 4];
        state.registers.tpidrro_el0 = 0x1234_5678_9abc_def0;
        let mut cache = ThreadContextCache::default();
        let a64 = cache.capture(&state, 0);
        assert_eq!(word(&a64, 232), u64::MAX);
        assert_eq!(word(&a64, 248), 0xabcdef);
        assert_eq!(word(&a64, 256), state.pc);
        assert_eq!(word(&a64, 768), 1);
        assert_eq!(word(&a64, 792), state.registers.tpidrro_el0);
        state.registers.x[0] = 2;
        assert_eq!(word(&cache.capture(&state, 79_999_999), 0), u64::MAX);
        assert_eq!(word(&cache.capture(&state, 80_000_000), 0), 2);
        state.mode = ExecutionMode::Thumb;
        let a32 = ThreadContextCache::default().capture(&state, 0);
        assert_eq!(word(&a32, 8), u64::from(u32::MAX));
        assert_eq!(word(&a32, 120), 0);
        assert_eq!(word(&a32, 232), 0);
        assert_eq!(word(&a32, 248), 0);
        assert_eq!(word(&a32, 256), u64::from(state.pc as u32));
        assert_eq!(word(&a32, 512), 3);
        assert_eq!(word(&a32, 528), 0);
        assert_eq!(word(&a32, 792), 0x9abc_def0);
        assert_eq!(
            u32::from_le_bytes(a32[264..268].try_into().unwrap()) & 32,
            32
        );
    }
}
