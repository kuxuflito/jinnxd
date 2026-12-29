//! On CPU-mapped Ampere code, shader installation records debug metadata in the unused
//! instructions after the final branch. GPU-only pools retain the compiler's tail.
use super::Stage;
use crate::{entries::Driver, guest};
use jinnxd_cpu::guest::HostCall;

const INSTRUCTION_BYTES: usize = 16;
const TAIL_INSTRUCTIONS: usize = 8;
const SCAN_INSTRUCTIONS: usize = 17;
const OPCODE: u64 = 0x1ff;
const NOP: u64 = 0x118;
const BRA: u64 = 0x147;
const MOV_RZ: u64 = 0xff7802;
const MOV_HIGH: u64 = 0xfc00000000f00;

#[derive(Clone, Copy)]
pub(super) struct ShaderTail {
    pub(super) base: u64,
    pub(super) bytes: u32,
    pub(super) hash: u64,
    pub(super) stage: Stage,
}
impl ShaderTail {
    pub(super) fn write(self, call: &HostCall<'_>) -> guest::Result {
        let code_bytes = self.bytes as usize / INSTRUCTION_BYTES * INSTRUCTION_BYTES;
        let count = (code_bytes / INSTRUCTION_BYTES).min(SCAN_INSTRUCTIONS);
        if count <= TAIL_INSTRUCTIONS {
            return Ok(());
        }
        let end = self.base + code_bytes as u64;
        let mappable = Driver::enter(call).objects().pools.iter().any(|pool| {
            pool.cpu_mappable && self.base >= pool.storage && end <= pool.storage + pool.size
        });
        if !mappable {
            return Ok(());
        }
        let mut scan = [0; SCAN_INSTRUCTIONS * INSTRUCTION_BYTES];
        let instructions = &mut scan[..count * INSTRUCTION_BYTES];
        guest::read(call, end - instructions.len() as u64, instructions)?;
        let mut codes = instructions
            .rchunks_exact(INSTRUCTION_BYTES)
            .map(|inst| u64::from_le_bytes(inst[..8].try_into().unwrap()) & OPCODE)
            .enumerate();
        if codes
            .find(|(_, op)| *op != NOP)
            .is_none_or(|(n, op)| n < TAIL_INSTRUCTIONS || op != BRA)
        {
            return Ok(());
        }
        let mut tail = [0; TAIL_INSTRUCTIONS * INSTRUCTION_BYTES];
        let words = [
            0x1234_5678,
            self.bytes,
            self.hash as u32,
            (self.hash >> 32) as u32,
            self.stage as u32,
            0,
            0,
            0,
        ];
        for (instruction, immediate) in tail.chunks_exact_mut(INSTRUCTION_BYTES).zip(words) {
            instruction[..8]
                .copy_from_slice(&(MOV_RZ | (u64::from(immediate) << 32)).to_le_bytes());
            instruction[8..].copy_from_slice(&MOV_HIGH.to_le_bytes());
        }
        guest::write(call, end - tail.len() as u64, &tail)
    }
}
