//! The at-exit handler a program installs in its prologue.
//!
//! An `EXIT` without `.NO_ATEXIT` jumps to the address in `ATEXIT_PC` when
//! one is installed. The guest compiler installs it in the first five
//! instructions, `LEPC Ra; MOV Rc, offset; IADD3 Ra, P, Ra, Rc, RZ;
//! (IADD3.X Ra+1, Ra+1, RZ, RZ, P, !PT | IMAD.X Ra+1, RZ, RZ, Ra+1, P);
//! BMOV.64 ATEXIT_PC, Ra`, so the handler is `offset` bytes from the program
//! start, and the handler clears it with `BMOV.64 ATEXIT_PC, 0` before its
//! own `EXIT`. Discovery reads that shape from the code words; every other
//! installation is unsupported.
use super::INSTRUCTION_BYTES;
use crate::queries::CodeQueries;
use crate::spirv::ShaderError;

/// The operand and modifier bits of the second word, below the scheduling
/// controls at bit 105.
const OPERAND_BITS: u64 = (1 << (105 - 64)) - 1;
/// The always-true guard in bits 12..16.
const UNGUARDED: u64 = 0x7 << 12;
const CONDITION_MASK: u64 = 0xf << (87 - 64);
const TRUE_CONDITION: u64 = 0x7 << (87 - 64);
/// The signed-multiply flag on `IMAD` (bit 73), irrelevant when both factors are `RZ`.
const IMAD_SIGNED_BIT: u64 = 1 << (73 - 64);
/// The instructions a handler may run before its clear and exit.
const HANDLER_LIMIT: u64 = 64;

/// An installed handler: where it starts, the address of the instruction
/// that installs it, and the clear and `EXIT` that end it.
#[derive(Clone, Copy)]
pub(super) struct Handler {
    pub(super) start: u64,
    pub(super) install: u64,
    pub(super) clear: u64,
    pub(super) exit: u64,
}

impl Handler {
    /// Reads the prologue at the program start; `None` when the program does
    /// not begin with `LEPC` installing `ATEXIT_PC`.
    pub(super) fn find(queries: &dyn CodeQueries) -> Result<Option<Self>, ShaderError> {
        let word = |index: u64| -> Result<[u64; 2], ShaderError> {
            let address = index * INSTRUCTION_BYTES;
            Ok([
                queries.code_word(address).map_err(ShaderError::Discovery)?,
                queries
                    .code_word(address + 8)
                    .map_err(ShaderError::Discovery)?,
            ])
        };
        let [lepc, lepc_high] = word(0)?;
        if lepc & 0xffff != UNGUARDED | 0x34e {
            return Ok(None);
        }
        let [bmov, bmov_high] = match word(4) {
            Ok(pair) => pair,
            Err(ShaderError::Discovery(crate::code_capture::DiscoveryError::MissingCode(_))) => {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        // Only treat a leading `LEPC` as an at-exit prologue when instruction 4
        // installs `ATEXIT_PC` (`0x357`). Otherwise it is a regular `LEPC` (for
        // example, a jump-table base); any other `0x357` is rejected by `flow`.
        if bmov & 0xfff != 0x357 {
            return Ok(None);
        }
        let failure = || ShaderError::UnsupportedInstruction {
            isa: crate::ShaderIsa::Ampere,
            address: 0,
            words: [lepc, lepc_high],
        };
        let field = |value: u64, start: u32| (value >> start) & 0xff;
        let pair = field(lepc, 16);
        let [mov, mov_high] = word(1)?;
        let temporary = field(mov, 16);
        let offset = mov >> 32;
        let [add, add_high] = word(2)?;
        let [carry, carry_high] = word(3)?;
        let carry_predicate = (add_high >> (81 - 64)) & 0x7;
        let add_operands_match = add
            == (UNGUARDED | 0x210 | pair << 16 | pair << 24 | temporary << 32)
            || add == (UNGUARDED | 0x210 | pair << 16 | temporary << 24 | pair << 32);
        let iadd_carry_match = carry
            == (UNGUARDED | 0x210 | (pair + 1) << 16 | (pair + 1) << 24 | 0xff << 32)
            && carry_high & OPERAND_BITS == (0x007f_e4ff | carry_predicate << (87 - 64));
        let imad_carry_match = carry
            == (UNGUARDED | 0x224 | (pair + 1) << 16 | 0xff << 24 | 0xff << 32)
            && (carry_high & OPERAND_BITS & !IMAD_SIGNED_BIT)
                == (0x000e_0400 | (pair + 1) | carry_predicate << (87 - 64));
        let shape = lepc >> 24 == 0
            && lepc_high & OPERAND_BITS == 0
            && mov & 0xffff_ffff == UNGUARDED | 0x802 | temporary << 16
            && mov_high & OPERAND_BITS == 0xf00
            && carry_predicate < 7
            && add_operands_match
            && add_high & OPERAND_BITS == (0x07f1_e0ff | carry_predicate << (81 - 64))
            && (iadd_carry_match || imad_carry_match)
            && bmov == UNGUARDED | 0x357 | pair << 32
            && bmov_high & OPERAND_BITS == 0;
        if !shape || pair % 2 != 0 || pair >= 254 || offset % INSTRUCTION_BYTES != 0 {
            return Err(failure());
        }
        let install = 4 * INSTRUCTION_BYTES;
        if offset <= install {
            return Err(failure());
        }
        // The handler runs straight to its clear and then its `EXIT`; the
        // instructions before them are decoded as any other.
        let mut clear = None;
        for index in 0..HANDLER_LIMIT {
            let address = offset + index * INSTRUCTION_BYTES;
            let [low, high] = word(address / INSTRUCTION_BYTES)?;
            match (low & 0xfff, clear) {
                (0x957, None)
                    if low & 0xf000 == UNGUARDED && low >> 16 == 0 && high & OPERAND_BITS == 0 =>
                {
                    clear = Some(address);
                }
                (0x94d, Some(clear))
                    if low & 0xf000 == UNGUARDED && high & CONDITION_MASK == TRUE_CONDITION =>
                {
                    return Ok(Some(Self {
                        start: offset,
                        install,
                        clear,
                        exit: address,
                    }));
                }
                (0x94d | 0x947 | 0x944 | 0x949 | 0x950 | 0x957, _) => break,
                _ => {}
            }
        }
        Err(failure())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemoryCode(Vec<[u64; 2]>);

    impl CodeQueries for MemoryCode {
        fn code_word(&self, address: u64) -> Result<u64, crate::code_capture::DiscoveryError> {
            let index = (address / INSTRUCTION_BYTES) as usize;
            let word = ((address % INSTRUCTION_BYTES) / 8) as usize;
            self.0
                .get(index)
                .map(|pair| pair[word])
                .ok_or(crate::code_capture::DiscoveryError::MissingCode(address))
        }

        fn cb1_word(&self, _offset: u32) -> Result<u32, crate::code_capture::DiscoveryError> {
            Ok(0)
        }

        fn complete_code(&self, _extent: u64) -> Result<(), crate::code_capture::DiscoveryError> {
            Ok(())
        }
    }

    #[test]
    fn finds_imad_x_and_iadd3_x_at_exit_prologues() {
        // Donkey Kong Bananza and Mario Tennis Fever add the carry with IMAD.X.
        let mut words = vec![[0u64; 2]; 16];
        words[0] = [0x0000_0000_0004_734e, 0x000f_e400_0000_0000]; // LEPC R4
        words[1] = [0x0000_00c0_0009_7802, 0x000f_c800_0000_0f00]; // MOV R9, 0xc0
        words[2] = [0x0000_0009_0404_7210, 0x000f_ca00_07f1_e0ff]; // IADD3 R4, P0, R4, R9, RZ
        words[3] = [0x0000_00ff_ff05_7224, 0x000f_c800_000e_0405]; // IMAD.X R5, RZ, RZ, R5, P0
        words[4] = [0x0000_0004_0000_7357, 0x0001_e400_0000_0000]; // BMOV.64 ATEXIT_PC, R4
        words[12] = [0x0000_0000_0000_7957, 0x000f_e200_0000_0000]; // BMOV.64 ATEXIT_PC, 0
        words[13] = [0x0000_0000_0000_794d, 0x000f_e200_0380_0000]; // EXIT

        let handler = Handler::find(&MemoryCode(words.clone()))
            .unwrap()
            .expect("IMAD.X prologue must be recognized");
        assert_eq!(handler.start, 0xc0);
        assert_eq!(handler.install, 0x40);
        assert_eq!(handler.clear, 0xc0);
        assert_eq!(handler.exit, 0xd0);

        // Same prologue using carry predicate P1 instead of P0.
        words[2][1] = 0x000f_ca00_07f1_e0ff | (1 << (81 - 64));
        words[3][1] = 0x000f_c800_000e_0405 | (1 << (87 - 64));
        let handler_p1 = Handler::find(&MemoryCode(words.clone()))
            .unwrap()
            .expect("P1 carry predicate must be recognized");
        assert_eq!(handler_p1.start, 0xc0);

        // Leading LEPC without BMOV.64 ATEXIT_PC at instruction 4 is not an at-exit prologue.
        words[4] = [0x0000_0000_0000_7918, 0x000f_e200_0000_0000];
        assert!(Handler::find(&MemoryCode(words)).unwrap().is_none());
    }
}
