use crate::ir::Builder;
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    match instruction.encoding {
        AtomCas | AtomsCas | B2r | Bpt | Cctl | Cctll | Cctlt | Cs2r | Getcrsptr | Getlmembase
        | Ide | Lepc | Pixld | R2b | Ram | Sam | Setcrsptr | Setlmembase | Stp | Txa | FchkR
        | FchkI | FchkC | PrmtR | PrmtI | PrmtC | PrmtRc | IdpR | IdpC | ImadspR | ImadspI
        | ImadspC | ImadspRc | Vabsdiff | Vabsdiff4 | Vadd | Vset | Vshl | Vshr => {
            builder.warnings.push(format!(
                "Shader instruction {:?} is not implemented.",
                instruction.encoding
            ));
        }
        // This proprietary instruction is omitted without a warning.
        Votevtg => {}
        _ => return false,
    }
    true
}
