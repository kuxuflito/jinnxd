use super::{Floating, GuestState, SemanticFault, View, format::Format, half, software};
use crate::x86_64::fp_environment::Arithmetic;

fn add(
    instruction: Floating,
    state: &mut GuestState,
    a: u64,
    b: u64,
) -> Result<u64, SemanticFault> {
    if instruction.format == Format::Half {
        return half::arithmetic(state, Arithmetic::Add, a, b);
    }
    software::arithmetic(
        state,
        instruction.double(),
        Arithmetic::Add,
        a,
        b,
        matches!(instruction.view, View::A32Vector { .. }),
    )
}

pub(super) fn execute(instruction: Floating, state: &mut GuestState) -> Result<(), SemanticFault> {
    let n = instruction.read(state, instruction.rn);
    let m = instruction.read(state, instruction.rm);
    let bits = instruction.format.bits();
    let mask = u64::MAX >> (64 - bits);
    let extract =
        |value: [u64; 2], lane: usize| (value[lane * bits / 64] >> (lane * bits % 64)) & mask;
    let mut result = [0; 2];
    if matches!(instruction.view, View::A64 { scalar: true, .. }) {
        result[0] = add(instruction, state, extract(n, 0), extract(n, 1))?;
    } else {
        let count = match instruction.view {
            View::A64 { quad, .. } | View::A32Vector { quad } => {
                if quad {
                    128 / bits
                } else {
                    64 / bits
                }
            }
            View::A32Scalar => unreachable!("pairwise addition has no A32 scalar factory"),
        };
        let pairs = count / 2;
        for (source, first_destination) in [(n, 0), (m, pairs)] {
            for pair in 0..pairs {
                let value = add(
                    instruction,
                    state,
                    extract(source, pair * 2),
                    extract(source, pair * 2 + 1),
                )?;
                let destination = first_destination + pair;
                result[destination * bits / 64] |= (value & mask) << (destination * bits % 64);
            }
        }
    }
    instruction.write_result(state, result);
    Ok(())
}
