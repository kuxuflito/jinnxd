use crate::ir::{Builder, Opcode, Value};

/// Decompose each Boolean variable into its false and true cofactors.
/// Truth bits use A:B:C as their three-bit index, independently for each bit
/// in the source words. Equal cofactors and constant branches need no mux.
pub(crate) fn truth_table(builder: &mut Builder, sources: [Value; 3], table: u8) -> Value {
    cofactors(builder, &sources, table)
}

fn cofactors(builder: &mut Builder, variables: &[Value], table: u8) -> Value {
    let Some((&variable, remaining)) = variables.split_first() else {
        return Value::Constant(if table & 1 != 0 { u32::MAX } else { 0 });
    };
    let half_bits = 1 << remaining.len();
    let mask = (1u16 << half_bits) - 1;
    let low_table = (u16::from(table) & mask) as u8;
    let high_table = table >> half_bits;
    let low = cofactors(builder, remaining, low_table);
    if low_table == high_table || variable == Value::Constant(0) {
        return low;
    }
    let high = cofactors(builder, remaining, high_table);
    if variable == Value::Constant(u32::MAX) {
        return high;
    }
    if low == high {
        return low;
    }
    match (low, high) {
        (Value::Constant(0), Value::Constant(u32::MAX)) => variable,
        (Value::Constant(u32::MAX), Value::Constant(0)) => {
            builder.unary(Opcode::BitwiseNot, variable)
        }
        (Value::Constant(0), _) => builder.binary(Opcode::BitwiseAnd, variable, high),
        (_, Value::Constant(0)) => {
            let inverse = builder.unary(Opcode::BitwiseNot, variable);
            builder.binary(Opcode::BitwiseAnd, inverse, low)
        }
        (Value::Constant(u32::MAX), _) => {
            let inverse = builder.unary(Opcode::BitwiseNot, variable);
            builder.binary(Opcode::BitwiseOr, inverse, high)
        }
        (_, Value::Constant(u32::MAX)) => builder.binary(Opcode::BitwiseOr, variable, low),
        _ => {
            let positive = builder.binary(Opcode::BitwiseAnd, variable, high);
            let inverse = builder.unary(Opcode::BitwiseNot, variable);
            let negative = builder.binary(Opcode::BitwiseAnd, inverse, low);
            builder.binary(Opcode::BitwiseOr, positive, negative)
        }
    }
}
