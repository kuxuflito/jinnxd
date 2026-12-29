use super::*;
#[inline(never)]
extern "sysv64" fn system_v<const OP: u8, const DOUBLE: bool, const STANDARD: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::system_v::<OP, DOUBLE, STANDARD>(context, n, m, a))
}
#[inline(never)]
extern "win64" fn windows<const OP: u8, const DOUBLE: bool, const STANDARD: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::windows::<OP, DOUBLE, STANDARD>(context, n, m, a))
}
fn address<const OP: u8>(double: bool, standard: bool, abi: Abi) -> Address {
    macro_rules! selected {
        ($double:literal, $standard:literal) => {
            match abi {
                Abi::SystemV => system_v::<OP, $double, $standard> as *const () as usize,
                Abi::Windows => windows::<OP, $double, $standard> as *const () as usize,
            }
        };
    }
    let value = match (double, standard) {
        (false, false) => selected!(false, false),
        (false, true) => selected!(false, true),
        (true, false) => selected!(true, false),
        (true, true) => selected!(true, true),
    };
    Address::new(
        value,
        Symbol::Floating {
            operation: OP,
            double,
            standard,
        },
    )
}
operation_kinds!(define_symbol_address);
