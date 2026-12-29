use super::*;

#[inline(never)]
extern "sysv64" fn system_v(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::system_v(context, n, m, a))
}
#[inline(never)]
extern "win64" fn windows(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::windows(context, n, m, a))
}
pub(in crate::x86_64::compiler) fn symbol_address(abi: Abi) -> usize {
    match abi {
        Abi::SystemV => system_v as *const () as usize,
        Abi::Windows => windows as *const () as usize,
    }
}
