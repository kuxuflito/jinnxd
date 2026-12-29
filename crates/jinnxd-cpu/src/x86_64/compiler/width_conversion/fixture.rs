use super::*;
#[inline(never)]
extern "sysv64" fn system_v<const SOURCE: u8, const DESTINATION: u8, const A32: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::system_v::<SOURCE, DESTINATION, A32>(
        context, n, m, a,
    ))
}
#[inline(never)]
extern "win64" fn windows<const SOURCE: u8, const DESTINATION: u8, const A32: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    crate::x86_64::compiler::tests_helpers::inspect();
    std::hint::black_box(super::windows::<SOURCE, DESTINATION, A32>(context, n, m, a))
}
pub(in crate::x86_64::compiler) fn symbol_address(
    source: u8,
    destination: u8,
    a32: bool,
    abi: Abi,
) -> usize {
    fn address<const SOURCE: u8, const DESTINATION: u8>(a32: bool, abi: Abi) -> usize {
        match (abi, a32) {
            (Abi::SystemV, false) => system_v::<SOURCE, DESTINATION, false> as *const () as usize,
            (Abi::SystemV, true) => system_v::<SOURCE, DESTINATION, true> as *const () as usize,
            (Abi::Windows, false) => windows::<SOURCE, DESTINATION, false> as *const () as usize,
            (Abi::Windows, true) => windows::<SOURCE, DESTINATION, true> as *const () as usize,
        }
    }
    conversion_address!(address, source, destination, a32, abi)
}
