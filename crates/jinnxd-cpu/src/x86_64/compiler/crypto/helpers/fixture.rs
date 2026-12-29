use super::*;
macro_rules! wrapper {
    ($s:ident,$w:ident) => {
        #[inline(never)]
        extern "sysv64" fn $s(context: crate::x86_64::compiler::link::CodeContext, registers: u64) {
            crate::x86_64::compiler::tests_helpers::inspect();
            super::$s(context, registers);
            std::hint::black_box(());
        }
        #[inline(never)]
        extern "win64" fn $w(context: crate::x86_64::compiler::link::CodeContext, registers: u64) {
            crate::x86_64::compiler::tests_helpers::inspect();
            super::$w(context, registers);
            std::hint::black_box(());
        }
    };
}
macro_rules! define_fixtures {
    ($($kind:literal => $system:ident, $windows:ident;)*) => {
        $(wrapper!($system, $windows);)*
        define_addresses!($($kind => $system, $windows;)*);
    };
}
helper_kinds!(define_fixtures);
