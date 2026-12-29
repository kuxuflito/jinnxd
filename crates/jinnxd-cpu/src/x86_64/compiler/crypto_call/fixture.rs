use super::*;
macro_rules! wrapper {
    ($s:ident,$w:ident,($($arg:ident:$ty:ty),*)) => {
        #[inline(never)]
        extern "sysv64" fn $s($($arg:$ty),*) -> Vector {
            crate::x86_64::compiler::tests_helpers::inspect();
            std::hint::black_box(super::$s($($arg),*))
        }
        #[inline(never)]
        extern "win64" fn $w($($arg:$ty),*) -> Vector {
            crate::x86_64::compiler::tests_helpers::inspect();
            std::hint::black_box(super::$w($($arg),*))
        }
    }
}
macro_rules! define_fixtures {
    ($($kind:path => $system:ident, $windows:ident, ($($arg:ident: $ty:ty),*), $body:expr;)*) => {
        $(wrapper!($system, $windows, ($($arg: $ty),*));)*
        define_addresses!($($kind => $system, $windows, ($($arg: $ty),*), $body;)*);
    };
}
helper_kinds!(define_fixtures);
