#![expect(
    dead_code,
    reason = "memory tests reject whole syscalls; kernel fault tests filter by pointer"
)]

//! A child-thread-only seccomp filter for native failure-policy tests.
//! No production hook or external process is modified.

#[repr(C)]
#[derive(Clone, Copy)]
struct Filter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}
#[repr(C)]
struct Program {
    len: u16,
    filter: *const Filter,
}

unsafe extern "C" {
    fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int;
}

pub fn install(syscall: u32, only_fixed_mmap: bool) {
    // x86-64 seccomp_data: syscall nr at 0, mmap flags (argument 3) at 40.
    // BPF return ERRNO|ENOMEM rejects the syscall before the kernel runs it.
    let mut filters = vec![Filter {
        code: 0x20,
        jt: 0,
        jf: 0,
        k: 0,
    }];
    filters.push(Filter {
        code: 0x15,
        jt: 0,
        jf: if only_fixed_mmap { 3 } else { 1 },
        k: syscall,
    });
    if only_fixed_mmap {
        filters.push(Filter {
            code: 0x20,
            jt: 0,
            jf: 0,
            k: 40,
        });
        filters.push(Filter {
            code: 0x45,
            jt: 0,
            jf: 1,
            k: 0x10,
        });
    }
    filters.push(Filter {
        code: 0x06,
        jt: 0,
        jf: 0,
        k: 0x0005_0000 | 12,
    });
    filters.push(Filter {
        code: 0x06,
        jt: 0,
        jf: 0,
        k: 0x7fff_0000,
    });
    let program = Program {
        len: filters.len() as u16,
        filter: filters.as_ptr(),
    };
    // SAFETY: valid variadic prctl ABI; kernel copies the filter synchronously.
    // Only the disposable test thread acquires no-new-privs and this filter.
    assert_eq!(unsafe { prctl(38, 1_usize, 0_usize, 0_usize, 0_usize) }, 0);
    assert_eq!(
        unsafe { prctl(22, 2_usize, &program as *const Program, 0_usize, 0_usize) },
        0
    );
}

/// Rejects one syscall only when argument zero is the selected 64-bit pointer.
pub fn install_first_argument(syscall: u32, pointer: usize) {
    let filters = [
        Filter {
            code: 0x20,
            jt: 0,
            jf: 0,
            k: 0,
        },
        Filter {
            code: 0x15,
            jt: 0,
            jf: 5,
            k: syscall,
        },
        Filter {
            code: 0x20,
            jt: 0,
            jf: 0,
            k: 16,
        },
        Filter {
            code: 0x15,
            jt: 0,
            jf: 3,
            k: pointer as u32,
        },
        Filter {
            code: 0x20,
            jt: 0,
            jf: 0,
            k: 20,
        },
        Filter {
            code: 0x15,
            jt: 0,
            jf: 1,
            k: (pointer >> 32) as u32,
        },
        Filter {
            code: 0x06,
            jt: 0,
            jf: 0,
            k: 0x0005_0000 | 12,
        },
        Filter {
            code: 0x06,
            jt: 0,
            jf: 0,
            k: 0x7fff_0000,
        },
    ];
    let program = Program {
        len: filters.len() as u16,
        filter: filters.as_ptr(),
    };
    // SAFETY: valid prctl ABI and kernel-copied filter on the disposable child.
    assert_eq!(unsafe { prctl(38, 1_usize, 0_usize, 0_usize, 0_usize) }, 0);
    assert_eq!(
        unsafe { prctl(22, 2_usize, &program as *const Program, 0_usize, 0_usize) },
        0
    );
}
