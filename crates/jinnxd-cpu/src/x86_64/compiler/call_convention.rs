//! Common context and register-passing entries for address-table targets.
use super::{frame, unwind};
use crate::x86_64::compiler::encoding::{self, Size};
use crate::{
    a64::A64State,
    x86_64::{Abi, CompileError, NativeAssembler},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
use std::{
    mem::offset_of,
    sync::{LazyLock, OnceLock},
};

const HOST_REGISTERS: [u8; 8] = [3, 5, 12, 13, 14, 15, 6, 8];
const DEFAULT_RANKING: [u8; 8] = [0, 30, 31, 8, 19, 20, 9, 29];
const CALLEE_SAVED: u32 = (1 << 3) | (1 << 5) | (15 << 12);

pub(super) struct Convention {
    enabled: bool,
    guest: Vec<u8>,
    explicit_set: bool,
    entry_offset: OnceLock<usize>,
}
impl Convention {
    fn parse(enabled: bool, set: Option<&str>, count: Option<&str>) -> Result<Self, String> {
        let ranking = match set.filter(|value| !value.is_empty()) {
            None => DEFAULT_RANKING.to_vec(),
            Some(value) => value
                .split(',')
                .map(|name| {
                    let name = name.trim().to_ascii_uppercase();
                    if name == "SP" {
                        return Ok(31);
                    }
                    name.strip_prefix('X')
                        .and_then(|number| number.trim().parse::<i32>().ok())
                        .filter(|register| (0..=30).contains(register))
                        .map(|register| register as u8)
                        .ok_or_else(|| format!("invalid pinned register {name}"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if ranking.len() > HOST_REGISTERS.len() {
            return Err("at most eight guest registers can be pinned".into());
        }
        let count = if !enabled {
            0
        } else if let Some(count) = count {
            count
                .trim()
                .parse::<i32>()
                .ok()
                .and_then(|count| usize::try_from(count).ok())
                .ok_or("invalid pinned-register count")?
        } else if set.is_some() {
            ranking.len()
        } else {
            0
        };
        if count > ranking.len() {
            return Err("pinned-register count exceeds its register set".into());
        }
        Ok(Self {
            enabled,
            guest: ranking[..count].to_vec(),
            explicit_set: set.is_some(),
            entry_offset: OnceLock::new(),
        })
    }
    pub(super) fn enabled(&self, abi: Abi) -> bool {
        self.enabled && matches!(abi, Abi::SystemV)
    }
    pub(super) fn poll_stub(&self, abi: Abi) -> bool {
        self.enabled(abi) && *POLL_STUB
    }
    pub(super) fn entry_offset(&self) -> usize {
        *self.entry_offset.get_or_init(|| {
            self.wrapper()
                .expect("native convention wrapper")
                .fast_offset
        })
    }
    pub(super) fn pinned(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        self.guest.iter().copied().zip(HOST_REGISTERS)
    }
    pub(super) fn pinned_homes(&self) -> impl Iterator<Item = (i32, u8)> + '_ {
        self.pinned().map(|(guest, host)| {
            let offset = if guest == 31 {
                crate::x86_64::compiler::layout::registers(offset_of!(A64State, sp))
            } else {
                crate::x86_64::compiler::layout::registers(offset_of!(A64State, x))
                    + i32::from(guest) * 8
            };
            (offset, host)
        })
    }
    pub(super) fn identity(&self) -> u32 {
        if !self.enabled {
            return 0;
        }
        let set = if self.explicit_set {
            1000 + self.guest.iter().fold(0u32, |hash, register| {
                hash.wrapping_mul(33).wrapping_add(u32::from(*register) + 1)
            }) % 9000
        } else {
            0
        };
        2_000_000 + 10_000 * self.guest.len() as u32 + set
    }
    pub(super) fn reserved(&self) -> u32 {
        self.pinned()
            .fold(1 << 7, |mask, (_, host)| mask | (1 << host))
    }
    pub(super) fn transfer_pinned(&self, asm: &mut NativeAssembler, store: bool) {
        if self.guest.is_empty() {
            return;
        }
        for (guest, host) in self.pinned() {
            let offset = super::layout::registers(if guest == 31 {
                offset_of!(A64State, sp)
            } else {
                offset_of!(A64State, x) + usize::from(guest) * 8
            });
            if store {
                encoding::store(asm, Size::Qword, encoding::RDI, offset, host);
            } else {
                encoding::load(asm, Size::Qword, host, encoding::RDI, offset);
            }
        }
    }
    /// Offset zero owns System V's nonvolatile saves; the fast entry preserves
    /// RDI and carries pinned homes while every other allocation is caller-saved.
    pub(super) fn wrapper(&self) -> Result<Prefix, CompileError> {
        let mut asm = NativeAssembler::new(0);
        let body = asm.new_dynamic_label();
        let frame = 56;
        frame::allocate(&mut asm, frame);
        let saves = frame::save(&mut asm, Abi::SystemV, 0, CALLEE_SAVED);
        self.transfer_pinned(&mut asm, false);
        dynasm!(asm; .arch x64; call =>body);
        self.transfer_pinned(&mut asm, true);
        frame::restore(&mut asm, Abi::SystemV, 0, CALLEE_SAVED);
        dynasm!(asm; .arch x64; add rsp, DWORD frame as i32);
        let restored = asm.offset().0;
        dynasm!(asm; .arch x64; ret);
        let end = asm.offset().0;
        while !asm.offset().0.is_multiple_of(16) {
            dynasm!(asm; .arch x64; nop);
        }
        dynasm!(asm; .arch x64; =>body);
        let body_offset = asm.offset().0;
        Ok(Prefix {
            bytes: asm.finalize().map_err(CompileError::Assembly)?,
            fast_offset: body_offset,
            body_offset,
            offset: 0,
            length: end,
            frame,
            saves,
            epilogue: unwind::Epilogue { restored, end },
        })
    }
    /// Ordinary targets expose the same fast offset. Their adapter publishes
    /// pinned homes before the context-ABI call and reloads them after return.
    pub(super) fn adapter(&self) -> Result<Prefix, CompileError> {
        let fast_offset = self.entry_offset();
        let mut asm = NativeAssembler::new(0);
        let body = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; jmp =>body);
        while asm.offset().0 < fast_offset {
            dynasm!(asm; .arch x64; nop);
        }
        let start = asm.offset().0;
        frame::allocate(&mut asm, 8);
        dynasm!(asm; .arch x64; mov [rsp], rdi);
        let saves = vec![frame::Save {
            register: 7,
            vector: false,
            offset: 0,
            end: asm.offset().0 - start,
        }];
        self.transfer_pinned(&mut asm, true);
        dynasm!(asm; .arch x64; call =>body; mov rdi, [rsp]);
        self.transfer_pinned(&mut asm, false);
        dynasm!(asm; .arch x64; add rsp, DWORD 8);
        let restored = asm.offset().0;
        dynasm!(asm; .arch x64; ret);
        let end = asm.offset().0;
        while !asm.offset().0.is_multiple_of(16) {
            dynasm!(asm; .arch x64; nop);
        }
        dynasm!(asm; .arch x64; =>body);
        let body_offset = asm.offset().0;
        Ok(Prefix {
            bytes: asm.finalize().map_err(CompileError::Assembly)?,
            fast_offset,
            body_offset,
            offset: start,
            length: end - start,
            frame: 8,
            saves,
            epilogue: unwind::Epilogue {
                restored: restored - start,
                end: end - start,
            },
        })
    }
}

pub(super) static CONVENTION: LazyLock<Convention> = LazyLock::new(|| {
    let enabled = cfg!(target_os = "linux")
        && std::env::var("JINNXD_CPU_REG_PASSING").as_deref() != Ok("0")
        && std::env::var("JINNXD_CPU_SSA_REGION").as_deref() != Ok("0");
    Convention::parse(
        enabled,
        std::env::var("JINNXD_CPU_REG_PASSING_SET").ok().as_deref(),
        std::env::var("JINNXD_CPU_REG_PASSING_COUNT")
            .ok()
            .as_deref(),
    )
    .expect("invalid register-passing configuration")
});
static POLL_STUB: LazyLock<bool> =
    LazyLock::new(|| std::env::var("JINNXD_CPU_POLL_STUB").as_deref() != Ok("0"));

pub(super) struct Prefix {
    pub bytes: Vec<u8>,
    pub fast_offset: usize,
    pub body_offset: usize,
    pub offset: usize,
    pub length: usize,
    pub frame: u32,
    pub saves: Vec<frame::Save>,
    pub epilogue: unwind::Epilogue,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_fast_convention_has_no_pinned_homes() {
        let convention = Convention::parse(true, None, None).unwrap();
        assert_eq!(convention.pinned().count(), 0);
        assert_eq!(convention.identity(), 2_000_000);
        assert_eq!(convention.reserved(), 1 << 7);
        assert!(!convention.enabled(Abi::Windows));
    }
    #[test]
    fn explicit_register_sets_define_order_and_cache_identity() {
        let convention = Convention::parse(true, Some("SP, x29, X19"), None).unwrap();
        assert_eq!(
            convention.pinned().collect::<Vec<_>>(),
            [(31, 3), (29, 5), (19, 12)]
        );
        assert_eq!(
            convention.identity(),
            2_030_000 + 1000 + ((32 * 33 + 30) * 33 + 20) % 9000
        );
        assert!(Convention::parse(true, Some("X31"), None).is_err());
        assert!(Convention::parse(true, Some("X0"), Some("2")).is_err());
        assert_eq!(
            Convention::parse(true, Some(" X+1, SP "), Some(" +2 "))
                .unwrap()
                .pinned()
                .collect::<Vec<_>>(),
            [(1, 3), (31, 5)]
        );
    }
    #[test]
    fn wrappers_and_adapters_share_the_actual_aligned_fast_entry() {
        for count in [0, 3, 8] {
            let convention = Convention::parse(true, None, Some(&count.to_string())).unwrap();
            let wrapper = convention.wrapper().unwrap();
            let adapter = convention.adapter().unwrap();
            assert_eq!(wrapper.fast_offset, adapter.fast_offset);
            assert_eq!(wrapper.fast_offset % 16, 0);
            assert_eq!(wrapper.body_offset, wrapper.fast_offset);
            assert!(adapter.body_offset > adapter.fast_offset);
            assert_eq!(wrapper.saves.len(), 6);
            assert_eq!(adapter.saves.len(), 1);
        }
    }
}
