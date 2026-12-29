//! Derived prescan classifications; diagnostics never affect proof admission.
use super::{Proof, Violation, probe};
use jinnxd_memory::GuestMemory;
use std::{collections::HashMap, io::Write};
fn name(memory: &dyn GuestMemory, pc: u64) -> &'static str {
    if pc & 3 != 0 || !probe::mapped(memory, pc) {
        return "unmapped";
    }
    probe::word(memory, pc)
        .and_then(|word| crate::guest::instruction_name(crate::guest::ExecutionMode::A64, word))
        .unwrap_or("undefined")
}
fn callee(memory: &dyn GuestMemory, site: u64) -> Option<u64> {
    if site & 3 != 0 || !probe::mapped(memory, site) {
        return None;
    }
    match probe::kind(site, probe::word(memory, site)?) {
        probe::Kind::Call(Some(target)) => Some(target),
        _ => None,
    }
}
impl Proof {
    pub(super) fn log_sites(
        &self,
        memory: &dyn GuestMemory,
        resolved: &[Violation],
        assumed: &[Violation],
    ) {
        if !log::log_enabled!(target: "Cpu", log::Level::Info) {
            return;
        }
        for v in resolved {
            if v.kind.starts_with("return site")
                && v.start >= 4
                && let Some(target) = callee(memory, v.start - 4)
            {
                log::info!(target: "Cpu", "Call-boundary flags: flag-live return site {:#x}: reader {} at {:#x} after BL at {:#x} to {target:#x} (callee begins with {}); kept synchronized.", v.start, name(memory, v.reader), v.reader, v.start - 4, name(memory, target));
            }
        }
        self.log_assumed(memory, assumed);
    }
    pub(super) fn log_assumed(&self, memory: &dyn GuestMemory, assumed: &[Violation]) {
        if !log::log_enabled!(target: "Cpu", log::Level::Info) {
            return;
        }
        for v in assumed {
            let detail = callee(memory, v.site).map_or_else(String::new, |target| {
                format!(
                    "; BL to {target:#x} (callee begins with {})",
                    name(memory, target)
                )
            });
            log::info!(target: "Cpu", "Call-boundary flags: unresolved {} at {:#x} (reader {:#x}); assumed dead by the calling convention, call site {:#x} kept synchronized{detail}.", v.kind, v.start, v.reader, v.site);
        }
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "the diagnostic record combines source labels and four distinct finding categories"
    )]
    pub(super) fn dump_sites(
        &self,
        memory: &dyn GuestMemory,
        sources: &HashMap<u64, &'static str>,
        incremental: bool,
        resolved: &[Violation],
        assumed: &[Violation],
        violations: &[Violation],
        address_taken: &[Violation],
    ) {
        static PATH: std::sync::LazyLock<Option<std::ffi::OsString>> =
            std::sync::LazyLock::new(|| {
                std::env::var_os("JINNXD_CPU_CALL_FLAGS_DIAG").filter(|path| !path.is_empty())
            });
        let Some(path) = &*PATH else {
            return;
        };
        // Diagnostic reads and file failures cannot change arming or execution.
        drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> std::io::Result<()> {
                let mut writer = std::io::BufWriter::new(
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)?,
                );
                let mut stale: Vec<_> = self
                    .stale_indirect
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(&pc, &ip)| (pc, ip))
                    .collect();
                stale.sort_unstable();
                writeln!(
                    writer,
                    "# {} prescan hard={} resolved={} address-taken={} stale-br={} (x16/x17={})",
                    if incremental {
                        "incremental"
                    } else {
                        "startup"
                    },
                    assumed.len() + violations.len(),
                    resolved.len(),
                    address_taken.len(),
                    stale.len(),
                    stale.iter().filter(|(_, ip)| *ip).count()
                )?;
                for (prefix, findings) in [
                    ("resolved ", resolved),
                    ("assumed dead ", assumed),
                    ("", violations),
                    ("", address_taken),
                ] {
                    for v in findings {
                        let mut detail = format!(
                            "reader={} before={}",
                            name(memory, v.reader),
                            name(memory, v.start.wrapping_sub(4))
                        );
                        if v.kind.contains("return site") {
                            if let Some(target) = callee(memory, v.start.wrapping_sub(4)) {
                                detail.push_str(&format!(
                                    " callee={target:x} callee-first={}",
                                    name(memory, target)
                                ));
                            }
                        } else if let Some(source) = sources.get(&v.start) {
                            detail.push_str(&format!(" source={source}"));
                        }
                        writeln!(
                            writer,
                            "{prefix}{}\t{:x}\t{:x}\t{detail}",
                            v.kind, v.start, v.reader
                        )?;
                    }
                }
                for (pc, ip) in stale {
                    let register = probe::word(memory, pc).map(|word| word >> 5 & 31);
                    let definition = (4..=32)
                        .step_by(4)
                        .filter_map(|back| pc.checked_sub(back))
                        .find(|&before| {
                            probe::word(memory, before).is_some_and(|word| {
                                Some(word & 31) == register
                                    && !(word & 0x0a00_0000 == 0x0800_0000 && word >> 22 & 1 == 0)
                            })
                        })
                        .map_or("none", |before| name(memory, before));
                    writeln!(
                        writer,
                        "stale br\t{pc:x}\t{}\tdef={definition}",
                        if ip { "ip" } else { "other" }
                    )?;
                }
                writer.flush()
            },
        )));
    }
}
