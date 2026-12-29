//! Translation-time experiment checks and full-sync runtime audit checks.
use super::{
    Configuration, Proof, Violation,
    probe::{self, Kind, Mode, Result},
};
use jinnxd_memory::GuestMemory;
impl Proof {
    /// Check only calls decoded in this unit. A live unit entry is permitted:
    /// jumps always synchronize; the caller checks entries reached by calls.
    pub fn check_unit(
        &self,
        memory: &dyn GuestMemory,
        instructions: impl IntoIterator<Item = (u64, u32)>,
    ) -> (bool, bool) {
        if self.configuration() != Configuration::Unchecked || !self.active() {
            return (false, false);
        }
        let mut disabled = false;
        let mut frontiers = indexmap::IndexMap::new();
        for (pc, word) in instructions {
            let Kind::Call(target) = probe::kind(pc, word) else {
                continue;
            };
            if let Some(target) = target
                && let Some(violation) =
                    self.check(memory, "call target", target, Mode::Lenient, &mut frontiers)
            {
                disabled |= self.disable(violation);
            }
            if let Some(violation) = self.check(
                memory,
                "return site",
                pc.wrapping_add(4),
                Mode::Lenient,
                &mut frontiers,
            ) {
                disabled |= self.disable(violation);
            }
        }
        (self.active(), disabled)
    }
    /// Audit the actual target on every transfer. Audit owners retain all flag
    /// stores and loads, including suspended generated caller frames.
    pub fn check_transfer(
        &self,
        memory: &dyn GuestMemory,
        target: u64,
        site: u64,
        returns: bool,
    ) -> bool {
        if self.configuration() != Configuration::Audit || !self.active() || returns && target == 0
        {
            return false;
        }
        // Guest managers can reject a diagnostic read. An audit failure must
        // disable the audit without propagating a Rust panic across native code.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.probe(memory, target, Mode::Observers, &mut Vec::new())
        }))
        .unwrap_or(Result::Undetermined(target));
        let (reader, undetermined) = match result {
            Result::Dead => return false,
            Result::Live(reader) => (reader, false),
            Result::Undetermined(reader) => (reader, true),
        };
        let kind = if returns {
            "runtime return target"
        } else {
            "runtime call target"
        };
        self.disable(Violation {
            kind: if undetermined {
                format!("{kind} (undetermined)")
            } else {
                kind.into()
            },
            start: target,
            reader,
            site,
        })
    }
}
