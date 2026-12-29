//! Native SSA compilation. Decoded guest operands remain the admission boundary.
mod a32;
mod artifact;
mod atomic;
mod atomic_rmw;
mod backend;
mod call_convention;
mod capture;
mod crc;
mod crypto;
mod crypto_call;
mod dsp32;
pub(super) mod encoding;
mod flags;
mod floating;
mod fp_allocated;
mod fp_helpers;
mod fp_math;
pub(in crate::x86_64) mod fp_mode;
mod frame;
mod graph;
pub(crate) mod host_call;
pub(crate) use graph::ir::Debugging;
mod integer_conversion;
mod ir;
pub(super) mod layout;
pub(crate) mod link;
mod lower;
mod memory;
mod memory32;
mod movement;
mod multiply32;
mod native;
mod optimize;
mod packed;
mod permutation;
mod provider;
pub(crate) use provider::cache_target_compatibility;
mod scalar_backend;
#[cfg(test)]
#[path = "../../../tests/support/simd_corrections.rs"]
mod simd_corrections;
mod simd_features;
mod simd_lane;
mod simd_shift;
mod simd_table;
mod stack_guard;
mod system;
#[cfg(test)]
use crate::guest::GuestState;
#[cfg(test)]
mod tests_a32;
#[cfg(test)]
mod tests_a32_simd;
#[cfg(test)]
mod tests_atomic;
#[cfg(test)]
mod tests_atomic_rmw;
#[cfg(test)]
mod tests_conversions;
#[cfg(test)]
mod tests_crypto;
#[cfg(test)]
mod tests_estimates;
#[cfg(test)]
mod tests_floating;
#[cfg(test)]
mod tests_fp16;
#[cfg(test)]
mod tests_fp_architecture;
#[cfg(test)]
mod tests_high_narrow;
#[cfg(test)]
mod tests_integer_conversions;
#[cfg(test)]
mod tests_link;
#[cfg(test)]
mod tests_memory;
#[cfg(test)]
mod tests_memory_continuation;
#[cfg(test)]
mod tests_memory_tag;
#[cfg(test)]
mod tests_movement;
#[cfg(test)]
mod tests_narrowing;
#[cfg(test)]
mod tests_pair_add;
#[cfg(test)]
mod tests_permutation;
#[cfg(test)]
mod tests_pointer_auth;
#[cfg(test)]
mod tests_polynomial;
#[cfg(test)]
mod tests_programs;
#[cfg(test)]
mod tests_reference;
#[cfg(test)]
mod tests_saturation;
#[cfg(test)]
mod tests_shifts;
#[cfg(test)]
mod tests_simd_ssa;
#[cfg(test)]
mod tests_system;
#[cfg(test)]
mod tests_system_cache;
#[cfg(test)]
mod tests_system_live;
#[cfg(test)]
mod tests_vector_integer;
#[cfg(test)]
mod tests_widening;
pub(super) mod unwind;
#[cfg(all(test, target_os = "linux"))]
pub(crate) use unwind::callback_fixture::Counter as StackWalkingCounter;
mod vector_integer;
mod vector_memory;
mod vector_memory32;
mod width_conversion;

use super::{Abi, CompileError};
#[cfg(test)]
use crate::{
    a64::A64State,
    guest::{DecodedInstruction, ExecutionMode},
};
pub(crate) use capture::DecodedGraph;
pub use graph::{CompiledGraph, GraphFault, GraphRun};
pub use provider::{OptimizingProvider, host_features, host_platform};
use regalloc2::{MachineEnv, PReg, PRegSet, RegClass};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Optimization {
    Baseline,
    Optimized,
}

fn environment(abi: Abi) -> MachineEnv {
    let volatile = match abi {
        Abi::SystemV => vec![0, 1, 2, 6, 7, 8, 9, 10, 11],
        Abi::Windows => vec![0, 1, 2, 8, 9, 10, 11],
    };
    let nonvolatile = match abi {
        Abi::SystemV => vec![3, 5, 12, 13, 14, 15],
        Abi::Windows => vec![3, 5, 6, 7, 12, 13, 14, 15],
    };
    let vector_volatile = if matches!(abi, Abi::Windows) { 6 } else { 16 };
    MachineEnv {
        preferred_regs_by_class: [
            volatile
                .into_iter()
                .map(|r| PReg::new(r, RegClass::Int))
                .collect(),
            (0..vector_volatile)
                .map(|r| PReg::new(r, RegClass::Float))
                .collect(),
            PRegSet::empty(),
        ],
        non_preferred_regs_by_class: [
            nonvolatile
                .into_iter()
                .map(|r| PReg::new(r, RegClass::Int))
                .collect(),
            (vector_volatile..16)
                .map(|r| PReg::new(r, RegClass::Float))
                .collect(),
            PRegSet::empty(),
        ],
        scratch_by_class: [None; 3],
        fixed_stack_slots: vec![],
    }
}

#[cfg(test)]
mod tests_fp_strategy;

#[cfg(test)]
mod tests_a32_fp;

#[cfg(test)]
mod tests_helpers;

/// LAHF/SAHF capability required by packed call-boundary flag emission.
pub(crate) fn packed_nzcv_supported() -> bool {
    flags::enabled()
}
