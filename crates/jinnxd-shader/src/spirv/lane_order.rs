//! The order in which a compute workgroup's invocations fill guest warps.
//!
//! The console fills warps in the order of the local invocation index, and guest programs rely
//! on it: a shuffle to the next lane reads the next pixel of a row. A warp is part of a host
//! subgroup, and Vulkan states no relationship between an invocation's place in its subgroup
//! and its local index.
//!
//! ANV runs the invocations of programs with images or textures down columns, and in index
//! order under the `DerivativeGroupLinearKHR` execution mode. The mode's contract covers groups
//! of four only: each four invocations with consecutive indices from a multiple of four are four
//! consecutive lanes. The order of the groups is ANV's choice.
use crate::{HostCapabilities, ssa::SsaGraph};
use rspirv::{dr::Builder, spirv as spv};

/// Invocations of a linear derivative group, which must divide the workgroup.
const GROUP: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LaneOrder {
    /// The driver's own order: it is the index order, or no result depends on it.
    Driver,
    /// The program declares linear derivative groups.
    Linear,
    /// Results can depend on the order, but the workgroup's size allows no linear groups.
    Unavailable,
}

impl LaneOrder {
    pub(super) fn of<'a>(
        graphs: impl Iterator<Item = &'a SsaGraph>,
        host: &HostCapabilities,
        local_size: [u32; 3],
    ) -> Self {
        // Rows and columns run in the same order where either has one invocation.
        let one_order = local_size[0] == 1 || local_size[1] == 1;
        if !host.linear_compute_lanes || one_order || !depends_on_lanes(graphs) {
            Self::Driver
        } else if local_size.iter().product::<u32>().is_multiple_of(GROUP) {
            Self::Linear
        } else {
            Self::Unavailable
        }
    }

    pub(super) fn warning(self, local_size: [u32; 3]) -> Option<String> {
        (self == Self::Unavailable).then(|| {
            format!(
                "Warp lanes may be out of order: workgroup size {local_size:?} is not a multiple of {GROUP}."
            )
        })
    }

    pub(super) fn declare(self, builder: &mut Builder, entry: u32) {
        if self == Self::Linear {
            builder.capability(spv::Capability::ComputeDerivativeGroupLinearKHR);
            builder.extension("SPV_KHR_compute_shader_derivatives");
            builder.execution_mode(entry, spv::ExecutionMode::DerivativeGroupLinearKHR, []);
        }
    }
}

/// Whether a result can depend on which invocations share a warp or on their lanes in it.
fn depends_on_lanes<'a>(graphs: impl Iterator<Item = &'a SsaGraph>) -> bool {
    graphs
        .flat_map(|graph| &graph.graph.blocks)
        .flat_map(|block| &block.operations)
        .any(|operation| operation.opcode.warp_use().is_some())
}
