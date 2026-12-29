//! Early fragment tests a fragment stage declares without the guest forcing them.
use super::*;
use crate::device_address::GlobalAddressUse;

/// Whether the fragment stage can run after the depth and stencil tests and the sample
/// counting instead of before them without a change to any result, so that it declares
/// `EarlyFragmentTests` and the host shades no fragment the tests reject.
///
/// Testing first has two consequences. Fragments the tests reject are not shaded, so the
/// stage may have no effect besides its outputs: it writes no guest memory, storage buffer or
/// image, and does not translate addresses through the tables, where an access that reaches
/// no copy records a fault in the status block. The tests also see the rasterized coverage
/// and depth instead of what shading leaves of them, so the stage may not discard (a guest
/// discard, the alpha test or the alpha to coverage dither), write the sample mask or the
/// depth, and the pipeline may not apply alpha to coverage.
pub(super) fn before_shading<'a>(
    definitions: GraphicsDefinitions<'_>,
    usage: &Usage,
    graphs: impl Iterator<Item = &'a SsaGraph> + Clone,
) -> bool {
    let records_faults = definitions.address_translation == crate::AddressTranslation::Tables
        && GlobalAddressUse::of(graphs.clone()) != GlobalAddressUse::None;
    usage.features & Usage::STORE == 0
        && !records_faults
        && !definitions.state.host_alpha_to_coverage()
        && !graphs
            .flat_map(|graph| &graph.graph.blocks)
            .any(changes_coverage_or_depth)
}

/// Whether the block discards its fragment or writes a built-in output, which in a fragment
/// stage is the depth or the sample mask.
fn changes_coverage_or_depth(block: &cfg::Block) -> bool {
    block.terminator == Terminator::Discard
        || block.operations.iter().any(|operation| {
            matches!(
                operation.opcode,
                Opcode::StoreAttribute {
                    attribute: Attribute::BuiltIn(_),
                    ..
                }
            )
        })
}
