use super::table::TEX_BINDLESS;
use super::{DecodedInstruction, InstructionName as N, Stage};
use crate::Usage;

/// Records the features and attributes a Maxwell instruction uses.
pub(super) fn record(usage: &mut Usage, op: DecodedInstruction, stage: Stage) {
    if op.properties & TEX_BINDLESS != 0 {
        usage.features |= Usage::BINDLESS;
    }
    usage.features |= match op.name {
        N::S2r
            if matches!(stage, Stage::Vertex | Stage::Geometry) && (op.word >> 20) as u8 == 29 =>
        {
            Usage::TOPOLOGY_CONSTANT
        }
        N::Shfl => Usage::SHUFFLE | Usage::SUBGROUP,
        N::Vote => Usage::SUBGROUP,
        N::Ldl | N::Stl => Usage::LOCAL_MEMORY,
        N::Atoms | N::AtomsCas | N::Lds | N::Sts => Usage::SHARED_MEMORY,
        N::Atom
        | N::AtomCas
        | N::Red
        | N::St
        | N::Stg
        | N::Suatom
        | N::SuatomB
        | N::SuatomB2
        | N::SuatomCas
        | N::SuatomCasB
        | N::Sured
        | N::SuredB
        | N::Sust
        | N::SustB
        | N::SustD
        | N::SustDB => Usage::STORE,
        _ => 0,
    };
    if matches!(op.name, N::Ald | N::Ast | N::Ipa) {
        usage.attribute(super::lower::decode_attribute(op), stage);
    }
}
