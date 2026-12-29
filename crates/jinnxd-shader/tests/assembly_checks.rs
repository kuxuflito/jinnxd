use super::{AssembledFunction, AssemblyError, assemble};
use crate::maxwell::DiscoveredFunction;
use std::collections::BTreeMap;

/// Assemble supported instruction bodies into owned logical-register blocks.
/// Ordinary calls require program assembly.
fn assemble_function(
    function: &DiscoveredFunction,
    is_main: bool,
) -> Result<AssembledFunction, AssemblyError> {
    assemble(
        function,
        is_main,
        if is_main { 0 } else { function.address },
        &BTreeMap::new(),
        None,
        None,
    )
}

#[path = "program.rs"]
mod program;
#[path = "program_reference.rs"]
mod program_reference;
