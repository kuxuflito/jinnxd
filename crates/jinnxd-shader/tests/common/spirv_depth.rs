use rspirv::spirv::Op;

/// Opcodes of every function body instruction with its structured nesting
/// depth: the number of selection and loop constructs whose declared merge
/// block has not been reached yet.
pub fn depths(words: &[u32]) -> Vec<(Op, usize)> {
    let module = rspirv::dr::load_words(words).unwrap();
    let mut result = Vec::new();
    for function in &module.functions {
        let mut open: Vec<u32> = Vec::new();
        for block in &function.blocks {
            let label = block.label.as_ref().unwrap().result_id.unwrap();
            if let Some(position) = open.iter().position(|&merge| merge == label) {
                open.truncate(position);
            }
            for instruction in &block.instructions {
                result.push((instruction.class.opcode, open.len()));
                if matches!(instruction.class.opcode, Op::SelectionMerge | Op::LoopMerge) {
                    open.push(instruction.operands[0].unwrap_id_ref());
                }
            }
        }
    }
    result
}

/// Depths of the instructions with one of `opcodes`, in module order.
pub fn depths_of(words: &[u32], opcodes: &[Op]) -> Vec<(Op, usize)> {
    depths(words)
        .into_iter()
        .filter(|(op, _)| opcodes.contains(op))
        .collect()
}
