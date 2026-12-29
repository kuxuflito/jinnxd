//! Must-valid facts for named homes crossing guest blocks. Invalid homes reload
//! at their next read, where the lowering already synchronizes overlapping views.
use super::{Event, Ir, LocalId, Program, consumes_snapshot};
use regalloc2::Block;

/// Keep instruction positions and block IDs unchanged while ordering dataflow.
pub(super) fn postorder(ir: &Ir) -> Vec<Block> {
    let mut seen = vec![false; ir.blocks.len()];
    let mut order = Vec::with_capacity(ir.blocks.len());
    let mut pending = vec![(Block::new(0), 0)];
    seen[0] = true;
    while let Some((block, next)) = pending.last_mut() {
        if let Some(&successor) = ir.blocks[block.index()].successors.get(*next) {
            *next += 1;
            if !seen[successor.index()] {
                seen[successor.index()] = true;
                pending.push((successor, 0));
            }
        } else {
            order.push(*block);
            pending.pop();
        }
    }
    order
}

pub(super) fn incoming(ir: &Ir, program: &Program, postorder: &[Block]) -> Vec<u64> {
    let words = program.catalog.len().div_ceil(64);
    let mut generated = vec![0u64; ir.blocks.len() * words];
    let mut killed = vec![0u64; generated.len()];
    for block in postorder {
        let index = block.index();
        let block = &ir.blocks[index];
        let generated = &mut generated[index * words..][..words];
        let killed = &mut killed[index * words..][..words];
        let mut set = |index: LocalId, valid: bool| {
            let (word, bit) = (index.0 / 64, 1u64 << (index.0 % 64));
            if valid {
                generated[word] |= bit;
                killed[word] &= !bit;
            } else {
                generated[word] &= !bit;
                killed[word] |= bit;
            }
        };
        let start = program
            .events
            .partition_point(|(point, _)| *point < block.range.first().index());
        let end = program
            .events
            .partition_point(|(point, _)| *point <= block.range.last().index());
        for (point, event) in &program.events[start..end] {
            match event {
                Event::Read { local, .. } | Event::Known { local, .. } => set(*local, true),
                Event::Write { local, .. } => {
                    for alias in program.aliases[local.0].into_iter().flatten() {
                        set(LocalId(alias), false);
                    }
                    set(*local, true);
                }
                Event::Invalidate(invalidation) => {
                    for (index, home) in program.catalog.iter().enumerate() {
                        if invalidation.affects(*home) {
                            set(LocalId(index), false);
                        }
                    }
                }
                Event::Snapshot { .. } => {
                    if consumes_snapshot(&ir.nodes[*point].operation) {
                        for local in &program.published_ids {
                            set(*local, true);
                        }
                    }
                }
                Event::JoinLocals(changed) => {
                    for local in changed {
                        for alias in program.aliases[local.0].into_iter().flatten() {
                            set(LocalId(alias), false);
                        }
                        set(*local, true);
                    }
                }
                _ => {}
            }
        }
    }
    // Entry locals come from the native context. Other inputs are the
    // intersection of predecessor outputs; each bit can only become invalid.
    let mut incoming = vec![u64::MAX; generated.len()];
    loop {
        let mut changed = false;
        for block in postorder.iter().rev() {
            let index = block.index();
            for successor in &ir.blocks[index].successors {
                for word in 0..words {
                    let source = index * words + word;
                    let target = successor.index() * words + word;
                    let output = generated[source] | (incoming[source] & !killed[source]);
                    let next = incoming[target] & output;
                    changed |= incoming[target] != next;
                    incoming[target] = next;
                }
            }
        }
        if !changed {
            break;
        }
    }
    incoming
}
