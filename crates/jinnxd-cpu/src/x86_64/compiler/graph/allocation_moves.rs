//! Resolve simultaneous allocator copies without memory-to-memory machine moves.
use regalloc2::{Allocation, Edit, PReg, RegClass, SpillSlot};
use std::collections::{BTreeMap, VecDeque};

pub(super) fn slot(slots: &mut usize, class: RegClass) -> Allocation {
    let width = if class == RegClass::Float { 2 } else { 1 };
    // Stack transfers use MOVDQU (or scalar MOV), so vector spills pack after scalar slots without
    // 16-byte alignment padding.
    let result = Allocation::stack(SpillSlot::new(*slots));
    *slots += width;
    result
}

pub(super) fn resolve(
    moves: &[(Allocation, Allocation, RegClass)],
    scratch: [Option<PReg>; 2],
    slots: &mut usize,
) -> Vec<Edit> {
    let mut result = Vec::new();
    let mut saved = [None; 2];
    if moves.len() <= 1 {
        if let Some(&(from, to, class)) = moves.first()
            && from != to
        {
            emit(
                &mut result,
                from,
                to,
                class,
                scratch[class as usize],
                &mut saved[class as usize],
                slots,
            );
        }
        return result;
    }
    for class in [RegClass::Int, RegClass::Float] {
        let mut seen = BTreeMap::new();
        let mut pending: Vec<_> = moves
            .iter()
            .filter(|(from, to, kind)| from != to && *kind == class)
            .filter_map(|&(from, to, _)| {
                if let Some(previous) = seen.insert(to.bits(), from) {
                    assert_eq!(previous, from, "parallel copies disagree on destination");
                    None
                } else {
                    Some(Some((from, to)))
                }
            })
            .collect();
        let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut destinations = BTreeMap::new();
        for (index, item) in pending.iter().enumerate() {
            let (from, to) = item.unwrap();
            readers.entry(from.bits()).or_default().push(index);
            assert!(destinations.insert(to.bits(), index).is_none());
        }
        let mut ready = VecDeque::new();
        for (&destination, &index) in &destinations {
            if !readers.contains_key(&destination) {
                ready.push_back(index);
            }
        }
        let mut remaining = pending.len();
        let mut cursor = 0;
        let mut cycle_slot = None;
        while remaining != 0 {
            if let Some(index) = ready.pop_front() {
                let Some((from, to)) = pending[index].take() else {
                    continue;
                };
                emit(
                    &mut result,
                    from,
                    to,
                    class,
                    scratch[class as usize],
                    &mut saved[class as usize],
                    slots,
                );
                remaining -= 1;
                let source_readers = readers.get_mut(&from.bits()).unwrap();
                source_readers.retain(|reader| *reader != index);
                if source_readers.is_empty() {
                    readers.remove(&from.bits());
                    if let Some(&next) = destinations.get(&from.bits()) {
                        ready.push_back(next);
                    }
                }
            } else {
                while pending[cursor].is_none() {
                    cursor += 1;
                }
                let (from, to) = pending[cursor].unwrap();
                let mut next = cursor;
                let mut registers_only = true;
                loop {
                    let (source, destination) = pending[next].unwrap();
                    registers_only &= source.as_reg().is_some() && destination.as_reg().is_some();
                    next = destinations[&source.bits()];
                    if next == cursor {
                        break;
                    }
                }
                if registers_only && scratch[class as usize].is_none() {
                    result.push(Edit::Swap {
                        a: from.as_reg().unwrap(),
                        b: to.as_reg().unwrap(),
                    });
                    pending[cursor] = None;
                    remaining -= 1;
                    readers.clear();
                    destinations.clear();
                    for (index, item) in pending.iter_mut().enumerate() {
                        if let Some((source, destination)) = item {
                            if *source == from {
                                *source = to;
                            } else if *source == to {
                                *source = from;
                            }
                            if source == destination {
                                *item = None;
                                remaining -= 1;
                            } else {
                                readers.entry(source.bits()).or_default().push(index);
                                destinations.insert(destination.bits(), index);
                            }
                        }
                    }
                    for (&destination, &index) in &destinations {
                        if !readers.contains_key(&destination) {
                            ready.push_back(index);
                        }
                    }
                    continue;
                }
                // Memory cycles need storage separate from the transfer scratch.
                let temporary = if registers_only {
                    Allocation::reg(scratch[class as usize].unwrap())
                } else {
                    *cycle_slot.get_or_insert_with(|| slot(slots, class))
                };
                emit(
                    &mut result,
                    from,
                    temporary,
                    class,
                    scratch[class as usize],
                    &mut saved[class as usize],
                    slots,
                );
                let source_readers = readers.remove(&from.bits()).unwrap();
                for &reader in &source_readers {
                    pending[reader].as_mut().unwrap().0 = temporary;
                }
                readers.insert(temporary.bits(), source_readers);
                ready.push_back(*destinations.get(&from.bits()).unwrap());
            }
        }
    }
    result
}

fn emit(
    output: &mut Vec<Edit>,
    from: Allocation,
    to: Allocation,
    class: RegClass,
    scratch: Option<PReg>,
    saved: &mut Option<Allocation>,
    slots: &mut usize,
) {
    if from.as_reg().is_some() || to.as_reg().is_some() {
        output.push(Edit::Move { from, to });
        return;
    }
    let register = Allocation::reg(scratch.unwrap_or_else(|| PReg::new(0, class)));
    if scratch.is_none() {
        let save = *saved.get_or_insert_with(|| slot(slots, class));
        output.push(Edit::Move {
            from: register,
            to: save,
        });
    }
    output.push(Edit::Move { from, to: register });
    output.push(Edit::Move { from: register, to });
    if scratch.is_none() {
        output.push(Edit::Move {
            from: saved.unwrap(),
            to: register,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn register_cycles_need_no_stack_and_identity_copies_disappear() {
        for class in [RegClass::Int, RegClass::Float] {
            let a = Allocation::reg(PReg::new(0, class));
            let b = Allocation::reg(PReg::new(1, class));
            for scratch in [None, Some(PReg::new(2, class))] {
                let mut slots = 0;
                let edits = resolve(&[(a, b, class), (b, a, class)], [scratch; 2], &mut slots);
                assert_eq!(slots, 0);
                assert_eq!(edits.len(), if scratch.is_some() { 3 } else { 1 });
            }
            assert!(resolve(&[(a, a, class)], [None; 2], &mut 0).is_empty());
        }
    }

    #[test]
    fn simultaneous_copies_keep_cycles_fanout_and_borrowed_hosts() {
        for class in [RegClass::Int, RegClass::Float] {
            let reg = |r| Allocation::reg(PReg::new(r, class));
            let stack = |s| Allocation::stack(SpillSlot::new(s));
            let moves = [
                (reg(1), stack(0), class),
                (stack(0), reg(1), class),
                (stack(2), stack(4), class),
                (stack(4), stack(2), class),
                (stack(2), reg(2), class),
            ];
            for scratch in [None, Some(PReg::new(3, class))] {
                let mut values = BTreeMap::new();
                for (i, location) in [reg(0), reg(1), reg(2), reg(3), stack(0), stack(2), stack(4)]
                    .into_iter()
                    .enumerate()
                {
                    values.insert(location.bits(), i);
                }
                let original = values.clone();
                let mut slots = 6;
                for edit in resolve(&moves, [scratch; 2], &mut slots) {
                    let Edit::Move { from, to } = edit else {
                        let Edit::Swap { a, b } = edit else {
                            unreachable!()
                        };
                        let a = Allocation::reg(a).bits();
                        let b = Allocation::reg(b).bits();
                        let left = values[&a];
                        let right = values[&b];
                        values.insert(a, right);
                        values.insert(b, left);
                        continue;
                    };
                    assert!(from.as_reg().is_some() || to.as_reg().is_some());
                    values.insert(to.bits(), values[&from.bits()]);
                }
                for (from, to, _) in moves {
                    assert_eq!(values[&to.bits()], original[&from.bits()]);
                }
                assert_eq!(values[&reg(0).bits()], original[&reg(0).bits()]);
            }
        }
    }
}
