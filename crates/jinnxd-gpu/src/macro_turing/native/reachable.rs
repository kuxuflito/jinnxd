use crate::{
    macro_engine::MacroError,
    macro_turing::{BRANCH_EXIT, Group, Operation, decode},
};
use std::collections::{BTreeMap, BTreeSet};

/// The way a group runs: an end flag runs the group after it as the last
/// of the macro.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Variant {
    Ordinary,
    /// Runs the group and then ends the macro.
    Ending,
}
impl Variant {
    /// The variant of the group that runs after `group` when ALU 0 takes
    /// no control flow.
    pub(super) fn next(group: &Group) -> Self {
        if group.end_next {
            Self::Ending
        } else {
            Self::Ordinary
        }
    }
    /// The variant of the group that runs after `group` when ALU 0 takes
    /// its control flow: a taken branch can cancel the end flag.
    pub(super) fn taken(group: &Group) -> Self {
        let cancels =
            group.alus[0].operation.is_branch() && decode::branch(group.immediates[0]).cancels_end;
        if cancels {
            Self::Ordinary
        } else {
            Self::next(group)
        }
    }
}

/// Where control goes along one path out of a group.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Edge {
    /// The group at `pc`, run in `variant`.
    Group { pc: usize, variant: Variant },
    /// A group past the instruction RAM.
    PastEnd,
    /// A jump before the instruction RAM, which fails at once.
    Before,
}

/// What a taken ALU 0 control-flow operation does.
#[derive(Clone, Copy)]
pub(super) enum Taken {
    Exit,
    Jump(Edge),
    /// A `LOOP` with `body` groups: its first body group for a count other
    /// than zero, and the group after the body for zero.
    Loop {
        body: u16,
        first: Edge,
        skip: Edge,
    },
}

/// The paths out of a group that does not end the macro.
#[derive(Clone, Copy)]
pub(super) struct Exits {
    /// The next group, when ALU 0 has no control flow or may not take it.
    pub(super) next: Option<Edge>,
    pub(super) taken: Option<Taken>,
}

/// The edge to the group `offset` groups from `pc`, run in `variant`.
pub(super) fn edge(pc: usize, offset: isize, variant: Variant, groups: usize) -> Edge {
    match pc.checked_add_signed(offset) {
        None => Edge::Before,
        Some(target) if target >= groups => Edge::PastEnd,
        Some(target) => Edge::Group {
            pc: target,
            variant,
        },
    }
}

/// The paths out of `group` at `pc` in a program of `groups` groups, before
/// an active `LOOP` sends a last body group back to its first.
pub(super) fn exits(group: &Group, pc: usize, groups: usize) -> Exits {
    let next = edge(pc, 1, Variant::next(group), groups);
    let taken_variant = Variant::taken(group);
    let alu = group.alus[0];
    let enabled = (group.when_zero | group.when_nonzero) & 1 != 0;
    let always = (group.when_zero & group.when_nonzero) & 1 != 0;
    let immediate = group.immediates[0];
    let taken = match alu.operation {
        _ if !enabled => None,
        Operation::JumpAndLink => Some(Taken::Jump(edge(
            pc,
            decode::jump(immediate) as isize,
            taken_variant,
            groups,
        ))),
        Operation::Loop => Some(Taken::Loop {
            body: immediate,
            first: next,
            skip: edge(pc, immediate as isize, taken_variant, groups),
        }),
        Operation::BranchLess
        | Operation::BranchLessUnsigned
        | Operation::BranchLessEqual
        | Operation::BranchLessEqualUnsigned
        | Operation::BranchEqual => {
            let branch = decode::branch(immediate);
            Some(if branch.offset == BRANCH_EXIT {
                Taken::Exit
            } else {
                Taken::Jump(edge(pc, branch.offset as isize, taken_variant, groups))
            })
        }
        _ => None,
    };
    // A branch may fail its condition; `JAL` and `LOOP` always act when
    // their ALU runs.
    let falls_through = match taken {
        None => true,
        Some(Taken::Exit | Taken::Jump(_)) if alu.operation.is_branch() => true,
        Some(_) => !always,
    };
    Exits {
        next: falls_through.then_some(next),
        taken,
    }
}

/// The groups a program can run and how the compiler links them.
pub(super) struct Layout {
    /// Each reachable group, decoded.
    pub(super) groups: BTreeMap<usize, Result<Group, MacroError>>,
    /// Each group with the variants it runs in.
    pub(super) blocks: BTreeSet<(usize, Variant)>,
    /// For each group that can be the last of a `LOOP` body, the `LOOP`
    /// groups whose body it ends.
    pub(super) loop_ends: BTreeMap<usize, BTreeSet<usize>>,
}

impl Layout {
    /// The groups reachable from the bound entry points `starts`: every
    /// path out of a reached group, including the jump back from a last
    /// `LOOP` body group to its first.
    pub(super) fn new(words: &[u32], starts: &[u32]) -> Self {
        let groups = words.len() / 3;
        let mut layout = Self {
            groups: BTreeMap::new(),
            blocks: BTreeSet::new(),
            loop_ends: BTreeMap::new(),
        };
        // A `LOOP` found later can add a back edge to a group already
        // visited, so the walk repeats until it finds nothing new.
        loop {
            let found = (
                layout.blocks.len(),
                layout.loop_ends.values().map(BTreeSet::len).sum::<usize>(),
            );
            let mut pending: Vec<_> = starts
                .iter()
                .filter(|&&start| (start as usize) < groups)
                .map(|&start| (start as usize, Variant::Ordinary))
                .collect();
            let mut seen = BTreeSet::new();
            while let Some((pc, variant)) = pending.pop() {
                if !seen.insert((pc, variant)) {
                    continue;
                }
                layout.blocks.insert((pc, variant));
                let decoded = *layout.groups.entry(pc).or_insert_with(|| {
                    Group::decode(words[pc * 3..pc * 3 + 3].try_into().unwrap())
                });
                let Ok(group) = decoded else { continue };
                if variant == Variant::Ending {
                    continue;
                }
                let exits = exits(&group, pc, groups);
                let mut push = |edge: Edge| {
                    if let Edge::Group { pc, variant } = edge {
                        pending.push((pc, variant));
                    }
                };
                exits.next.into_iter().for_each(&mut push);
                match exits.taken {
                    Some(Taken::Jump(target)) => push(target),
                    Some(Taken::Loop { body, first, skip }) => {
                        push(first);
                        push(skip);
                        layout
                            .loop_ends
                            .entry(pc + usize::from(body) - 1)
                            .or_default()
                            .insert(pc);
                    }
                    Some(Taken::Exit) | None => {}
                }
                for &start in layout.loop_ends.get(&pc).into_iter().flatten() {
                    for variant in [Variant::next(&group), Variant::taken(&group)] {
                        push(edge(start, 1, variant, groups));
                    }
                }
            }
            let now = (
                layout.blocks.len(),
                layout.loop_ends.values().map(BTreeSet::len).sum::<usize>(),
            );
            if now == found {
                return layout;
            }
        }
    }
}
