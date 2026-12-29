use super::table::{NO_PRED, REGISTER_DEST};
use super::{DecodedInstruction, DiscoveredFunction, DiscoveredProgram, InstructionName as Name};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const REGISTER_A: u16 = 1 << 2;
const REGISTER_B: u16 = 1 << 3;
const REGISTER_B2: u16 = 1 << 4;
const IMMEDIATE_B: u16 = 1 << 5;
const REGISTER_C: u16 = 1 << 6;
const PREDICATE_DEST: u16 = 1 << 7;
const LOGICAL_PREDICATE_DEST: u16 = 2 << 7;
const SURFACE_PREDICATE_DEST: u16 = 3 << 7;
const TEXTURE_PREDICATE_DEST: u16 = 4 << 7;
const VOTE_PREDICATE_DEST: u16 = 5 << 7;
const PREDICATE_DEST_MASK: u16 = 7 << 7;
const SOURCE_PREDICATE: u16 = 1 << 11;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FunctionKind {
    #[default]
    Ordinary,
    Unused,
    InterlockBegin,
    InterlockEnd,
}

pub(crate) struct FunctionRecognition {
    kinds: BTreeMap<u64, FunctionKind>,
}
impl FunctionRecognition {
    pub(crate) fn kind(&self, address: u64) -> FunctionKind {
        self.kinds.get(&address).copied().unwrap_or_default()
    }
}

#[derive(Clone, Copy)]
struct Use {
    index: i16,
    inverted: bool,
    node: Option<usize>,
}
impl Use {
    const ZERO: Self = Self {
        index: -1,
        inverted: false,
        node: None,
    };
    fn external(register: u8) -> Self {
        Self {
            index: -(i16::from(register) + 2),
            ..Self::ZERO
        }
    }
    fn output(node: usize, index: i16) -> Self {
        Self {
            index,
            node: Some(node),
            ..Self::ZERO
        }
    }
    fn inverted(self) -> Self {
        Self {
            inverted: !self.inverted,
            ..self
        }
    }
}

struct Node {
    instruction: Option<DecodedInstruction>,
    order: u8,
    uses: Vec<Use>,
    root: bool,
}
struct Tree {
    nodes: Vec<Node>,
    roots: Vec<usize>,
}

impl Tree {
    fn build(function: &DiscoveredFunction) -> Self {
        let mut nodes: Vec<Node> = Vec::new();
        let mut labels = BTreeMap::new();
        let mut predicates = [None; 8];
        let mut registers = [None; 256];
        let mut order = 0u8;
        fn read(nodes: &mut [Node], value: Option<Use>, register: u8, zero: u8) -> Use {
            if register == zero {
                Use::ZERO
            } else if let Some(value) = value {
                nodes[value.node.unwrap()].root = false;
                value
            } else {
                Use::external(register)
            }
        }
        for block in &function.blocks {
            if block.predecessors.len() > 1 {
                let label = nodes.len();
                nodes.push(Node {
                    instruction: None,
                    order,
                    uses: vec![],
                    root: true,
                });
                labels.insert(block.address, label);
                order = order.wrapping_add(1);
            }
            for &instruction in &block.instructions {
                let word = instruction.word;
                let properties = instruction.properties;
                let mut uses = Vec::new();
                if properties & NO_PRED == 0 {
                    let predicate = ((word >> 16) & 7) as u8;
                    let value = read(&mut nodes, predicates[predicate as usize], predicate, 7);
                    uses.push(if predicate != 7 && word & (1 << 19) != 0 {
                        value.inverted()
                    } else {
                        value
                    });
                }
                if properties & SOURCE_PREDICATE != 0 {
                    let predicate = ((word >> 39) & 7) as u8;
                    let value = read(&mut nodes, predicates[predicate as usize], predicate, 7);
                    uses.push(if predicate != 7 && word & (1 << 42) != 0 {
                        value.inverted()
                    } else {
                        value
                    });
                }
                if properties & REGISTER_A != 0 {
                    let register = (word >> 8) as u8;
                    uses.push(read(
                        &mut nodes,
                        registers[register as usize],
                        register,
                        255,
                    ));
                }
                if properties & (REGISTER_B | REGISTER_B2) != 0 {
                    let register = if properties & REGISTER_B2 != 0 {
                        word as u8
                    } else {
                        (word >> 20) as u8
                    };
                    uses.push(read(
                        &mut nodes,
                        registers[register as usize],
                        register,
                        255,
                    ));
                }
                if properties & REGISTER_C != 0 {
                    let register = (word >> 39) as u8;
                    uses.push(read(
                        &mut nodes,
                        registers[register as usize],
                        register,
                        255,
                    ));
                }
                if instruction.name == Name::Bra
                    && let Some(&label) = labels.get(&target(instruction))
                {
                    uses.push(Use::output(label, 0));
                }
                let node = nodes.len();
                let mut output = 0;
                let predicate_bit = match properties & PREDICATE_DEST_MASK {
                    0 => None,
                    PREDICATE_DEST => Some(3),
                    LOGICAL_PREDICATE_DEST => Some(48),
                    SURFACE_PREDICATE_DEST => Some(30),
                    TEXTURE_PREDICATE_DEST => Some(51),
                    VOTE_PREDICATE_DEST => Some(45),
                    _ => {
                        return Self {
                            nodes: vec![],
                            roots: vec![],
                        };
                    }
                };
                if let Some(bit) = predicate_bit {
                    let predicate = ((word >> bit) & 7) as usize;
                    if predicate != 7 {
                        predicates[predicate] = Some(Use::output(node, output));
                    }
                    output += 1;
                }
                if properties & REGISTER_DEST != 0 && word as u8 != 255 {
                    registers[word as u8 as usize] = Some(Use::output(node, output));
                }
                nodes.push(Node {
                    instruction: Some(instruction),
                    order: if ordered(instruction.name) { order } else { 0 },
                    uses,
                    root: true,
                });
            }
        }
        let roots = nodes
            .iter()
            .enumerate()
            .filter_map(|(index, node)| node.root.then_some(index))
            .collect();
        Self { nodes, roots }
    }
}

fn target(instruction: DecodedInstruction) -> u64 {
    let address = instruction.relative_target();
    if address.is_multiple_of(32) {
        address.wrapping_add(8)
    } else {
        address
    }
}
fn ordered(name: Name) -> bool {
    matches!(
        name,
        Name::Atom
            | Name::AtomCas
            | Name::Atoms
            | Name::AtomsCas
            | Name::Ld
            | Name::Ldg
            | Name::Ldl
            | Name::Lds
            | Name::Suatom
            | Name::SuatomB
            | Name::SuatomB2
            | Name::SuatomCas
            | Name::SuatomCasB
            | Name::Suld
            | Name::SuldB
            | Name::SuldD
            | Name::SuldDB
    )
}

#[derive(Clone, Copy)]
enum Rule {
    Label,
    Bfi(u32),
    Bra,
    Cal,
    Flo,
    Iadd {
        extended: bool,
        slot: u8,
        word: u16,
    },
    Iadd32i(u32),
    Iscadd {
        cc: bool,
        shift: u8,
        cb: Option<(u8, u16)>,
    },
    Isetp(u8),
    Lop,
    Lop32i(u32),
    Membar,
    Popc,
    Ret,
    S2r(u8),
    Shr(u32),
    Ldg,
    Red,
    Vote(u8),
    Xmad {
        operation: u8,
        shift: bool,
        merge: bool,
        high_a: bool,
        high_b: bool,
    },
}
impl Rule {
    fn name(self) -> Name {
        match self {
            Self::Label => Name::Invalid,
            Self::Bfi(_) => Name::Bfi,
            Self::Bra => Name::Bra,
            Self::Cal => Name::Cal,
            Self::Flo => Name::Flo,
            Self::Iadd { .. } => Name::Iadd,
            Self::Iadd32i(_) => Name::Iadd32i,
            Self::Iscadd { .. } => Name::Iscadd,
            Self::Isetp(_) => Name::Isetp,
            Self::Lop => Name::Lop,
            Self::Lop32i(_) => Name::Lop32i,
            Self::Membar => Name::Membar,
            Self::Popc => Name::Popc,
            Self::Ret => Name::Ret,
            Self::S2r(_) => Name::S2r,
            Self::Shr(_) => Name::Shr,
            Self::Ldg => Name::Ldg,
            Self::Red => Name::Red,
            Self::Vote(_) => Name::Vote,
            Self::Xmad { .. } => Name::Xmad,
        }
    }
    fn matches(self, instruction: DecodedInstruction) -> bool {
        if self.name() != instruction.name {
            return false;
        }
        let word = instruction.word;
        let bit = |n: u32| word & (1u64 << n) != 0u64;
        let field = |n: u32, mask: u64| (word >> n) & mask;
        let imm20 = || field(20, 0x7ffff) | field(37, 0x80000);
        match self {
            Self::Label => false,
            Self::Bfi(imm) => !bit(47) && imm20() == u64::from(imm),
            Self::Bra => field(0, 31) == 15 && !bit(5),
            Self::Cal => !bit(5) && bit(6),
            Self::Flo => !bit(48) && !bit(41) && !bit(40) && !bit(47),
            Self::Iadd {
                extended,
                slot,
                word: offset,
            } => {
                !bit(50)
                    && !bit(47)
                    && bit(43) == extended
                    && field(48, 3) == 0
                    && field(34, 31) == u64::from(slot)
                    && field(20, 0x3fff) == u64::from(offset)
            }
            Self::Iadd32i(imm) => {
                !bit(54) && !bit(52) && !bit(53) && field(55, 3) == 0 && (word >> 20) as u32 == imm
            }
            Self::Iscadd { cc, shift, cb } => {
                bit(47) == cc
                    && field(48, 3) == 0
                    && field(39, 31) == u64::from(shift)
                    && cb.is_none_or(|(slot, offset)| {
                        field(34, 31) == u64::from(slot) && field(20, 0x3fff) == u64::from(offset)
                    })
            }
            Self::Isetp(compare) => {
                !bit(48) && field(49, 7) == u64::from(compare) && field(45, 3) == 0
            }
            Self::Lop => {
                !bit(39)
                    && bit(40)
                    && !bit(47)
                    && !bit(43)
                    && field(41, 3) == 3
                    && field(44, 3) == 0
            }
            Self::Lop32i(imm) => {
                !bit(55)
                    && !bit(56)
                    && !bit(57)
                    && !bit(52)
                    && field(53, 3) == 0
                    && (word >> 20) as u32 == imm
            }
            Self::Membar => field(8, 3) == 3,
            Self::Popc => !bit(40),
            Self::Ret => field(0, 31) == 15,
            Self::S2r(register) => field(20, 255) == u64::from(register),
            Self::Shr(imm) => {
                !bit(48) && !bit(40) && bit(39) && field(43, 3) == 0 && imm20() == u64::from(imm)
            }
            Self::Ldg => bit(45) && field(46, 3) == 1 && field(48, 7) == 4,
            Self::Red => bit(48) && field(23, 7) == 0 && field(20, 7) == 0,
            Self::Vote(mode) => field(48, 3) == u64::from(mode),
            Self::Xmad {
                operation,
                shift,
                merge,
                high_a,
                high_b,
            } => {
                field(50, 7) == u64::from(operation)
                    && bit(36) == shift
                    && bit(37) == merge
                    && bit(53) == high_a
                    && bit(35) == high_b
            }
        }
    }
}
struct PatternNode {
    rule: Rule,
    order: u8,
    uses: Vec<Use>,
}
#[derive(Default)]
struct Pattern {
    nodes: Vec<PatternNode>,
    roots: Vec<usize>,
}
impl Pattern {
    fn add(&mut self, rule: Rule, uses: &[Use]) -> Use {
        let node = self.nodes.len();
        self.nodes.push(PatternNode {
            rule,
            order: 0,
            uses: uses.to_vec(),
        });
        Use::output(node, 0)
    }
    fn root(&mut self, value: Use) {
        self.roots.push(value.node.unwrap());
    }
    fn matches(&self, tree: &Tree, external: &[u8; 4]) -> bool {
        if self.roots.len() != tree.roots.len() {
            return false;
        }
        self.roots
            .iter()
            .zip(&tree.roots)
            .all(|(&pattern, &node)| self.node_matches(pattern, tree, node, external))
    }
    fn node_matches(&self, pattern: usize, tree: &Tree, node: usize, external: &[u8; 4]) -> bool {
        let pattern = &self.nodes[pattern];
        let node = &tree.nodes[node];
        if pattern.order != node.order {
            return false;
        }
        if matches!(pattern.rule, Rule::Label) {
            return node.instruction.is_none();
        }
        let Some(instruction) = node.instruction else {
            return false;
        };
        if !pattern.rule.matches(instruction)
            || matches!(pattern.rule, Rule::Bfi(_) | Rule::Shr(_))
                != (instruction.properties & IMMEDIATE_B != 0)
            || pattern.uses.len() != node.uses.len()
        {
            return false;
        }
        pattern.uses.iter().zip(&node.uses).all(|(pattern, node)| {
            let index = if pattern.index <= -2 {
                Use::external(external[(-pattern.index - 2) as usize]).index
            } else {
                pattern.index
            };
            index == node.index
                && pattern.inverted == node.inverted
                && match (pattern.node, node.node) {
                    (Some(pattern), Some(node)) => self.node_matches(pattern, tree, node, external),
                    (None, None) => true,
                    _ => false,
                }
        })
    }
}

fn address_pattern(version2: bool) -> Pattern {
    let mut p = Pattern::default();
    let affinity = p.add(Rule::S2r(28), &[Use::ZERO]);
    let ticket = p.add(Rule::S2r(15), &[Use::ZERO]);
    let masked_ticket = p.add(Rule::Lop32i(255), &[Use::ZERO, ticket]);
    let packed = if version2 {
        p.add(Rule::Bfi(0x808), &[Use::ZERO, affinity, masked_ticket])
    } else {
        let masked_affinity = p.add(Rule::Lop32i(255), &[Use::ZERO, affinity]);
        p.add(
            Rule::Iscadd {
                cc: false,
                shift: 8,
                cb: None,
            },
            &[Use::ZERO, masked_affinity, masked_ticket],
        )
    };
    let address = p.add(
        Rule::Iscadd {
            cc: true,
            shift: 2,
            cb: Some((0, 404)),
        },
        &[Use::ZERO, packed],
    );
    let expected = p.add(Rule::Shr(16), &[Use::ZERO, ticket]);
    let masked = p.add(Rule::Lop32i(0xfe00), &[Use::ZERO, ticket]);
    let increment = p.add(Rule::Iadd32i(0x200), &[Use::ZERO, masked]);
    let high = p.add(
        Rule::Iadd {
            extended: true,
            slot: 0,
            word: 405,
        },
        &[Use::ZERO, Use::ZERO],
    );
    let ret = p.add(Rule::Ret, &[Use::ZERO]);
    for node in if version2 {
        [expected, increment, address, high, ret]
    } else {
        [address, expected, increment, high, ret]
    } {
        p.root(node);
    }
    p
}
fn last_warp_pattern() -> Pattern {
    let mut p = Pattern::default();
    let killed = p.add(Rule::S2r(19), &[Use::ZERO]);
    let lane = p.add(Rule::S2r(0), &[Use::ZERO]);
    let not_killed = p.add(Rule::Lop, &[Use::ZERO, Use::ZERO, killed]);
    let live = p.add(
        Rule::Isetp(5),
        &[
            Use::ZERO,
            Use::ZERO,
            Use::output(not_killed.node.unwrap(), 1),
            Use::ZERO,
        ],
    );
    let vote = p.add(Rule::Vote(1), &[Use::ZERO, live]);
    let last = p.add(Rule::Flo, &[Use::ZERO, Use::output(vote.node.unwrap(), 1)]);
    let predicate = p.add(Rule::Isetp(2), &[Use::ZERO, Use::ZERO, last, lane]);
    let ret = p.add(Rule::Ret, &[Use::ZERO]);
    p.root(predicate);
    p.root(ret);
    p
}
fn high_equals(p: &mut Pattern, address: Use) -> Use {
    let high = p.add(Rule::Shr(16), &[Use::ZERO, address]);
    p.add(
        Rule::Isetp(2),
        &[Use::ZERO, Use::ZERO, high, Use::external(3)],
    )
}
fn begin_pattern() -> Pattern {
    let mut p = Pattern::default();
    let call = p.add(Rule::Cal, &[]);
    p.root(call);
    let ret = p.add(Rule::Ret, &[Use::external(0).inverted()]);
    p.root(ret);
    let load = p.add(Rule::Ldg, &[Use::ZERO, Use::external(1)]);
    let equal = high_equals(&mut p, load);
    let ret = p.add(Rule::Ret, &[equal]);
    p.root(ret);
    let label = p.add(Rule::Label, &[]);
    p.root(label);
    let load = p.add(Rule::Ldg, &[Use::ZERO, Use::external(1)]);
    p.nodes[load.node.unwrap()].order = 1;
    let equal = high_equals(&mut p, load);
    let branch = p.add(Rule::Bra, &[equal.inverted(), label]);
    p.root(branch);
    let ret = p.add(Rule::Ret, &[Use::ZERO]);
    p.root(ret);
    p
}
fn end_pattern() -> Pattern {
    let mut p = Pattern::default();
    let call = p.add(Rule::Cal, &[]);
    p.root(call);
    let ret = p.add(Rule::Ret, &[Use::external(0).inverted()]);
    p.root(ret);
    let barrier = p.add(Rule::Membar, &[Use::ZERO]);
    p.root(barrier);
    let killed = p.add(Rule::S2r(19), &[Use::ZERO]);
    let live = p.add(Rule::Isetp(5), &[Use::ZERO, Use::ZERO, killed, Use::ZERO]);
    let ret = p.add(Rule::Ret, &[live]);
    p.root(ret);
    let vote = p.add(Rule::Vote(0), &[Use::ZERO, Use::ZERO]);
    let vote = Use::output(vote.node.unwrap(), 1);
    let count = p.add(Rule::Popc, &[Use::ZERO, vote]);
    let lane = p.add(Rule::S2r(0), &[Use::ZERO]);
    let last = p.add(Rule::Flo, &[Use::ZERO, vote]);
    let predicate = p.add(Rule::Isetp(2), &[Use::ZERO, Use::ZERO, last, lane]);
    let merge = p.add(
        Rule::Xmad {
            operation: 0,
            shift: false,
            merge: true,
            high_a: false,
            high_b: true,
        },
        &[Use::ZERO, Use::external(2), count, Use::ZERO],
    );
    let product = p.add(
        Rule::Xmad {
            operation: 0,
            shift: false,
            merge: false,
            high_a: false,
            high_b: false,
        },
        &[Use::ZERO, Use::external(2), count, Use::ZERO],
    );
    let increment = p.add(
        Rule::Xmad {
            operation: 4,
            shift: true,
            merge: false,
            high_a: true,
            high_b: true,
        },
        &[Use::ZERO, Use::external(2), merge, product],
    );
    let update = p.add(Rule::Red, &[predicate, Use::external(1), increment]);
    p.root(update);
    let ret = p.add(Rule::Ret, &[Use::ZERO]);
    p.root(ret);
    p
}

// Functions in decoder discovery order (breadth first from main), the order IDs follow.
fn discovery_order(program: &DiscoveredProgram) -> Vec<&DiscoveredFunction> {
    let functions: BTreeMap<_, _> = program
        .functions
        .iter()
        .map(|function| (function.address, function))
        .collect();
    let Some((&main, _)) = functions.first_key_value() else {
        return vec![];
    };
    let mut pending = VecDeque::from([main]);
    let mut seen = BTreeSet::from([main]);
    let mut ordered = Vec::new();
    while let Some(address) = pending.pop_front() {
        let Some(&function) = functions.get(&address) else {
            continue;
        };
        ordered.push(function);
        let blocks: BTreeMap<_, _> = function
            .blocks
            .iter()
            .map(|block| (block.address, block))
            .collect();
        let mut queue = VecDeque::from([address]);
        let mut visited = BTreeSet::new();
        while let Some(address) = queue.pop_front() {
            if !visited.insert(address) {
                continue;
            }
            let Some(&block) = blocks.get(&address) else {
                continue;
            };
            for instruction in &block.instructions {
                if instruction.name == Name::Cal && seen.insert(target(*instruction)) {
                    pending.push_back(target(*instruction));
                }
            }
            queue.extend(block.reconvergence.iter().map(|&(_, address)| address));
            queue.extend(block.successors.iter().rev().copied());
        }
    }
    ordered.extend(
        functions
            .into_iter()
            .filter_map(|(address, function)| (!seen.contains(&address)).then_some(function)),
    );
    ordered
}

pub(crate) fn recognize(program: &DiscoveredProgram) -> FunctionRecognition {
    let ordered = discovery_order(program);
    let mut kinds = BTreeMap::new();
    let Some(main) = ordered.first() else {
        return FunctionRecognition { kinds };
    };
    // Only called functions can match; skip building trees when main calls none.
    if ordered.len() == 1 {
        return FunctionRecognition { kinds };
    }
    let trees: BTreeMap<_, _> = ordered
        .iter()
        .map(|function| (function.address, Tree::build(function)))
        .collect();
    let mut callers: BTreeMap<_, BTreeSet<_>> = ordered
        .iter()
        .map(|function| (function.address, function.callers.iter().copied().collect()))
        .collect();
    let mut external = [0; 4];
    let mut address_found = false;
    for function in ordered.iter().skip(1) {
        let tree = &trees[&function.address];
        let version = if address_pattern(false).matches(tree, &external) {
            Some(false)
        } else if address_pattern(true).matches(tree, &external) {
            Some(true)
        } else {
            None
        };
        let Some(version2) = version else { continue };
        let register = |root: usize| tree.nodes[tree.roots[root]].instruction.unwrap().word as u8;
        if version2 {
            external[1] = register(2);
            external[2] = register(1);
            external[3] = register(0);
        } else {
            external[1] = register(0);
            external[2] = register(2);
            external[3] = register(1);
        }
        let high = register(3);
        if external[1] != external[2]
            && external[2] != external[3]
            && external[1] != external[3]
            && u16::from(external[1]) + 1 != u16::from(external[2])
            && u16::from(external[1]) + 1 != u16::from(external[3])
            && u16::from(external[1]) + 1 == u16::from(high)
            && high != 255
            && external[2] != 255
            && external[3] != 255
        {
            kinds.insert(function.address, FunctionKind::Unused);
            address_found = true;
            break;
        }
    }
    if address_found {
        let begin = begin_pattern();
        let end = end_pattern();
        let last = last_warp_pattern();
        for function in &ordered {
            if function.address == main.address
                || kinds
                    .get(&function.address)
                    .is_some_and(|kind| *kind != FunctionKind::Ordinary)
            {
                continue;
            }
            let Some(call) = function
                .blocks
                .first()
                .and_then(|block| block.instructions.last())
                .filter(|instruction| instruction.name == Name::Cal)
            else {
                continue;
            };
            let address = target(*call);
            let Some(tree) = trees.get(&address) else {
                continue;
            };
            if !last.matches(tree, &external) {
                continue;
            }
            external[0] = ((tree.nodes[tree.roots[0]].instruction.unwrap().word >> 3) & 7) as u8;
            let tree = &trees[&function.address];
            let kind = if begin.matches(tree, &external) {
                FunctionKind::InterlockBegin
            } else if end.matches(tree, &external) {
                FunctionKind::InterlockEnd
            } else {
                continue;
            };
            kinds.insert(function.address, kind);
            if let Some(callers) = callers.get_mut(&address)
                && callers.remove(&function.address)
                && callers.is_empty()
            {
                kinds.insert(address, FunctionKind::Unused);
            }
        }
    }
    FunctionRecognition { kinds }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxwell::{DiscoveryInput, Stage, discover};

    fn fixture(line: &str) -> (Vec<u64>, BTreeMap<String, u64>) {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let words = record["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        let labels = record["labels"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, address)| (name.clone(), address.as_u64().unwrap()))
            .collect();
        (words, labels)
    }
    fn program(words: &[u64]) -> DiscoveredProgram {
        discover(&DiscoveryInput::capture(words, &[], Stage::Fragment)).unwrap()
    }

    #[test]
    fn interlock_address_forms_remove_unreachable_helpers() {
        for line in
            include_str!("../../../../tests/fixtures/shader-interlock-programs.jsonl").lines()
        {
            let (words, labels) = fixture(line);
            let functions = program(&words);
            let roles = recognize(&functions);
            assert_eq!(roles.kind(8), FunctionKind::Ordinary);
            assert_eq!(roles.kind(labels["address"]), FunctionKind::Unused);
            assert_eq!(roles.kind(labels["begin"]), FunctionKind::InterlockBegin);
            assert_eq!(roles.kind(labels["end"]), FunctionKind::InterlockEnd);
            assert_eq!(roles.kind(labels["last-warp"]), FunctionKind::Unused);
        }
    }

    #[test]
    fn address_pair_ending_in_rz_preserves_ordinary_helper() {
        let (mut words, labels) = fixture(
            include_str!("../../../../tests/fixtures/shader-interlock-programs.jsonl")
                .lines()
                .next()
                .unwrap(),
        );
        let functions = program(&words);
        let address = functions
            .functions
            .iter()
            .find(|function| function.address == labels["address"])
            .unwrap();
        let tree = Tree::build(address);
        for (root, register) in [(0, 254u64), (3, 255u64)] {
            let instruction = tree.nodes[tree.roots[root]].instruction.unwrap();
            words[instruction.address as usize / 8] = (instruction.word & !255) | register;
        }
        let functions = program(&words);
        let address = functions
            .functions
            .iter()
            .find(|function| function.address == labels["address"])
            .unwrap();
        assert!(address_pattern(false).matches(&Tree::build(address), &[0; 4]));
        let roles = recognize(&functions);
        assert_eq!(roles.kind(labels["address"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["begin"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["end"]), FunctionKind::Ordinary);
    }

    #[test]
    fn changed_fields_and_external_aliases_keep_ordinary_calls() {
        let (words, labels) = fixture(
            include_str!("../../../../tests/fixtures/shader-interlock-programs.jsonl")
                .lines()
                .next()
                .unwrap(),
        );
        let mut wrong_address = words.clone();
        let address = program(&words)
            .functions
            .into_iter()
            .find(|function| function.address == labels["address"])
            .unwrap();
        let iscadd = address
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|instruction| {
                instruction.name == Name::Iscadd && instruction.word & (1 << 47) != 0
            })
            .unwrap();
        wrong_address[iscadd.address as usize / 8] ^= 1 << 20;
        let roles = recognize(&program(&wrong_address));
        assert_eq!(roles.kind(labels["address"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["begin"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["end"]), FunctionKind::Ordinary);

        let mut alias = words.clone();
        let increment = address
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|instruction| instruction.name == Name::Iadd32i)
            .unwrap();
        alias[increment.address as usize / 8] = (increment.word & !255) | 9;
        let roles = recognize(&program(&alias));
        assert_eq!(roles.kind(labels["address"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["begin"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["end"]), FunctionKind::Ordinary);

        let mut wrong_load = words.clone();
        let begin = program(&words)
            .functions
            .into_iter()
            .find(|function| function.address == labels["begin"])
            .unwrap();
        let load = begin
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|instruction| instruction.name == Name::Ldg)
            .unwrap();
        wrong_load[load.address as usize / 8] ^= 1 << 46;
        let roles = recognize(&program(&wrong_load));
        assert_eq!(roles.kind(labels["begin"]), FunctionKind::Ordinary);
        assert_eq!(roles.kind(labels["end"]), FunctionKind::InterlockEnd);
        assert_eq!(roles.kind(labels["last-warp"]), FunctionKind::Ordinary);
    }

    #[test]
    fn another_ordinary_caller_keeps_the_last_warp_function_live() {
        let (words, labels) = fixture(
            include_str!("../../../../tests/fixtures/shader-interlock-programs.jsonl")
                .lines()
                .next()
                .unwrap(),
        );
        let mut functions = program(&words);
        functions
            .functions
            .iter_mut()
            .find(|function| function.address == labels["last-warp"])
            .unwrap()
            .callers
            .push(8);
        let roles = recognize(&functions);
        assert_eq!(roles.kind(labels["begin"]), FunctionKind::InterlockBegin);
        assert_eq!(roles.kind(labels["end"]), FunctionKind::InterlockEnd);
        assert_eq!(roles.kind(labels["last-warp"]), FunctionKind::Ordinary);
    }
}
