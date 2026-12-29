//! Mesh programs whose attribute stores each provably write one line of one
//! vertex or primitive, which translation stores straight to the outputs
//! instead of staging them in the attribute region.
//!
//! A word store's byte address in the region is
//! `(group >> 5) * group_bytes + ((lane << 2) & 124) + constant`, in any
//! operand order, where either dynamic term may be absent. It writes element
//! `((group >> 5) << 5) + (lane & 31)` of the part the constant falls in:
//! with `group_bytes` the bytes of that part's group, and the constant a
//! line's first word in it, any element of the part lands on that line.
//! The constant may also name an element, when no lane term is present.
//! A program in which any attribute store has another address stays staged
//! as a whole.
use super::{AttributeStores, GROUP_ELEMENTS, MeshLayout, MeshLimits, WORD_BYTES};
use crate::cfg::GraphError;
use crate::ir::{Builder, MemorySpace, MemoryWidth, Opcode, Operation, Value};
use crate::spirv::ShaderError;
use crate::ssa::SsaGraph;
use std::collections::HashMap;

/// An element's index within its group.
const LANE_MASK: u32 = GROUP_ELEMENTS - 1;
/// The byte of an element's word within its line.
const LANE_BYTES_MASK: u32 = LANE_MASK * WORD_BYTES;
/// The shift from an element to its group.
const GROUP_ELEMENTS_SHIFT: u32 = GROUP_ELEMENTS.trailing_zeros();
/// The shift from a byte address to its word.
const WORD_SHIFT: u32 = WORD_BYTES.trailing_zeros();

/// One added term of a store's byte address.
enum Term {
    /// `(element >> 5) * bytes`.
    Group {
        element: Value,
        bytes: u32,
    },
    /// `(element << 2) & 124`.
    Lane(Value),
    Constant(u32),
}

/// Where a proven attribute store writes: the line's attribute, the part
/// and the element `((group >> 5) << 5) + (lane & 31) + offset`.
struct Target {
    attribute: u16,
    per_primitive: bool,
    group: Option<Value>,
    lane: Option<Value>,
    offset: u32,
}

/// The operations defining a graph's locals.
struct Definitions<'a>(HashMap<u32, &'a Operation>);

impl<'a> Definitions<'a> {
    fn new(graph: &'a SsaGraph) -> Self {
        let definitions = graph
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|operation| match *operation.destinations {
                [Value::Local(local)] => Some((local, operation)),
                _ => None,
            })
            .collect();
        Self(definitions)
    }

    /// The value `value` copies, through any chain of copies.
    fn resolve(&self, mut value: Value) -> Value {
        while let Value::Local(local) = value
            && let Some(operation) = self.0.get(&local)
            && operation.opcode == Opcode::Copy
        {
            value = operation.sources[0];
        }
        value
    }

    /// `value` as `opcode` applied to another value and a constant, the
    /// constant second unless `opcode` commutes.
    fn with_constant(&self, value: Value, opcode: Opcode) -> Option<(Value, u32)> {
        let Value::Local(local) = self.resolve(value) else {
            return None;
        };
        let operation = self.0.get(&local)?;
        if operation.opcode != opcode {
            return None;
        }
        let [first, second] = [0, 1].map(|index| self.resolve(operation.sources[index]));
        match (first, second) {
            (value, Value::Constant(constant)) => Some((value, constant)),
            (Value::Constant(constant), value)
                if matches!(opcode, Opcode::Add | Opcode::Multiply | Opcode::BitwiseAnd) =>
            {
                Some((value, constant))
            }
            _ => None,
        }
    }

    /// `value` as another value times a constant factor, by a multiply or
    /// a left shift.
    fn scaled(&self, value: Value) -> Option<(Value, u32)> {
        self.with_constant(value, Opcode::Multiply).or_else(|| {
            let (value, shift) = self.with_constant(value, Opcode::ShiftLeft)?;
            Some((value, 1u32.checked_shl(shift)?))
        })
    }

    /// `value` as a term of a store's byte address, if it has one of the
    /// proven forms.
    fn term(&self, value: Value) -> Option<Term> {
        if let Value::Constant(constant) = self.resolve(value) {
            return Some(Term::Constant(constant));
        }
        if let Some((scaled, bytes)) = self.scaled(value) {
            if let Some((element, GROUP_ELEMENTS_SHIFT)) =
                self.with_constant(scaled, Opcode::ShiftRightU32)
            {
                return Some(Term::Group { element, bytes });
            }
            // (lane & 31) * 4
            if bytes == WORD_BYTES
                && let Some((element, LANE_MASK)) = self.with_constant(scaled, Opcode::BitwiseAnd)
            {
                return Some(Term::Lane(element));
            }
        }
        let (scaled, LANE_BYTES_MASK) = self.with_constant(value, Opcode::BitwiseAnd)? else {
            return None;
        };
        match self.scaled(scaled)? {
            (element, WORD_BYTES) => Some(Term::Lane(element)),
            _ => None,
        }
    }

    /// The terms `value` adds up.
    fn add_terms(&self, value: Value, terms: &mut Vec<Value>) {
        let value = self.resolve(value);
        if let Value::Local(local) = value
            && let Some(operation) = self.0.get(&local)
            && operation.opcode == Opcode::Add
        {
            for &source in &operation.sources {
                self.add_terms(source, terms);
            }
        } else {
            terms.push(value);
        }
    }

    /// Where the attribute store at word `index` writes, if its address has
    /// the proven form.
    fn target(&self, layout: &MeshLayout, index: Value) -> Option<Target> {
        let byte_address = match self.resolve(index) {
            Value::Constant(word) => Value::Constant(word.checked_mul(WORD_BYTES)?),
            _ => {
                let (byte_address, WORD_SHIFT) =
                    self.with_constant(index, Opcode::ShiftRightU32)?
                else {
                    return None;
                };
                byte_address
            }
        };
        let mut terms = Vec::new();
        self.add_terms(byte_address, &mut terms);
        let (mut group, mut lane, mut constant) = (None, None, 0u32);
        for term in terms {
            match self.term(term)? {
                Term::Group { element, bytes } => {
                    if group.replace((element, bytes)).is_some() {
                        return None;
                    }
                }
                Term::Lane(element) => {
                    if lane.replace(element).is_some() {
                        return None;
                    }
                }
                Term::Constant(value) => constant = constant.wrapping_add(value),
            }
        }
        // The dynamic terms are whole words, so the constant's low bits do
        // not reach the word index.
        let word = constant / WORD_BYTES;
        let primitive_base = layout.primitive_base();
        let (per_primitive, lines, count, word) = if word < primitive_base {
            (false, &layout.vertex_lines, layout.max_vertices, word)
        } else {
            let word = word - primitive_base;
            (true, &layout.primitive_lines, layout.max_primitives, word)
        };
        let group_words = GROUP_ELEMENTS * u32::try_from(lines.len()).ok()?;
        if group_words == 0 {
            return None;
        }
        if group.is_some_and(|(_, bytes)| bytes != group_words * WORD_BYTES) {
            return None;
        }
        let line = word % group_words / GROUP_ELEMENTS;
        let lane_offset = word % GROUP_ELEMENTS;
        // A lane term plus a lane in the constant could carry into the next
        // line.
        if lane.is_some() && lane_offset != 0 {
            return None;
        }
        let offset = word / group_words * GROUP_ELEMENTS + lane_offset;
        // The stage's end copies no element past the count, which a dynamic
        // element within the last group could name when the count does not
        // fill it.
        let dynamic = group.is_some() || lane.is_some();
        if offset >= count || dynamic && count % GROUP_ELEMENTS != 0 {
            return None;
        }
        Some(Target {
            attribute: lines[line as usize],
            per_primitive,
            group: group.map(|(element, _)| element),
            lane,
            offset,
        })
    }
}

/// The targets of `graph`'s attribute stores, by block and operation
/// index, or `None` if one is not proven or the graph reads the region.
fn targets(layout: &MeshLayout, graph: &SsaGraph) -> Option<HashMap<(usize, usize), Target>> {
    let definitions = Definitions::new(graph);
    let mut targets = HashMap::new();
    for (block_index, block) in graph.graph.blocks.iter().enumerate() {
        for (index, operation) in block.operations.iter().enumerate() {
            match operation.opcode {
                Opcode::StoreMemory {
                    space: MemorySpace::MeshAttributes,
                    width: MemoryWidth::Word,
                } => {
                    let target = definitions.target(layout, operation.sources[0])?;
                    targets.insert((block_index, index), target);
                }
                Opcode::LoadMemory { space }
                | Opcode::StoreMemory { space, .. }
                | Opcode::AtomicMemory { space, .. }
                | Opcode::CompareExchangeMemory { space, .. }
                    if space == MemorySpace::MeshAttributes =>
                {
                    return None;
                }
                _ => {}
            }
        }
    }
    Some(targets)
}

/// The element a store writes, computed by operations `builder` emits.
fn element(builder: &mut Builder, target: &Target) -> Value {
    let mut masked = |value, mask| builder.binary(Opcode::BitwiseAnd, value, Value::Constant(mask));
    let dynamic = match (target.group, target.lane) {
        (Some(group), Some(lane)) if group == lane => Some(group),
        (Some(group), Some(lane)) => {
            let group = masked(group, !LANE_MASK);
            let lane = masked(lane, LANE_MASK);
            Some(builder.binary(Opcode::Add, group, lane))
        }
        (Some(group), None) => Some(masked(group, !LANE_MASK)),
        (None, Some(lane)) => Some(masked(lane, LANE_MASK)),
        (None, None) => None,
    };
    match dynamic {
        None => Value::Constant(target.offset),
        Some(element) if target.offset == 0 => element,
        Some(element) => builder.binary(Opcode::Add, element, Value::Constant(target.offset)),
    }
}

/// Rewrites `graph`'s attribute stores at `targets` to output stores.
fn rewrite(
    graph: &mut SsaGraph,
    mut targets: HashMap<(usize, usize), Target>,
) -> Result<(), ShaderError> {
    let next_local = graph
        .next_local()
        .ok_or(ShaderError::Graph(GraphError::ValueLimit))?;
    let mut builder = Builder::with_next_local(next_local);
    for (block_index, block) in graph.graph.blocks.iter_mut().enumerate() {
        for (index, operation) in std::mem::take(&mut block.operations)
            .into_iter()
            .enumerate()
        {
            match targets.remove(&(block_index, index)) {
                Some(target) => {
                    let element = element(&mut builder, &target);
                    builder.effect(
                        Opcode::StoreMeshOutput {
                            attribute: target.attribute,
                            per_primitive: target.per_primitive,
                        },
                        [element, operation.sources[1]],
                    );
                }
                None => builder.operations.push(operation),
            }
        }
        block.operations = std::mem::take(&mut builder.operations);
    }
    Ok(())
}

impl MeshLayout {
    /// Makes a mesh program's attribute stores direct, rewriting them in
    /// `graphs`, if every one is proven and the cull flag the direct form
    /// adds fits the host's output memory. Otherwise the program and the
    /// layout stay staged.
    pub(crate) fn store_attributes_directly<'a>(
        &mut self,
        graphs: impl Iterator<Item = &'a mut SsaGraph>,
        limits: &MeshLimits,
    ) -> Result<(), ShaderError> {
        let mut graphs: Vec<_> = graphs.collect();
        let Some(targets) = graphs
            .iter()
            .map(|graph| targets(self, graph))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(());
        };
        self.attribute_stores = AttributeStores::Direct;
        if self.output_memory_bytes(limits) > u64::from(limits.output_memory_bytes) {
            self.attribute_stores = AttributeStores::Staged;
            return Ok(());
        }
        for (graph, targets) in graphs.iter_mut().zip(targets) {
            rewrite(graph, targets)?;
        }
        Ok(())
    }
}
