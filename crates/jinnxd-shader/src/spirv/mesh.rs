//! Task and mesh modules. The stage buffer regions live in workgroup memory
//! (the task output region in task payload memory) and the program's returns
//! all reach the stage's end, which this module emits: a task program launches
//! its mesh workgroups, and a mesh program declares its output counts and
//! moves each element's lines from the attribute region to the outputs they
//! name: the position, point size and generics per vertex, and the primitive
//! identifier, layer, viewport and generics per primitive. A mesh program
//! whose attribute stores go straight to the outputs
//! ([`AttributeStores::Direct`]) has no attribute region: it declares its
//! maximum counts at its start and at its end culls the primitives past the
//! count it wrote.
//!
//! A task program run as compute ([`TaskPayload::Stored`]) keeps the task
//! output region in workgroup memory and ends by storing it at its workgroup's
//! payload slot, and its launch record after all slots, from the address in
//! the pushed block's [`crate::blocks::TASK_PAYLOADS_ENTRY`]; the mesh program starts by
//! loading the slot of its draw index into its own workgroup copy of the
//! region.
use super::*;
use crate::blocks::PushedValue;
use crate::mesh::{
    AttributeStores, GROUP_ELEMENTS, MAP_INDICES, MeshGenerics, MeshLayout, MeshOutput,
    MeshTopology, POSITION, TaskPayload,
};
use std::collections::BTreeSet;
use std::collections::btree_map::Entry;

/// The payload word that holds the mesh workgroup count.
const TASK_COUNT_WORD: u32 = 1;
/// The words of a stored launch record: the mesh workgroup count in x, then
/// one in y and z (`VkDrawMeshTasksIndirectCommandEXT`).
const LAUNCH_RECORD_WORDS: u32 = 3;
/// The position's z and w components.
const DEPTH: u32 = 2;
const W: u32 = 3;

fn builtin(output: MeshOutput) -> Option<spv::BuiltIn> {
    match output {
        MeshOutput::Generic(_) => None,
        MeshOutput::Position => Some(spv::BuiltIn::Position),
        MeshOutput::PointSize => Some(spv::BuiltIn::PointSize),
        MeshOutput::PrimitiveId => Some(spv::BuiltIn::PrimitiveId),
        MeshOutput::Layer => Some(spv::BuiltIn::Layer),
        MeshOutput::ViewportIndex => Some(spv::BuiltIn::ViewportIndex),
    }
}

/// A declared per-element output array: the variable, a pointer type to its
/// scalars and whether those are floats.
#[derive(Clone, Copy)]
struct OutputArray {
    variable: u32,
    pointer: u32,
    float: bool,
}

/// One line's move from the attribute region to an output.
struct LineCopy {
    /// The line's first word within its element group.
    line_word: u32,
    output: OutputArray,
    component: Option<u32>,
    /// For the position's z with depth conversion, the w line's first word.
    depth_w_word: Option<u32>,
}

/// The vertices or the primitives of a mesh program: where their groups
/// start in the attribute region, the words per group and the line copies.
struct Elements {
    base: u32,
    group_words: u32,
    copies: Vec<LineCopy>,
}

/// How a mesh program's attribute words reach its outputs, with what the
/// stage's end needs for it.
enum OutputForm {
    /// The stage's end copies the lines of each element.
    Staged {
        vertices: Elements,
        primitives: Elements,
    },
    /// Stores write the outputs; the stage's end sets each primitive's
    /// `CullPrimitiveEXT` flag, in this array of blocks.
    Direct { cull: u32 },
}

/// A mesh program's declared output arrays, by whether they are per
/// primitive and by output.
type OutputArrays = BTreeMap<(bool, MeshOutput), OutputArray>;

pub(super) struct MeshModule {
    layout: MeshLayout,
    /// Whether positions are converted from the guest's [-1, 1] depth range.
    convert_depth: bool,
    outputs: OutputArrays,
    /// A mesh program's form, once its outputs are declared.
    form: Option<OutputForm>,
    primitive_indices: u32,
    default_point_size: Option<OutputArray>,
    /// With a stored payload, the built-in input this module declares for the
    /// payload slot: the draw index of a mesh program, the workgroup id of a
    /// task program whose interfaces do not declare it.
    slot_input: Option<u32>,
}

impl MeshModule {
    pub(super) fn layout(&self) -> &MeshLayout {
        &self.layout
    }

    pub(super) fn new(layout: MeshLayout, convert_depth: bool) -> Self {
        Self {
            layout,
            convert_depth,
            outputs: BTreeMap::new(),
            form: None,
            primitive_indices: 0,
            default_point_size: None,
            slot_input: None,
        }
    }

    /// The words of a stage buffer region, which accesses are clamped to.
    pub(super) fn region_words(&self, space: ir::MemorySpace) -> Option<u32> {
        match space {
            ir::MemorySpace::TaskPayload => Some(self.layout.payload_words),
            ir::MemorySpace::MeshAttributes => Some(self.layout.attribute_words()),
            ir::MemorySpace::MeshMap => Some(self.layout.map_bytes()),
            ir::MemorySpace::MeshPrimitiveCount => Some(1),
            ir::MemorySpace::Local(_)
            | ir::MemorySpace::Shared
            | ir::MemorySpace::FragmentExchange => None,
        }
    }
}

impl Emitter {
    /// SPIR-V 1.4 entry points list every global variable they use, not only
    /// their inputs and outputs.
    pub(super) fn list_global_interfaces(&mut self) {
        let listed: BTreeSet<u32> = self.interfaces.iter().copied().collect();
        let globals: Vec<u32> = self
            .b
            .module_ref()
            .types_global_values
            .iter()
            .filter(|instruction| {
                instruction.class.opcode == spv::Op::Variable
                    && instruction.operands.first()
                        != Some(&Operand::StorageClass(spv::StorageClass::Function))
            })
            .filter_map(|instruction| instruction.result_id)
            .filter(|id| !listed.contains(id))
            .collect();
        let entry = self.function_ids[0];
        let point = self
            .b
            .module_mut()
            .entry_points
            .iter_mut()
            .find(|point| point.operands.get(1) == Some(&Operand::IdRef(entry)))
            .expect("declared entry point");
        point
            .operands
            .extend(globals.into_iter().map(Operand::IdRef));
    }

    /// Declares the stage buffer regions and, for a mesh program, its
    /// outputs.
    pub(super) fn declare_mesh(&mut self, mut module: MeshModule) {
        let payload = module.layout.payload;
        // A task program run as compute uses no mesh shading instruction.
        if self.stage == Stage::Mesh || payload != TaskPayload::Stored {
            self.b.extension("SPV_EXT_mesh_shader");
            self.b.capability(spv::Capability::MeshShadingEXT);
        }
        // Without a task program nothing writes the task output region, so
        // a mesh program keeps it private and reads zeros from it.
        let payload_class = match payload {
            TaskPayload::None => spv::StorageClass::Private,
            TaskPayload::Launched => spv::StorageClass::TaskPayloadWorkgroupEXT,
            TaskPayload::Stored => spv::StorageClass::Workgroup,
        };
        let mut regions = vec![(ir::MemorySpace::TaskPayload, payload_class)];
        if self.stage == Stage::Mesh {
            let staged = module.layout.attribute_stores == AttributeStores::Staged;
            regions.extend(
                [
                    staged.then_some(ir::MemorySpace::MeshAttributes),
                    Some(ir::MemorySpace::MeshMap),
                    Some(ir::MemorySpace::MeshPrimitiveCount),
                ]
                .into_iter()
                .flatten()
                .map(|space| (space, spv::StorageClass::Workgroup)),
            );
        }
        for (space, class) in regions {
            let length = self.constant(module.region_words(space).unwrap());
            let array = self.b.type_array(self.uint, length);
            let pointer = self.b.type_pointer(None, class, array);
            let initializer =
                (class == spv::StorageClass::Private).then(|| self.b.constant_null(array));
            let variable = self.b.variable(pointer, None, class, initializer);
            let pointer = self.b.type_pointer(None, class, self.uint);
            self.memories.insert(
                space,
                Resource {
                    variable,
                    pointer,
                    storage: class,
                },
            );
        }
        if self.stage == Stage::Mesh {
            self.declare_mesh_outputs(&mut module);
        }
        self.mesh = Some(module);
    }

    fn declare_mesh_outputs(&mut self, module: &mut MeshModule) {
        let topology = module.layout.topology;
        let index_type = self.primitive_index_type(topology);
        let primitives = self.constant(module.layout.max_primitives);
        let array = self.b.type_array(index_type, primitives);
        let builtin = match topology {
            MeshTopology::Points => spv::BuiltIn::PrimitivePointIndicesEXT,
            MeshTopology::Triangles => spv::BuiltIn::PrimitiveTriangleIndicesEXT,
        };
        module.primitive_indices = self.output_variable(array, Some(builtin), None, false);
        let layout = &module.layout;
        let generics = layout.generics();
        module.default_point_size = layout.uses_default_point_size().then(|| {
            self.output_array(MeshOutput::PointSize, false, layout.max_vertices, generics)
        });
        for (lines, per_primitive, elements) in [
            (&layout.vertex_lines, false, layout.max_vertices),
            (&layout.primitive_lines, true, layout.max_primitives),
        ] {
            for &line in lines {
                let Some((output, _)) = MeshOutput::of(line, per_primitive) else {
                    continue;
                };
                if let Entry::Vacant(entry) = module.outputs.entry((per_primitive, output)) {
                    entry.insert(self.output_array(output, per_primitive, elements, generics));
                }
            }
        }
        module.form = Some(match layout.attribute_stores {
            AttributeStores::Staged => {
                let mut vertices = element_copies(&layout.vertex_lines, false, &module.outputs);
                if module.convert_depth {
                    add_depth_conversion(&layout.vertex_lines, &mut vertices);
                }
                OutputForm::Staged {
                    vertices: Elements {
                        base: 0,
                        group_words: GROUP_ELEMENTS * layout.vertex_lines.len() as u32,
                        copies: vertices,
                    },
                    primitives: Elements {
                        base: layout.primitive_base(),
                        group_words: GROUP_ELEMENTS * layout.primitive_lines.len() as u32,
                        copies: element_copies(&layout.primitive_lines, true, &module.outputs),
                    },
                }
            }
            AttributeStores::Direct => {
                // The flag is the member of a per-primitive block, the form
                // spirv-val accepts for `CullPrimitiveEXT`.
                let block = self.b.type_struct([self.boolean]);
                self.b.decorate(block, spv::Decoration::Block, []);
                self.b.member_decorate(
                    block,
                    0,
                    spv::Decoration::BuiltIn,
                    [Operand::BuiltIn(spv::BuiltIn::CullPrimitiveEXT)],
                );
                self.b
                    .member_decorate(block, 0, spv::Decoration::PerPrimitiveEXT, []);
                let array = self.b.type_array(block, primitives);
                let cull = self.output_variable(array, None, None, true);
                OutputForm::Direct { cull }
            }
        });
    }

    fn output_array(
        &mut self,
        output: MeshOutput,
        per_primitive: bool,
        elements: u32,
        generics: MeshGenerics,
    ) -> OutputArray {
        if output == MeshOutput::ViewportIndex {
            self.b.capability(spv::Capability::MultiViewport);
        }
        let scalar = if output.float() {
            self.float
        } else {
            self.uint
        };
        let element = if output.vector() {
            self.b.type_vector(scalar, 4)
        } else {
            scalar
        };
        let count = self.constant(elements);
        let array = self.b.type_array(element, count);
        let location = match output {
            MeshOutput::Generic(generic) => Some(generics.location(generic)),
            _ => None,
        };
        let variable = self.output_variable(array, builtin(output), location, per_primitive);
        OutputArray {
            variable,
            pointer: self.b.type_pointer(None, spv::StorageClass::Output, scalar),
            float: output.float(),
        }
    }

    fn output_variable(
        &mut self,
        ty: u32,
        builtin: Option<spv::BuiltIn>,
        location: Option<u32>,
        per_primitive: bool,
    ) -> u32 {
        let pointer = self.b.type_pointer(None, spv::StorageClass::Output, ty);
        let variable = self
            .b
            .variable(pointer, None, spv::StorageClass::Output, None);
        if let Some(builtin) = builtin {
            self.b.decorate(
                variable,
                spv::Decoration::BuiltIn,
                [Operand::BuiltIn(builtin)],
            );
        }
        if let Some(location) = location {
            self.b.decorate(
                variable,
                spv::Decoration::Location,
                [Operand::LiteralBit32(location)],
            );
        }
        if per_primitive {
            self.b
                .decorate(variable, spv::Decoration::PerPrimitiveEXT, []);
        }
        self.interfaces.push(variable);
        variable
    }

    /// Clamps a stage buffer word index to its region, as the console's
    /// stage buffer keeps accesses within it.
    pub(super) fn stage_buffer_index(&mut self, space: ir::MemorySpace, index: u32) -> u32 {
        let Some(words) = self.mesh.as_ref().and_then(|mesh| mesh.region_words(space)) else {
            return index;
        };
        self.at_most(index, words - 1)
    }

    fn at_most(&mut self, value: u32, maximum: u32) -> u32 {
        let maximum = self.constant(maximum);
        self.glsl(self.uint, spv::GlslStd450Op::UMin, &[value, maximum])
    }

    pub(super) fn workgroup_barrier(&mut self) {
        let scope = self.constant(spv::Scope::Workgroup as u32);
        let semantics = self.constant(
            (spv::MemorySemantics::ACQUIRE_RELEASE | spv::MemorySemantics::WORKGROUP_MEMORY).bits(),
        );
        self.b.control_barrier(scope, scope, semantics).unwrap();
    }

    fn region_pointer(&mut self, space: ir::MemorySpace, index: u32) -> u32 {
        let resource = self.memories[&space];
        self.b
            .access_chain(resource.pointer, None, resource.variable, [index])
            .unwrap()
    }

    fn region_word(&mut self, space: ir::MemorySpace, index: u32) -> u32 {
        let pointer = self.region_pointer(space, index);
        self.load(pointer)
    }

    /// Declares the built-in input that names the payload slot of a stored
    /// payload, unless the program's interfaces declare it. Runs after the
    /// interfaces are declared and before any function.
    pub(super) fn declare_payload_slot(&mut self) {
        let Some(module) = &self.mesh else {
            return;
        };
        if module.layout.payload != TaskPayload::Stored {
            return;
        }
        let (builtin, ty) = match self.stage {
            Stage::Mesh => {
                self.b.capability(spv::Capability::DrawParameters);
                (spv::BuiltIn::DrawIndex, self.uint)
            }
            Stage::Task => {
                let workgroup = Attribute::BuiltIn(spv::BuiltIn::WorkgroupId);
                if self.io.contains_key(&(false, workgroup, 0)) {
                    return;
                }
                (spv::BuiltIn::WorkgroupId, self.b.type_vector(self.uint, 3))
            }
            _ => return,
        };
        let pointer = self.b.type_pointer(None, spv::StorageClass::Input, ty);
        let variable = self
            .b
            .variable(pointer, None, spv::StorageClass::Input, None);
        self.b.decorate(
            variable,
            spv::Decoration::BuiltIn,
            [Operand::BuiltIn(builtin)],
        );
        self.interfaces.push(variable);
        self.mesh.as_mut().unwrap().slot_input = Some(variable);
    }

    /// The payload slot of this workgroup's stored payload: the draw index of
    /// a mesh workgroup, the linear workgroup index of a task workgroup, whose
    /// dispatch is one-dimensional.
    fn payload_slot(&mut self) -> u32 {
        let slot_input = self.mesh.as_ref().and_then(|module| module.slot_input);
        match (self.stage, slot_input) {
            (Stage::Mesh, Some(variable)) => self.load(variable),
            (_, Some(variable)) => {
                let pointer = self
                    .b
                    .type_pointer(None, spv::StorageClass::Input, self.uint);
                let x = self.constant(0);
                let component = self.b.access_chain(pointer, None, variable, [x]).unwrap();
                self.load(component)
            }
            (_, None) => {
                self.load_attribute(Attribute::BuiltIn(spv::BuiltIn::WorkgroupId), 0, false)
            }
        }
    }

    /// Starts the stage with a zero count, stored by the first invocation: a
    /// task program launches no mesh workgroups and a mesh program emits no
    /// primitives unless it writes the count. The host leaves both counts
    /// undefined. A mesh program with a stored payload loads it first. A
    /// mesh program with direct attribute stores first declares its maximum
    /// counts, which must precede any output store.
    pub(super) fn stage_prologue(&mut self) {
        let (space, word) = match self.stage {
            Stage::Task => (ir::MemorySpace::TaskPayload, TASK_COUNT_WORD),
            Stage::Mesh => (ir::MemorySpace::MeshPrimitiveCount, 0),
            _ => return,
        };
        if let Some(layout) = self
            .mesh
            .as_ref()
            .map(MeshModule::layout)
            .filter(|layout| layout.attribute_stores == AttributeStores::Direct)
        {
            let (vertices, primitives) = (layout.max_vertices, layout.max_primitives);
            let [vertices, primitives] = [vertices, primitives].map(|count| self.constant(count));
            self.b.set_mesh_outputs_ext(vertices, primitives).unwrap();
        }
        let invocation = self.load_attribute(
            Attribute::BuiltIn(spv::BuiltIn::LocalInvocationId),
            0,
            false,
        );
        let zero = self.constant(0);
        let first = self
            .b
            .i_equal(self.boolean, None, invocation, zero)
            .unwrap();
        self.if_then(first, |e| {
            let index = e.constant(word);
            let pointer = e.region_pointer(space, index);
            e.store(pointer, zero);
        });
        let stored = self
            .mesh
            .as_ref()
            .is_some_and(|module| module.layout.payload == TaskPayload::Stored);
        if self.stage == Stage::Mesh && stored {
            self.load_stored_payload();
        }
        self.workgroup_barrier();
    }

    /// Copies the payload slot of this mesh workgroup's draw into the task
    /// output region.
    fn load_stored_payload(&mut self) {
        let layout = &self.mesh.as_ref().unwrap().layout;
        let (words, threads) = (layout.payload_words, layout.threads);
        let base = self.task_payloads_address();
        let slot = self.payload_slot();
        let slot_words = self.constant(words);
        let start = self.b.i_mul(self.uint, None, slot, slot_words).unwrap();
        self.each_element(slot_words, threads, |e, word| {
            let offset = e.b.i_add(e.uint, None, start, word).unwrap();
            let source = e.block_storage_pointer(base, offset);
            let value = e.load_aligned(e.uint, source, 4);
            let target = e.region_pointer(ir::MemorySpace::TaskPayload, word);
            e.store(target, value);
        });
    }

    /// Emits `body` in a block that runs when `condition` holds.
    fn if_then(&mut self, condition: u32, body: impl FnOnce(&mut Self)) {
        let [inside, merge] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(condition, inside, merge, [])
            .unwrap();
        self.begin(inside);
        body(self);
        self.b.branch(merge).unwrap();
        self.begin(merge);
    }

    /// Ends the current function. The entry function of a task or mesh
    /// program ends the stage instead of returning.
    pub(super) fn function_return(&mut self) {
        let stored = self
            .mesh
            .as_ref()
            .is_some_and(|module| module.layout.payload == TaskPayload::Stored);
        match self.stage {
            Stage::Task if self.emitting_entry() && stored => {
                self.store_task_launch();
                self.b.ret().unwrap();
            }
            Stage::Task if self.emitting_entry() => self.launch_mesh_workgroups(),
            Stage::Mesh if self.emitting_entry() => {
                self.write_mesh_outputs();
                self.b.ret().unwrap();
            }
            _ => self.b.ret().unwrap(),
        }
    }

    /// Launches the mesh workgroup count the task program wrote, at most the
    /// host's limit, passing the task output region as the payload.
    fn launch_mesh_workgroups(&mut self) {
        self.workgroup_barrier();
        let index = self.constant(TASK_COUNT_WORD);
        let written = self.region_word(ir::MemorySpace::TaskPayload, index);
        let limit = self.mesh.as_ref().unwrap().layout.max_mesh_workgroups;
        let count = self.at_most(written, limit);
        let one = self.constant(1);
        let payload = self.memories[&ir::MemorySpace::TaskPayload].variable;
        self.b
            .emit_mesh_tasks_ext(count, one, one, Some(payload))
            .unwrap();
    }

    /// Stores the task output region at this workgroup's payload slot and,
    /// from the first invocation, the launch record of the mesh workgroup
    /// count the program wrote, at most the host's limit. A workgroup past the
    /// slots the draw has room for stores nothing.
    fn store_task_launch(&mut self) {
        self.workgroup_barrier();
        let layout = &self.mesh.as_ref().unwrap().layout;
        let (words, threads, limit) = (
            layout.payload_words,
            layout.threads,
            layout.max_mesh_workgroups,
        );
        let slot = self.payload_slot();
        let slots = self.pushed_value(PushedValue::TaskGroups);
        let within = self.b.u_less_than(self.boolean, None, slot, slots).unwrap();
        self.if_then(within, |e| {
            let base = e.task_payloads_address();
            let slot_words = e.constant(words);
            let index = e.constant(TASK_COUNT_WORD);
            let written = e.region_word(ir::MemorySpace::TaskPayload, index);
            let count = e.at_most(written, limit);
            let zero = e.constant(0);
            // A zero-count workgroup launches no mesh workgroups, so nothing reads its payload.
            let emits = e.b.i_not_equal(e.boolean, None, count, zero).unwrap();
            e.if_then(emits, |e| {
                let start = e.b.i_mul(e.uint, None, slot, slot_words).unwrap();
                e.each_element(slot_words, threads, |e, word| {
                    let value = e.region_word(ir::MemorySpace::TaskPayload, word);
                    let offset = e.b.i_add(e.uint, None, start, word).unwrap();
                    let target = e.block_storage_pointer(base, offset);
                    e.store_aligned(target, value, 4);
                });
            });
            let invocation = e.load_attribute(
                Attribute::BuiltIn(spv::BuiltIn::LocalInvocationId),
                0,
                false,
            );
            let first = e.b.i_equal(e.boolean, None, invocation, zero).unwrap();
            e.if_then(first, |e| {
                let one = e.constant(1);
                // The records follow the payloads of all slots.
                let payloads = e.b.i_mul(e.uint, None, slots, slot_words).unwrap();
                let record_words = e.constant(LAUNCH_RECORD_WORDS);
                let record = e.b.i_mul(e.uint, None, slot, record_words).unwrap();
                let record = e.b.i_add(e.uint, None, payloads, record).unwrap();
                for (word, value) in [count, one, one].into_iter().enumerate() {
                    let word = e.constant(word as u32);
                    let offset = e.b.i_add(e.uint, None, record, word).unwrap();
                    let target = e.block_storage_pointer(base, offset);
                    e.store_aligned(target, value, 4);
                }
            });
        });
    }

    fn write_mesh_outputs(&mut self) {
        self.workgroup_barrier();
        let module = self.mesh.take().expect("declared mesh module");
        let layout = &module.layout;
        let zero = self.constant(0);
        let written = self.region_word(ir::MemorySpace::MeshPrimitiveCount, zero);
        let primitives = self.at_most(written, layout.max_primitives);
        let vertices = self.constant(layout.max_vertices);
        match module.form.as_ref().expect("declared mesh outputs") {
            OutputForm::Staged {
                vertices: vertex_copies,
                primitives: primitive_copies,
            } => {
                self.b.set_mesh_outputs_ext(vertices, primitives).unwrap();
                // Without a primitive no vertex is drawn, so nothing is copied.
                let emits = self
                    .b
                    .i_not_equal(self.boolean, None, primitives, zero)
                    .unwrap();
                self.if_then(emits, |e| {
                    e.each_element(vertices, layout.threads, |e, vertex| {
                        e.copy_element(vertex_copies, vertex);
                        e.store_default_point_size(&module, vertex);
                    });
                    e.each_element(primitives, layout.threads, |e, primitive| {
                        e.copy_primitive_indices(&module, primitive);
                        e.copy_element(primitive_copies, primitive);
                    });
                });
            }
            &OutputForm::Direct { cull } => {
                if module.default_point_size.is_some() {
                    self.each_element(vertices, layout.threads, |e, vertex| {
                        e.store_default_point_size(&module, vertex);
                    });
                }
                // Every declared primitive gets vertex indices within the
                // vertex count; those past the written count are culled.
                let declared = self.constant(layout.max_primitives);
                self.each_element(declared, layout.threads, |e, primitive| {
                    e.copy_primitive_indices(&module, primitive);
                    let culled =
                        e.b.u_greater_than_equal(e.boolean, None, primitive, primitives)
                            .unwrap();
                    let pointer_type = e.b.type_pointer(None, spv::StorageClass::Output, e.boolean);
                    let flag = e.constant(0);
                    let pointer =
                        e.b.access_chain(pointer_type, None, cull, [primitive, flag])
                            .unwrap();
                    e.store(pointer, culled);
                });
            }
        }
        self.mesh = Some(module);
    }

    /// Stores point size 1 for `vertex` when the program writes none.
    fn store_default_point_size(&mut self, module: &MeshModule, vertex: u32) {
        if let Some(point_size) = module.default_point_size {
            let pixel = self.constant_bits(self.float, 1.0f32.to_bits());
            self.store_component(point_size, None, vertex, pixel);
        }
    }

    /// Stores word `value` of an attribute line, per vertex or per primitive,
    /// at `element`, at most the last, of the output the line names.
    ///
    /// A dynamic element at or past the maximum count so lands on the last
    /// element of this output, where a staged store clamps its word index to
    /// the attribute region's last word, a word of another line
    /// (`stage_buffer_index`). Both clamp an access the console keeps inside
    /// the stage buffer; a guard to match them would add a branch per store
    /// and stop the driver combining component stores.
    pub(super) fn store_mesh_output(
        &mut self,
        attribute: u16,
        per_primitive: bool,
        element: u32,
        value: u32,
    ) {
        let Some((output, component)) = MeshOutput::of(attribute, per_primitive) else {
            return;
        };
        let module = self.mesh.as_ref().expect("declared mesh module");
        let array = module.outputs[&(per_primitive, output)];
        let count = if per_primitive {
            module.layout.max_primitives
        } else {
            module.layout.max_vertices
        };
        let element = self.at_most(element, count - 1);
        let word = self.output_word(array, value);
        self.store_component(array, component, element, word);
    }

    /// Emits a loop running `body` for this invocation's elements below
    /// `count`: its invocation index, then every `threads` elements after it.
    fn each_element(&mut self, count: u32, threads: u32, body: impl FnOnce(&mut Self, u32)) {
        let first = self.load_attribute(
            Attribute::BuiltIn(spv::BuiltIn::LocalInvocationId),
            0,
            false,
        );
        let stride = self.constant(threads);
        let before = self.current_label;
        let [header, inside, continuing, merge, next] = [(); 5].map(|()| self.b.id());
        self.b.branch(header).unwrap();
        self.begin(header);
        let element = self
            .b
            .phi(self.uint, None, [(first, before), (next, continuing)])
            .unwrap();
        let remaining = self
            .b
            .u_less_than(self.boolean, None, element, count)
            .unwrap();
        self.b
            .loop_merge(merge, continuing, spv::LoopControl::NONE, [])
            .unwrap();
        self.b
            .branch_conditional(remaining, inside, merge, [])
            .unwrap();
        self.begin(inside);
        body(self, element);
        self.b.branch(continuing).unwrap();
        self.begin(continuing);
        self.b
            .i_add(self.uint, Some(next), element, stride)
            .unwrap();
        self.b.branch(header).unwrap();
        self.begin(merge);
    }

    /// Moves `element`'s word of each line to its output.
    fn copy_element(&mut self, elements: &Elements, element: u32) {
        let shift = self.constant(GROUP_ELEMENTS.trailing_zeros());
        let lane_mask = self.constant(GROUP_ELEMENTS - 1);
        let group = self
            .b
            .shift_right_logical(self.uint, None, element, shift)
            .unwrap();
        let group_words = self.constant(elements.group_words);
        let group_start = self.b.i_mul(self.uint, None, group, group_words).unwrap();
        let lane = self
            .b
            .bitwise_and(self.uint, None, element, lane_mask)
            .unwrap();
        let element_word = self.b.i_add(self.uint, None, group_start, lane).unwrap();
        for copy in &elements.copies {
            let word = self.attribute_word(element_word, elements.base + copy.line_word);
            let mut word = self.output_word(copy.output, word);
            if let Some(w_word) = copy.depth_w_word {
                word = self.converted_depth(word, element_word, elements.base + w_word);
            }
            self.store_component(copy.output, copy.component, element, word);
        }
    }

    /// An attribute word as `output`'s scalar type.
    fn output_word(&mut self, output: OutputArray, word: u32) -> u32 {
        if output.float {
            self.b.bitcast(self.float, None, word).unwrap()
        } else {
            word
        }
    }

    /// Stores `value` as `element`'s `component` of `output`, or as its
    /// value if the output is a scalar.
    fn store_component(
        &mut self,
        output: OutputArray,
        component: Option<u32>,
        element: u32,
        value: u32,
    ) {
        let mut indices = vec![element];
        indices.extend(component.map(|component| self.constant(component)));
        let pointer = self
            .b
            .access_chain(output.pointer, None, output.variable, indices)
            .unwrap();
        self.store(pointer, value);
    }

    /// The attribute region word `line_word` words past `element_word`.
    fn attribute_word(&mut self, element_word: u32, line_word: u32) -> u32 {
        let offset = self.constant(line_word);
        let index = self.b.i_add(self.uint, None, element_word, offset).unwrap();
        self.region_word(ir::MemorySpace::MeshAttributes, index)
    }

    /// Maps the depth `z` from [-w, w] to [0, w]: (z + w) / 2, with w read
    /// from the element's w line.
    fn converted_depth(&mut self, z: u32, element_word: u32, w_word: u32) -> u32 {
        let w = self.attribute_word(element_word, w_word);
        let w = self.b.bitcast(self.float, None, w).unwrap();
        let sum = self.b.f_add(self.float, None, z, w).unwrap();
        let half = self.constant_bits(self.float, 0.5f32.to_bits());
        self.b.f_mul(self.float, None, sum, half).unwrap()
    }

    fn primitive_index_type(&mut self, topology: MeshTopology) -> u32 {
        match topology {
            MeshTopology::Points => self.uint,
            MeshTopology::Triangles => self
                .b
                .type_vector(self.uint, topology.vertices_per_primitive()),
        }
    }

    /// Stores the primitive's map bytes as its vertex indices, each at most
    /// the last vertex.
    fn copy_primitive_indices(&mut self, module: &MeshModule, primitive: u32) {
        let topology = module.layout.topology;
        let count = topology.vertices_per_primitive();
        let stride = self.constant(count);
        let offset = self.b.i_mul(self.uint, None, primitive, stride).unwrap();
        let start = self.constant(MAP_INDICES);
        let first_byte = self.b.i_add(self.uint, None, offset, start).unwrap();
        let indices: Vec<u32> = (0..count)
            .map(|corner| {
                let offset = self.constant(corner);
                let byte = self.b.i_add(self.uint, None, first_byte, offset).unwrap();
                let index = self.region_word(ir::MemorySpace::MeshMap, byte);
                self.at_most(index, module.layout.max_vertices - 1)
            })
            .collect();
        let index_type = self.primitive_index_type(topology);
        let value = match topology {
            MeshTopology::Points => indices[0],
            MeshTopology::Triangles => self
                .b
                .composite_construct(index_type, None, indices)
                .unwrap(),
        };
        let pointer_type = self
            .b
            .type_pointer(None, spv::StorageClass::Output, index_type);
        let pointer = self
            .b
            .access_chain(pointer_type, None, module.primitive_indices, [primitive])
            .unwrap();
        self.store(pointer, value);
    }
}

/// The copies of `lines` to the declared `outputs`.
fn element_copies(lines: &[u16], per_primitive: bool, outputs: &OutputArrays) -> Vec<LineCopy> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(index, &line)| {
            let (output, component) = MeshOutput::of(line, per_primitive)?;
            Some(LineCopy {
                line_word: index as u32 * GROUP_ELEMENTS,
                output: outputs[&(per_primitive, output)],
                component,
                depth_w_word: None,
            })
        })
        .collect()
}

/// Converts the depth of the position's z line, when the program writes
/// both z and w.
fn add_depth_conversion(lines: &[u16], copies: &mut [LineCopy]) {
    let word = |component: u32| {
        let line = POSITION + component as u16 * 4;
        lines
            .iter()
            .position(|&address| address == line)
            .map(|index| index as u32 * GROUP_ELEMENTS)
    };
    let (Some(z_word), Some(w_word)) = (word(DEPTH), word(W)) else {
        return;
    };
    if let Some(copy) = copies.iter_mut().find(|copy| copy.line_word == z_word) {
        copy.depth_w_word = Some(w_word);
    }
}
