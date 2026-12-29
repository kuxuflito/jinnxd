//! The packing of the fragment stage's inputs into the device's input
//! locations.
//!
//! A fragment shader that reads few varyings can still name a location past
//! the `maxFragmentInputComponents / 4` locations the device admits. Packing
//! moves the inputs the fragment stage reads to the lowest locations and
//! moves the matching outputs of the last pre-rasterization stage with them.
use super::StageSource;
use super::stage_interface::{Interface, module_hash, range_mask, rank, rewrite};
use crate::{Error, Result};
use ash::vk;
use rspirv::spirv::StorageClass;

/// Components of one interface location.
const COMPONENTS_PER_LOCATION: u32 = 4;

/// Packs the locations the fragment stage of `sources` reads, and the
/// outputs of the last pre-rasterization stage that write them, to the
/// lowest locations: a location the fragment stage reads moves to the
/// number of read locations below it, and the other outputs follow in
/// order. Both stages keep matching locations and components.
///
/// A fragment stage whose packed inputs still end past `components / 4`,
/// where `components` is `maxFragmentInputComponents`, fails with
/// [`Error::ShaderLimit`], which names the fragment module by its hash.
/// Built-in inputs have no location and do not count, as
/// VUID-RuntimeSpirv-Location-06272 states. Returns whether a user input
/// takes a value from the provoking vertex.
pub(super) fn pack_fragment_inputs(sources: &mut [StageSource], components: u32) -> Result<bool> {
    let Some(fragment) = sources
        .iter()
        .position(|source| source.stage == vk::ShaderStageFlags::FRAGMENT)
    else {
        return Ok(false);
    };
    let producer = [
        vk::ShaderStageFlags::GEOMETRY,
        vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        vk::ShaderStageFlags::VERTEX,
    ]
    .into_iter()
    .find_map(|stage| sources.iter().position(|source| source.stage == stage));
    let inputs = Interface::scan(&sources[fragment].words)?;
    let (mut read, input_ranges) = inputs.locations(StorageClass::Input)?;
    let outputs = producer
        .map(|producer| Interface::scan(&sources[producer].words))
        .transpose()?;
    let (written, output_ranges) = match &outputs {
        Some(outputs) => outputs.locations(StorageClass::Output)?,
        None => (0, Vec::new()),
    };
    // An output that shares a location with a read input moves with it as a
    // whole, so its locations stay contiguous.
    loop {
        let widened = output_ranges
            .iter()
            .map(|range| range_mask(range.first, range.count))
            .filter(|&range| range & read != 0)
            .fold(read, |mask, range| mask | range);
        if widened == read {
            break;
        }
        read = widened;
    }
    let packed = |location: u32| {
        if read & 1 << location != 0 {
            rank(read, location)
        } else {
            read.count_ones() + rank(written & !read, location)
        }
    };
    let used = input_ranges
        .iter()
        .map(|range| packed(range.first) + range.count)
        .max()
        .unwrap_or(0);
    let supported = components / COMPONENTS_PER_LOCATION;
    if used > supported {
        return Err(Error::ShaderLimit {
            limit: "maxFragmentInputComponents / 4 locations",
            shader: module_hash(&sources[fragment].words),
            used,
            supported,
        });
    }
    rewrite(&mut sources[fragment], &input_ranges, packed);
    if let Some(producer) = producer {
        rewrite(&mut sources[producer], &output_ranges, packed);
    }
    Ok(inputs.flat_vertex_input)
}

#[cfg(test)]
mod tests {
    use super::pack_fragment_inputs;
    use crate::Error;
    use crate::graphics::StageSource;
    use ash::vk;
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand},
        spirv::*,
    };

    /// The type of a test interface variable.
    #[derive(Clone, Copy)]
    enum Shape {
        Float,
        /// An array of vec4 values.
        Array(u32),
    }
    use Shape::{Array, Float};

    /// A module of `model` with one interface variable of `class` per
    /// `(location, shape)`, and a FragCoord input when `model` is the
    /// fragment stage.
    fn module(
        model: ExecutionModel,
        class: StorageClass,
        variables: &[(u32, Shape)],
    ) -> StageSource {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::Geometry);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let float = b.type_float(32, None);
        let vector = b.type_vector(float, 4);
        let uint = b.type_int(32, 0);
        let mut interface: Vec<_> = variables
            .iter()
            .map(|&(location, shape)| {
                let ty = match shape {
                    Float => float,
                    Array(length) => {
                        let length = b.constant_bit32(uint, length);
                        b.type_array(vector, length)
                    }
                };
                let pointer = b.type_pointer(None, class, ty);
                let variable = b.variable(pointer, None, class, None);
                b.decorate(
                    variable,
                    Decoration::Location,
                    [Operand::LiteralBit32(location)],
                );
                variable
            })
            .collect();
        if model == ExecutionModel::Fragment {
            let pointer = b.type_pointer(None, StorageClass::Input, vector);
            let variable = b.variable(pointer, None, StorageClass::Input, None);
            b.decorate(
                variable,
                Decoration::BuiltIn,
                [Operand::BuiltIn(BuiltIn::FragCoord)],
            );
            interface.push(variable);
        }
        let function = b.type_function(void, []);
        let main = b
            .begin_function(void, None, FunctionControl::NONE, function)
            .unwrap();
        b.entry_point(model, main, "main", interface);
        let stage = match model {
            ExecutionModel::Fragment => {
                b.execution_mode(main, ExecutionMode::OriginUpperLeft, []);
                vk::ShaderStageFlags::FRAGMENT
            }
            ExecutionModel::Geometry => {
                b.execution_mode(main, ExecutionMode::Triangles, []);
                b.execution_mode(main, ExecutionMode::OutputTriangleStrip, []);
                b.execution_mode(main, ExecutionMode::OutputVertices, [3]);
                b.execution_mode(main, ExecutionMode::Invocations, [1]);
                vk::ShaderStageFlags::GEOMETRY
            }
            _ => vk::ShaderStageFlags::VERTEX,
        };
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        // SAFETY: The module declares interface variables and no resources.
        unsafe { StageSource::new(stage, b.module().assemble().into()) }.unwrap()
    }
    /// The Location decorations of `source`, in declaration order.
    fn locations(source: &StageSource) -> Vec<u32> {
        rspirv::dr::load_words(&*source.words)
            .unwrap()
            .annotations
            .iter()
            .filter_map(|annotation| match annotation.operands[..] {
                [
                    _,
                    Operand::Decoration(Decoration::Location),
                    Operand::LiteralBit32(location),
                ] => Some(location),
                _ => None,
            })
            .collect()
    }

    /// The fragment stage's inputs move to the lowest locations, the
    /// producer's outputs that feed them move to the same locations as
    /// whole variables, unread outputs follow, and only inputs that end past
    /// a quarter of the component limit fail; built-ins do not count.
    #[test]
    fn fragment_inputs_pack_with_the_outputs_that_feed_them() {
        let vertex = || {
            vec![
                module(
                    ExecutionModel::Vertex,
                    StorageClass::Output,
                    &[(27, Float), (5, Float), (0, Float)],
                ),
                module(
                    ExecutionModel::Fragment,
                    StorageClass::Input,
                    &[(27, Float), (0, Float)],
                ),
            ]
        };
        let mut packed = vertex();
        pack_fragment_inputs(&mut packed, 8).unwrap();
        assert_eq!(locations(&packed[0]), [1, 2, 0]);
        assert_eq!(locations(&packed[1]), [1, 0]);
        let error = pack_fragment_inputs(&mut vertex(), 7).unwrap_err();
        assert!(
            matches!(
                error,
                Error::ShaderLimit {
                    used: 2,
                    supported: 1,
                    ..
                }
            ),
            "{error}"
        );
        // Reading location 5 of the array at 4..=6 moves the whole array.
        let mut packed = vec![
            module(ExecutionModel::Vertex, StorageClass::Output, &[(20, Float)]),
            module(
                ExecutionModel::Geometry,
                StorageClass::Output,
                &[(4, Array(3)), (10, Float), (1, Float)],
            ),
            module(
                ExecutionModel::Fragment,
                StorageClass::Input,
                &[(5, Float), (10, Float)],
            ),
        ];
        pack_fragment_inputs(&mut packed, 16).unwrap();
        assert_eq!(locations(&packed[0]), [20]);
        assert_eq!(locations(&packed[1]), [0, 3, 4]);
        assert_eq!(locations(&packed[2]), [1, 3]);
    }
}
