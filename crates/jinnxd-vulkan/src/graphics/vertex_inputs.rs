//! The packing of a vertex shader's inputs into the device's vertex input
//! locations.
use super::StageSource;
use super::stage_interface::{Interface, module_hash, rank, rewrite};
use crate::{Error, Result};
use rspirv::spirv::StorageClass;

/// Packs the input locations of a vertex shader and returns the guest
/// locations its input variables occupy, one bit each.
///
/// Guest attributes keep their guest locations in the translated module, so
/// a shader that reads few attributes can still name locations at or above
/// `maxVertexInputAttributes`. Each input moves to the host location
/// [`host_location`] gives, the number of occupied guest locations below its
/// own; multi-location inputs stay contiguous and inputs sharing a location
/// keep sharing it. A draw describes each guest attribute at that host
/// location. A shader occupying more than `limit` locations fails with
/// [`Error::ShaderLimit`], which names the module by its hash.
///
/// The module has one entry point, the vertex stage, so every input variable
/// it declares belongs to that stage.
pub(super) fn pack_vertex_inputs(source: &mut StageSource, limit: u32) -> Result<u32> {
    let interface = Interface::scan(&source.words)?;
    let (mask, ranges) = interface.locations(StorageClass::Input)?;
    let attributes = mask.count_ones();
    if attributes > limit {
        return Err(Error::ShaderLimit {
            limit: "maxVertexInputAttributes",
            shader: module_hash(&source.words),
            used: attributes,
            supported: limit,
        });
    }
    rewrite(source, &ranges, |guest| host_location(mask, guest));
    Ok(mask)
}

/// The host location of the guest attribute at `guest`, an occupied location
/// of the vertex inputs `inputs`: the number of occupied locations below it.
pub(super) fn host_location(inputs: u32, guest: u32) -> u32 {
    rank(inputs, guest)
}

#[cfg(test)]
mod tests {
    use super::pack_vertex_inputs;
    use crate::Error;
    use crate::graphics::StageSource;
    use ash::vk;
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand},
        spirv::*,
    };

    /// The type of a test input.
    #[derive(Clone, Copy)]
    enum Shape {
        Vector,
        Array(u32),
        Matrix,
    }
    use Shape::{Array, Matrix, Vector};

    /// A vertex shader with one input per `(location, shape)` of vec4 values.
    fn vertex_shader(inputs: &[(u32, Shape)]) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let float = b.type_float(32, None);
        let vector = b.type_vector(float, 4);
        let uint = b.type_int(32, 0);
        let matrix = b.type_matrix(vector, 4);
        let variables: Vec<_> = inputs
            .iter()
            .map(|&(location, shape)| {
                let ty = match shape {
                    Vector => vector,
                    Array(length) => {
                        let length = b.constant_bit32(uint, length);
                        b.type_array(vector, length)
                    }
                    Matrix => matrix,
                };
                let pointer = b.type_pointer(None, StorageClass::Input, ty);
                let variable = b.variable(pointer, None, StorageClass::Input, None);
                b.decorate(
                    variable,
                    Decoration::Location,
                    [Operand::LiteralBit32(location)],
                );
                variable
            })
            .collect();
        let function = b.type_function(void, []);
        let main = b
            .begin_function(void, None, FunctionControl::NONE, function)
            .unwrap();
        b.entry_point(ExecutionModel::Vertex, main, "main", variables);
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.module().assemble()
    }
    /// The Location decorations of `words`, in declaration order.
    fn locations(words: &[u32]) -> Vec<u32> {
        let module = rspirv::dr::load_words(words).unwrap();
        module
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
    fn pack(inputs: &[(u32, Shape)], limit: u32) -> Result<(u32, Vec<u32>), Error> {
        // SAFETY: The module declares inputs and no resources.
        let mut source =
            unsafe { StageSource::new(vk::ShaderStageFlags::VERTEX, vertex_shader(inputs).into()) }
                .unwrap();
        let mask = pack_vertex_inputs(&mut source, limit)?;
        Ok((mask, locations(&source.words)))
    }

    /// Inputs at high guest locations move below the limit, arrays and
    /// matrices stay contiguous, and only a shader occupying more locations
    /// than the limit fails.
    #[test]
    fn vertex_inputs_pack_below_the_attribute_limit() {
        let inputs = [(30, Vector), (0, Vector), (4, Array(2))];
        assert_eq!(
            pack(&inputs, 4).unwrap(),
            (1 << 30 | 0b11_0001, vec![3, 0, 1])
        );
        assert_eq!(
            pack(&[(20, Vector), (8, Matrix), (0, Vector)], 6).unwrap(),
            (1 << 20 | 0xf << 8 | 1, vec![5, 1, 0])
        );
        // The indexed form keeps its locations.
        assert_eq!(pack(&[(0, Array(16))], 16).unwrap(), (0xffff, vec![0]));
        let error = pack(&inputs, 3).unwrap_err();
        assert!(
            matches!(
                error,
                Error::ShaderLimit {
                    used: 4,
                    supported: 3,
                    ..
                }
            ),
            "{error}"
        );
    }
}
