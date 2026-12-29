use super::{texture_comparison::ComparisonImage, *};
use crate::ir::{
    AtomicOperation, ImageAtomicOperation, TextureBinding, TextureInstruction, TextureKind,
    TextureLod, TextureOffset,
};
use crate::resource_types::{TextureScalarType, texture_scalar_type};

/// How a program uses a declared image: through a sampler or texel fetch, or as storage.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageUse {
    Sampled,
    Storage,
}

#[derive(Clone, Copy)]
pub(super) struct ImageResource {
    variable: u32,
    loaded_type: u32,
    image_type: u32,
    scalar: u32,
    shape: TextureShape,
    pointer: u32,
    array_length: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SamplerResource {
    variable: u32,
    ty: u32,
    pointer: u32,
    array_length: u32,
}

impl Emitter {
    pub(super) fn declare_images(&mut self, registry: &ResourceRegistry, support: bool) {
        let mut indexing = false;
        for (usage, descriptors) in [
            (ImageUse::Sampled, registry.texture_declarations(true)),
            (ImageUse::Storage, registry.image_descriptors(true)),
        ] {
            let image = usage == ImageUse::Storage;
            for descriptor in descriptors {
                if descriptor.shape.is_none() {
                    let ty = self.b.type_sampler();
                    let pointer = self
                        .b
                        .type_pointer(None, spv::StorageClass::UniformConstant, ty);
                    let variable = self.declare_texture_variable(
                        ty,
                        pointer,
                        &descriptor,
                        ImageUse::Sampled,
                        &mut indexing,
                    );
                    self.samplers.insert(
                        (descriptor.binding.set, descriptor.binding.binding),
                        SamplerResource {
                            variable,
                            ty,
                            pointer,
                            array_length: descriptor.array_length,
                        },
                    );
                    continue;
                }
                let shape = descriptor.shape.unwrap();
                if shape.dimension == spv::Dim::DimBuffer {
                    self.b.capability(if image {
                        spv::Capability::ImageBuffer
                    } else {
                        spv::Capability::SampledBuffer
                    });
                }
                if shape.dimension == spv::Dim::Dim1D {
                    self.b.capability(if image {
                        spv::Capability::Image1D
                    } else {
                        spv::Capability::Sampled1D
                    });
                }
                if shape.dimension == spv::Dim::DimCube && shape.array {
                    self.b.capability(if image {
                        spv::Capability::ImageCubeArray
                    } else {
                        spv::Capability::SampledCubeArray
                    });
                }
                if image && descriptor.format == spv::ImageFormat::Unknown {
                    if descriptor.usage.image_load {
                        self.b
                            .capability(spv::Capability::StorageImageReadWithoutFormat);
                    }
                    if descriptor.usage.image_store {
                        self.b
                            .capability(spv::Capability::StorageImageWriteWithoutFormat);
                    }
                }
                if image
                    && !matches!(
                        descriptor.format,
                        spv::ImageFormat::Unknown
                            | spv::ImageFormat::Rgba32f
                            | spv::ImageFormat::Rgba16f
                            | spv::ImageFormat::R32f
                            | spv::ImageFormat::Rgba8
                            | spv::ImageFormat::Rgba8Snorm
                            | spv::ImageFormat::Rgba32i
                            | spv::ImageFormat::Rgba16i
                            | spv::ImageFormat::Rgba8i
                            | spv::ImageFormat::R32i
                            | spv::ImageFormat::Rgba32ui
                            | spv::ImageFormat::Rgba16ui
                            | spv::ImageFormat::Rgba8ui
                            | spv::ImageFormat::R32ui
                    )
                {
                    self.b
                        .capability(spv::Capability::StorageImageExtendedFormats);
                }
                let numeric_format = registry
                    .texture_numeric_format(descriptor.binding)
                    .unwrap_or(descriptor.format);
                let scalar = match texture_scalar_type(numeric_format) {
                    TextureScalarType::UnsignedInteger => self.uint,
                    TextureScalarType::SignedInteger => self.sint,
                    TextureScalarType::Float => self.float,
                };
                let image_type = self.b.type_image(
                    scalar,
                    shape.dimension,
                    u32::from(shape.shadow),
                    u32::from(shape.array),
                    u32::from(shape.multisample),
                    if image { 2 } else { 1 },
                    descriptor.format,
                    None,
                );
                // Texel-buffer fetches and queries consume an image without a
                // sampler. Keep their descriptor type samplerless as well.
                let loaded_type =
                    if image || descriptor.separate || shape.dimension == spv::Dim::DimBuffer {
                        image_type
                    } else {
                        self.b.type_sampled_image(image_type)
                    };
                let pointer =
                    self.b
                        .type_pointer(None, spv::StorageClass::UniformConstant, loaded_type);
                let variable = self.declare_texture_variable(
                    loaded_type,
                    pointer,
                    &descriptor,
                    usage,
                    &mut indexing,
                );
                if descriptor.usage.coherent {
                    self.b.decorate(variable, spv::Decoration::Coherent, []);
                }
                self.images.insert(
                    (image, descriptor.binding.set, descriptor.binding.binding),
                    ImageResource {
                        variable,
                        loaded_type,
                        image_type,
                        scalar,
                        shape,
                        pointer,
                        array_length: descriptor.array_length,
                    },
                );
            }
        }
        if support && self.blocks.is_none() {
            let vector = self.b.type_vector(self.uint, 4);
            let bytes = if self.addresses.is_some() {
                device_address::ADDRESS_SUPPORT_BUFFER_BYTES
            } else {
                SUPPORT_BUFFER_BYTES
            };
            let length = self.constant(bytes / 16);
            let array = self.b.type_array(vector, length);
            self.b.decorate(
                array,
                spv::Decoration::ArrayStride,
                [Operand::LiteralBit32(16)],
            );
            let block = self.b.type_struct([array]);
            self.b.decorate(block, spv::Decoration::Block, []);
            self.b.member_decorate(
                block,
                0,
                spv::Decoration::Offset,
                [Operand::LiteralBit32(0)],
            );
            let pointer = self.b.type_pointer(None, spv::StorageClass::Uniform, block);
            let variable = self
                .b
                .variable(pointer, None, spv::StorageClass::Uniform, None);
            self.binding(variable, SUPPORT_BUFFER_BINDING);
            let pointer = self
                .b
                .type_pointer(None, spv::StorageClass::Uniform, self.uint);
            self.support = Some(Resource {
                variable,
                pointer,
                storage: spv::StorageClass::Uniform,
            });
        }
    }

    fn declare_texture_variable(
        &mut self,
        ty: u32,
        pointer: u32,
        descriptor: &TextureDescriptor,
        usage: ImageUse,
        indexing: &mut bool,
    ) -> u32 {
        let declaration_pointer = if descriptor.array_length > 1 {
            if !*indexing {
                self.b.extension("SPV_EXT_descriptor_indexing");
                self.b.capability(spv::Capability::ShaderNonUniform);
                self.b
                    .capability(spv::Capability::SampledImageArrayNonUniformIndexing);
                self.b
                    .capability(spv::Capability::StorageImageArrayNonUniformIndexing);
                *indexing = true;
            }
            if descriptor
                .shape
                .is_some_and(|shape| shape.dimension == spv::Dim::DimBuffer)
            {
                self.b.capability(match usage {
                    ImageUse::Storage => spv::Capability::StorageTexelBufferArrayNonUniformIndexing,
                    ImageUse::Sampled => spv::Capability::UniformTexelBufferArrayNonUniformIndexing,
                });
            }
            let length = self.constant(descriptor.array_length);
            let array = self.b.type_array(ty, length);
            self.b
                .type_pointer(None, spv::StorageClass::UniformConstant, array)
        } else {
            pointer
        };
        let variable = self.b.variable(
            declaration_pointer,
            None,
            spv::StorageClass::UniformConstant,
            None,
        );
        self.binding(variable, descriptor.binding);
        variable
    }

    fn indexed_texture_pointer(
        &mut self,
        variable: u32,
        pointer: u32,
        length: u32,
        index: u32,
    ) -> u32 {
        let maximum = self.constant(length - 1);
        let in_bounds = self
            .b
            .u_less_than_equal(self.boolean, None, index, maximum)
            .unwrap();
        let index = self
            .b
            .select(self.uint, None, in_bounds, index, maximum)
            .unwrap();
        let result = self
            .b
            .access_chain(pointer, None, variable, [index])
            .unwrap();
        self.b.decorate(result, spv::Decoration::NonUniform, []);
        result
    }

    /// The heap index of the sampler at pool index `index` for a `kind` access of `image`, of
    /// `shape`, in a sampler heap that holds each sampler twice
    /// ([`crate::blocks::PoolHeaps::forced_anisotropy`]): the forced variant where the access
    /// filters and the texture takes the forced level
    /// ([`crate::anisotropy::takes_forced_anisotropy`], evaluated here from the image's levels and
    /// base size), the sampler as the game made it otherwise.
    fn paired_sampler_index(
        &mut self,
        index: u32,
        image: u32,
        kind: TextureKind,
        shape: TextureShape,
    ) -> u32 {
        let one = self.constant(1);
        let own = self
            .b
            .shift_left_logical(self.uint, None, index, one)
            .unwrap();
        if !matches!(kind, TextureKind::Sample | TextureKind::QueryLod)
            || !crate::anisotropy::shape_takes_forced_anisotropy(shape)
        {
            return own;
        }
        self.b.capability(spv::Capability::ImageQuery);
        let levels = self.b.image_query_levels(self.uint, None, image).unwrap();
        let size_type = self
            .b
            .type_vector(self.uint, shape.size_count().unwrap() as u32);
        let base_level = self.constant(0);
        let size = self
            .b
            .image_query_size_lod(size_type, None, image, base_level)
            .unwrap();
        let width = self
            .b
            .composite_extract(self.uint, None, size, [0])
            .unwrap();
        let height = self
            .b
            .composite_extract(self.uint, None, size, [1])
            .unwrap();
        let largest = self.glsl(self.uint, spv::GlslStd450Op::UMax, &[width, height]);
        let largest = self.glsl(self.uint, spv::GlslStd450Op::UMax, &[largest, one]);
        let top_bit = self.glsl(self.uint, spv::GlslStd450Op::FindUMsb, &[largest]);
        let full_chain = self.b.i_add(self.uint, None, top_bit, one).unwrap();
        let fewest = self.constant(crate::anisotropy::FORCED_ANISOTROPY_LEVELS);
        let required = self.glsl(self.uint, spv::GlslStd450Op::UMin, &[full_chain, fewest]);
        let takes = self
            .b
            .u_greater_than_equal(self.boolean, None, levels, required)
            .unwrap();
        let zero = self.constant(0);
        let forced = self.b.select(self.uint, None, takes, one, zero).unwrap();
        self.b.bitwise_or(self.uint, None, own, forced).unwrap()
    }

    pub(super) fn support_word(&mut self, word: u32) -> u32 {
        let resource = match self.support {
            Some(resource) => resource,
            None => self.block_support(),
        };
        let pointer = self.uniform_word_pointer(resource, word);
        self.load_resource_word(resource, pointer)
    }

    pub(super) fn float_word(&mut self, value: u32) -> u32 {
        self.cast(self.float, value)
    }
    pub(super) fn signed_word(&mut self, value: u32) -> u32 {
        self.cast(self.sint, value)
    }
    fn word(&mut self, value: u32) -> u32 {
        self.cast(self.uint, value)
    }
    pub(super) fn float_constant(&mut self, value: f32) -> u32 {
        self.constant_bits(self.float, value.to_bits())
    }

    pub(super) fn texture_operation(
        &mut self,
        texture: TextureInstruction,
        sources: &[u32],
        count: usize,
    ) -> Vec<u32> {
        let (binding, indexed) = match texture.binding {
            TextureBinding::Resolved(binding) => (binding, false),
            TextureBinding::Indexed(binding) => (binding, true),
            TextureBinding::SeparateIndexed { texture, .. } => (texture, true),
            _ => unreachable!("validated resource"),
        };
        let storage = matches!(
            texture.kind,
            TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
        );
        let resource = self.images[&(storage, binding.set, binding.binding)];
        let shape = texture.shape.unwrap();
        let spatial = shape.dimensions().unwrap() as usize;
        let coordinate_count = shape.coordinate_count().unwrap();
        let comparison_reference = texture.has_comparison_reference();
        let shader_comparison = texture.shader_comparison.filter(|_| comparison_reference);
        // Under Always and Never every tap compares to 1 or 0, so the filtered result is that
        // constant, as in Vulkan's depth comparison.
        if let Some(value) =
            shader_comparison.and_then(|comparison| match comparison.sampler.function {
                crate::ComparisonFunction::Always => Some(1.0),
                crate::ComparisonFunction::Never => Some(0.0),
                _ => None,
            })
        {
            let value = self.float_constant(value);
            if matches!(texture.kind, TextureKind::Gather { .. }) {
                let ty = self.b.type_vector(self.float, 4);
                let result = self.b.composite_construct(ty, None, [value; 4]).unwrap();
                return self.texture_vector(result, self.float, 4, texture.mask, count);
            }
            return vec![value];
        }
        let variable = if indexed {
            self.indexed_texture_pointer(
                resource.variable,
                resource.pointer,
                resource.array_length,
                sources[0],
            )
        } else {
            resource.variable
        };
        let source_count = if matches!(texture.binding, TextureBinding::SeparateIndexed { .. }) {
            2
        } else {
            usize::from(indexed)
        };
        let sampler_index = sources.get(1).copied();
        let sources = &sources[source_count..];
        let mut loaded = self
            .b
            .load(resource.loaded_type, None, variable, None, [])
            .unwrap();
        if indexed {
            self.b.decorate(loaded, spv::Decoration::NonUniform, []);
        }
        if let TextureBinding::SeparateIndexed { sampler, .. } = texture.binding {
            let sampler = self.samplers[&(sampler.set, sampler.binding)];
            let mut sampler_index = sampler_index.unwrap();
            if self.forced_anisotropy {
                sampler_index =
                    self.paired_sampler_index(sampler_index, loaded, texture.kind, resource.shape);
            }
            let pointer = self.indexed_texture_pointer(
                sampler.variable,
                sampler.pointer,
                sampler.array_length,
                sampler_index,
            );
            let sampler = self.b.load(sampler.ty, None, pointer, None, []).unwrap();
            self.b.decorate(sampler, spv::Decoration::NonUniform, []);
            let sampled_type = self.b.type_sampled_image(resource.image_type);
            loaded = self
                .b
                .sampled_image(sampled_type, None, loaded, sampler)
                .unwrap();
            self.b.decorate(loaded, spv::Decoration::NonUniform, []);
        }
        let image = if storage || shape.dimension == spv::Dim::DimBuffer {
            loaded
        } else {
            self.b.image(resource.image_type, None, loaded).unwrap()
        };
        if matches!(
            texture.kind,
            TextureKind::QuerySize | TextureKind::QueryLevels | TextureKind::QuerySamples
        ) {
            let shape = resource.shape;
            self.b.capability(spv::Capability::ImageQuery);
            let values = match texture.kind {
                TextureKind::QuerySize => {
                    let dimensions = shape.size_count().unwrap();
                    let ty = if dimensions == 1 {
                        self.uint
                    } else {
                        self.b.type_vector(self.uint, dimensions as u32)
                    };
                    let size = if shape.multisample || shape.dimension == spv::Dim::DimBuffer {
                        self.b.image_query_size(ty, None, image).unwrap()
                    } else {
                        self.b
                            .image_query_size_lod(ty, None, image, sources[0])
                            .unwrap()
                    };
                    (0..dimensions)
                        .map(|component| {
                            if dimensions == 1 {
                                size
                            } else {
                                self.b
                                    .composite_extract(self.uint, None, size, [component as u32])
                                    .unwrap()
                            }
                        })
                        .collect::<Vec<_>>()
                }
                TextureKind::QueryLevels => {
                    vec![self.b.image_query_levels(self.uint, None, image).unwrap()]
                }
                _ => vec![self.b.image_query_samples(self.uint, None, image).unwrap()],
            };
            let values = values
                .into_iter()
                .enumerate()
                .filter_map(|(component, value)| {
                    (texture.mask & (1 << component) != 0).then_some(value)
                })
                .take(count)
                .collect();
            return values;
        }
        if texture.kind == TextureKind::QueryLod {
            self.b.capability(spv::Capability::ImageQuery);
            let values = sources[..spatial]
                .iter()
                .map(|&v| self.float_word(v))
                .collect::<Vec<_>>();
            let coords = if spatial == 1 {
                values[0]
            } else {
                let ty = self.b.type_vector(self.float, spatial as u32);
                self.b.composite_construct(ty, None, values).unwrap()
            };
            let ty = self.b.type_vector(self.float, 2);
            let result = self.b.image_query_lod(ty, None, loaded, coords).unwrap();
            return self.texture_scalars(result, self.float, 2, texture.mask, count);
        }
        let sampled = matches!(
            texture.kind,
            TextureKind::Sample | TextureKind::Gather { .. }
        );
        let coordinate_scalar = if sampled { self.float } else { self.sint };
        let coordinate_type = if coordinate_count == 1 {
            coordinate_scalar
        } else {
            self.b
                .type_vector(coordinate_scalar, coordinate_count as u32)
        };
        let mut coords = sources[..coordinate_count].to_vec();
        for (component, value) in coords.iter_mut().enumerate() {
            if sampled {
                *value = if component == spatial {
                    let signed = self.signed_word(*value);
                    self.b.convert_s_to_f(self.float, None, signed).unwrap()
                } else {
                    self.float_word(*value)
                };
            } else {
                *value = self.signed_word(*value);
            }
        }
        let shader_gradients = indexed
            && !self.quad_divergent_implicit_lod
            && self.stage == Stage::Fragment
            && texture.kind == TextureKind::Sample
            && matches!(texture.lod, TextureLod::Implicit | TextureLod::Bias);
        // Gradients taken in the shader come from the replaced coordinates,
        // which the host's own reading of NaN does not reach.
        if sampled && (shader_gradients || self.replaces_nan_coordinates(shape.dimension)) {
            self.sanitize_sample_coordinates(&mut coords);
        }
        let indexed_gradients = if shader_gradients {
            self.b.capability(spv::Capability::DerivativeControl);
            let ty = if spatial == 1 {
                self.float
            } else {
                self.b.type_vector(self.float, spatial as u32)
            };
            let coordinates = if spatial == 1 {
                coords[0]
            } else {
                self.b
                    .composite_construct(ty, None, coords[..spatial].iter().copied())
                    .unwrap()
            };
            let mut gradients = [
                self.b.d_pdx_coarse(ty, None, coordinates).unwrap(),
                self.b.d_pdy_coarse(ty, None, coordinates).unwrap(),
            ];
            if texture.lod == TextureLod::Bias {
                let bias =
                    self.float_word(sources[coordinate_count + usize::from(comparison_reference)]);
                let scale = self
                    .b
                    .ext_inst(
                        self.float,
                        None,
                        self.ext,
                        spv::GlslStd450Op::Exp2 as u32,
                        [Operand::IdRef(bias)],
                    )
                    .unwrap();
                for gradient in &mut gradients {
                    *gradient = if spatial == 1 {
                        self.b.f_mul(ty, None, *gradient, scale).unwrap()
                    } else {
                        self.b
                            .vector_times_scalar(ty, None, *gradient, scale)
                            .unwrap()
                    };
                }
            }
            Some(gradients)
        } else {
            None
        };
        let comparison = shader_comparison.map(|comparison| ComparisonImage {
            sampled: loaded,
            image,
            scalar: resource.scalar,
            shape,
            comparison,
            reference: self.comparison_reference(comparison, sources[coordinate_count]),
        });
        if let Some(comparison) = comparison
            && texture.kind == TextureKind::Sample
        {
            return vec![self.sample_color_comparison(
                comparison,
                &coords,
                texture.lod,
                texture.offset,
                &sources[coordinate_count + 1..],
            )];
        }
        let coords = if coordinate_count == 1 {
            coords[0]
        } else {
            self.b
                .composite_construct(coordinate_type, None, coords)
                .unwrap()
        };
        if let TextureKind::Atomic(operation) = texture.kind {
            return self.image_atomic(
                resource,
                coords,
                operation,
                &sources[coordinate_count..],
                count,
            );
        }
        let ty = self.b.type_vector(resource.scalar, 4);
        if texture.kind == TextureKind::Store {
            let zero = if resource.scalar == self.float {
                self.float_constant(0.0)
            } else {
                self.constant_bits(resource.scalar, 0)
            };
            let mut data = [zero; 4];
            // Surface component masks compact register words; the payload goes into
            // consecutive components, and the remaining words are zero.
            for (data, source) in data.iter_mut().zip(&sources[coordinate_count..]) {
                *data = self.cast(resource.scalar, *source);
            }
            let data = self.b.composite_construct(ty, None, data).unwrap();
            self.b.image_write(image, coords, data, None, []).unwrap();
            return Vec::new();
        }
        let mut mask = spv::ImageOperands::NONE;
        let mut operands = Vec::new();
        if let TextureOffset::Constant(offset) = texture.offset {
            let values = offset[..spatial]
                .iter()
                .map(|&value| self.constant_bits(self.sint, value as u32))
                .collect::<Vec<_>>();
            let value = if spatial == 1 {
                values[0]
            } else {
                let ty = self.b.type_vector(self.sint, spatial as u32);
                self.constant_composite(ty, values)
            };
            mask |= spv::ImageOperands::CONST_OFFSET;
            operands.push(Operand::IdRef(value));
        }
        if let TextureOffset::ConstantFour(offsets) = texture.offset {
            self.b.capability(spv::Capability::ImageGatherExtended);
            let vector = self.b.type_vector(self.sint, 2);
            let values = offsets
                .into_iter()
                .map(|offset| {
                    let words = offset.map(|word| self.constant_bits(self.sint, word as u32));
                    self.constant_composite(vector, words.to_vec())
                })
                .collect::<Vec<_>>();
            let length = self.constant(4);
            let ty = self.b.type_array(vector, length);
            let value = self.constant_composite(ty, values);
            mask |= spv::ImageOperands::CONST_OFFSETS;
            operands.push(Operand::IdRef(value));
        }
        let result = match texture.kind {
            TextureKind::Sample => {
                let start = coordinate_count + usize::from(comparison_reference);
                let implicit = indexed_gradients.is_none()
                    && self.stage == Stage::Fragment
                    && matches!(texture.lod, TextureLod::Implicit | TextureLod::Bias);
                if let Some(gradients) = indexed_gradients {
                    mask |= spv::ImageOperands::GRAD;
                    operands.splice(0..0, gradients.into_iter().map(Operand::IdRef));
                } else {
                    match texture.lod {
                        TextureLod::Grad => {
                            let ty = if spatial == 1 {
                                self.float
                            } else {
                                self.b.type_vector(self.float, spatial as u32)
                            };
                            let gradients = (0..2)
                                .map(|vector| {
                                    let values = sources
                                        [start + vector * spatial..start + (vector + 1) * spatial]
                                        .iter()
                                        .map(|&v| self.float_word(v))
                                        .collect::<Vec<_>>();
                                    if spatial == 1 {
                                        values[0]
                                    } else {
                                        self.b.composite_construct(ty, None, values).unwrap()
                                    }
                                })
                                .collect::<Vec<_>>();
                            mask |= spv::ImageOperands::GRAD;
                            operands.splice(0..0, gradients.into_iter().map(Operand::IdRef));
                        }
                        TextureLod::Implicit if implicit => {}
                        TextureLod::Bias if implicit => {
                            let bias = self.float_word(sources[start]);
                            mask |= spv::ImageOperands::BIAS;
                            operands.insert(0, Operand::IdRef(bias));
                        }
                        _ => {
                            let lod = if texture.lod == TextureLod::Implicit {
                                self.float_constant(0.0)
                            } else {
                                self.float_word(sources[start])
                            };
                            mask |= spv::ImageOperands::LOD;
                            operands.insert(0, Operand::IdRef(lod));
                        }
                    }
                }
                if comparison_reference {
                    let reference = self.float_word(sources[coordinate_count]);
                    let result = if implicit {
                        self.b.image_sample_dref_implicit_lod(
                            self.float,
                            None,
                            loaded,
                            coords,
                            reference,
                            (mask != spv::ImageOperands::NONE).then_some(mask),
                            operands,
                        )
                    } else {
                        self.b.image_sample_dref_explicit_lod(
                            self.float, None, loaded, coords, reference, mask, operands,
                        )
                    }
                    .unwrap();
                    return vec![result];
                }
                if implicit {
                    self.b
                        .image_sample_implicit_lod(
                            ty,
                            None,
                            loaded,
                            coords,
                            (mask != spv::ImageOperands::NONE).then_some(mask),
                            operands,
                        )
                        .unwrap()
                } else {
                    self.b
                        .image_sample_explicit_lod(ty, None, loaded, coords, mask, operands)
                        .unwrap()
                }
            }
            TextureKind::Gather { component } => {
                // A comparison gather reads the first channel.
                if let Some(component) = component.or(comparison.map(|_| 0)) {
                    let component = self.constant(u32::from(component));
                    self.b
                        .image_gather(
                            ty,
                            None,
                            loaded,
                            coords,
                            component,
                            (mask != spv::ImageOperands::NONE).then_some(mask),
                            operands,
                        )
                        .unwrap()
                } else {
                    let reference = self.float_word(sources[coordinate_count]);
                    self.b
                        .image_dref_gather(
                            ty,
                            None,
                            loaded,
                            coords,
                            reference,
                            (mask != spv::ImageOperands::NONE).then_some(mask),
                            operands,
                        )
                        .unwrap()
                }
            }
            TextureKind::Fetch if shape.dimension == spv::Dim::DimBuffer => self
                .b
                .image_fetch(ty, None, image, coords, None, [])
                .unwrap(),
            TextureKind::Fetch => self
                .b
                .image_fetch(
                    ty,
                    None,
                    image,
                    coords,
                    Some(
                        mask | if shape.multisample {
                            spv::ImageOperands::SAMPLE
                        } else {
                            spv::ImageOperands::LOD
                        },
                    ),
                    {
                        operands.insert(0, Operand::IdRef(sources[coordinate_count]));
                        operands
                    },
                )
                .unwrap(),
            TextureKind::Load => self
                .b
                .image_read(ty, None, image, coords, None, [])
                .unwrap(),
            _ => unreachable!("validated instruction"),
        };
        if let Some(comparison) = comparison {
            let components = [0, 1, 2, 3].map(|lane| self.compare_texel(comparison, result, lane));
            let ty = self.b.type_vector(self.float, 4);
            let result = self.b.composite_construct(ty, None, components).unwrap();
            return self.texture_vector(result, self.float, 4, texture.mask, count);
        }
        self.texture_vector(result, resource.scalar, 4, texture.mask, count)
    }

    fn texture_scalars(
        &mut self,
        result: u32,
        scalar: u32,
        components: usize,
        mask: u8,
        count: usize,
    ) -> Vec<u32> {
        (0..components as u32)
            .filter(|index| mask & (1 << index) != 0)
            .take(count)
            .map(|index| {
                self.b
                    .composite_extract(scalar, None, result, [index])
                    .unwrap()
            })
            .collect()
    }
    fn texture_vector(
        &mut self,
        result: u32,
        scalar: u32,
        components: usize,
        mask: u8,
        count: usize,
    ) -> Vec<u32> {
        let indices: Vec<_> = (0..components as u32)
            .filter(|index| mask & (1 << index) != 0)
            .take(count)
            .collect();
        if indices.len() == 1 {
            let value = self
                .b
                .composite_extract(scalar, None, result, indices)
                .unwrap();
            return vec![if scalar == self.uint {
                value
            } else {
                self.word(value)
            }];
        }
        if indices.is_empty() {
            return Vec::new();
        }
        if indices.len() == components && mask == (1u8 << components) - 1 {
            return vec![result];
        }
        let ty = self.b.type_vector(scalar, indices.len() as u32);
        vec![
            self.b
                .vector_shuffle(ty, None, result, result, indices)
                .unwrap(),
        ]
    }

    /// Whether NaN sample coordinates of a `dimension` image need replacing,
    /// because the host's texture unit does not read them as zero.
    fn replaces_nan_coordinates(&self, dimension: spv::Dim) -> bool {
        match self.nan_coordinates {
            crate::NanCoordinates::Unknown => true,
            crate::NanCoordinates::ExceptCube => dimension == spv::Dim::DimCube,
            crate::NanCoordinates::Zero => false,
        }
    }

    fn sanitize_sample_coordinates(&mut self, coordinates: &mut [u32]) {
        // NaN coordinates become zero after normalization, bias and synthesized offsets.
        for coordinate in coordinates {
            let nan = self.b.is_nan(self.boolean, None, *coordinate).unwrap();
            let zero = self.float_constant(0.0);
            *coordinate = self
                .b
                .select(self.float, None, nan, zero, *coordinate)
                .unwrap();
        }
    }

    fn image_atomic(
        &mut self,
        resource: ImageResource,
        coords: u32,
        operation: ImageAtomicOperation,
        sources: &[u32],
        count: usize,
    ) -> Vec<u32> {
        let pointer_type = self
            .b
            .type_pointer(None, spv::StorageClass::Image, resource.scalar);
        let zero = self.constant(0);
        let pointer = self
            .b
            .image_texel_pointer(pointer_type, None, resource.variable, coords, zero)
            .unwrap();
        let scope = self.constant(spv::Scope::Device as u32);
        let semantics = self.constant(0);
        let value = self.cast(resource.scalar, sources[0]);
        let result = match operation {
            ImageAtomicOperation::CompareExchange => {
                let replacement = self.cast(resource.scalar, sources[1]);
                self.b.atomic_compare_exchange(
                    resource.scalar,
                    None,
                    pointer,
                    scope,
                    semantics,
                    semantics,
                    replacement,
                    value,
                )
            }
            ImageAtomicOperation::Increment => {
                self.b
                    .atomic_i_increment(resource.scalar, None, pointer, scope, semantics)
            }
            ImageAtomicOperation::Decrement => {
                self.b
                    .atomic_i_decrement(resource.scalar, None, pointer, scope, semantics)
            }
            ImageAtomicOperation::Word(op) => match op {
                AtomicOperation::Add => {
                    self.b
                        .atomic_i_add(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::MinS32 => {
                    self.b
                        .atomic_s_min(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::MinU32 => {
                    self.b
                        .atomic_u_min(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::MaxS32 => {
                    self.b
                        .atomic_s_max(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::MaxU32 => {
                    self.b
                        .atomic_u_max(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::And => {
                    self.b
                        .atomic_and(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::Or => {
                    self.b
                        .atomic_or(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::Xor => {
                    self.b
                        .atomic_xor(resource.scalar, None, pointer, scope, semantics, value)
                }
                AtomicOperation::Exchange => {
                    self.b
                        .atomic_exchange(resource.scalar, None, pointer, scope, semantics, value)
                }
            },
        }
        .unwrap();
        if count == 0 {
            Vec::new()
        } else {
            vec![if resource.scalar == self.uint {
                result
            } else {
                self.word(result)
            }]
        }
    }
}
