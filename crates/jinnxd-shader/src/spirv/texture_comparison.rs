//! Comparison samples of color textures, compared in the shader. Level selection, taps and
//! weights follow the console's filtering of a comparison: nearest mip selection rounds half up,
//! linear filter weights have 8 bits, and each tap is compared before the taps are filtered.
//! A read that does not compare returns the same filter of the first channel. Filtering is
//! isotropic: an anisotropic guest sampler takes one footprint at the level of its largest
//! derivative, where a native depth comparison keeps the guest's anisotropy.
mod cube;

use self::cube::CubeFace;
use super::*;

use crate::{
    ComparisonFunction, ComparisonMipmap, ComparisonTexel, ShaderComparison,
    ir::{TextureLod, TextureOffset},
};

/// Linear filter weights are quantized to this many steps, as the console's are.
const FILTER_WEIGHT_STEPS: f32 = 256.0;
/// The largest unsigned 16-bit value, which reads as 1.0.
const UNORM16_MAXIMUM: f32 = 65535.0;

#[derive(Clone, Copy)]
pub(super) struct ComparisonImage {
    pub(super) sampled: u32,
    pub(super) image: u32,
    /// The image's sampled scalar type.
    pub(super) scalar: u32,
    pub(super) shape: TextureShape,
    pub(super) comparison: ShaderComparison,
    pub(super) reference: u32,
}

impl ComparisonImage {
    fn footprint_dimensions(self) -> usize {
        match self.shape.dimension {
            spv::Dim::DimCube => 2,
            spv::Dim::Dim2D if self.comparison.one_dimensional => 1,
            _ => self.shape.dimensions().unwrap() as usize,
        }
    }
}

#[derive(Clone, Copy)]
enum SpatialFilter {
    Nearest,
    Linear,
    /// The SPIR-V condition that selects linear filtering.
    SelectLinear(u32),
}

#[derive(Clone, Copy)]
struct ComparisonFootprint<'a> {
    coordinates: &'a [u32],
    offsets: [Option<u32>; 3],
    filter: SpatialFilter,
    face: Option<CubeFace>,
}

impl Emitter {
    pub(super) fn comparison_reference(&mut self, comparison: ShaderComparison, word: u32) -> u32 {
        let reference = self.float_word(word);
        // The console clamps the reference to [0, 1] for unsigned normalized formats only.
        if comparison.clamp_reference {
            let zero = self.float_constant(0.0);
            let one = self.float_constant(1.0);
            self.comparison_math(spv::GlslStd450Op::FClamp, [reference, zero, one])
        } else {
            reference
        }
    }

    /// The result of one tap's first channel at `component` of `sampled`: the channel compared
    /// with the reference, or the channel itself when the read does not compare.
    pub(super) fn compare_texel(
        &mut self,
        image: ComparisonImage,
        sampled: u32,
        component: u32,
    ) -> u32 {
        use ComparisonFunction::*;
        let texel = self.texel_value(image, sampled, component);
        let reference = image.reference;
        let condition = match image.comparison.sampler.function {
            Disabled => return texel,
            Less => self.b.f_ord_less_than(self.boolean, None, reference, texel),
            Equal => self.b.f_ord_equal(self.boolean, None, reference, texel),
            LessOrEqual => self
                .b
                .f_ord_less_than_equal(self.boolean, None, reference, texel),
            Greater => self
                .b
                .f_ord_greater_than(self.boolean, None, reference, texel),
            NotEqual => self
                .b
                .f_unord_not_equal(self.boolean, None, reference, texel),
            GreaterOrEqual => self
                .b
                .f_ord_greater_than_equal(self.boolean, None, reference, texel),
            Never | Always => unreachable!("constant comparisons return before sampling"),
        }
        .unwrap();
        let zero = self.float_constant(0.0);
        let one = self.float_constant(1.0);
        self.b
            .select(self.float, None, condition, one, zero)
            .unwrap()
    }

    /// The channel at `component` of `sampled` as the float the comparison reads.
    fn texel_value(&mut self, image: ComparisonImage, sampled: u32, component: u32) -> u32 {
        let channel = self
            .b
            .composite_extract(image.scalar, None, sampled, [component])
            .unwrap();
        match image.comparison.texel {
            ComparisonTexel::Float => channel,
            ComparisonTexel::Unorm16 => {
                let bits = if image.scalar == self.uint {
                    channel
                } else {
                    self.b.bitcast(self.uint, None, channel).unwrap()
                };
                let mask = self.constant_bits(self.uint, u32::from(u16::MAX));
                let low = self.b.bitwise_and(self.uint, None, bits, mask).unwrap();
                let value = self.b.convert_u_to_f(self.float, None, low).unwrap();
                let maximum = self.float_constant(UNORM16_MAXIMUM);
                self.b.f_div(self.float, None, value, maximum).unwrap()
            }
            // A stencil-only view is declared with a float sampled type, as every S8
            // read is; the channel is returned as the host reads it.
            ComparisonTexel::IntegerBits if image.scalar == self.float => channel,
            ComparisonTexel::IntegerBits => self.b.bitcast(self.float, None, channel).unwrap(),
        }
    }

    pub(super) fn sample_color_comparison(
        &mut self,
        image: ComparisonImage,
        coordinates: &[u32],
        lod: TextureLod,
        offset: TextureOffset,
        operands: &[u32],
    ) -> u32 {
        self.b.capability(spv::Capability::ImageQuery);
        let sampled_dimensions = image.shape.dimensions().unwrap() as usize;
        let spatial = image.footprint_dimensions();
        let direction = &coordinates[..sampled_dimensions];
        let face = (image.shape.dimension == spv::Dim::DimCube)
            .then(|| self.cube_face(direction.try_into().unwrap()));
        let sampler = image.comparison.sampler;
        let (level, minification_level) =
            self.comparison_level(image, direction, face, lod, operands);
        let filter = match (sampler.linear_magnification, sampler.linear_minification) {
            (false, false) => SpatialFilter::Nearest,
            (true, true) => SpatialFilter::Linear,
            (magnification, _) => {
                let zero = self.float_constant(0.0);
                let condition = if magnification {
                    self.b
                        .f_ord_less_than_equal(self.boolean, None, minification_level, zero)
                } else {
                    self.b
                        .f_ord_greater_than(self.boolean, None, minification_level, zero)
                }
                .unwrap();
                SpatialFilter::SelectLinear(condition)
            }
        };
        let offsets: [Option<u32>; 3] = std::array::from_fn(|axis| {
            if axis >= spatial {
                return None;
            }
            match offset {
                TextureOffset::Constant(offset) if offset[axis] != 0 => {
                    Some(self.float_constant(offset[axis] as f32))
                }
                TextureOffset::Single => {
                    let offset =
                        self.signed_word(operands[operands.len() - sampled_dimensions + axis]);
                    Some(self.b.convert_s_to_f(self.float, None, offset).unwrap())
                }
                _ => None,
            }
        });
        let face_coordinates = face.map(|face| {
            let [u, v] = self.cube_face_coordinates(face, direction.try_into().unwrap());
            [u, v, if image.shape.array { coordinates[3] } else { 0 }]
        });
        let coordinates = face_coordinates
            .as_ref()
            .map_or(coordinates, |projected| &projected[..coordinates.len() - 1]);
        let footprint = ComparisonFootprint {
            coordinates,
            offsets,
            filter,
            face,
        };
        if sampler.mipmap != ComparisonMipmap::Linear {
            return self.compare_at_level(image, footprint, level);
        }
        let lower_level = self.comparison_math(spv::GlslStd450Op::Floor, [level]);
        // The level weight is not quantized: the measured levels, in quarters, do not settle
        // its precision.
        let weight = self.b.f_sub(self.float, None, level, lower_level).unwrap();
        let lower = self.compare_at_level(image, footprint, lower_level);
        let zero = self.float_constant(0.0);
        let between_levels = self
            .b
            .f_ord_greater_than(self.boolean, None, weight, zero)
            .unwrap();
        self.compare_if(between_levels, lower, |this| {
            let one = this.float_constant(1.0);
            let upper_level = this.b.f_add(this.float, None, lower_level, one).unwrap();
            let upper = this.compare_at_level(image, footprint, upper_level);
            this.comparison_math(spv::GlslStd450Op::FMix, [lower, upper, weight])
        })
    }

    fn comparison_level(
        &mut self,
        image: ComparisonImage,
        coordinates: &[u32],
        face: Option<CubeFace>,
        lod: TextureLod,
        operands: &[u32],
    ) -> (u32, u32) {
        use spv::GlslStd450Op as Math;

        let sampler = image.comparison.sampler;
        let [minimum, maximum] = sampler.lod_range().map(|level| self.float_constant(level));
        let base_level = self.float_constant(0.0);
        let given = match lod {
            TextureLod::Implicit | TextureLod::Bias if self.stage == Stage::Fragment => {
                let coordinate = self.comparison_coordinates(coordinates);
                let pair = self.b.type_vector(self.float, 2);
                let query = self
                    .b
                    .image_query_lod(pair, None, image.sampled, coordinate)
                    .unwrap();
                // The texel-tap sampler has no bias or anisotropy, so lambda comes from the derivatives.
                self.b
                    .composite_extract(self.float, None, query, [1])
                    .unwrap()
            }
            TextureLod::Implicit | TextureLod::Bias => base_level,
            TextureLod::Level => self.float_word(operands[0]),
            TextureLod::Grad => self.comparison_gradient_level(image, coordinates, face, operands),
        };
        let mut bias = self.float_constant(sampler.lod_bias());
        if lod == TextureLod::Bias {
            let instruction_bias = self.float_word(operands[0]);
            bias = self
                .b
                .f_add(self.float, None, bias, instruction_bias)
                .unwrap();
        }
        let biased = self.b.f_add(self.float, None, given, bias).unwrap();
        let filter_level = self.comparison_math(Math::FClamp, [biased, minimum, maximum]);
        if sampler.mipmap == ComparisonMipmap::None {
            return (minimum, filter_level);
        }
        let levels = self
            .b
            .image_query_levels(self.sint, None, image.image)
            .unwrap();
        let one = self.constant_bits(self.sint, 1);
        let last = self.b.i_sub(self.sint, None, levels, one).unwrap();
        let last = self.b.convert_s_to_f(self.float, None, last).unwrap();
        let selected = self.comparison_math(Math::FClamp, [filter_level, base_level, last]);
        let selected = if sampler.mipmap == ComparisonMipmap::Nearest {
            // The console selects floor(level + 0.5): a level exactly between two takes the upper.
            let half = self.float_constant(0.5);
            let shifted = self.b.f_add(self.float, None, selected, half).unwrap();
            self.comparison_math(Math::Floor, [shifted])
        } else {
            selected
        };
        (selected, filter_level)
    }

    fn comparison_gradient_level(
        &mut self,
        image: ComparisonImage,
        coordinates: &[u32],
        face: Option<CubeFace>,
        gradients: &[u32],
    ) -> u32 {
        let spatial = image.footprint_dimensions();
        let base_level = self.constant_bits(self.sint, 0);
        let size = self.comparison_image_size(image, base_level);
        let lengths: [u32; 2] = std::array::from_fn(|direction| {
            let words = &gradients[direction * coordinates.len()..];
            let mut gradient = [0; 3];
            if let Some(face) = face {
                let derivative = std::array::from_fn(|axis| self.float_word(words[axis]));
                let projected =
                    self.cube_face_gradient(face, coordinates.try_into().unwrap(), derivative);
                gradient[..2].copy_from_slice(&projected);
            } else {
                for (component, &word) in gradient[..spatial].iter_mut().zip(words) {
                    *component = self.float_word(word);
                }
            }
            for (component, extent) in gradient[..spatial].iter_mut().zip(size) {
                *component = self.b.f_mul(self.float, None, *component, extent).unwrap();
            }
            if spatial == 1 {
                self.comparison_math(spv::GlslStd450Op::FAbs, [gradient[0]])
            } else {
                let ty = self.b.type_vector(self.float, spatial as u32);
                let vector = self
                    .b
                    .composite_construct(ty, None, gradient[..spatial].iter().copied())
                    .unwrap();
                self.comparison_math(spv::GlslStd450Op::Length, [vector])
            }
        });
        let footprint = self.comparison_math(spv::GlslStd450Op::FMax, lengths);
        // A zero footprint selects the minimum LOD without passing zero to Log2.
        let minimum = self.float_constant(f32::MIN_POSITIVE);
        let footprint = self.comparison_math(spv::GlslStd450Op::FMax, [footprint, minimum]);
        self.comparison_math(spv::GlslStd450Op::Log2, [footprint])
    }

    fn comparison_image_size(&mut self, image: ComparisonImage, level: u32) -> [u32; 3] {
        let spatial = image.footprint_dimensions();
        let dimensions = image.shape.size_count().unwrap();
        let ty = if dimensions == 1 {
            self.sint
        } else {
            self.b.type_vector(self.sint, dimensions as u32)
        };
        let size = self
            .b
            .image_query_size_lod(ty, None, image.image, level)
            .unwrap();
        std::array::from_fn(|axis| {
            if axis >= spatial {
                return 0;
            }
            let extent = if dimensions == 1 {
                size
            } else {
                self.b
                    .composite_extract(self.sint, None, size, [axis as u32])
                    .unwrap()
            };
            self.b.convert_s_to_f(self.float, None, extent).unwrap()
        })
    }

    /// Interpolates the comparison results of the taps at `level` with the console's 8-bit
    /// weights.
    fn compare_at_level(
        &mut self,
        image: ComparisonImage,
        footprint: ComparisonFootprint<'_>,
        level: u32,
    ) -> u32 {
        let ComparisonFootprint {
            coordinates,
            offsets,
            filter,
            face,
        } = footprint;
        let spatial = image.footprint_dimensions();
        let integer_level = self.b.convert_f_to_s(self.sint, None, level).unwrap();
        let size = self.comparison_image_size(image, integer_level);
        let half = self.float_constant(0.5);
        let mut texel_centers = [0; 3];
        let mut fractions = [0; 3];
        for axis in 0..spatial {
            let mut position = self
                .b
                .f_mul(self.float, None, coordinates[axis], size[axis])
                .unwrap();
            if let Some(offset) = offsets[axis] {
                position = self.b.f_add(self.float, None, position, offset).unwrap();
            }
            let filter_position = match filter {
                SpatialFilter::Nearest => position,
                SpatialFilter::Linear => self.b.f_sub(self.float, None, position, half).unwrap(),
                SpatialFilter::SelectLinear(condition) => {
                    let linear = self.b.f_sub(self.float, None, position, half).unwrap();
                    self.b
                        .select(self.float, None, condition, linear, position)
                        .unwrap()
                }
            };
            let lower = self.comparison_math(spv::GlslStd450Op::Floor, [filter_position]);
            if !matches!(filter, SpatialFilter::Nearest) {
                let fraction = self
                    .b
                    .f_sub(self.float, None, filter_position, lower)
                    .unwrap();
                fractions[axis] = self.filter_weight(fraction);
            }
            let center = self.b.f_add(self.float, None, lower, half).unwrap();
            texel_centers[axis] = if face.is_some() && !matches!(filter, SpatialFilter::Linear) {
                let last = self.b.f_sub(self.float, None, size[axis], half).unwrap();
                let clamped = self.comparison_math(spv::GlslStd450Op::FClamp, [center, half, last]);
                match filter {
                    SpatialFilter::SelectLinear(condition) => self
                        .b
                        .select(self.float, None, condition, center, clamped)
                        .unwrap(),
                    _ => clamped,
                }
            } else {
                center
            };
        }

        let mut tap = [0; 4];
        tap[..coordinates.len()].copy_from_slice(coordinates);
        if spatial == 1 && image.shape.dimension == spv::Dim::Dim2D {
            // A height-one host view filters a 1D texture along U only.
            tap[1] = half;
        }
        let mut centers = [[0; 2]; 3];
        for axis in 0..spatial {
            centers[axis][0] = self
                .b
                .f_div(self.float, None, texel_centers[axis], size[axis])
                .unwrap();
            tap[axis] = centers[axis][0];
        }
        let first = self.compare_tap(image, footprint, tap, size, level);
        let mut linear = |this: &mut Self| {
            let one = this.float_constant(1.0);
            for axis in 0..spatial {
                let adjacent = this
                    .b
                    .f_add(this.float, None, texel_centers[axis], one)
                    .unwrap();
                centers[axis][1] = this
                    .b
                    .f_div(this.float, None, adjacent, size[axis])
                    .unwrap();
            }
            let mut results = [first; 8];
            for (neighbor, result) in results[..1 << spatial].iter_mut().enumerate().skip(1) {
                for axis in 0..spatial {
                    tap[axis] = centers[axis][(neighbor >> axis) & 1];
                }
                *result = this.compare_tap(image, footprint, tap, size, level);
            }
            for (axis, &fraction) in fractions[..spatial].iter().enumerate() {
                for pair in 0..1 << (spatial - axis - 1) {
                    results[pair] = this.comparison_math(
                        spv::GlslStd450Op::FMix,
                        [results[pair * 2], results[pair * 2 + 1], fraction],
                    );
                }
            }
            results[0]
        };
        match filter {
            SpatialFilter::Nearest => first,
            SpatialFilter::Linear => linear(self),
            SpatialFilter::SelectLinear(condition) => self.compare_if(condition, first, linear),
        }
    }

    fn compare_tap(
        &mut self,
        image: ComparisonImage,
        footprint: ComparisonFootprint<'_>,
        mut coordinates: [u32; 4],
        size: [u32; 3],
        level: u32,
    ) -> u32 {
        let mut count = footprint.coordinates.len();
        if let Some(face) = footprint.face {
            let uv = [coordinates[0], coordinates[1]];
            let direction = if matches!(footprint.filter, SpatialFilter::Nearest) {
                self.direction_from_cube_face(face, uv)
            } else {
                self.cube_tap_direction(face, uv, size[0])
            };
            coordinates[3] = coordinates[2];
            coordinates[..3].copy_from_slice(&direction);
            count += 1;
        }
        let coordinate = self.comparison_coordinates(&coordinates[..count]);
        let ty = self.b.type_vector(image.scalar, 4);
        let texel = self
            .b
            .image_sample_explicit_lod(
                ty,
                None,
                image.sampled,
                coordinate,
                spv::ImageOperands::LOD,
                [Operand::IdRef(level)],
            )
            .unwrap();
        // Compares the first channel, the channel a depth comparison reads.
        self.compare_texel(image, texel, 0)
    }

    /// `fraction` rounded to the nearest of the console's 8-bit filter weights.
    fn filter_weight(&mut self, fraction: u32) -> u32 {
        let steps = self.float_constant(FILTER_WEIGHT_STEPS);
        let scaled = self.b.f_mul(self.float, None, fraction, steps).unwrap();
        let rounded = self.comparison_math(spv::GlslStd450Op::RoundEven, [scaled]);
        let step = self.float_constant(FILTER_WEIGHT_STEPS.recip());
        self.b.f_mul(self.float, None, rounded, step).unwrap()
    }

    fn compare_if(
        &mut self,
        condition: u32,
        otherwise: u32,
        compare: impl FnOnce(&mut Self) -> u32,
    ) -> u32 {
        let incoming = self.current_label;
        let branch = self.b.id();
        let merge = self.b.id();
        self.b
            .selection_merge(merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(condition, branch, merge, [])
            .unwrap();
        self.begin(branch);
        let result = compare(self);
        let compared = self.current_label;
        self.b.branch(merge).unwrap();
        self.begin(merge);
        self.b
            .phi(
                self.float,
                None,
                [(otherwise, incoming), (result, compared)],
            )
            .unwrap()
    }

    fn comparison_coordinates(&mut self, coordinate: &[u32]) -> u32 {
        if coordinate.len() == 1 {
            coordinate[0]
        } else {
            let ty = self.b.type_vector(self.float, coordinate.len() as u32);
            self.b
                .composite_construct(ty, None, coordinate.iter().copied())
                .unwrap()
        }
    }

    fn comparison_math(
        &mut self,
        operation: spv::GlslStd450Op,
        operands: impl IntoIterator<Item = u32>,
    ) -> u32 {
        self.b
            .ext_inst(
                self.float,
                None,
                self.ext,
                operation as u32,
                operands.into_iter().map(Operand::IdRef),
            )
            .unwrap()
    }
}
