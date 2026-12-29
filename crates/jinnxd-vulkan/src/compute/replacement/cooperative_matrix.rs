//! The cooperative matrices a module declares and multiplies, checked against the configurations
//! the device lists: Vulkan requires every cooperative matrix type to match a matrix of a listed
//! configuration, and every multiply-add to match a listed configuration whole.
use super::{declarations::Mismatch, reader::Reader};
use crate::capabilities::{CooperativeMatrices, MatrixConfiguration};
use ash::vk;
use rspirv::{
    dr::{Instruction, Operand},
    spirv::{CooperativeMatrixOperands, CooperativeMatrixUse, Op},
};
use std::collections::HashMap;

/// One cooperative matrix type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MatrixType {
    /// The component type, as an unsigned type for integers: SPIR-V integer types carry no
    /// signedness that Vulkan reads, a multiply-add states it.
    component: vk::ComponentTypeKHR,
    scope: vk::ScopeKHR,
    rows: u32,
    columns: u32,
    role: CooperativeMatrixUse,
}

/// One multiply-add: the types of A, B, C and the result, and its operands.
#[derive(Clone, Copy, Debug)]
struct MatrixProduct {
    a: MatrixType,
    b: MatrixType,
    c: MatrixType,
    result: MatrixType,
    operands: CooperativeMatrixOperands,
}

/// The cooperative matrix types and multiply-adds of a module.
#[derive(Debug, Default)]
pub(super) struct MatrixUses {
    types: Vec<MatrixType>,
    products: Vec<MatrixProduct>,
}

impl MatrixUses {
    /// Reads the cooperative matrix types and multiply-adds of the module `reader` reads. Fails
    /// for a type whose component type, scope, size or use is not a constant this reads.
    pub(super) fn read(reader: &Reader<'_>) -> Result<Self, Mismatch> {
        let mut types = HashMap::new();
        for instruction in reader.instructions() {
            if instruction.class.opcode == Op::TypeCooperativeMatrixKHR
                && let Some(id) = instruction.result_id
            {
                types.insert(id, matrix_type(instruction, reader)?);
            }
        }
        if types.is_empty() {
            return Ok(Self::default());
        }
        let matrix_of = |id: &Operand| {
            let Operand::IdRef(id) = id else {
                return None;
            };
            types.get(&reader.definition(*id)?.result_type?).copied()
        };
        let mut products = Vec::new();
        for instruction in reader.instructions() {
            if instruction.class.opcode != Op::CooperativeMatrixMulAddKHR {
                continue;
            }
            let product = match instruction.operands.as_slice() {
                [a, b, c, rest @ ..] => (|| {
                    Some(MatrixProduct {
                        a: matrix_of(a)?,
                        b: matrix_of(b)?,
                        c: matrix_of(c)?,
                        result: *types.get(&instruction.result_type?)?,
                        operands: match rest {
                            [Operand::CooperativeMatrixOperands(operands)] => *operands,
                            _ => CooperativeMatrixOperands::NONE_KHR,
                        },
                    })
                })(),
                _ => None,
            };
            products.push(product.ok_or(Mismatch::CooperativeMatrix(
                "a multiply-add whose matrix types it does not declare",
            ))?);
        }
        Ok(Self {
            types: types.into_values().collect(),
            products,
        })
    }

    /// Checks every type and multiply-add against the configurations of `device`, none where the
    /// device does not enable cooperative matrices.
    pub(super) fn check(&self, device: Option<&CooperativeMatrices>) -> Result<(), Mismatch> {
        let configurations = device.map_or(&[][..], |matrices| &matrices.configurations);
        if !self
            .types
            .iter()
            .all(|ty| configurations.iter().any(|c| type_listed(ty, c)))
        {
            return Err(Mismatch::CooperativeMatrix(
                "a matrix type no configuration of the device has",
            ));
        }
        if !self
            .products
            .iter()
            .all(|product| configurations.iter().any(|c| product_listed(product, c)))
        {
            return Err(Mismatch::CooperativeMatrix(
                "a multiply-add no configuration of the device has",
            ));
        }
        Ok(())
    }
}

/// The matrix type that `instruction`, an `OpTypeCooperativeMatrixKHR`, declares.
fn matrix_type(instruction: &Instruction, reader: &Reader<'_>) -> Result<MatrixType, Mismatch> {
    let constant = |operand: &Operand| match operand {
        // rspirv reads the scope operand as an `IdScope`.
        Operand::IdRef(id) | Operand::IdScope(id) => match reader.definition(*id)? {
            constant if constant.class.opcode == Op::Constant => match constant.operands.first() {
                Some(Operand::LiteralBit32(value)) => Some(*value),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    let read = || -> Option<MatrixType> {
        let [component, scope, rows, columns, role] = instruction.operands.as_slice() else {
            return None;
        };
        let Operand::IdRef(component) = component else {
            return None;
        };
        Some(MatrixType {
            component: component_type(reader.definition(*component)?)?,
            scope: vk::ScopeKHR::from_raw(i32::try_from(constant(scope)?).ok()?),
            rows: constant(rows)?,
            columns: constant(columns)?,
            role: CooperativeMatrixUse::from_u32(constant(role)?)?,
        })
    };
    read().ok_or(Mismatch::CooperativeMatrix(
        "a matrix type whose component type, scope, size or use is not a constant",
    ))
}

/// The component type of scalar type `instruction`, unsigned for integers.
fn component_type(instruction: &Instruction) -> Option<vk::ComponentTypeKHR> {
    match (instruction.class.opcode, instruction.operands.as_slice()) {
        (Op::TypeFloat, [Operand::LiteralBit32(width)]) => match width {
            16 => Some(vk::ComponentTypeKHR::FLOAT16),
            32 => Some(vk::ComponentTypeKHR::FLOAT32),
            64 => Some(vk::ComponentTypeKHR::FLOAT64),
            _ => None,
        },
        (Op::TypeInt, [Operand::LiteralBit32(width), _]) => match width {
            8 => Some(vk::ComponentTypeKHR::UINT8),
            16 => Some(vk::ComponentTypeKHR::UINT16),
            32 => Some(vk::ComponentTypeKHR::UINT32),
            64 => Some(vk::ComponentTypeKHR::UINT64),
            _ => None,
        },
        _ => None,
    }
}

/// `component` as a signed type where `signed` and it is an integer type.
fn signed(component: vk::ComponentTypeKHR, signed: bool) -> vk::ComponentTypeKHR {
    match (component, signed) {
        (vk::ComponentTypeKHR::UINT8, true) => vk::ComponentTypeKHR::SINT8,
        (vk::ComponentTypeKHR::UINT16, true) => vk::ComponentTypeKHR::SINT16,
        (vk::ComponentTypeKHR::UINT32, true) => vk::ComponentTypeKHR::SINT32,
        (vk::ComponentTypeKHR::UINT64, true) => vk::ComponentTypeKHR::SINT64,
        _ => component,
    }
}

/// Whether `listed` is `component` or its signed integer form.
fn same_component(component: vk::ComponentTypeKHR, listed: vk::ComponentTypeKHR) -> bool {
    listed == component || listed == signed(component, true)
}

/// Whether `ty` is one of the matrices of `configuration`.
fn type_listed(ty: &MatrixType, configuration: &MatrixConfiguration) -> bool {
    let c = configuration;
    let (rows, columns, components) = match ty.role {
        CooperativeMatrixUse::MatrixAKHR => (c.m, c.k, [c.a, c.a]),
        CooperativeMatrixUse::MatrixBKHR => (c.k, c.n, [c.b, c.b]),
        CooperativeMatrixUse::MatrixAccumulatorKHR => (c.m, c.n, [c.c, c.result]),
    };
    ty.scope == c.scope
        && ty.rows == rows
        && ty.columns == columns
        && components
            .iter()
            .any(|&listed| same_component(ty.component, listed))
}

/// Whether `product` is the multiply-add of `configuration`: an `m` by `k` A matrix, a `k` by `n`
/// B matrix, and `m` by `n` accumulators for C and the result, each of the listed component type
/// with the signedness the operands give, in the listed scope, with the listed saturation.
fn product_listed(product: &MatrixProduct, configuration: &MatrixConfiguration) -> bool {
    let c = configuration;
    let operands = product.operands;
    let is = |ty: MatrixType, flag, listed| {
        signed(ty.component, operands.contains(flag)) == listed && ty.scope == c.scope
    };
    let shaped = |ty: MatrixType, role, rows, columns| {
        ty.role == role && ty.rows == rows && ty.columns == columns
    };
    shaped(product.a, CooperativeMatrixUse::MatrixAKHR, c.m, c.k)
        && shaped(product.b, CooperativeMatrixUse::MatrixBKHR, c.k, c.n)
        && shaped(
            product.c,
            CooperativeMatrixUse::MatrixAccumulatorKHR,
            c.m,
            c.n,
        )
        && shaped(
            product.result,
            CooperativeMatrixUse::MatrixAccumulatorKHR,
            c.m,
            c.n,
        )
        && is(
            product.a,
            CooperativeMatrixOperands::MATRIX_A_SIGNED_COMPONENTS_KHR,
            c.a,
        )
        && is(
            product.b,
            CooperativeMatrixOperands::MATRIX_B_SIGNED_COMPONENTS_KHR,
            c.b,
        )
        && is(
            product.c,
            CooperativeMatrixOperands::MATRIX_C_SIGNED_COMPONENTS_KHR,
            c.c,
        )
        && is(
            product.result,
            CooperativeMatrixOperands::MATRIX_RESULT_SIGNED_COMPONENTS_KHR,
            c.result,
        )
        && operands.contains(CooperativeMatrixOperands::SATURATING_ACCUMULATION_KHR)
            == c.saturating_accumulation
}
