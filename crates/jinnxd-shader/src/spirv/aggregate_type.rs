//! Aggregate operand types shared by AST construction and emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarType {
    Bool,
    S32,
    U32,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AggregateType {
    scalar: ScalarType,
    components: u8,
}
impl AggregateType {
    const fn new(scalar: ScalarType) -> Self {
        Self {
            scalar,
            components: 1,
        }
    }
    pub(super) const BOOL: Self = Self::new(ScalarType::Bool);
    pub(super) const S32: Self = Self::new(ScalarType::S32);
    pub(super) const U32: Self = Self::new(ScalarType::U32);
    pub(super) const F32: Self = Self::new(ScalarType::F32);
    pub(super) const F64: Self = Self::new(ScalarType::F64);
    pub(super) fn vector(self, count: usize) -> Self {
        Self {
            components: count as u8,
            ..self
        }
    }
    pub(super) fn scalar(self) -> Self {
        Self::new(self.scalar)
    }
    pub(super) fn components(self) -> usize {
        usize::from(self.components)
    }
}

impl super::Emitter {
    pub(super) fn physical_type(&mut self, ty: AggregateType) -> u32 {
        let scalar = match ty.scalar() {
            AggregateType::BOOL => self.boolean,
            AggregateType::S32 => self.sint,
            AggregateType::F64 if self.native_double => self.double_type(),
            AggregateType::F32 => self.float,
            _ => self.uint,
        };
        if ty.components() == 1 {
            scalar
        } else {
            self.b.type_vector(scalar, ty.components() as u32)
        }
    }
}
