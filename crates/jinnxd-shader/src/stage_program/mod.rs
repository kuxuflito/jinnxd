//! A stage's program as the frontends share it: the lowering context of a
//! stage, the attribute and feature usage discovery records, the attribute
//! access lowering and the linking of a stage group.
mod attribute;
mod prepare;
mod usage;

pub(crate) use attribute::{
    AccessKind, AttributeAccess, FIRST_INSTANCE_ID, Interpolation, InvalidAttribute, ZERO_REGISTER,
    lower_access,
};
pub(crate) use prepare::*;
pub(crate) use usage::{ConcurrentWrites, Float32Denorm, FloatModel, Usage};

/// Explicit immutable captures for instructions that depend on stage or host
/// state, and whether lowering read the stage's constant buffer use.
pub(crate) struct InstructionContext<'a> {
    stage: &'a crate::StageCapture,
    host: &'a crate::HostCapabilities,
    resources: &'a dyn crate::queries::ResourceQueries,
    fixed_function: Option<&'a crate::FixedFunctionAttributes>,
    buffers: crate::blocks::BufferForm,
    queried_constant_buffer_use: std::cell::Cell<bool>,
}

impl<'a> InstructionContext<'a> {
    pub(crate) fn with_resources(
        stage: &'a crate::StageCapture,
        host: &'a crate::HostCapabilities,
        resources: &'a dyn crate::queries::ResourceQueries,
    ) -> Self {
        Self {
            stage,
            host,
            resources,
            fixed_function: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            queried_constant_buffer_use: std::cell::Cell::new(false),
        }
    }
    pub(crate) fn stage(&self) -> &'a crate::StageCapture {
        self.stage
    }
    /// The invocation info system value: the vertices of the stage's input primitive or
    /// patch, in bits 16 and up; zero in stages without one.
    pub(crate) fn invocation_info(&self, builder: &mut crate::ir::Builder) -> crate::ir::Value {
        use crate::ir::{Opcode, Value};
        match (self.stage.stage(), self.stage.parameters()) {
            (crate::Stage::TessellationControl | crate::Stage::TessellationEvaluation, _) => {
                let vertices = builder.emit(
                    Opcode::LoadInput {
                        builtin: rspirv::spirv::BuiltIn::PatchVertices,
                        component: 0,
                    },
                    [],
                );
                builder.binary(Opcode::ShiftLeft, vertices, Value::Constant(16))
            }
            (
                crate::Stage::Vertex | crate::Stage::Geometry,
                crate::StageParameters::Graphics { state, .. },
            ) => Value::Constant(state.topology.vertex_count() << 16),
            _ => Value::Constant(0),
        }
    }
    pub(crate) fn host(&self) -> &'a crate::HostCapabilities {
        self.host
    }
    pub(crate) fn resources(&self) -> &'a dyn crate::queries::ResourceQueries {
        self.resources
    }
    /// The attribute map from linking; none outside linked graphics stages.
    pub(crate) fn fixed_function(&self) -> Option<&'a crate::FixedFunctionAttributes> {
        self.fixed_function
    }
    pub(crate) fn with_fixed_function(
        mut self,
        attributes: &'a crate::FixedFunctionAttributes,
    ) -> Self {
        self.fixed_function = Some(attributes);
        self
    }
    /// The context of a stage translated in `buffers`.
    pub(crate) fn with_buffers(mut self, buffers: crate::blocks::BufferForm) -> Self {
        self.buffers = buffers;
        self
    }
    /// Whether the draw pushes the values the graphics state otherwise fixes at translation:
    /// the stage reads them with `LoadPushed`.
    pub(crate) fn pushes_values(&self) -> bool {
        self.buffers != crate::blocks::BufferForm::Descriptors
    }
    /// The mask of bound uniform buffers; reading it specializes the program for
    /// that mask.
    pub(crate) fn constant_buffer_use(&self) -> u32 {
        self.queried_constant_buffer_use.set(true);
        self.resources.constant_buffer_use()
    }
    /// Lowering read the constant buffer use, so the program matches only
    /// draws with the same mask.
    pub(crate) fn queried_constant_buffer_use(&self) -> bool {
        self.queried_constant_buffer_use.get()
    }
}
