//! Shader execution stages shared by guest frontends and the host backend.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Compute,
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Fragment,
    /// A Switch 2 task program, which launches mesh workgroups.
    Task,
    /// A Switch 2 mesh program, which emits vertices and primitives.
    Mesh,
}
impl Stage {
    /// Every stage, in declaration order. Where two stages of a program
    /// declare the same texture or image binding, the earlier one here
    /// gives its declaration.
    pub const ALL: [Self; 8] = [
        Self::Compute,
        Self::Vertex,
        Self::TessellationControl,
        Self::TessellationEvaluation,
        Self::Geometry,
        Self::Fragment,
        Self::Task,
        Self::Mesh,
    ];
    /// The stage's name in a mod's program rules and in the host driver's logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::TessellationControl => "tessellation-control",
            Self::TessellationEvaluation => "tessellation-evaluation",
            Self::Geometry => "geometry",
            Self::Fragment => "fragment",
            Self::Task => "task",
            Self::Mesh => "mesh",
        }
    }
    pub(crate) fn supports_render_scale(self) -> bool {
        matches!(self, Self::Vertex | Self::Fragment | Self::Compute)
    }
}
