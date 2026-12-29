use crate::{
    Device, Error,
    gal::{Generation, Program, ProgramCreation},
    graphics::{ProgramMetadata, ShaderProgram, uses_descriptor_buffer},
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProgramRole {
    Vertex,
    Geometry,
    Task,
    Main,
}
impl ProgramRole {
    /// The graphics stage a companion runs as compute; none for the main program.
    pub(super) fn companion_stage(self) -> Option<jinnxd_shader::Stage> {
        match self {
            Self::Vertex => Some(jinnxd_shader::Stage::Vertex),
            Self::Geometry => Some(jinnxd_shader::Stage::Geometry),
            Self::Task => Some(jinnxd_shader::Stage::Task),
            Self::Main => None,
        }
    }
}

/// A guest program as the GPU frontend binds it: its metadata and host
/// program handle, published before native creation completes. The render
/// thread waits for the handle when the program is selected.
pub struct LinkedProgram {
    program: Program,
    metadata: Arc<ProgramMetadata>,
    vertex: Option<Arc<Self>>,
    geometry: Option<Arc<Self>>,
    task: Option<Arc<Self>>,
    device: Arc<Device>,
    /// Whether the program's descriptor layout uses `VK_EXT_descriptor_buffer`.
    descriptor_buffer: bool,
}
/// Completes a linked program's handles when its native creation ends.
/// Dropped without completion, the handles report a failed creation.
pub(super) struct ProgramCreations {
    program: Option<ProgramCreation>,
    vertex: Option<ProgramCreation>,
    geometry: Option<ProgramCreation>,
    task: Option<ProgramCreation>,
}
impl LinkedProgram {
    /// Companions share the source-generation task and its pacing policy.
    pub(super) fn pending(
        device: &Arc<Device>,
        metadata: &Arc<ProgramMetadata>,
        preparation: &super::ProgramPreparationInfo,
        generation: Generation,
    ) -> (Arc<Self>, ProgramCreations) {
        let sources = match generation {
            Generation::Immediate => None,
            Generation::Deferred => Some(Arc::new(
                super::compiler::SourceCompletion::with_preparation(preparation),
            )),
        };
        let (program, creation) = Program::pending_creation(sources);
        let companion = |metadata: Option<&Arc<ProgramMetadata>>| {
            metadata.map(|metadata| {
                let (handle, creation) = Program::pending_companion(&program);
                (
                    Arc::new(Self {
                        program: handle,
                        metadata: metadata.clone(),
                        vertex: None,
                        geometry: None,
                        task: None,
                        device: device.clone(),
                        descriptor_buffer: uses_descriptor_buffer(device, metadata.layout()),
                    }),
                    creation,
                )
            })
        };
        let (vertex, vertex_creation) = companion(metadata.vertex_as_compute()).unzip();
        let (geometry, geometry_creation) = companion(metadata.geometry_as_compute()).unzip();
        let (task, task_creation) = companion(metadata.task_as_compute()).unzip();
        (
            Arc::new(Self {
                program,
                metadata: metadata.clone(),
                vertex,
                geometry,
                task,
                device: device.clone(),
                descriptor_buffer: uses_descriptor_buffer(device, metadata.layout()),
            }),
            ProgramCreations {
                program: Some(creation),
                vertex: vertex_creation,
                geometry: geometry_creation,
                task: task_creation,
            },
        )
    }
    pub(super) fn roles(&self) -> impl Iterator<Item = ProgramRole> {
        self.vertex
            .as_ref()
            .map(|_| ProgramRole::Vertex)
            .into_iter()
            .chain(self.geometry.as_ref().map(|_| ProgramRole::Geometry))
            .chain(self.task.as_ref().map(|_| ProgramRole::Task))
            .chain(std::iter::once(ProgramRole::Main))
    }
    pub(super) fn role(&self, role: ProgramRole) -> &Self {
        match role {
            ProgramRole::Main => self,
            ProgramRole::Vertex => self.vertex.as_deref().expect("vertex program"),
            ProgramRole::Geometry => self.geometry.as_deref().expect("geometry program"),
            ProgramRole::Task => self.task.as_deref().expect("task program"),
        }
    }
    pub(super) fn admit_native(&self) {
        self.program.admit_native();
        if let Some(vertex) = &self.vertex {
            vertex.admit_native();
        }
        if let Some(geometry) = &self.geometry {
            geometry.admit_native();
        }
        if let Some(task) = &self.task {
            task.admit_native();
        }
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// Whether this program's descriptor layout uses `VK_EXT_descriptor_buffer`.
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.descriptor_buffer
    }
    pub fn metadata(&self) -> &Arc<ProgramMetadata> {
        &self.metadata
    }
    pub fn vertex_as_compute(&self) -> Option<&Arc<Self>> {
        self.vertex.as_ref()
    }
    pub fn geometry_as_compute(&self) -> Option<&Arc<Self>> {
        self.geometry.as_ref()
    }
    /// The program that runs the task stage as compute, before this program draws its mesh
    /// stage without one.
    pub fn task_as_compute(&self) -> Option<&Arc<Self>> {
        self.task.as_ref()
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.device
    }
}
impl ProgramCreations {
    pub(super) fn take(&mut self, role: ProgramRole) -> ProgramCreation {
        match role {
            ProgramRole::Main => self.program.take(),
            ProgramRole::Vertex => self.vertex.take(),
            ProgramRole::Geometry => self.geometry.take(),
            ProgramRole::Task => self.task.take(),
        }
        .expect("unique role creation")
    }
    pub(super) fn complete(self, native: &Arc<ShaderProgram>) {
        let companion = |creation: Option<ProgramCreation>,
                         program: Option<&Arc<ShaderProgram>>| {
            if let Some(creation) = creation {
                creation.complete(program.cloned().ok_or_else(|| {
                    Arc::new(Error::Unsupported(
                        "planned compute companion was not created",
                    ))
                }));
            }
        };
        companion(self.vertex, native.vertex_as_compute());
        companion(self.geometry, native.geometry_as_compute());
        companion(self.task, native.task_as_compute());
        self.program
            .expect("main creation")
            .complete(Ok(native.clone()));
    }
    pub(super) fn fail(self, error: &Arc<Error>) {
        for creation in [self.program, self.vertex, self.geometry, self.task]
            .into_iter()
            .flatten()
        {
            creation.complete(Err(error.clone()));
        }
    }
}
impl std::ops::Deref for LinkedProgram {
    type Target = ProgramMetadata;
    fn deref(&self) -> &Self::Target {
        &self.metadata
    }
}
impl jinnxd_shader::spirv::CompiledShaderMetadata for LinkedProgram {
    fn stage_metadata(
        &self,
        stage: jinnxd_shader::Stage,
    ) -> Option<&jinnxd_shader::spirv::ShaderMetadata> {
        jinnxd_shader::spirv::CompiledShaderMetadata::stage_metadata(self.metadata.as_ref(), stage)
    }
}
impl std::fmt::Debug for LinkedProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinkedProgram")
            .field("vertex", &self.vertex.is_some())
            .field("geometry", &self.geometry.is_some())
            .field("task", &self.task.is_some())
            .finish_non_exhaustive()
    }
}
