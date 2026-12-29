use crate as shader;
use constant_capture as constant;

/// A helper file shared with other crates' tests, which name this crate
/// `jinnxd_shader`, included under that name.
macro_rules! shared {
    ($(#[$attribute:meta])* $name:ident, $path:literal) => {
        $(#[$attribute])*
        pub(crate) mod $name {
            use crate as jinnxd_shader;
            include!($path);
        }
    };
}

shared!(ampere_capture, "ampere_capture.rs");
shared!(
    #[expect(
        dead_code,
        reason = "the GPU tests also use these shared capture helpers"
    )]
    compute_inputs,
    "compute_inputs.rs"
);
shared!(constant_capture, "constant_capture.rs");
pub(crate) mod constant_resources;
pub(crate) mod context;
pub(crate) mod emission;
shared!(float64_capture, "float64_capture.rs");
pub(crate) mod float64_select;
pub(crate) mod memory_capture;
shared!(
    #[expect(
        dead_code,
        reason = "the Vulkan tests also use these shared capture helpers"
    )]
    mesh_graphics,
    "../../../jinnxd-vulkan/tests/common/mesh_graphics.rs"
);
shared!(native_compute, "native_compute.rs");
pub(crate) mod program;
pub(crate) mod recorded;
pub(crate) mod scalar;
pub(crate) mod spirv_depth;
pub(crate) mod spirv_val;
pub(crate) mod storage_capture;
shared!(system_capture, "system_capture.rs");
shared!(texture_capture, "texture_capture.rs");
pub(crate) mod wave;
shared!(
    #[expect(
        dead_code,
        reason = "the Vulkan tests also use these shared capture helpers"
    )]
    graphics_capture,
    "../../../jinnxd-vulkan/tests/common/maxwell_graphics.rs"
);
