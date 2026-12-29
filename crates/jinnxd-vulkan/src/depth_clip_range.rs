//! Whether the device clips to the guest's -1..1 depth range when a draw sets it with
//! `vkCmdSetDepthClipNegativeOneToOneEXT`, the form graphics draws use. A device can report
//! depth clip control and still clip such draws to 0..1; its translated shaders then convert
//! depth instead.
use crate::{
    Device, Result,
    guest_memory::sparse_buffers::wait_for_probe,
    resources::{Commands, Fence, FencePurpose},
};
use ash::vk;
use rspirv::spirv;
use std::sync::Arc;

/// The clip-space depth of the checked triangle, with `w` one: inside the -1..1 range and
/// outside the 0..1 range.
const CHECKED_DEPTH: f32 = -0.5;

/// Whether draws on `device` clip to -1..1 with the range set as dynamic state: false without
/// depth clip control, when the checked triangle is clipped away, or when the check fails
/// short of a lost device. Runs before `queue` is published.
///
/// # Errors
/// A lost device.
pub(crate) fn applies_dynamic_range(device: &Arc<Device>, queue: vk::Queue) -> Result<bool> {
    if !device.capabilities().depth_clip_control {
        return Ok(false);
    }
    match draws_inside_range(device, queue) {
        Ok(true) => Ok(true),
        Ok(false) => {
            log::warn!(
                target: "Gpu",
                "The device does not apply the dynamic -1..1 depth clip range; shaders convert depth"
            );
            Ok(false)
        }
        Err(error) if error.is_device_lost() => Err(error),
        Err(error) => {
            log::warn!(
                target: "Gpu",
                "Shaders convert depth: the depth clip range check failed: {error}"
            );
            Ok(false)
        }
    }
}

/// The objects of one check, destroyed when it ends; no submission uses them by then.
struct CheckObjects<'a> {
    device: &'a Device,
    queries: vk::QueryPool,
    vertex: vk::ShaderEXT,
}
impl Drop for CheckObjects<'_> {
    fn drop(&mut self) {
        // SAFETY: Both handles belong to this device or are null, and the check waits for its
        // submission, or for a lost device, before dropping them.
        unsafe {
            self.device.shaders.destroy_shader(self.vertex, None);
            self.device.raw.destroy_query_pool(self.queries, None);
        }
    }
}

/// Draws one triangle at [`CHECKED_DEPTH`] with the -1..1 range set and returns whether an
/// occlusion query counted any of its samples.
fn draws_inside_range(device: &Arc<Device>, queue: vk::Queue) -> Result<bool> {
    let mut objects = CheckObjects {
        device,
        queries: vk::QueryPool::null(),
        vertex: vk::ShaderEXT::null(),
    };
    // SAFETY: The device is live and the pool is destroyed with `objects`.
    objects.queries = unsafe {
        device.raw.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::OCCLUSION)
                .query_count(1),
            None,
        )
    }?;
    objects.vertex = vertex_shader(device)?;
    let commands = Commands::light(device)?;
    let command = commands.buffers[0];
    let fence = Fence::new(device.clone(), false, FencePurpose::Render)?;
    // SAFETY: The unpublished queue and the command lease are exclusive to the check, and the
    // query pool and shader live until the fence wait.
    unsafe {
        device.raw.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record_draw(device, command, &objects);
        device.raw.end_command_buffer(command)?;
        let buffers = [command];
        device.raw.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&buffers)],
            fence.handle,
        )?;
    }
    wait_for_probe(&fence)?;
    let mut samples = [0_u64];
    // SAFETY: The submission that wrote the query has completed.
    unsafe {
        device.raw.get_query_pool_results(
            objects.queries,
            0,
            &mut samples,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
    }?;
    Ok(samples[0] != 0)
}

/// Records the checked draw: a triangle covering a one-pixel render area without attachments,
/// inside an occlusion query.
///
/// # Safety
/// `command` must be `device`'s command buffer in the recording state, and `objects` must
/// belong to `device`.
unsafe fn record_draw(device: &Device, command: vk::CommandBuffer, objects: &CheckObjects<'_>) {
    let api = &device.shaders;
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: 1,
            height: 1,
        },
    };
    // SAFETY: The caller's contract. The query is reset outside the rendering and begun and
    // ended inside it.
    unsafe {
        device
            .raw
            .cmd_reset_query_pool(command, objects.queries, 0, 1);
        device.raw.cmd_begin_rendering(
            command,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1),
        );
        device.bind_graphics_shaders(command, &[(vk::ShaderStageFlags::VERTEX, objects.vertex)]);
        device.set_internal_draw_state(command);
        api.cmd_set_depth_clip_negative_one_to_one(command, true);
        api.cmd_set_vertex_input(command, &[], &[]);
        api.cmd_set_viewport_with_count(
            command,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        api.cmd_set_scissor_with_count(command, &[area]);
        device
            .raw
            .cmd_begin_query(command, objects.queries, 0, vk::QueryControlFlags::empty());
        device.raw.cmd_draw(command, 3, 1, 0, 0);
        device.raw.cmd_end_query(command, objects.queries, 0);
        device.raw.cmd_end_rendering(command);
    }
}

/// The vertex shader of the checked triangle.
fn vertex_shader(device: &Device) -> Result<vk::ShaderEXT> {
    let words = vertex_shader_words();
    // SAFETY: Any initialized `u32` is four initialized bytes, and `u8` has no alignment.
    let code = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(&*words)) };
    let info = vk::ShaderCreateInfoEXT::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .code_type(vk::ShaderCodeTypeEXT::SPIRV)
        .code(code)
        .name(c"main");
    // SAFETY: The device is live and the code is a complete vertex module.
    match unsafe { device.shaders.create_shaders(&[info], None) } {
        Ok(shaders) => Ok(shaders[0]),
        Err((_, error)) => Err(error.into()),
    }
}

/// SPIR-V for vertices 0, 1 and 2 at (-1, -1), (3, -1) and (-1, 3), which cover the viewport,
/// all at depth [`CHECKED_DEPTH`].
fn vertex_shader_words() -> Vec<u32> {
    build_vertex_shader().expect("the checked vertex shader's instructions are in one block")
}

fn build_vertex_shader() -> std::result::Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::{binary::Assemble, dr::Operand};
    let mut b = rspirv::dr::Builder::new();
    b.set_version(1, 0);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let function_type = b.type_function(void, []);
    let int = b.type_int(32, 1);
    let float = b.type_float(32, None);
    let vec4 = b.type_vector(float, 4);
    let input_int = b.type_pointer(None, spirv::StorageClass::Input, int);
    let output_vec4 = b.type_pointer(None, spirv::StorageClass::Output, vec4);
    let index = b.variable(input_int, None, spirv::StorageClass::Input, None);
    let position = b.variable(output_vec4, None, spirv::StorageClass::Output, None);
    b.decorate(
        index,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)],
    );
    b.decorate(
        position,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::Position)],
    );
    let int_constant = |b: &mut rspirv::dr::Builder, value: i32| {
        b.constant_bit32(int, u32::from_ne_bytes(value.to_ne_bytes()))
    };
    let one = int_constant(&mut b, 1);
    let two = int_constant(&mut b, 2);
    let four = int_constant(&mut b, 4);
    let depth = b.constant_bit32(float, CHECKED_DEPTH.to_bits());
    let w = b.constant_bit32(float, 1.0_f32.to_bits());

    let main = b.begin_function(void, None, spirv::FunctionControl::NONE, function_type)?;
    b.begin_block(None)?;
    let vertex = b.load(int, None, index, None, [])?;
    // x = (vertex & 1) * 4 - 1 and y = (vertex & 2) * 2 - 1.
    let x_bit = b.bitwise_and(int, None, vertex, one)?;
    let x_scaled = b.i_mul(int, None, x_bit, four)?;
    let x = b.i_sub(int, None, x_scaled, one)?;
    let y_bit = b.bitwise_and(int, None, vertex, two)?;
    let y_scaled = b.i_mul(int, None, y_bit, two)?;
    let y = b.i_sub(int, None, y_scaled, one)?;
    let x = b.convert_s_to_f(float, None, x)?;
    let y = b.convert_s_to_f(float, None, y)?;
    let clip = b.composite_construct(vec4, None, [x, y, depth, w])?;
    b.store(position, clip, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(
        spirv::ExecutionModel::Vertex,
        main,
        "main",
        [index, position],
    );
    Ok(b.module().assemble())
}
