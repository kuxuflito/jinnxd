#version 450
layout(location=0) in vec2 position;
layout(location=1) in vec4 color;
layout(location=2) in vec2 tex_coord;
layout(location=0) out vec4 vertex_color;
layout(location=1) out vec2 uv;
layout(push_constant) uniform Parameters { mat4 transform; vec2 translation; vec2 extent; vec4 target; vec4 effects; } p;
void main() {
    vec4 pixel = p.transform * vec4(position + p.translation, 0.0, 1.0);
    gl_Position = vec4(2.0 * pixel.xy / p.extent - pixel.ww, pixel.z, pixel.w);
    vertex_color = color;
    uv = tex_coord;
}
