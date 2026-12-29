#version 450
// Shared by every intro compute pass.
// Texture coordinates follow the intro's GL convention: uv.y = 0 is the bottom
// row, which is texel row 0 of every simulation image and of the mask.
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0) uniform sampler2D input0;
layout(set = 0, binding = 1) uniform sampler2D input1;
layout(set = 0, binding = 2) uniform sampler2D input2;
layout(set = 0, binding = 3) uniform sampler2D input3;

layout(push_constant) uniform Constants {
    vec4 dissipation;
    vec2 nx_span;
    float aspect;
    float time;
    float dt;
    float exit_fade;
    float solid_strength;
    float light;
    float exhale;
    float gust;
    float carry;
    float solid_decay;
    float condense;
    float sweep;
    float glitch;
    float appear;
    float caption;       // loading caption opacity
    float progress;      // bar fill from 0 to 1, or below 0 to sweep it
    float bar_row;       // bar centre, in pixels from the top
    float bar_width;
    float bar_thickness;
    float line_row;      // first row of the stage line's strip
    float step_fraction; // how far the frame is past the last step, in steps
} c;

// Mask channels: r is the drawn word, g the flow obstacle, b the blurred obstacle.
vec4 at(sampler2D image, vec2 uv) { return textureLod(image, uv, 0.0); }

// GLSL leaves smoothstep undefined for reversed edges; the intro relies on them.
float ramp(float edge0, float edge1, float x) {
    float t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
float hash(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p)));
    return float(pcg(q.x ^ pcg(q.y))) * (1.0 / 4294967296.0);
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    // Rotate each octave so the value-noise lattices do not share their axes.
    const mat2 rotation = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 5; i++) {
        v += a * noise(p);
        p = rotation * p * 2.03 + vec2(1.7, 9.2);
        a *= 0.5;
    }
    return v;
}
// Where the front light has reached the letters: patchy, following a fixed smoke-like pattern.
float lit_at(vec2 q) {
    float threshold = clamp((fbm(q * vec2(c.aspect, 1.0) * 3.0 + vec2(7.0, 3.0)) - 0.3) / 0.45, 0.0, 1.0);
    return smoothstep(threshold - 0.12, threshold + 0.12, mix(-0.15, 1.15, c.light));
}

// The invocation's texel and its centre; false outside the output image.
bool cell(ivec2 size, out ivec2 texel, out vec2 uv) {
    texel = ivec2(gl_GlobalInvocationID.xy);
    uv = (vec2(texel) + 0.5) / vec2(size);
    return all(lessThan(texel, size));
}
