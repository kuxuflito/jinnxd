#version 450
// Lights the banks of mist with one colour from behind the row of tiles.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;
layout(set = 0, binding = 1) uniform sampler2D banks;
layout(push_constant) uniform Light {
    vec3 colour;            // linear
    float brightness;
    float opacity;
    float aspect;           // the window's width over its height
    float linear_target;
} light;

#include "../output.glsl"
void main() {
    vec3 mist = textureLod(banks, uv, 0.0).rgb;
    float height = 1.0 - uv.y;
    vec2 from_glow = (vec2(uv.x, height) - vec2(0.5, 0.60)) * vec2(light.aspect, 1.0);
    float glow = exp(-dot(from_glow, from_glow) * 2.6);
    // The nearer the bank, the lower it lies.
    float far = mist.r * mix(0.25, 1.0, 1.0 - smoothstep(0.35, 1.0, height));
    float middle = mist.g * mix(0.12, 1.0, 1.0 - smoothstep(0.2, 0.9, height));
    float near = mist.b * (1.0 - smoothstep(0.0, 0.75, height));
    vec3 pale = mix(light.colour, vec3(dot(light.colour, vec3(0.25, 0.6, 0.15))), 0.30) + 0.012;
    vec3 lit = light.colour * (0.006 + 0.035 * glow)
             + light.colour * far * (0.10 + 0.42 * glow)
             + pale * middle * (0.12 + 0.32 * glow)
             + pale * near * 0.26;
    vec2 from_middle = (vec2(uv.x, height) - vec2(0.5, 0.45)) * vec2(1.1, 1.0);
    float edges = 1.0 - 0.75 * smoothstep(0.30, 0.95, length(from_middle));
    lit = (lit * edges + vec3(0.0014, 0.0014, 0.0020)) * light.brightness;
    lit /= 1.0 + lit * 0.6;
    vec3 shown = clamp(pow(lit, vec3(1.0 / 2.2)) + dither_lsb(gl_FragCoord.xy), 0.0, 1.0);
    if (light.linear_target > 0.5) shown = to_linear(shown);
    colour = vec4(shown * light.opacity, light.opacity);
}
