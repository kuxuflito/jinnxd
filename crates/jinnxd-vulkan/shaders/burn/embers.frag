#include "common.glsl"
layout(location = 0) in vec2 corner;
layout(location = 1) in float life;
layout(location = 2) in float age_share;
layout(location = 0) out vec4 colour;
#include "../output.glsl"

void main() {
    float d = dot(corner, corner);
    float glow = exp(-d * 5.0) * life;
    vec3 heat = mix(vec3(1.0, 0.74, 0.38), vec3(1.0, 0.26, 0.04), clamp(age_share * 1.5, 0.0, 1.0));
    vec3 light = heat * glow + vec3(1.0, 0.9, 0.7) * exp(-d * 28.0) * life * 0.7;
    if (c.linear_target > 0.5) light = to_linear(min(light, 1.0));
    colour = vec4(light, glow * 0.25) * c.opacity;
}
