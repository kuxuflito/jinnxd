#version 450
// Draws the intro frame over whatever the frontend shows next. While the intro
// fades out, the next screen fades in from the page colour underneath it.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;
layout(set = 0, binding = 0) uniform sampler2D frame;
layout(push_constant) uniform Blend {
    vec3 page;          // sRGB page colour under the next screen
    float shown;        // intro opacity
    float revealed;     // next screen opacity
    float linear_target;
} b;
#include "../output.glsl"
void main() {
    float page_weight = (1.0 - b.shown) * (1.0 - b.revealed);
    float alpha = b.shown + page_weight;
    if (alpha <= 0.0) discard;
    vec3 straight = (b.shown * textureLod(frame, uv, 0.0).rgb + page_weight * b.page) / alpha;
    straight = clamp(straight + dither_lsb(gl_FragCoord.xy), 0.0, 1.0);
    if (b.linear_target > 0.5) straight = to_linear(straight);
    colour = vec4(straight * alpha, alpha);
}
