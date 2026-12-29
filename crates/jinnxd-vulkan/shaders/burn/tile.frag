#include "common.glsl"
// The tile as far as the fire has left it, and the light of the fire and of
// the ember around it.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;
layout(set = 0, binding = 0) uniform sampler2D artwork;
#include "../output.glsl"

const float BORDER = 3.0, MAT = 11.0;   // the border's and the mat's inner edges, dp

// The point of the border at a place along it.
vec2 spot(float place) {
    float s = clamp(place, 0.0, 1.0) * 8.0;
    vec2 p = s < 1.0 ? vec2(s, -1.0)
           : s < 3.0 ? vec2(1.0, s - 2.0)
           : s < 5.0 ? vec2(4.0 - s, 1.0)
           : s < 7.0 ? vec2(-1.0, 6.0 - s)
           : vec2(s - 8.0, -1.0);
    return p * (HALF - BORDER * 0.5);
}
// Premultiplied; light that covers nothing has opacity 0 and only adds.
vec4 shade(vec2 p) {
    vec2 picture = p / (2.0 * (HALF - MAT)) + 0.5;
    float level = textureQueryLod(artwork, picture).x;
    vec2 inside = HALF - abs(p);
    float depth = min(inside.x, inside.y);
    float place = along(p);
    float flicker = 0.75 + 0.25 * noise(p / 13.0 + vec2(0.0, c.clock * 4.0));

    float far = length(max(abs(p) - HALF * c.reach, 0.0));
    vec3 light = vec3(1.0, 0.36, 0.08) * c.blaze * flicker
               * (0.20 * exp(-far / 46.0) + 0.07 * exp(-far / 150.0))
               * (1.0 - smoothstep(120.0, 360.0, far));
    float to_ember = length(p - spot(c.fuse));
    light += c.ember * (vec3(1.0, 0.40, 0.10) * (0.50 * exp(-to_ember / 11.0)
                                                + 0.13 * exp(-to_ember / 38.0))
                      + vec3(1.0, 0.93, 0.80) * exp(-to_ember * to_ember / 9.0));
    if (depth < 0.0) return vec4(min(light, 1.0), 0.0);

    // How far the fire has come here: the fuse scorches the border behind the
    // ember, the scorch spreads inwards, then the fire runs.
    float burning = (c.time / c.span) * (1.0 + LAG) - lag(place);
    float scorched = smoothstep(0.0, 0.45, c.fuse - place) * exp(-max(depth - MAT, 0.0) / 15.0);
    float spread = smoothstep(0.0, 0.85, c.time - lag(place) * 1.6);
    float cold = mix(-1.5, COLD, smoothstep(0.0, 0.05, c.fuse));
    float front = mix(cold, LIT, 1.0 - (1.0 - scorched) * (1.0 - spread))
                + (END - LIT) * progress(max(burning, 0.0));
    float left = catches(p) - front;
    if (left < 0.0) {
        float glow = exp(left * 20.0) * flicker;
        light += vec3(1.0, 0.36, 0.07) * glow * 0.50 * min(1.0, c.blaze * 2.0)
               + vec3(1.0, 0.72, 0.34) * exp(left * 110.0);
        return vec4(min(light, 1.0), glow * 0.35);
    }
    vec3 surface;
    if (depth < BORDER) {
        surface = mix(c.border, vec3(1.0, 0.50, 0.20), smoothstep(-0.004, 0.004, c.fuse - place));
    } else if (depth < MAT) {
        surface = vec3(0.039, 0.039, 0.051);
    } else {
        surface = textureLod(artwork, picture, level).rgb;
    }
    float hot = smoothstep(0.0, 0.10, burning);
    float charred = 1.0 - smoothstep(0.015, 0.20, left);
    float cracks = smoothstep(0.55, 0.75, octaves(p / 6.0 + c.seed, 3)) * (1.0 - smoothstep(0.0, 0.13, left));
    surface = mix(surface, surface * vec3(0.75, 0.42, 0.25), 1.0 - smoothstep(0.12, 0.38, left))
            * (1.0 - 0.97 * charred);
    surface += vec3(1.0, 0.78, 0.42) * exp(-left * 150.0) * 1.3
             + vec3(1.0, 0.34, 0.05) * exp(-left * 42.0) * 0.85 * flicker * mix(0.35, 1.0, hot)
             + vec3(1.0, 0.30, 0.05) * cracks * 0.8 * flicker * mix(0.4, 1.0, hot);
    // On the tile the ember's light adds to the surface.
    return vec4(min(surface + light, 1.0), 1.0);
}
void main() {
    vec4 shown = shade((uv * c.window - c.centre) / c.scale) * c.opacity;
    if (c.linear_target > 0.5) shown.rgb = to_linear(shown.rgb);
    colour = shown;
}
