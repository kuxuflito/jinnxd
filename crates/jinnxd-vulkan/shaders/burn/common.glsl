#version 450
// The launching tile, in its own space: dp from its centre, y down.
layout(push_constant) uniform Constants {
    vec2 window;            // dp
    vec2 centre;            // the tile's centre from the window's top left, dp
    vec3 border;            // sRGB colour of the border before the fuse passes
    float scale;            // the tile's size, 1 for the selected tile's
    float seed;             // makes each fire its own
    float fuse;             // the ember's place along the border, from 0 to 1; below 0 without one
    float time;             // seconds the fire burns
    float span;             // seconds the fire takes to eat the tile
    float clock;            // seconds since the launch
    float blaze;            // how strongly the fire lights what is around it
    float ember;            // the ember's brightness
    float reach;            // the share of the tile the light still comes from
    float opacity;
    float linear_target;
} c;
#include "../noise.glsl"

const float HALF = 132.0;   // half the tile's size, dp
// How far the fire has come, in the units of `catches`: before the launch,
// scorched by the fuse, alight, and with nothing left.
const float COLD = -0.66, LIT = -0.25, END = 0.68;
// The fire starts where the ember ends and reaches the far side this much later.
const float LAG = 0.20;

// When each point catches fire: the border first, then inwards, unevenly like
// paper.
float catches(vec2 p) {
    vec2 inside = HALF - abs(p);
    float depth = clamp(min(inside.x, inside.y) / HALF, 0.0, 1.0);
    return depth * 0.62 + (octaves(p / 58.0 + c.seed, 3) - 0.44) * 0.85
         + (octaves(p / 15.0 + c.seed * 2.0, 4) - 0.47) * 0.20;
}
// The place of a point's direction along the border: 0 to 1, clockwise from
// the top centre.
float along(vec2 p) {
    p /= HALF;
    p /= max(max(abs(p.x), abs(p.y)), 1e-4);
    if (p.y <= -0.9999) return p.x >= 0.0 ? p.x / 8.0 : (8.0 + p.x) / 8.0;
    if (p.x >= 0.9999) return (2.0 + p.y) / 8.0;
    if (p.y >= 0.9999) return (4.0 - p.x) / 8.0;
    return (6.0 - p.y) / 8.0;
}
// The fire's progress: it gathers, runs, then slows for the last scraps.
float progress(float x) {
    float t = clamp(x, 0.0, 1.0);
    return 0.10 * t + 0.90 * t * t * (3.0 - 2.0 * t) + max(x - 1.0, 0.0) * 0.8;
}
float lag(float place) {
    return 2.0 * min(place, 1.0 - place) * LAG;
}
