#include "common.glsl"
// Embers. Each waits at its own place on the tile, lifts off when the fire
// passes, then rises, drifts and dies. An instance draws one as two triangles.
layout(location = 0) out vec2 corner;
layout(location = 1) out float life;
layout(location = 2) out float age_share;

const vec2 CORNERS[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(-1, 1),
                               vec2(-1, 1), vec2(1, -1), vec2(1, 1));

void main() {
    float own[4];
    for (int i = 0; i < 4; i++) own[i] = hash(ivec2(gl_InstanceIndex, i + 1));
    vec2 p = (vec2(own[0], own[1]) * 2.0 - 1.0) * HALF;
    // The time at which `progress` reaches this place, by bisection.
    float wanted = (catches(p) - LIT) / (END - LIT);
    float low = 0.0, high = 1.4;
    for (int i = 0; i < 12; i++) {
        float middle = (low + high) * 0.5;
        if (progress(middle) < wanted) low = middle; else high = middle;
    }
    float age = c.time - c.span * (high + lag(along(p))) / (1.0 + LAG);
    float span = 0.8 + 2.4 * own[2] * own[2];
    age_share = age / span;
    life = age < 0.0 || age > span ? 0.0 : min(1.0, age * 6.0) * pow(1.0 - age_share, 1.6);
    corner = CORNERS[gl_VertexIndex];
    if (life <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }
    p.y -= age * (42.0 + 150.0 * own[3]) - age * age * 9.0;
    p.x += sin(age * (1.6 + 3.0 * own[2]) + float(gl_InstanceIndex)) * (10.0 + 26.0 * own[3]) * min(age, 1.4)
         + age * (own[2] - 0.5) * 60.0;
    float radius = (2.2 + 9.0 * pow(own[2] * own[3], 1.6)) * (1.0 - 0.5 * age_share);
    vec2 place = c.centre + p * c.scale + corner * radius;
    gl_Position = vec4(place / c.window * 2.0 - 1.0, 0.0, 1.0);
}
