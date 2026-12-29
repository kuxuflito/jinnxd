// FSR 1 RCAS of the host driver's upscale: sharpens `scaled` into `destination`.
#version 430 core
layout (local_size_x = 64) in;
layout (binding = 0) uniform parameters {
    // Sharpening in stops below the strongest.
    float sharpness;
    // Nonzero when `destination` holds linear light: the gamma 2.0 encoding EASU filtered is
    // decoded before the store.
    uint linearDestination;
};
layout (binding = 1) uniform sampler2D scaled;
layout (binding = 2) uniform writeonly image2D destination;

#define A_GPU 1
#define A_GLSL 1
#include "ffx_a.h"

#define FSR_RCAS_F 1
AF4 FsrRcasLoadF(ASU2 p) { return texelFetch(scaled, p, 0); }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}

#include "ffx_fsr1.h"

void filterPixel(AU2 position, AU4 con) {
    if (any(greaterThanEqual(position, AU2(imageSize(destination))))) {
        return;
    }
    AF3 color;
    FsrRcasF(color.r, color.g, color.b, position, con);
    if (linearDestination != 0u) {
        color = AFromTwoF3(color);
    }
    imageStore(destination, ASU2(position), AF4(color, 1));
}

void main() {
    AU4 con;
    FsrRcasCon(con, sharpness);
    // Each invocation filters four pixels 8 apart of the workgroup's 16x16 tile.
    AU2 position = ARmp8x8(gl_LocalInvocationID.x) + AU2(gl_WorkGroupID.x << 4u, gl_WorkGroupID.y << 4u);
    filterPixel(position, con);
    position.x += 8u;
    filterPixel(position, con);
    position.y += 8u;
    filterPixel(position, con);
    position.x -= 8u;
    filterPixel(position, con);
}
