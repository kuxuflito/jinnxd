// FSR 1 EASU of the host driver's upscale: scales `source` to the size of `scaled`.
#version 430 core
layout (local_size_x = 64) in;
layout (binding = 0) uniform parameters {
    // Nonzero when `source` holds linear light from 0 to 1: EASU then filters its gamma 2.0
    // encoding, the perceptual space it expects.
    uint linearSource;
};
layout (binding = 1) uniform sampler2D source;
layout (rgba16f, binding = 2) uniform writeonly image2D scaled;

#define A_GPU 1
#define A_GLSL 1
#include "ffx_a.h"

#define FSR_EASU_F 1
AF4 encode(AF4 channel) { return linearSource != 0u ? sqrt(channel) : channel; }
AF4 FsrEasuRF(AF2 p) { return encode(textureGather(source, p, 0)); }
AF4 FsrEasuGF(AF2 p) { return encode(textureGather(source, p, 1)); }
AF4 FsrEasuBF(AF2 p) { return encode(textureGather(source, p, 2)); }

#include "ffx_fsr1.h"

void filterPixel(AU2 position, AU4 con0, AU4 con1, AU4 con2, AU4 con3) {
    if (any(greaterThanEqual(position, AU2(imageSize(scaled))))) {
        return;
    }
    AF3 color;
    FsrEasuF(color, position, con0, con1, con2, con3);
    imageStore(scaled, ASU2(position), AF4(color, 1));
}

void main() {
    AF2 sourceSize = AF2(textureSize(source, 0));
    AF2 scaledSize = AF2(imageSize(scaled));
    AU4 con0, con1, con2, con3;
    FsrEasuCon(con0, con1, con2, con3, sourceSize.x, sourceSize.y, sourceSize.x, sourceSize.y,
        scaledSize.x, scaledSize.y);
    // Each invocation filters four pixels 8 apart of the workgroup's 16x16 tile.
    AU2 position = ARmp8x8(gl_LocalInvocationID.x) + AU2(gl_WorkGroupID.x << 4u, gl_WorkGroupID.y << 4u);
    filterPixel(position, con0, con1, con2, con3);
    position.x += 8u;
    filterPixel(position, con0, con1, con2, con3);
    position.y += 8u;
    filterPixel(position, con0, con1, con2, con3);
    position.x -= 8u;
    filterPixel(position, con0, con1, con2, con3);
}
