# Graphics image helper shaders

Each stage here is either unchanged from Ryubing at
`475615f0431b4995b03c930c5089d20f6f3570e0`
(`src/Ryujinx.Graphics.Vulkan/Shaders` and its `SpirvBinaries` directory) or
jinnxd's own. jinnxd's stages adapt the named Ryubing stage, except the console
resolve, which has no Ryubing counterpart. Ryubing's MIT notice is in
`LICENSE.txt`.

| jinnxd asset | Ryubing stage | Origin |
| --- | --- | --- |
| clear.vert | ColorClearVertex | jinnxd: also passes the clear value's bits as a flat integer |
| clear-float.frag | ColorClearFFragment | unchanged |
| clear-sint.frag | ColorClearSIFragment | jinnxd: writes the flat integer bits |
| clear-uint.frag | ColorClearUIFragment | jinnxd: writes the flat integer bits |
| clear-depth-stencil.frag | DepthStencilClearFragment | unchanged |
| blit.vert | ColorBlitVertex | unchanged |
| blit-color.frag | ColorBlitFragment | unchanged |
| blit-color-ms.frag | ColorBlitMsFragment | unchanged |
| blit-depth.frag | DepthBlitFragment | unchanged |
| blit-depth-ms.frag | DepthBlitMsFragment | unchanged |
| blit-stencil.frag | StencilBlitFragment | jinnxd: unsigned sampler |
| blit-stencil-ms.frag | StencilBlitMsFragment | jinnxd: unsigned sampler |
| reinterpret-widen.comp | ColorCopyWideningCompute | unchanged |
| reinterpret-shorten.comp | ColorCopyShorteningCompute | unchanged |
| to-ms.vert | ColorDrawToMsVertex | unchanged |
| to-ms-color.frag | ColorDrawToMsFragment | unchanged |
| to-ms-depth.frag | DepthDrawToMsFragment | unchanged |
| to-ms-stencil.frag | StencilDrawToMsFragment | jinnxd: unsigned sampler |
| from-ms-color.comp | ColorCopyToNonMsCompute | unchanged |
| from-ms-depth.frag | DepthDrawToNonMsFragment | unchanged |
| from-ms-stencil.frag | StencilDrawToNonMsFragment | jinnxd: unsigned sampler |
| from-ms-1x-color.comp | ColorCopyToNonMsCompute | jinnxd: ordinary-sampler adapter |
| from-ms-1x-depth.frag | DepthDrawToNonMsFragment | jinnxd: ordinary-sampler adapter |
| from-ms-1x-stencil.frag | StencilDrawToNonMsFragment | jinnxd: ordinary-sampler adapter |
| resolve-console.comp | none | jinnxd |
| planar-to-guest.comp | ConvertD32S8ToD24S8 | jinnxd: four output modes |
| change-buffer-stride.comp | ChangeBufferStride | jinnxd: bounded partial records and zeroed padding |
| convert-index-buffer.comp | ConvertIndexBuffer | jinnxd adapts the GLSL and applies the robust-access transform |
| convert-indirect-data.comp | ConvertIndirectData | jinnxd adapts the GLSL and applies the robust-access transform |

"Unchanged" covers both the GLSL source and the SPIR-V binary. Every binary
except the two index conversion modules passes
`spirv-val --target-env vulkan1.2`; those two pass with the options given at the
end of this file.

The planar conversion stage takes its D24 rounding from `depth-to-d24.glsl`.
Regenerate and validate its binary with these commands.

    glslang -V --target-env vulkan1.2 -S comp -o planar-to-guest.comp.spv planar-to-guest.comp
    spirv-val --target-env vulkan1.2 planar-to-guest.comp.spv

The stride conversion stage preserves a final partial source record and zeros
its missing bytes and destination padding. Source indices remain relative until
a byte is checked against the source size. Build and validate it with:

    glslc --target-env=vulkan1.2 -fshader-stage=compute -O0 change-buffer-stride.comp -o change-buffer-stride.comp.spv
    spirv-val --target-env vulkan1.2 change-buffer-stride.comp.spv

jinnxd's stencil stages use unsigned samplers and an explicit integer conversion
for the signed stencil export. Ryubing's signed sampler produces the expected byte
values on lavapipe, but violates Vulkan's stencil-view numeric type contract
(VUID-vkCmdDraw-format-07753). Ryubing's and jinnxd's stages produce identical
results for every byte from 0 through 255, including the multisample source
sample-zero witness. Coordinates, filtering and `gl_SampleID` remain unchanged.
This adaptation addresses host descriptor typing; it makes no console-result
correction.

The maintained stencil assemblies accompany their GLSL sources. Build with
`spirv-as --target-env spv1.0 <stage>.spvasm -o <stage>.spv`, then validate with
`spirv-val --target-env vulkan1.2 <stage>.spv`. SPIR-V 1.0 keeps Ryubing's module
version and entry-point interface convention. Runtime shader-object creation
uses the asynchronous compiler workers.

The reinterpret stages keep Ryubing's four fetches/stores and ratio parameter,
and the native API admits what Ryubing's `CopyIncompatibleFormats` admits: any
texel size ratio in either direction, `Log2(ratio)` as the parameter, the
component format `min(source, destination, 4)` bytes wide on each side, and one
dispatch per selected mip and layer over the smaller extent. There are no
per-mip bounds checks. Ryubing's behaviour is kept where it is not exact: with
ratio two the shortening stage's third and fourth stores land on the next
invocation's texels, and on the last column both stages fetch or store past
the right edge. Both views must be single-sample colour in uncompressed
formats.

The to-MS stages keep Ryubing's requested/actual sample-grid coordinates and
`gl_SampleID`. They unpack source texels into individual samples, including the
actual-1x fallback, rather than resolve or replicate one texel. Color uses the
source-selected unsigned format alias; depth and stencil use their actual aspect.
The maintained to-MS stencil assembly applies the same unsigned sampler and
explicit signed export conversion described above. Its sample selection and
value conversion are Ryubing's.

The from-MS stages pack individual native samples into Ryubing's requested grid.
The color compute and depth fragment binaries are copied unchanged from
Ryubing's stages. The maintained from-MS stencil assembly applies only the
same unsigned sampler and explicit signed export adaptation. Requested versus
actual grid spacing, sample index, coordinates and relative mip zero remain
unchanged. The separate
from-ms-1x modules adapt the sampled image declaration to an ordinary sampler and
replace the fetch sample operand with relative mip zero. When actual samples are
one, both actual grid logarithms are zero, so Ryubing's sample-index equation is
identically zero; requested-grid coordinates remain unchanged. The maintained
GLSL and assembly omit the unused sample-index arithmetic and retain only the
requested XY shifts, with the same vec4 uniform ABI. The stencil adapter also
retains the unsigned sampler and explicit signed export described above. These
three binaries are SPIR-V 1.0. Prepared helper kinds distinguish physical MS
and 1x images before commands are created. Packing does not require per-sample
shading; stencil export remains an actual enabled-feature requirement.

The console resolve compute stage is jinnxd's own. It reads packed unsigned
aliases and resolves each byte independently, with integer half-way rounding
and the 8x subset (samples 0, 1, 3 and 6). The native API requires matching
requested and actual source counts. The 32x source mask wraps to zero; 64x is
explicitly rejected because shader shifts at that width are undefined. No native
average resolve substitutes for these bytes. Selected layer slices use relative
mip zero and retain the existing asynchronous shader preparation owner.

The planar compute stage is jinnxd's adaptation of Ryubing's
`ConvertD32S8ToD24S8ShaderSource.comp`. Its four `PlanarGuestMode` values select
the depth rounding, depth bits and stencil byte placement. Its unconditional
stencil load requires an admitted 8-byte-per-pixel input even for depth-only
output. Its signed indices and rounded
64-invocation dispatch are checked before capture. Runtime preparation uses the
same asynchronous workers as the other compute helpers.

The index conversion shaders adapt Ryubing's `ConvertIndexBuffer` and
`ConvertIndirectData`. The command shader groups draws by their first index
modulo the primitive stride and selects the corresponding output indices for
each draw. The index shader converts each group and closes the final edge of a
line loop. `robust-index-helpers.sh` compiles both GLSL sources for Vulkan 1.1,
applies SPIRV-Tools' graphics robust-access transform and validates each module.
The transform bounds each storage access by the descriptor's length, including
on devices where shader objects use the device's default robustness.

The shading-rate compute stage converts the guest's byte indices into the
Vulkan attachment's byte-sized rates. Each invocation packs four neighboring
attachment texels into one word. Compile and validate the embedded shader with

    glslc --target-env=vulkan1.0 -O shading-rate.comp -o shading-rate.comp.spv
    spirv-val --target-env vulkan1.0 shading-rate.comp.spv
