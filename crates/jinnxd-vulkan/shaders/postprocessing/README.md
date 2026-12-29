# Postprocessing shaders

The GLSL sources and the SMAA lookup tables (`SmaaAreaTexture.bin`,
`SmaaSearchTexture.bin`) are unchanged from Ryubing at
`475615f0431b4995b03c930c5089d20f6f3570e0`
(`src/Ryujinx.Graphics.Vulkan/Effects/Shaders` and `Effects/Textures`). The
shader notices and Ryubing's MIT license (`LICENSE.txt`) are retained. Area
sampling is public domain; FXAA and SMAA carry their original notices, and the
FSR sources include AMD and Michal Drobot's MIT notices. The `.spv` modules are
jinnxd's builds of those sources, made by `compile.sh`.

The FSR 1 library parts that `FsrScaling.glsl` and `FsrSharpening.glsl` held
alike are kept once, unchanged, in `ffx_a.h` (AMD's portability header) and
`ffx_fsr1.h` (FSR 1), which both shaders include. `FsrUpscaleEasu.glsl` and `FsrUpscaleRcas.glsl` are jinnxd's FSR 1
passes for the host driver's upscale of an image view into a larger one, with
the same includes. `ConvertedCopy.glsl` is jinnxd's bilinear scaled copy for the
host driver's image operations between linear light and its square roots.

Run `GLSLC=/path/to/glslc SPIRV_VAL=/path/to/spirv-val ./compile.sh` to rebuild and
validate the runtime modules. The verified tool is Fedora glslc 2026.1, using
shaderc 2026.1, glslang 301b4ede and SPIRV-Tools 2026.1. The command uses Vulkan 1.1,
compute stages and no optimization; it does not change the source shaders.

Runtime compilation uses the shared asynchronous shader-object program path.
The shaders retain source coordinate, crop and edge behavior.
