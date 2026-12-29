# Texture conversion programs

Compute programs that convert texture data on the GPU: ASTC textures on devices
without ASTC sampling (`src/graphics/astc_conversion.rs`), and block-linear
slices the host graphics driver loads from guest memory
(`src/graphics/block_linear_load.rs`):

| Source | Pass |
| --- | --- |
| `astc-decode.comp` | ASTC blocks to RGBA8 texels |
| `bc7-encode.comp` | RGBA8 texels to BC7 blocks, for texture recompression |
| `block-linear-load.comp` | A block-linear 2D slice to linear rows of its blocks |

The ASTC programs are jinnxd's own GLSL, written from jinnxd-texture's CPU converters and
the Khronos ASTC specification. They reproduce the CPU converters byte for
byte, so the CPU code is the reference for their behaviour:

- `astc-decode.comp` follows `jinnxd-texture/src/astc/block.rs` and
  `astc/ise.rs`, including the deviations from the ASTC specification listed
  in `block.rs` (rejected blocks decode to zero, the rounding of 16-bit
  values to eight bits, sRGB decoded like UNORM) and the 3D layout described
  in `astc/mod.rs`.
- `bc7-encode.comp` follows `jinnxd-texture/src/bc7_encode/block.rs` and
  `bc7_encode/solid.rs`, including the SSE4.1-equivalent search for full
  blocks, the edge-block texel numbering and the endpoint table of blocks of
  one colour. Its eight partition masks are the frequent partitions of
  `bcn::PARTITIONS`.

`block-linear-load.comp` follows `jinnxd-texture`'s `TextureLayout::guest_row`
and `GobArrangement` for a slice of one layer of one level, for both GOB
arrangements, moving whole 16-byte segments.

The native identity tests compare the programs with the CPU converters.

Run `GLSLC=/path/to/glslc SPIRV_VAL=/path/to/spirv-val SPIRV_DIS=/path/to/spirv-dis
./compile.sh` to rebuild, validate and disassemble the modules. The command
targets Vulkan 1.1 with performance optimization (`-O`). The ASTC programs'
binaries were built with shaderc 2026.1 (Fedora `libshaderc` 2026.1, through
the `glslc` command line) and validated and disassembled with SPIRV-Tools
2026.1. The `.spvasm` files are the disassembly of the committed binaries,
for review. `block-linear-load.comp.spv` was built with shaderc 2026.3 and
validated and disassembled with SPIRV-Tools 2026.3 (Vulkan SDK 1.4.357), with
the same command line.
