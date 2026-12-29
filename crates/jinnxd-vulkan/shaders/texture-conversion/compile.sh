#!/usr/bin/env bash
set -euo pipefail
shader_dir="$(cd "$(dirname "$0")" && pwd)"
compiler="${GLSLC:-glslc}"
validator="${SPIRV_VAL:-spirv-val}"
disassembler="${SPIRV_DIS:-spirv-dis}"
for source in "$shader_dir"/*.comp; do
    "$compiler" --target-env=vulkan1.1 -fshader-stage=compute -O "$source" -o "$source.spv"
    "$validator" --target-env vulkan1.1 "$source.spv"
    "$disassembler" "$source.spv" -o "$source.spvasm"
done
