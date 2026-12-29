#!/usr/bin/env bash
set -euo pipefail
shader_dir="$(cd "$(dirname "$0")" && pwd)"
compiler="${GLSLC:-glslc}"
validator="${SPIRV_VAL:-spirv-val}"
for source in "$shader_dir"/*.glsl; do
    "$compiler" --target-env=vulkan1.1 -fshader-stage=compute -O0 "$source" -o "${source%.glsl}.spv"
    "$validator" --target-env vulkan1.1 "${source%.glsl}.spv"
done
