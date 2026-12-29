#!/usr/bin/env bash
# Rebuild the index conversion modules with bounds checks on buffer accesses.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
for shader in convert-index-buffer convert-indirect-data; do
    source="$here/$shader.comp"
    intermediate="$(mktemp)"
    trap 'rm -f "$intermediate"' EXIT
    "${GLSLANG:-glslang}" --target-env vulkan1.1 -V "$source" -o "$intermediate"
    "${SPIRV_OPT:-spirv-opt}" --graphics-robust-access "$intermediate" -o "$source.spv"
    "${SPIRV_VAL:-spirv-val}" --target-env vulkan1.1 --uniform-buffer-standard-layout "$source.spv"
    rm -f "$intermediate"
    trap - EXIT
done
