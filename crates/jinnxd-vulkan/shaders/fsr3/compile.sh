#!/usr/bin/env bash
set -euo pipefail

shader_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$shader_dir/../../../.." && pwd)"
src_root="$repo_root/vendor/fidelityfx-fsr3/src"
pass_dir="$src_root/upscalers/fsr3/internal/shaders"
out_dir="$shader_dir/spv"
dxc="${DXC:-dxc}"

mkdir -p "$out_dir"

# Generate a temporary Vulkan-format-annotated copy of ffx_fsr3upscaler_callbacks_hlsl.h
# so DXC emits exact OpTypeImage storage formats matching fsr3::surfaces (VUID-vkCmdDispatch-OpTypeImage-07027)
# while keeping vendor/fidelityfx-fsr3/ verbatim.
tmp_inc="$(mktemp -d)"
trap 'rm -rf "$tmp_inc"' EXIT
mkdir -p "$tmp_inc/fsr3upscaler"

python3 - "$src_root/upscalers/fsr3/include/gpu/fsr3upscaler/ffx_fsr3upscaler_callbacks_hlsl.h" \
          "$tmp_inc/fsr3upscaler/ffx_fsr3upscaler_callbacks_hlsl.h" <<'PY'
import re, sys

src_path, dst_path = sys.argv[1], sys.argv[2]
text = open(src_path, "r", encoding="utf-8").read()

# Fix relative includes so the temp header still resolves into vendor/fidelityfx-fsr3/src.
text = text.replace('#include "ffx_fsr3upscaler_resources.h"', '#include "fsr3upscaler/ffx_fsr3upscaler_resources.h"')
text = text.replace('#include "../../../../../api/internal/gpu/ffx_core.h"', '#include "ffx_core.h"')

uav_formats = {
    "rw_luma_history": "rgba16f",
    "rw_internal_upscaled_color": "rgba16f",
    "rw_upscaled_output": "unknown",
    "rw_accumulation": "r8",
    "rw_shading_change": "r8",
    "rw_farthest_depth": "r16f",
    "rw_farthest_depth_mip1": "r16f",
    "rw_current_luma": "r16f",
    "rw_luma_instability": "r16f",
    "rw_new_locks": "r8",
    "rw_reconstructed_previous_nearest_depth": "r32ui",
    "rw_dilated_depth": "r32f",
    "rw_dilated_motion_vectors": "rg16f",
    "rw_dilated_reactive_masks": "rgba8",
    "rw_frame_info": "rgba32f",
    "rw_spd_mip0": "rg16f",
    "rw_spd_mip1": "rg16f",
    "rw_spd_mip2": "rg16f",
    "rw_spd_mip3": "rg16f",
    "rw_spd_mip4": "rg16f",
    "rw_spd_mip5": "rg16f",
    "rw_spd_global_atomic": "r32ui",
}

out_lines = []
for line in text.splitlines():
    m = re.match(r'^(\s*(?:globallycoherent\s+)?RWTexture2D<[^>]+>\s+(\w+)\s+FFX_DECLARE_UAV\()', line)
    if m and m.group(2) in uav_formats:
        fmt = uav_formats[m.group(2)]
        line = f'[[vk::image_format("{fmt}")]] ' + line
    out_lines.append(line)

open(dst_path, "w", encoding="utf-8").write("\n".join(out_lines) + "\n")
PY

common_flags=(
    -spirv
    -fspv-target-env=vulkan1.2
    -T cs_6_2
    -E main
    -DCS=main
    -O3
    -I "$tmp_inc"
    -I "$src_root/api/internal/gpu"
    -I "$src_root/upscalers/fsr3/include/gpu"
    -fvk-b-shift 0 0
    -fvk-s-shift 4 0
    -fvk-t-shift 8 0
    -fvk-u-shift 24 0
    -DFFX_GPU=1
    -DFFX_HLSL=1
    -DFFX_HLSL_SM=62
    -DFFX_HALF=0
    -DFFX_SPD_NO_WAVE_OPERATIONS=1
    -DFFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE=1
    -DFFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS=1
)

compile() {
    local src="$1"
    local out="$2"
    shift 2
    "$dxc" "${common_flags[@]}" "$@" "$pass_dir/$src" -Fo "$out_dir/$out"
}

# Prepare inputs: 2 (depth inverted) x 2 (low-res MV) = 4 permutations.
for inv in 0 1; do
    inv_tag=$([ "$inv" -eq 1 ] && echo "inv" || echo "std")
    for lowmv in 0 1; do
        mv_tag=$([ "$lowmv" -eq 1 ] && echo "lowmv" || echo "highmv")
        compile ffx_fsr3upscaler_prepare_inputs_pass.hlsl \
            "prepare_inputs_${inv_tag}_${mv_tag}.spv" \
            -DFFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH="$inv" \
            -DFFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS="$lowmv"
    done
done

# Option-invariant passes.
compile ffx_fsr3upscaler_luma_pyramid_pass.hlsl luma_pyramid.spv
compile ffx_fsr3upscaler_shading_change_pyramid_pass.hlsl shading_change_pyramid.spv
compile ffx_fsr3upscaler_shading_change_pass.hlsl shading_change.spv
compile ffx_fsr3upscaler_prepare_reactivity_pass.hlsl prepare_reactivity.spv
compile ffx_fsr3upscaler_luma_instability_pass.hlsl luma_instability.spv
compile ffx_fsr3upscaler_rcas_pass.hlsl rcas.spv

# Accumulate: 2 (HDR) x 2 (low-res MV) x 2 (sharpening) = 8 permutations.
for hdr in 0 1; do
    hdr_tag=$([ "$hdr" -eq 1 ] && echo "hdr" || echo "sdr")
    for lowmv in 0 1; do
        mv_tag=$([ "$lowmv" -eq 1 ] && echo "lowmv" || echo "highmv")
        for sharp in 0 1; do
            sharp_tag=$([ "$sharp" -eq 1 ] && echo "sharp" || echo "nosharp")
            compile ffx_fsr3upscaler_accumulate_pass.hlsl \
                "accumulate_${hdr_tag}_${mv_tag}_${sharp_tag}.spv" \
                -DFFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT="$hdr" \
                -DFFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS="$lowmv" \
                -DFFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING="$sharp"
        done
    done
done
