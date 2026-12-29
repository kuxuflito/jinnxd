# AMD FidelityFX Super Resolution 3.1.6 (MIT)

The HLSL compute passes and GPU headers of AMD FidelityFX SDK `v2.4.0`
(`GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`, FSR 3.1.6 upscaler), vendored
unchanged at `vendor/fidelityfx-fsr3/` with their licence in
`vendor/fidelityfx-fsr3/LICENSE.txt`, compiled to Vulkan 1.2 SPIR-V in `spv/`
by `compile.sh` with Microsoft DirectXShaderCompiler (`dxc`).

Descriptor binding layout (all in descriptor set `0`):
- Constant buffers (`b#`): bindings `0..1` (`-fvk-b-shift 0 0`)
- Samplers (`s#`): bindings `4..5` (`-fvk-s-shift 4 0`)
- Sampled textures (`t#`): bindings `8..16` (`-fvk-t-shift 8 0`)
- Storage textures (`u#`): bindings `24..32` (`-fvk-u-shift 24 0`)

All passes are compiled with `FFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS=1`
(passing zero `motionVectorJitterCancellation` when jitter cancellation is
inactive) and `FFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE=1` (LUT).

## Build record

The `dxc` version that built the modules in `spv/` was not recorded. Their
headers name DXC's SPIR-V back end (generator word `0x000E0000`) and SPIR-V
1.5. A rebuild records its `dxc --version` here and replaces these hashes;
until then the modules are not known to be reproducible.

| Module | SHA-256 |
| --- | --- |
| `accumulate_hdr_highmv_nosharp.spv` | `e393ad55b02899720f877d3b29a587c3609471e66e89a8a93d1f8bae762c8491` |
| `accumulate_hdr_highmv_sharp.spv` | `8452478437295ea9a232b0a5fcb537362d67825d183fbb4bff2e65d177f5aa43` |
| `accumulate_hdr_lowmv_nosharp.spv` | `c0590e3ed904e4f2908089ed975a0444e1c7aa2b764d756cd52b480279332597` |
| `accumulate_hdr_lowmv_sharp.spv` | `3156775ad396842045599e0e718fdf9fb8cfad75ed08dd420fce7e64413bb798` |
| `accumulate_sdr_highmv_nosharp.spv` | `d35bb4b23adbb3be237ea3f1a873ab306a6de3e555596b25712cb3247750e085` |
| `accumulate_sdr_highmv_sharp.spv` | `41752b5b5af3fc0cd78cfd97de7a9f49c411778cd7ecb4e60c7f8ce06f7da97d` |
| `accumulate_sdr_lowmv_nosharp.spv` | `99b07995368cee8f6f5386c2fc238bdb4b8083e767fa41b787459fa8cf40a3c8` |
| `accumulate_sdr_lowmv_sharp.spv` | `600ff68b5b461cc59bc95a437fc939820ae08ea28d0c8700fc21e1f6dbbba369` |
| `luma_instability.spv` | `75ab5eb1d81f15338933f7bca6d909013b4c694d249d5a4c030a75a7da4abdde` |
| `luma_pyramid.spv` | `a6d97a34a513428bee326b086f676227937ed1c179894a2b15e6005f91a217ee` |
| `prepare_inputs_inv_highmv.spv` | `7f66e9c599462be1f6ad22ef495ed2e8b488700a696b8ae166bb2a8992e9eeca` |
| `prepare_inputs_inv_lowmv.spv` | `8b127ebf6b3b72611ba361cd6d613399fca4523ec03663ee245c7c9032c0e849` |
| `prepare_inputs_std_highmv.spv` | `d3cb08cad382fda263636f1c29a99849866f9d10cd8f4665f959e01773591e07` |
| `prepare_inputs_std_lowmv.spv` | `39fdd30f32b857a11c610364022128ada92c46df8f23743bd5271abb895b8c67` |
| `prepare_reactivity.spv` | `8c1cc147379c39259b54d5d8d7949920d0ff189d066fe9bf659f22e8fabfc0ec` |
| `rcas.spv` | `e1e90004ee35bfbaa11bbf9a165744894bccb431ea635792142e139a299fa0ad` |
| `shading_change_pyramid.spv` | `1a914ad581ee1287d2ff07535ca303d75afaa17dd10deeb4f83ca0e70c81f1a7` |
| `shading_change.spv` | `6376e3f3ebd9596a5f4ff5107d88b586bf8ccf939bb9bc4cf06a83d01c2e3edf` |
