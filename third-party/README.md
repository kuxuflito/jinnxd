# Third-party notices

Every package carries this directory's notices next to two generated or
build-supplied parts:

- `crate-licenses.txt`: the licences of every Rust crate the package's release
  build compiles, generated per target by `ci/crate_notices.py` with
  cargo-about (`about.toml`, `about.hbs`). Packaging fails when a compiled
  crate has no licence text in it.
- `runtime/` and `native/`: the notices of the statically linked Rust, C and C++
  runtimes and bundled native libraries, taken by `ci/package-target.sh` from
  the installed compiler toolchains and the FFmpeg and dav1d builds. Rust's
  `COPYRIGHT-library.html` and licence texts come from the rustc component,
  including with rustup's minimal profile; absent required notices fail packaging.

`deny.toml` holds the licence policy that CI checks against `Cargo.lock`. Crate
dependencies need a hand-kept supplement only when their upstream licence files
omit required copyright or embedded-source notices. The crates patched under
`vendor/` (regalloc2, dicebear-core and ruzstd) keep their upstream licence
files and reach `crate-licenses.txt` the same way; each directory's
`PATCHES.md` records the local changes.

The notices kept here by hand cover code that no crate's own licence files
cover:

| Notice | Code | Why it is kept by hand |
| --- | --- | --- |
| `rmlui-6.4-dev+3045e6e/`, `freetype-2.13.3/`, `lunasvg-3.2.1+f8aabfb/`, `plutovg-0.0.13+5e4712c/`, [NATIVE-UI.md](NATIVE-UI.md) | RmlUi, FreeType, LunaSVG and PlutoVG under `vendor/`, compiled by `jinnxd-rmlui` | Vendored C and C++ code, not crates; `tools/rmlui-native/vendor.py` writes the notice directories with the sources, and NATIVE-UI.md records versions and build options |
| `ffmpeg/` | FFmpeg's libavcodec and libavutil, loaded at run time | Not a crate; LGPL-2.1-or-later shared libraries whose source each release carries |
| `dav1d/` | libdav1d, loaded at run time for AV1 | Not a crate; a BSD-2-Clause shared library with x264's ISC-licensed assembly layer, whose notices the dav1d build copies into `native/` |
| `opus-1.6.1/` | libopus compiled by `opusic-sys` | The copyright lines of the compiled C sources; the crate's licence file has the terms only |
| `SDL3-3.4.18-video/` | SDL's video code under its own permissive notices: the X11 keysym table, EDID parser and XSETTINGS client, stb_image, and the code generated from SDL's bundled Wayland protocol definitions | Bundled code inside `sdl3-src` whose notices its licence files do not carry; the file copies each notice from the SDL 3.4.18 sources |
| `fidelityfx-fsr/` | The FSR 1 (`shaders/postprocessing/Fsr*.glsl`) and FSR 3.1.6 (`shaders/fsr3/spv/*.spv`) shaders of `jinnxd-vulkan`, and its FSR 3.1.6 host code (`src/graphics/fsr3/`), derived from `ffx_fsr3upscaler.cpp`. The FSR 3.1.6 shader sources in `vendor/fidelityfx-fsr3/` are the HLSL passes and GPU headers of FidelityFX SDK tag `v2.4.0` (`Kits/FidelityFX/api/internal/gpu/` and `Kits/FidelityFX/upscalers/fsr3/`), unchanged | AMD and Michal Drobot MIT notices for code compiled into the executable |
| `libhac/` ([provenance](libhac/PROVENANCE.md)), `dotnet-runtime-10.0.9/`, [RENDERER-VOICE-ORDER.md](RENDERER-VOICE-ORDER.md), [VULKAN-CAPABILITIES.md](VULKAN-CAPABILITIES.md), [GPU-PROVENANCE.md](GPU-PROVENANCE.md) | Code derived from LibHac, the .NET runtime and Ryubing | Derived code inside the workspace; `NOTICE` reproduces the licences, and the documents name the sources of the audio voice sort, Vulkan capability tables, GPU blend recognition and shader support layout. The IEEE 754-2019 maximum and minimum helpers of the audio effects (`ieee_maximum` and `ieee_minimum` in `crates/jinnxd-audio/src/renderer/effect_dsp/mod.rs`) follow the branch structure of .NET's `Math.Max(float)` and `Math.Min(float)`. The shader READMEs under `crates/jinnxd-vulkan/shaders/` give each shader's origin: unchanged from Ryubing at `475615f04`, or jinnxd's own |
| `LASRecomp/` ([provenance](LASRecomp/PROVENANCE.md)) | NVN entry names, argument shapes and enum values used as references for `jinnxd-nvn` | MIT declarations used by workspace code; the directory carries the supplied licence text and copyright lines |
| `SavageWindRecomp/` ([provenance](SavageWindRecomp/PROVENANCE.md)) | NVN entry names, argument shapes and enum values used as references for `jinnxd-nvn`; the recorder ring of `runtime/nvn/vulkan/record.c` as the model for the host driver's command queue (`jinnxd-vulkan` `driver/queue.rs`) | MIT declarations used by workspace code; the directory carries the supplied licence text and copyright lines |
| `totk-pc-recomp/` ([provenance](totk-pc-recomp/PROVENANCE.md)) | NVN entry names, argument shapes and enum values used as references for `jinnxd-nvn` | MIT declarations used by workspace code; the directory carries the supplied licence text and copyright lines |
| `MacNativeGames/` ([provenance](MacNativeGames/PROVENANCE.md)) | The NVN procedure-name list and d2r-mobile front-end lineage inherited through totk-pc-recomp | MIT API reference lineage; the directory retains the supplied licence text and copyright line |
| `d2r-mobile/` ([provenance](d2r-mobile/PROVENANCE.md)) | NVN host object layouts, command record format and NVN front end inherited through MacNativeGames' copy and totk-pc-recomp | MIT API reference lineage; the directory retains the supplied licence text and copyright line |
| `nxnative/` ([provenance](nxnative/PROVENANCE.md)) | NVN front-end view modes, stencil-view rule, Downsample and indirect records inherited through totk-pc-recomp | MIT API reference lineage; the directory retains the supplied licence text and copyright line |
| [UI-ACTION-ICONS.md](UI-ACTION-ICONS.md) | The original interface symbols in `assets/ui/icons/actions/`, `assets/ui/icons/check.svg` and `assets/ui/icons/star.svg` | Project artwork, shipped as SVG files under the project licence |
| `brand-fonts/` | Glyph outlines of Rampart One, Cinzel, Montserrat and Noto Sans in the artwork under `assets/brand/` and `assets/art/`, the interface mark `assets/ui/icons/mark.svg`, the window and executable icons, the game-card file icons and the default profile picture (`crates/jinnxd-services/src/application/assets/default-user.jpg`) | Font outlines converted to SVG paths by `tools/brand/generate.py`, not fonts or crates. The faces come from the google/fonts repository at commit `9862abc066c9b83bf84c3e8ed1fc2d8d48f9bbf0` under the SIL Open Font License 1.1, whose texts the directory holds |
| `timezone/` | Embedded IANA time-zone rules | Public-domain tzdb data; pinned sources and preparation in `assets/timezone/README.md` |
| `shared-fonts/` | All six embedded shared fonts | M PLUS 1p, Noto, Nanum, IBM Plex, Droid, original artwork and Adobe mapping notices; OFL-1.1, Apache-2.0, BSD and specification terms |
| [HOST-AUDIO-PROVENANCE.md](HOST-AUDIO-PROVENANCE.md), `host-audio/CHROMIUM-LICENSE.txt` | Intro audio filter equations, compressor curve and reverb normalization in `jinnxd-host` | Equations derived from Chromium Blink audio code; the notice retains its copyright and redistribution terms |
| `certificates/` | Embedded guest SSL certificate export inventory | NSS MPL-2.0, NintendoClients MIT, Chromium BSD and issuer certificate terms |
| `ngc-dictionary/` | Embedded independent NGC filtering policy | Shutterstock CC BY 4.0 word lists, OpenCC Apache 2.0 script renderings and Unicode V3 substitutions; source revisions and adaptations are recorded with the notices |
| `ngc-unicode/` | Compatibility-symbol ranges used by NGC word boundaries | Unicode 16.0.0 source, derivation and Unicode License V3 notice |
| `dynasmrt/` | The MPL-2.0 crates dynasm and dynasmrt | MPL-2.0 requires telling recipients where the source is |
| `libvpx/` | The VP9 decoder of `jinnxd-vp9` | Derived code inside the workspace: the decoder follows libvpx's VP9 decoder through Ryubing's transcription of it (`Ryujinx.Graphics.Nvdec.Vp9` at `475615f04`), whose MIT notice `NOTICE` reproduces; the file keeps libvpx's BSD notice |
| `bcdec_rs-0.2.0/` | The `bcdec_rs` crate | Its crate archive has no licence file. `ci/crate_notices.py` adds this full copyright/permission notice to generated crate notices; it comes from the repository root licence at commit `be82800d4cdf20375cd1f3dedb662d42e62242a3` of ScanMountGoat/image_dds, recorded by the package's VCS metadata |
| `oozextract-0.5.7/` | The `oozextract` crate, the Oodle decoder of the Unreal Engine archive reader in `jinnxd-gpu` | Its crate archive has no licence file and names no copyright holder, and the crate presents itself as a port of powzix/ooz, whose sources are GPL-3.0-or-later. `ci/crate_notices.py` adds the notice, which states these facts, to generated crate notices |
| `texture2ddecoder-0.1.2-FP16.txt` | FP16 conversion in `texture2ddecoder`'s `src/f16.rs` | The MIT copyright/permission notice exists only in the source header, not its root licence file; `ci/crate_notices.py` includes it in generated crate notices |

The tile sort of the VP9 decoder (`introspective_sort` in
`crates/jinnxd-vp9/src/decode_frame.rs`) adapts the same .NET runtime
comparison sort as the audio voice ordering in
[RENDERER-VOICE-ORDER.md](RENDERER-VOICE-ORDER.md): equal tile sizes keep its
order, which decides which tiles a corrupt tile worker skips. The order in
which the CPU translation cache picks its dictionary training samples
(`crates/jinnxd-cpu/src/dispatch/persistent/sampling.rs`) adapts the .NET
runtime's seeded `System.Random` generator. The notice for both is in
`dotnet-runtime-10.0.9/LICENSE.TXT`.

These data files come from Ryubing at `475615f04`:
`crates/jinnxd-content/src/npdm/homebrew.npdm` is its
`src/Ryujinx.HLE/Homebrew.npdm`, and the `HORIZON` table in
`crates/jinnxd-ipc/src/result_names.rs` is generated from its
`src/Ryujinx.Horizon.Common/ResultNames.cs`. Below its
`src/Ryujinx.HLE/HOS/Services/Settings/`, the keyboard layouts in
`crates/jinnxd-services/src/system/settings/keymaps/` are the arrays of
`KeyCodeMaps.cs`, and the system settings in
`crates/jinnxd-services/src/system/settings/nx_values.rs` those of
`NxSettings.cs`.

SDL and its HIDAPI and yuv2rgb code reach `crate-licenses.txt` through
`about.toml`'s clarification of `sdl3-src`. jinnxd builds SDL statically for the
window and controller input: its video (X11 and Wayland on Linux, Win32 on
Windows, with Vulkan surfaces), joystick, gamepad, HIDAPI, haptic, power, sensor
and event components, without the audio, GPU, render, camera, dialog and tray
subsystems. On Linux SDL loads the display libraries, libdecor among them, from
the system at run time; packages do not carry them.

The postprocessing shader notices are retained in their GLSL sources
(`crates/jinnxd-vulkan/shaders/postprocessing/`). FXAA's NVIDIA header contains
its copyright and warranty disclaimer, with no additional binary-notice
condition stated there. SMAA's permission notice explicitly waives inclusion
of its copyright and permission in binary distributions; source distributions
retain them. These are distinct from the FSR notices listed above.

The debugger embeds the complete target XML files under
`crates/jinnxd-diagnostics/src/debugger/xml/` and serves them through its
`qXfer:features:read` protocol. Their Free Software Foundation copyright and
royalty-free redistribution notices remain in the embedded XML, as the
permission requires; they are not GPL-covered debugger implementation code.
