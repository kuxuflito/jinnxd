# Native UI libraries

The application's frontend links four C and C++ libraries
statically. `jinnxd-rmlui`'s build script compiles them from unmodified subsets
of their pinned upstream sources in `vendor/`; `tools/rmlui-native` in the jinnxd repository
selects those subsets from the archives that `sources.json` pins by URL and
SHA-256, and writes the notice directories below.

| Library | Version | Source | License | Notices |
| --- | --- | --- | --- | --- |
| RmlUi | 6.4-dev | mikke89/RmlUi commit `3045e6e3510425ef2870f7647b3f59d3ae9970f5` | MIT; bundled containers MIT | [rmlui-6.4-dev+3045e6e](rmlui-6.4-dev+3045e6e/) |
| FreeType | 2.13.3 | official release `freetype-2.13.3.tar.xz` | FreeType License (FTL), chosen over GPLv2; bundled zlib under the zlib license | [freetype-2.13.3](freetype-2.13.3/) |
| LunaSVG | 3.2.1 | sammycage/lunasvg commit `f8aabfb444bb37f69df7290790f57e4a27730a93` | MIT | [lunasvg-3.2.1+f8aabfb](lunasvg-3.2.1+f8aabfb/) |
| PlutoVG | 0.0.13 | sammycage/plutovg commit `5e4712cf873b0c7829a4a6157763e2ad3ac49164` | MIT; FreeType-derived rasterizer under the FTL; stb headers under MIT or public domain | [plutovg-0.0.13+5e4712c](plutovg-0.0.13+5e4712c/) |

Portions of this software are copyright © 2024 The FreeType Project
(https://freetype.org). All rights reserved.

The build uses the options of each library's CMake Release build: optimized,
`NDEBUG`, static. RmlUi builds its core with the FreeType font engine and the
SVG plugin, which renders through LunaSVG; its debugger, Lua and Lottie plugins
are not built. FreeType builds its default module set with its default
`ftoption.h`: no external zlib, bzip2, libpng, HarfBuzz or Brotli, so gzip
streams use its own zlib copy, whose notice is `zlib-notice.txt`. LunaSVG
rasterizes through PlutoVG. Notice excerpts come from the compiled source files
named in `sources.json`.

Linux builds link GCC's C++ runtime and exception support statically; Windows
builds link the static MSVC CRT and code compiled by clang-cl. Packages carry
the matching notices (GCC's; the MSVC CRT's and LLVM's) in
`third-party/runtime/`, which `ci/package-target.sh` takes from the build
environment.
