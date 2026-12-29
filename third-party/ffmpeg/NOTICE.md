# FFmpeg shared decoder libraries

Linux x64 and Windows x64 packages include an unmodified FFmpeg 6.1.6 source
build of libavcodec 60 and libavutil 58, with the native H.264, VP8 and VP9
decoders.
The source release is from https://ffmpeg.org/releases/ffmpeg-6.1.6.tar.xz.
Its SHA256 is d4fcb164028dd3beee5d92c0ac72e46aac6973c75ea12dc14de07bf8f407370a.
The detached signature was checked against FFmpeg's published release key,
fingerprint FCF986EA15E6E293A5644F10B4322F04D67658D8.

The generated build configuration reports “LGPL version 2.1 or later”. Each
package's third-party/native directory contains the actual source LICENSE.md,
COPYING texts, configuration, build recipe and output/import/source manifest.
The jinnxd license does not replace these upstream terms. The complete
unchanged upstream source archive and the recipe/key/signature are included in
the accompanying ffmpeg-6.1.6-linux-x86_64-source.zip or
ffmpeg-6.1.6-windows-x86_64-source.zip release artifact. To rebuild, unpack that
artifact, create `target/native-ffmpeg/source/`, copy `source/*` into it, and run
`bash ci/prepare-native-ffmpeg.sh x86_64-unknown-linux-gnu` or
`bash ci/prepare-native-ffmpeg.sh x86_64-pc-windows-msvc` with the compiler,
Make, NASM, Python 3.11 or newer, ELF/PE inspection tools and GnuPG installed.
The artifact includes the recipe's Python modules, pins and required UI
manifest; rebuilding FFmpeg does not need an application checkout. Both
recipes run on Linux. Windows uses clang-cl against the pinned Microsoft SDK
in the CI image (source `/opt/jinnxd/msvc/env.sh` first), with the static CRT.
Native outputs depend on the host
toolchain; this records a reproducible recipe, not a bit-for-bit build claim.

These libraries are loaded dynamically by jinnxd-codec. Package contents include
only their recorded runtime dependency closure. Configure flags alone are not a
license determination; see the retained upstream texts and actual build record.
