#!/usr/bin/env bash
# Build only the shared native decoders the application uses. No system install.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: prepare-native-ffmpeg.sh TARGET}
case "$target" in
    x86_64-unknown-linux-gnu|x86_64-pc-windows-msvc) ;;
    *) echo "Unsupported FFmpeg target: $target" >&2; exit 1 ;;
esac
base=$(realpath -m "${JINNXD_NATIVE_ROOT:-target}/native-ffmpeg")
mkdir -p "$base/source" "$base/$target/build"
# A short private keyring path: gpg-agent's socket must fit a Unix socket path.
gnupg=$(mktemp -d /tmp/gnupg.XXXXXX)
trap 'gpgconf --homedir "$gnupg" --kill gpg-agent; rm -rf -- "$gnupg"' EXIT
python3 ci/ffmpeg_bundle.py acquire "$base/source"
archive="$base/source/ffmpeg-6.1.6.tar.xz"
gpg --batch --homedir "$gnupg" --import ci/ffmpeg-release-key.asc
gpg --batch --homedir "$gnupg" --no-auto-key-retrieve --status-fd 1 \
    --verify "$archive.asc" "$archive" > "$base/$target/signature.log"
grep -q '^\[GNUPG:\] VALIDSIG FCF986EA15E6E293A5644F10B4322F04D67658D8 ' "$base/$target/signature.log"
# Recreate source and outputs after verification; cached objects must not mask a changed source/configuration.
rm -rf -- "$base/source/ffmpeg-6.1.6" "$base/$target/build" "$base/$target/prefix" "$base/$target/notices"
rm -f -- "$base/$target/manifest.json"
mkdir -p "$base/$target/build"
tar --no-same-owner -xJf "$archive" -C "$base/source"
prefix="$base/$target/prefix"
options=(--prefix="$prefix" --disable-autodetect --disable-everything
    --disable-programs --disable-doc --disable-static --enable-shared --enable-pic
    --disable-debug --disable-network --disable-avdevice --disable-avformat
    --disable-avfilter --disable-swscale --disable-swresample --disable-postproc
    --enable-avcodec --enable-avutil --enable-decoder=h264,vp8,vp9 --enable-parser=h264,vp8,vp9)
make_environment=()
if [[ "$target" == x86_64-pc-windows-msvc ]]; then
    # clang-cl from the pinned SDK toolchain; its wrapper selects the static CRT
    # (/MT), so the DLLs import only Windows system libraries.
    : "${CC_x86_64_pc_windows_msvc:?source the MSVC environment first}"
    llvm=$(dirname "$CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER")
    options+=(--enable-cross-compile --target-os=win64 --arch=x86_64 --toolchain=msvc
        --cc="$CC_x86_64_pc_windows_msvc" --cxx="$CXX_x86_64_pc_windows_msvc"
        --ld="$llvm/lld-link" --ar="$llvm/llvm-ar" --nm="$llvm/llvm-nm" --host-cc=cc
        --disable-stripping --enable-w32threads --extra-ldflags="$JINNXD_MSVC_LINK_FLAGS")
    # FFmpeg's MSVC export-list helper falls back to lib.exe and dumpbin.exe
    # unless these name the LLVM tools; V=1 keeps them free of make's echo prefix.
    make_environment=(AR="$llvm/llvm-ar" NM="$llvm/llvm-nm" V=1)
fi
(
    cd "$base/$target/build"
    "$base/source/ffmpeg-6.1.6/configure" "${options[@]}" 2>&1 | tee configure.log
    env "${make_environment[@]}" make -j "${CARGO_BUILD_JOBS:-$(nproc)}"
    make install
)
python3 ci/ffmpeg_bundle.py record "$base" "$target"
