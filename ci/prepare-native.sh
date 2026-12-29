#!/usr/bin/env bash
# Ensure the native prefixes for TARGET: FFmpeg and dav1d, plus the AppImage
# tools for Linux. Each set builds once per pin set, build scripts and CI image on the
# persistent cache, and is reused afterwards; a lock keeps concurrent jobs from
# building the same set twice. Writes target/native/TARGET.env with everything
# tests and packaging read.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: prepare-native.sh TARGET}
case "$target" in
    x86_64-unknown-linux-gnu|x86_64-pc-windows-msvc) ;;
    *) echo "Unsupported native target: $target" >&2; exit 1 ;;
esac
msvc_environment=/opt/jinnxd/msvc/env.sh
if [[ "$target" == x86_64-pc-windows-msvc ]]; then
    # shellcheck source=/dev/null
    source "$msvc_environment"
fi
cache=${JINNXD_NATIVE_CACHE:-/cache/native}
# Upstream files come from the source store (ci/source_store.py), which its
# fetch command fills; this script never downloads. The store refuses
# to lie inside this cache, whose cleanup below removes whole sets.
export JINNXD_NATIVE_CACHE=$cache
inputs=(ci/image-tag ci/prepare-native.sh
    ci/prepare-native-ffmpeg.sh ci/ffmpeg_bundle.py ci/ffmpeg-source.json ci/ffmpeg-release-key.asc
    ci/prepare-native-dav1d.sh ci/dav1d_bundle.py ci/dav1d-source.json ci/dav1d-release-key.asc
    ci/fetch_tools.py ci/source_store.py ci/tools.json ci/native_dependencies.py)
key=$( { printf '%s\n' "$target"; sha256sum "${inputs[@]}"; } | sha256sum | cut -c1-16)
root="$cache/$target/$key"
mkdir -p "$cache/$target"

# A fixed 256-lock namespace bounds lock files without unlinking a live inode.
# Keys sharing a bucket serialize their builds and pruning.
exec 9> "$cache/$target/.lock-${key:0:2}"
flock 9
if [[ ! -f "$root/complete" ]]; then
    echo "Building native prefixes for $target in $root"
    rm -rf -- "$root"
    mkdir -p "$root"
    export JINNXD_NATIVE_ROOT="$root"
    bash ci/prepare-native-ffmpeg.sh "$target"
    bash ci/prepare-native-dav1d.sh "$target"
    if [[ "$target" == x86_64-unknown-linux-gnu ]]; then
        python3 ci/fetch_tools.py --directory "$root/packaging-tools"
    fi
    # Keep installed prefixes, notices and verified sources; drop build trees.
    rm -rf -- "$root/native-ffmpeg/source/ffmpeg-"*[0-9] "$root/native-ffmpeg/$target/build" \
        "$root/native-dav1d/source/"*[0-9] "$root/native-dav1d/$target/build"
    touch "$root/complete"
else
    echo "Reusing native prefixes for $target from $root"
fi
touch "$root/last-used"
flock -u 9
exec 9>&-

# Recheck age under the same bucket lock as builders; a waiting reuse may have
# refreshed last-used since the directory was enumerated.
for other in "$cache/$target"/*/; do
    other=${other%/}
    other_key=${other##*/}
    [[ "$other_key" =~ ^[0-9a-f]{16}$ && "$other" != "$root" ]] || continue
    (
        flock -n 9 || exit 0
        if [[ -d "$other" ]] && { [[ ! -f "$other/last-used" ]] \
            || [[ -n $(find "$other/last-used" -mtime +14) ]]; }; then
            rm -rf -- "$other"
        fi
    ) 9> "$cache/$target/.lock-${other_key:0:2}"
done

mkdir -p target/native
{
    if [[ "$target" == x86_64-pc-windows-msvc ]]; then
        printf 'source %q\n' "$msvc_environment"
    fi
    printf 'export JINNXD_NATIVE_FFMPEG=%q\n' "$root/native-ffmpeg"
    printf 'export JINNXD_NATIVE_DAV1D=%q\n' "$root/native-dav1d"
    if [[ "$target" == x86_64-unknown-linux-gnu ]]; then
        printf 'export JINNXD_PACKAGING_TOOLS=%q\n' "$root/packaging-tools"
    fi
} > "target/native/$target.env"
echo "Native environment: target/native/$target.env"
