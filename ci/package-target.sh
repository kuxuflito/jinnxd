#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
platform=${1:?usage: package-target.sh linux|windows CPU}
cpu=${2:?usage: package-target.sh linux|windows CPU}
build_target=$(realpath -m "${CARGO_TARGET_DIR:-target}")
version=$(python3 ci/release_assets.py version)
if [[ ${FORGEJO_REF:-} == refs/tags/* && ${FORGEJO_REF#refs/tags/} != "v$version" ]]; then
    echo 'Tag must match the Cargo workspace version' >&2
    exit 1
fi
mkdir -p dist
case "$platform" in
    linux) triple=x86_64-unknown-linux-gnu ;;
    windows) triple=x86_64-pc-windows-msvc ;;
    *) echo 'Unsupported package target' >&2; exit 1 ;;
esac
output="dist/$(python3 ci/release_assets.py package-name "$platform" "$cpu")"
staging="build/$platform-$cpu"
# ci/prepare-native.sh built these; source target/native/$triple.env first.
ffmpeg_base=${JINNXD_NATIVE_FFMPEG:?source the native environment first}
dav1d_base=${JINNXD_NATIVE_DAV1D:?source the native environment first}
source_output="dist/$(python3 ci/release_assets.py sidecar-name "$platform")"
# Licences of every crate the release build compiles for this target.
crate_notices="$staging/crate-licenses.txt"
mkdir -p "$staging"
python3 ci/crate_notices.py --target "$triple" --output "$crate_notices"
# rustc installs the standard-library attribution and licence texts even with
# rustup's minimal profile; use the compiler that built this binary.
rust_notices="$(rustc --print sysroot)/share/doc/rust"
common_runtime_notices=(--runtime-notice "Rust-COPYRIGHT-library.html=$rust_notices/COPYRIGHT-library.html")
for license in "$rust_notices"/licenses/*.txt; do
    common_runtime_notices+=(--runtime-notice "Rust-${license##*/}=$license")
done
case "$platform" in
    linux)
        binary="$build_target/$triple/release/jinnxd"
        python3 ci/check_native.py --binary "$binary" --target "$triple"
        # The binary links GCC's C++ runtime statically. Debian's compiler
        # copyright contains the GCC Runtime Library Exception; the license
        # texts it references go with it.
        archive=$(readlink -f "$("${CXX:-c++}" -print-file-name=libstdc++.a)")
        owner=$(dpkg-query -S "$archive")
        owner=${owner%%: *}
        runtime_notices=("${common_runtime_notices[@]}"
            --runtime-notice "GCC-copyright=/usr/share/doc/${owner%%:*}/copyright")
        for license in GPL-3 GPL-2 LGPL-2 LGPL-2.1 LGPL-3 GFDL-1.2 Artistic; do
            runtime_notices+=(--runtime-notice "$license=/usr/share/common-licenses/$license")
        done
        python3 ci/ffmpeg_bundle.py package "$ffmpeg_base" "$triple" --source-output "$source_output" --binary "$binary" \
            --output "$staging/jinnxd.AppDir" --version "$version" \
            --crate-notices "$crate_notices" --dav1d "$dav1d_base" "${runtime_notices[@]}"
        tools=${JINNXD_PACKAGING_TOOLS:?source the native environment first}
        python3 ci/fetch_tools.py --offline --directory "$tools"
        ARCH=x86_64 "$tools/appimagetool" --appimage-extract-and-run \
            --mksquashfs-opt=-processors --mksquashfs-opt="${CARGO_BUILD_JOBS:-$(nproc)}" \
            --runtime-file "$tools/runtime-x86_64" \
            "$staging/jinnxd.AppDir" "$output"
        # Run the package only where this runner's CPU has every target feature
        # of the build; the checks above need no execution.
        runs=$(python3 ci/cpu_support.py "$cpu" "$triple")
        if [[ $runs == yes ]]; then
            "$output" --appimage-extract-and-run --version
            python3 ci/codec_package_smoke.py "$output"
        fi
        ;;
    windows)
        binary="$build_target/$triple/release/jinnxd.exe"
        python3 ci/check_native.py --binary "$binary" --target "$triple"
        # The binary links the static MSVC CRT and code compiled by clang-cl.
        runtime_notices=("${common_runtime_notices[@]}"
            --runtime-notice "Microsoft-CRT-LICENSE=${JINNXD_MSVC_RUNTIME_NOTICE:?source /opt/jinnxd/msvc/env.sh first}"
            --runtime-notice "LLVM-LICENSE=${JINNXD_LLVM_RUNTIME_NOTICE:?source /opt/jinnxd/msvc/env.sh first}")
        python3 ci/ffmpeg_bundle.py package "$ffmpeg_base" "$triple" --source-output "$source_output" --binary "$binary" \
            --output "$output" --version "$version" \
            --crate-notices "$crate_notices" --dav1d "$dav1d_base" "${runtime_notices[@]}"
        ;;
    *) echo 'Unsupported package target' >&2; exit 1 ;;
esac
