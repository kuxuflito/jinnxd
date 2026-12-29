#!/usr/bin/env bash
# Build libdav1d as the shared library the AV1 decoder loads. No system install.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: prepare-native-dav1d.sh TARGET}
case "$target" in
    x86_64-unknown-linux-gnu|x86_64-pc-windows-msvc) ;;
    *) echo "Unsupported dav1d target: $target" >&2; exit 1 ;;
esac
base=$(realpath -m "${JINNXD_NATIVE_ROOT:-target}/native-dav1d")
mkdir -p "$base/source"
read -r version meson_version signer < <(python3 ci/dav1d_bundle.py pin)
# A short private keyring path: gpg-agent's socket must fit a Unix socket path.
gnupg=$(mktemp -d /tmp/gnupg.XXXXXX)
trap 'gpgconf --homedir "$gnupg" --kill gpg-agent; rm -rf -- "$gnupg"' EXIT
python3 ci/dav1d_bundle.py acquire "$base/source"
archive="$base/source/dav1d-$version.tar.xz"
mkdir -p "$base/$target"
gpg --batch --homedir "$gnupg" --import ci/dav1d-release-key.asc
gpg --batch --homedir "$gnupg" --no-auto-key-retrieve --status-fd 1 \
    --verify "$archive.asc" "$archive" > "$base/$target/signature.log"
grep -q "^\[GNUPG:\] VALIDSIG $signer " "$base/$target/signature.log"
# Recreate sources and outputs after verification; cached objects must not
# mask a changed source or configuration.
rm -rf -- "$base/source/dav1d-$version" "$base/source/meson-$meson_version" \
    "$base/$target/build" "$base/$target/prefix" "$base/$target/notices"
rm -f -- "$base/$target/manifest.json"
tar --no-same-owner -xJf "$archive" -C "$base/source"
tar --no-same-owner -xzf "$base/source/meson-$meson_version.tar.gz" -C "$base/source"
meson=(python3 "$base/source/meson-$meson_version/meson.py")
# Both bit depths, so a 10-bit stream reaches the decoder's format check
# rather than failing inside libdav1d. Release builds keep no assertions.
options=(--prefix="$base/$target/prefix" --libdir=lib --buildtype=release
    -Db_ndebug=true --default-library=shared -Denable_tools=false
    -Denable_tests=false -Denable_examples=false -Denable_docs=false)
if [[ "$target" == x86_64-pc-windows-msvc ]]; then
    # clang-cl from the pinned SDK toolchain with the static CRT, so the DLL
    # imports only Windows system libraries.
    : "${CC_x86_64_pc_windows_msvc:?source the MSVC environment first}"
    llvm=$(dirname "$CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER")
    cross="$base/$target/cross.ini"
    read -r -a link_flags <<< "$JINNXD_MSVC_LINK_FLAGS"
    # The resource compiler preprocesses dav1d.rc with the SDK's headers,
    # which sit beside the libraries the link flags name.
    sdk=${link_flags[0]#/libpath:}
    sdk=${sdk%/crt/lib/x86_64}
    rc_includes=""
    for directory in crt/include sdk/include/ucrt sdk/include/um sdk/include/shared; do
        rc_includes+=", '/I', '$sdk/$directory'"
    done
    {
        echo "[binaries]"
        echo "c = '$CC_x86_64_pc_windows_msvc'"
        echo "c_ld = '$llvm/lld-link'"
        echo "ar = '$llvm/llvm-lib'"
        echo "windres = ['$llvm/llvm-rc'$rc_includes]"
        echo "nasm = 'nasm'"
        echo "[built-in options]"
        printf "c_link_args = [%s]\n" "$(printf "'%s', " "${link_flags[@]}")"
        echo "b_vscrt = 'mt'"
        echo "[host_machine]"
        echo "system = 'windows'"
        echo "cpu_family = 'x86_64'"
        echo "cpu = 'x86_64'"
        echo "endian = 'little'"
    } > "$cross"
    options+=(--cross-file "$cross")
fi
"${meson[@]}" setup "${options[@]}" "$base/$target/build" "$base/source/dav1d-$version"
"${meson[@]}" compile -C "$base/$target/build" -j "${CARGO_BUILD_JOBS:-$(nproc)}"
"${meson[@]}" install -C "$base/$target/build" --quiet
python3 ci/dav1d_bundle.py record "$base" "$target"
