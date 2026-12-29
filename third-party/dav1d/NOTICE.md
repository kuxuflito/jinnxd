# dav1d shared AV1 decoder library

Linux x64 and Windows x64 packages include an unmodified dav1d 1.5.4 source
build of libdav1d: `libdav1d.so.7` in the AppImage and `dav1d.dll` in the ZIP.
The source release is from
https://downloads.videolan.org/pub/videolan/dav1d/1.5.4/dav1d-1.5.4.tar.xz.
Its SHA256 is 686616b7c69eb88d44459391ab25cac13b6647a3b288835c5784e71c1514a5c5.
The detached signature was checked against the VideoLAN release signing key,
fingerprint 65F7C6B4206BD057A7EB73787180713BE58D1ADC.

dav1d is under the BSD 2-Clause License. Its x86 assembly is built on
`x86inc.asm` from the x264 project, under the ISC License. Each package's
third-party/native directory contains:

- `dav1d-COPYING`: dav1d's licence;
- `dav1d-x86inc-LICENSE`: the x264 project's notice from `x86inc.asm`;
- `dav1d-COPYRIGHTS`: the copyright lines of the sources compiled for x86-64,
  all under the BSD 2-Clause terms above except `x86inc.asm`'s;
- `dav1d-build.sh` and `dav1d-build.json`: the build recipe, the source pin and
  the library's digest and imports.

The library is built with Meson 1.12.1 and loaded at run time by
jinnxd-codec; it is not linked into the executable. The jinnxd license does
not replace these upstream terms.
