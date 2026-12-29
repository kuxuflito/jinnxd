![魔神 JINNXD](assets/brand/lockup.svg)

# jinnxd

jinnxd is a Nintendo Switch and Switch 2 emulator for x86-64 Linux and Windows,
written in Rust and strongly based on
[Ryubing](https://git.ryujinx.app/ryubing/ryujinx). This repository holds its
source code. Builds are on the
[releases page](https://github.com/kuxuflito/jinnxd-releases/releases).

No games, keys or firmware are included. Encrypted games need the keys from
your own console. Installing firmware is optional.

## What it does

- Translates A64, A32 and Thumb guest code to x86-64 and caches the result on
  disk.
- Renders with Vulkan. The driver must support `VK_EXT_shader_object` and
  dynamic rendering.
- Opens NSP, XCI, NSZ, XCZ, NUP, NCA, NRO and NSO files, with updates and DLC.
- Has an interface that works with only a controller. It covers the game
  library, settings, users, saves, mods and cheats, and the screens a game opens
  over itself, such as the on-screen keyboard and the controller screen.
- Supports local wireless multiplayer through RyuLDN or ldn_mitm, motion
  controls, rumble and resolution scaling.

Switch 2 games need a CPU with AVX2.

## Compared with Ryubing

jinnxd changes these parts:

- **CPU.** The translator is extensively reworked to spend less on each guest
  function call than ARMeilleure, Ryubing's translator. ARMeilleure writes the
  guest registers a function changed to memory before a call and reads the ones
  it uses back afterwards. jinnxd leaves out writes of values that memory already
  holds, and leaves out the condition flags where no code reads them across the
  call. On Linux, optimized 64-bit functions call each other without saving host
  registers.
- **Shader stutter.** Two things reduce it:
  - Vulkan shader objects and dynamic rendering replace graphics pipelines. A
    pipeline is compiled for one combination of shaders, render target formats
    and drawing state, so a new combination can stall a frame even when its
    shaders are known. jinnxd compiles the shaders and sets the rest while
    drawing.
  - The host driver replaces the graphics driver inside a game. Games that use
    NVN, Nintendo's graphics API, carry their own copy of it. For 64-bit games
    whose NVN version it knows, jinnxd runs those calls as native code on Vulkan
    instead of emulating the console's GPU commands. It sees a shader when the
    game creates it, so it can compile it in the background before the first
    draw. Other games use the emulated GPU.
- **Shared memory.** On integrated GPUs, such as those in handhelds, the host
  driver lets the GPU use the game's buffers where they are in memory, if the
  Vulkan driver allows it, instead of keeping copies.
- **One renderer.** Vulkan with shader objects is the only rendering path. There
  is no OpenGL renderer and no fallback for older drivers.

It adds Switch 2 games, shader preparation before a game starts, a mod browser,
and a server that shares games, saves and caches on a local network.

It leaves out macOS, Arm computers, OpenGL, Discord status and translations of
the interface. Ryubing has all of these.

## Why Rust

Ryubing is written in C#, whose garbage collector can pause the emulator in the
middle of a frame. Avoiding those pauses means working around the collector in
all code that runs every frame. Rust has no garbage collector: memory is freed
at points the code decides, and outside `unsafe` code the compiler checks that
nothing uses it afterwards. Translated game code also calls the emulator
directly, without crossing into a managed runtime.

## Layout

| Path | Contents |
| --- | --- |
| `apps/jinnxd` | The emulator: command line and interface |
| `apps/jinnxd-server` | A server that shares games, saves and caches on a local network |
| `crates/jinnxd-cpu`, `jinnxd-memory`, `jinnxd-kernel` | CPU translation, guest memory and the kernel |
| `crates/jinnxd-services`, `jinnxd-ipc`, `jinnxd-filesystem` | System services and file systems |
| `crates/jinnxd-gpu`, `jinnxd-shader`, `jinnxd-texture`, `jinnxd-vulkan`, `jinnxd-nvn` | GPU emulation, shader translation and the Vulkan renderer |
| `crates/jinnxd-audio`, `jinnxd-codec`, `jinnxd-nvdec`, `jinnxd-vic`, `jinnxd-vp9` | Audio and video |
| `crates/jinnxd-content`, `jinnxd-catalog`, `jinnxd-mods`, `jinnxd-patches`, `jinnxd-cheats` | Game files, library, mods and cheats |
| `crates/jinnxd-host`, `jinnxd-rmlui`, `jinnxd-runtime` | Window, input, interface and game sessions |
| `crates/jinnxd-local`, `jinnxd-diagnostics`, `jinnxd-common` | Local server protocol, diagnostics and shared host code |
| `assets`, `distribution`, `ci`, `tools` | Bundled files, packaging scripts and asset generators |
| `tests`, `vendor`, `third-party` | Shared test data, vendored sources and license notices |

## Building

Rust 1.92 or later:

```sh
cargo build --release
```

This builds the emulator and the server. Cargo compiles the interface's native
libraries from `vendor/`
([third-party/NATIVE-UI.md](third-party/NATIVE-UI.md)), SDL and Opus with CMake,
and downloads no native sources.

On Linux, install a C and C++ compiler with its static C++ runtime, CMake and
the libraries the build links:

```sh
# Debian, Ubuntu
sudo apt install build-essential cmake pkg-config \
    libasound2-dev libudev-dev libusb-1.0-0-dev \
    libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev libxi-dev \
    libxss-dev libxtst-dev libxkbcommon-dev libwayland-dev libegl-dev libdecor-0-dev
# Fedora
sudo dnf install gcc-c++ libstdc++-static make cmake pkgconf-pkg-config \
    alsa-lib-devel systemd-devel libusb1-devel \
    libX11-devel libXext-devel libXrandr-devel libXcursor-devel libXfixes-devel \
    libXi-devel libXScrnSaver-devel libXtst-devel libxkbcommon-devel \
    wayland-devel mesa-libEGL-devel libdecor-devel
```

Without the libudev and libusb headers, SDL silently builds without its HIDAPI
controller support, and without the X11, Wayland or libdecor headers without
that window support; after installing them, run `cargo clean -p sdl3-sys`.

## Running on Linux

jinnxd opens a native Wayland window, or an X11 window without a Wayland
compositor; it loads the display libraries from the system. On compositors that
leave window decorations to applications, GNOME among them, the window gets a
title bar only through libdecor. Without it the window has none: move it with
Super and drag, close it with Alt+F4. jinnxd does not bundle libdecor, so
install it if your desktop does not already have it:

```sh
# Fedora
sudo dnf install libdecor
# Debian, Ubuntu
sudo apt install libdecor-0-0 libdecor-0-plugin-1-gtk
# Arch
sudo pacman -S libdecor
```

Audio requires the host's ALSA runtime (`libasound.so.2`) and its configured
plugins or sound-server bridge. Packages deliberately do not bundle ALSA:
its configuration and plugin paths must match the host distribution. Install
`alsa-lib` on Fedora or Arch, or `libasound2t64` on current Debian/Ubuntu
(`libasound2` on releases that use that package name).

## Thanks

jinnxd builds on the work of these projects and their contributors:

- [Ryubing](https://git.ryujinx.app/ryubing/ryujinx), which jinnxd is strongly
  based on, and Ryujinx, which Ryubing continues.
- [LibHac](https://git.ryujinx.app/ryubing/libhac) by Alex Barney, for the
  Switch file system and content formats.
- [regalloc2](https://github.com/bytecodealliance/regalloc2) and
  [dynasm-rs](https://github.com/CensoredUsername/dynasm-rs) in the CPU
  translator, and [Unicorn](https://www.unicorn-engine.org/) for checking it.
- [SDL](https://www.libsdl.org/) for the window and input,
  [RmlUi](https://github.com/mikke89/RmlUi),
  [FreeType](https://freetype.org/) and
  [lunasvg](https://github.com/sammycage/lunasvg) for the interface,
  [FFmpeg](https://ffmpeg.org/) for video and [Opus](https://opus-codec.org/)
  for audio.
- [texture2ddecoder](https://github.com/UniversalGameExtraction/texture2ddecoder),
  [bcdec_rs](https://crates.io/crates/bcdec_rs),
  [texpresso](https://github.com/jansol/texpresso) and
  [rspirv](https://github.com/gfx-rs/rspirv) for textures and shaders.
- The fonts listed in [assets/ui/PROVENANCE.txt](assets/ui/PROVENANCE.txt), the
  Rust crates in `Cargo.lock`, and the other code credited under
  [third-party/](third-party/).

## License

Apache License 2.0 with the Commons Clause, see [LICENSE.txt](LICENSE.txt):
you may use, modify and share jinnxd, but not sell it or services built on it.
[NOTICE](NOTICE) carries the license notices of the projects jinnxd derives
code from. Packages carry the licenses of every Rust crate they compile,
generated from `Cargo.lock` at packaging time, and the notices for other
third-party code kept in [third-party/](third-party/); font licenses are beside
the bundled assets.
