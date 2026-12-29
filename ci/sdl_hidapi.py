"""Reject a Linux build whose SDL lacks its HIDAPI controller backends or a
video driver the window needs.

SDL's CMake drops a backend without an error when its headers are missing, so
the check reads SDL_build_config.h of every SDL that Cargo built in a profile
directory (target/debug, target/release or target/TRIPLE/release).
"""

import argparse
from pathlib import Path
import re
import sys

# The defines SDL compiles each backend under. hidraw: SDL_USE_LIBUDEV
# (src/core/linux/SDL_udev.h) needs both headers, and the platform backend in
# src/hidapi/SDL_hidapi_linux.h needs SDL_USE_LIBUDEV.
REQUIRED = {
    "HAVE_LIBUDEV_H": "hidraw backend (libudev headers)",
    "HAVE_LINUX_INPUT_H": "hidraw backend (Linux input headers)",
    "SDL_JOYSTICK_HIDAPI": "HIDAPI controller drivers",
    "HAVE_LIBUSB": "libusb backend (libusb headers)",
    # Video drivers loaded at run time, so the binary links no display library.
    "SDL_VIDEO_DRIVER_WAYLAND_DYNAMIC": "Wayland video (Wayland, EGL and xkbcommon headers)",
    "SDL_VIDEO_DRIVER_WAYLAND_DYNAMIC_LIBDECOR": "Wayland decorations (libdecor headers)",
    "SDL_VIDEO_DRIVER_X11_DYNAMIC": "X11 video (X11 headers)",
    "SDL_VIDEO_VULKAN": "Vulkan surfaces",
}
CONFIGURATIONS = "build/sdl3-sys-*/out/build/include-config-*/build_config/SDL_build_config.h"
DEFINE = re.compile(r"^#define\s+(\w+)", re.MULTILINE)


class MissingBackend(Exception):
    pass


def check(profile):
    """Report the checked configurations; raise if there are none or one lacks a backend."""
    configurations = sorted(profile.glob(CONFIGURATIONS))
    if not configurations:
        raise MissingBackend(f"no SDL build configuration under {profile}")
    for configuration in configurations:
        defined = set(DEFINE.findall(configuration.read_text()))
        missing = [description for name, description in REQUIRED.items() if name not in defined]
        if missing:
            raise MissingBackend(
                f"{configuration} lacks: {', '.join(missing)}. Install the missing development "
                "packages, then rebuild SDL with cargo clean -p sdl3-sys")
    return "\n".join(f"SDL backends present: {configuration}" for configuration in configurations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Cargo profile directory, such as target/debug")
    args = parser.parse_args()
    try:
        print(check(args.profile))
    except MissingBackend as error:
        sys.exit(f"SDL backend check failed: {error}")


if __name__ == "__main__":
    main()
