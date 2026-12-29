"""Check the binary to ship before package staging.

Rejects accidental dynamic UI/compiler dependencies and, on Linux, an SDL
built without its HIDAPI controller backends.
"""

import argparse
from pathlib import Path

import ffmpeg_bundle
import native_dependencies
import sdl_hidapi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--target", required=True, choices=native_dependencies.TARGETS)
    args = parser.parse_args()
    # Share the package step's import policy, including its bundled decoders.
    decoders = ffmpeg_bundle.FFMPEG_LIBRARIES[args.target]
    baseline = ffmpeg_bundle.linux_application_baseline(decoders)
    windows = ffmpeg_bundle.WINDOWS_APPLICATION_SYSTEM | {name.casefold() for name in decoders}
    print(native_dependencies.inspect_dependencies(args.binary, args.target, linux_baseline=baseline, windows_baseline=windows))
    if args.target == ffmpeg_bundle.LINUX:
        # The binary sits in the Cargo profile directory that built its SDL.
        print(sdl_hidapi.check(args.binary.parent))


if __name__ == "__main__":
    main()
