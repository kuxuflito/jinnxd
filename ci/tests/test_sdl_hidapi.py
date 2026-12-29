import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("sdl_hidapi", Path(__file__).resolve().parents[1] / "sdl_hidapi.py")
sdl_hidapi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sdl_hidapi)


class SdlHidapiTests(unittest.TestCase):
    def profile(self, directory, *headers):
        profile = Path(directory)
        for index, header in enumerate(headers):
            path = profile / f"build/sdl3-sys-{index}/out/build/include-config-release/build_config/SDL_build_config.h"
            path.parent.mkdir(parents=True)
            path.write_text(header)
        return profile

    def test_sdl_configured_without_udev_fails(self):
        complete = "".join(f"#define {name} 1\n" for name in sdl_hidapi.REQUIRED)
        without_udev = complete.replace("#define HAVE_LIBUDEV_H 1", "/* #undef HAVE_LIBUDEV_H */")
        with tempfile.TemporaryDirectory() as directory:
            sdl_hidapi.check(self.profile(directory, complete))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(sdl_hidapi.MissingBackend):
                sdl_hidapi.check(self.profile(directory, complete, without_udev))

    def test_profile_without_sdl_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(sdl_hidapi.MissingBackend):
                sdl_hidapi.check(self.profile(directory))


if __name__ == "__main__":
    unittest.main()
