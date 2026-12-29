"""Dependency inspection checks; no compiler or executable required."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location("native_dependencies", Path(__file__).resolve().parents[1] / "native_dependencies.py")
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    @staticmethod
    def pe_report(*names):
        return "Format: COFF-x86-64\n  IMAGE_FILE_EXECUTABLE_IMAGE (0x2)\nImport {\n" + "".join(
            f"  Name: {name}\n" for name in names) + "}\n"

    def test_msvc_pe_inspection_checks_imports_and_delay_imports(self):
        report = self.pe_report("KERNEL32.dll") + "DelayImport {\n  Name: VCRUNTIME140.dll\n}\n"
        with mock.patch.object(build, "run", return_value=report):
            with self.assertRaises(build.BuildError):
                build.inspect_dependencies(self.root / "app.exe", build.TARGETS[1], windows_baseline={"kernel32.dll"})
        report = report.replace("VCRUNTIME140.dll", "api-ms-win-core-synch-l1-2-0.dll")
        with mock.patch.object(build, "run", return_value=report):
            build.inspect_dependencies(self.root / "app.exe", build.TARGETS[1],
                                       windows_baseline={"kernel32.dll"})

    def test_msvc_pe_inspection_uses_configured_llvm_reader(self):
        with mock.patch.dict(build.os.environ, {"JINNXD_LLVM_READOBJ": "/usr/bin/llvm-readobj-19"}):
            with mock.patch.object(build, "run", return_value=self.pe_report("KERNEL32.dll")) as run:
                build.pe_imports(self.root / "app.exe")
                self.assertEqual(run.call_args.args[0][0], "/usr/bin/llvm-readobj-19")

    def test_msvc_pe_inspection_rejects_wrong_machine_and_missing_imports(self):
        for report in ("Format: COFF-ARM64\nName: KERNEL32.dll", "Format: COFF-x86-64\nIMAGE_FILE_EXECUTABLE_IMAGE"):
            with self.subTest(report=report), mock.patch.object(build, "run", return_value=report):
                with self.assertRaises(build.BuildError):
                    build.pe_imports(self.root / "app.exe")

    def test_linux_cpp_runtime_dependency_is_rejected(self):
        report = "0x1 (NEEDED) Shared library: [libc.so.6]\n0x1 (NEEDED) Shared library: [libstdc++.so.6]\n"
        with mock.patch.object(build, "run", return_value=report):
            with self.assertRaises(build.BuildError):
                build.inspect_dependencies(self.root / "probe", build.TARGETS[0])

    def test_windows_baseline_is_the_callers_and_matches_without_case(self):
        with mock.patch.object(build, "run", return_value=self.pe_report("COMBASE.dll")):
            build.inspect_dependencies(self.root / "app.exe", build.TARGETS[1],
                                       windows_baseline={"combase.dll"})
        with mock.patch.object(build, "run", return_value=self.pe_report("combase.dll", "libfreetype-6.dll")):
            with self.assertRaises(build.BuildError):
                build.inspect_dependencies(self.root / "app.exe", build.TARGETS[1], windows_baseline={"combase.dll"})


if __name__ == "__main__":
    unittest.main()
