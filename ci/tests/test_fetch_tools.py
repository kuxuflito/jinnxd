import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
spec = importlib.util.spec_from_file_location("fetch_tools", CI / "fetch_tools.py")
fetch_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_tools)
import source_store  # noqa: E402
sys.path.remove(str(CI))


class InstallToolTests(unittest.TestCase):
    def test_bad_cached_tool_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "tool"
            output.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                fetch_tools.install_tool("0" * 64, output, source_store.SourceStore(root / "store"))

    def test_offline_missing_tool_is_not_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "absent-tool"
            store = source_store.SourceStore(root / "store")
            with self.assertRaises(FileNotFoundError):
                fetch_tools.install_tool("0" * 64, destination, store, offline=True)
            self.assertFalse(destination.exists())
