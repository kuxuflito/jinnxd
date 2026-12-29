"""Minimal valid UI assets, crate notices and static runtime notices for packaging tests."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_package_payload(root: Path) -> tuple[Path, Path, dict[str, Path]]:
    """UI assets, crate notices, and runtime notices that satisfy both platforms' packages."""
    assets = root / "ui"
    assets.mkdir()
    spec = importlib.util.spec_from_file_location("package", ROOT / "ci/package.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    for name in package.UI_FILES:
        path = assets / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("asset " + name)
    runtime = root / "runtime-notices"
    runtime.mkdir()
    notices = {}
    for name in sorted({name for names in package.RUNTIME_NOTICES.values() for name in names}):
        notices[name] = runtime / name
        notices[name].write_text("runtime attribution " + name)
    crate_notices = root / "crate-licenses.txt"
    crate_notices.write_text("crate attribution")
    return assets, crate_notices, notices
