from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys

from gdsdiff import __version__, backend_diagnostics


def test_backend_diagnostics_is_cpu_safe_and_structured():
    diagnostics = backend_diagnostics()

    assert diagnostics["capabilities"]["cpu_available"] is True
    assert diagnostics["platform"]["system"]
    assert diagnostics["python"]["version"]
    assert diagnostics["native_cache"]["environment"] == "GDSDIFF_NATIVE_CACHE_DIR"


def test_backend_diagnostics_does_not_build_native_code(tmp_path, monkeypatch):
    cache = tmp_path / "unused-cache"
    monkeypatch.setenv("GDSDIFF_NATIVE_CACHE_DIR", str(cache))
    diagnostics = backend_diagnostics()
    assert diagnostics["capabilities"]["cpu_available"] is True
    assert not cache.exists()


def test_diagnostics_module_prints_json():
    completed = subprocess.run(
        [sys.executable, "-m", "gdsdiff.diagnostics"],
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["capabilities"]["cpu_available"] is True


def test_imported_code_owns_report_version(tmp_path, monkeypatch):
    from gdsdiff import _version
    from gdsdiff.report import TOOL_VERSION

    assert TOOL_VERSION == __version__
    local = tmp_path / "src" / "gdsdiff" / "_version.py"
    local.parent.mkdir(parents=True)
    shutil.copyfile(_version.__file__, local)
    for root, version in ((tmp_path, "0.1.0"), (tmp_path / "src", "9.9.9")):
        metadata = root / f"gdsdiff-{version}.dist-info" / "METADATA"
        metadata.parent.mkdir()
        metadata.write_text(f"Name: gdsdiff\nVersion: {version}\n")
        monkeypatch.syspath_prepend(str(root))
        actual = runpy.run_path(str(local))["__version__"]
        assert actual == (__version__ if root == tmp_path else version)
