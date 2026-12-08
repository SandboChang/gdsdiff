import os
from pathlib import Path
import sys
import tempfile

import pytest

from gdsdiff._host_memory import _darwin_address_limit
from gdsdiff._recovery_worker import RecoveryResourceError, in_recovery_worker, run_cpu_recovery


@pytest.mark.skipif(sys.platform not in ("linux", "darwin", "win32"), reason="no tested worker memory limit")
def test_opaque_recovery_runs_in_fresh_capped_process():
    cap = 256 << 20
    memory = {}
    assert run_cpu_recovery(os.getpid, limit=cap, worker_memory=memory) != os.getpid()
    if sys.platform == "win32":
        assert memory["commit_limit_bytes"] == cap
    else:
        import resource

        limits = {}
        soft, hard = run_cpu_recovery(resource.getrlimit, resource.RLIMIT_AS, limit=cap, worker_memory=limits)
        address_limit = limits["address_space_limit_bytes"]
        assert soft == hard == address_limit
        if address_limit > cap:
            assert sys.platform == "darwin"
            assert limits["address_space_growth_limit_bytes"] == cap
        if sys.platform == "linux":
            assert limits["host_peak_rss_bytes"] <= limits["peak_address_space_bytes"] <= address_limit
    assert memory["host_peak_rss_bytes"] > 0
    assert run_cpu_recovery(in_recovery_worker, limit=cap)
    assert not in_recovery_worker()


@pytest.mark.skipif(sys.platform not in ("linux", "darwin", "win32"), reason="no tested worker memory limit")
def test_recovery_hard_refusal_does_not_kill_caller():
    with pytest.raises(RecoveryResourceError):
        # Return only the length, so large-result transfer limits cannot make
        # this test pass in the absence of a memory limit.
        run_cpu_recovery(eval, "len(bytearray(300 << 20))", limit=256 << 20)
    assert run_cpu_recovery(os.getpid, limit=256 << 20) != os.getpid()


def test_compatibility_allowance_cannot_raise_default_worker_ceiling(monkeypatch):
    from gdsdiff import _recovery_worker as worker

    monkeypatch.setattr(worker, "_WORKER_LIMIT", 256 << 20)
    with pytest.raises(RecoveryResourceError):
        run_cpu_recovery(eval, "len(bytearray(300 << 20))", limit=16 << 30)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RAM-backed filesystems")
def test_recovery_spools_and_subprocess_temps_stay_off_tmpfs(monkeypatch):
    from gdsdiff._temp_storage import _linux_disk_directory

    shared = "/dev/shm"
    if not os.path.isdir(shared) or _linux_disk_directory(shared):
        pytest.skip("no tmpfs available to detect")
    monkeypatch.setattr(tempfile, "tempdir", shared)
    monkeypatch.setenv("TMPDIR", shared)
    monkeypatch.setenv("SQLITE_TMPDIR", shared)

    actual = Path(run_cpu_recovery(tempfile.gettempdir, limit=256 << 20))
    assert actual.name.startswith("gdsdiff-recovery-")
    assert _linux_disk_directory(str(actual.parent))
    assert not actual.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RAM-backed filesystems")
def test_recovery_refuses_if_no_disk_temp_is_available(monkeypatch):
    from gdsdiff import _temp_storage

    monkeypatch.setattr(_temp_storage, "_linux_disk_directory", lambda path: False)
    with pytest.raises(RecoveryResourceError, match="no disk-backed temporary directory"):
        run_cpu_recovery(os.getpid, limit=256 << 20)


@pytest.mark.skipif(sys.platform not in {"linux", "win32"}, reason="hard limits for external compiler images")
def test_cold_toolchain_is_limited_before_exec(monkeypatch):
    from gdsdiff import _host_memory
    from gdsdiff.native_cache import run_native_compiler

    monkeypatch.setattr(_host_memory, "available_host_bytes", lambda: 256 << 20)
    result = run_native_compiler([sys.executable, "-c", "print('x'*8192,flush=True); bytearray(320<<20)"])
    assert result.returncode != 0
    assert "MemoryError" in result.stderr and len(result.stderr) <= 4096


def test_cold_toolchain_log_keeps_only_the_tail():
    from gdsdiff.native_cache import run_native_compiler

    result = run_native_compiler([sys.executable, "-c", "print('x'*8192); print('at the end')"])
    assert result.returncode == 0
    assert len(result.stderr) <= 4096 and result.stderr.splitlines()[-1] == "at the end"


@pytest.mark.parametrize("fallback", (False, True))
def test_normal_comparison_and_failed_cuda_share_no_unbounded_cpu_route(tmp_path, monkeypatch, fallback):
    import gdstk
    from gdsdiff import CompareConfig, compare_gds_files
    from gdsdiff import api
    from gdsdiff.backends import cuda_exact

    paths = tuple(tmp_path / name for name in ("before.gds", "after.gds"))
    for index, path in enumerate(paths):
        lib = gdstk.Library()
        lib.new_cell("TOP").add(gdstk.rectangle((0, 0), (index + 1, 1)))
        lib.write_gds(path)

    def forbidden(*args, **kwargs):
        pytest.fail("a CPU comparison ran in the caller")

    monkeypatch.setattr(api, "_compare_gds_files", forbidden)
    if fallback:
        monkeypatch.setattr(api, "_select_backend", lambda *a, **k: {"name": "cuda"})

        def unavailable():
            raise cuda_exact.CudaCtypesUnavailable("test GPU is unavailable")

        monkeypatch.setattr(cuda_exact, "_library", unavailable)
    cap = 384 << 20
    result = compare_gds_files(CompareConfig(*paths, top="TOP", backend="cuda" if fallback else "cpu",
                                            memory_budget_bytes=cap))
    assert result.exit_code == 1
    assert 0 < result.report.memory["cpu_comparison_worker"]["allowance_bytes"] <= cap
    if fallback:
        assert result.report.exact_verification_complete
        assert not result.report.backend["gpu_work_performed"]
        assert result.report.exact_fallback["bounded_gpu_attempt"]["failures"]
        assert not result.report.exact_fallback["audit_cpu_oracle"]


def test_small_gds_with_large_tile_expansion_runs_bounded_cpu_exact(tmp_path):
    import gdstk
    from gdsdiff import CompareConfig, compare_gds_files

    paths = tuple(tmp_path / name for name in ("before.gds", "after.gds"))
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        cell = lib.new_cell("TOP")
        for i in range(160):
            x = 128 * i + side
            cell.add(gdstk.rectangle((x, 0), (x + 63, 63)))
        lib.write_gds(path)

    result = compare_gds_files(CompareConfig(*paths, top="TOP", backend="cpu", tile_size=1))
    assert result.exit_code == 1 and result.report.exact_verification_complete
    assert result.report.exact_fallback["tile_prefilter_admission"]["stage"] == "tile-prefilter-admission"
    assert result.exact_result.layers[0].xor_twice_area == 4 * 160 * 63


def test_darwin_growth_limit_accounts_for_large_initial_reservations():
    class Limits:
        RLIMIT_AS = 5
        RLIM_INFINITY = -1
        values = RLIM_INFINITY, RLIM_INFINITY
        initial = (384 << 30) + 16384

        def getrlimit(self, kind):
            return self.values

        def setrlimit(self, kind, values):
            if 0 <= values[0] < self.initial:
                raise ValueError("below initial address-space size")
            self.values = values

    limits = Limits()
    cap = 256 << 20
    adjusted = _darwin_address_limit(cap, limits)
    assert 0 < limits.initial + cap - adjusted < 1 << 20
    assert limits.values == (-1, -1)
