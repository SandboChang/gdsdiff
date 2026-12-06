"""Run opaque CPU recovery outside the comparison process's heap."""
from __future__ import annotations

from importlib import import_module
import mmap
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory


class RecoveryResourceError(RuntimeError):
    """Recovery did not have enough resources to return complete evidence."""

    stage = "recovery-memory"


_WORKER_LIMIT = 2 << 30
_RESULT_EXPANSION = 64
_IN_WORKER = False
_BOOTSTRAP = """
import errno, mmap, sys
import resource
cap = int(sys.argv[1])
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
if resource.getrlimit(resource.RLIMIT_AS) != (cap, cap):
    sys.exit(71)
try:
    probe = mmap.mmap(-1, cap + mmap.PAGESIZE)
except OSError as exc:
    if exc.errno != errno.ENOMEM:
        sys.exit(71)
else:
    probe.close()
    sys.exit(71)
from gdsdiff._recovery_worker import _serve
_serve(*sys.argv[2:])
"""


def in_recovery_worker() -> bool:
    return _IN_WORKER


class _LimitedWrite:
    def __init__(self, file, limit):
        self.file = file
        self.remaining = limit

    def write(self, data):
        if len(data) > self.remaining:
            raise RecoveryResourceError("recovery transfer exceeds its host allowance")
        self.remaining -= len(data)
        return self.file.write(data)


def run_cpu_recovery(target, *args, limit: int | None = None, worker_memory: dict | None = None, **kwargs):
    if _IN_WORKER:
        return target(*args, **kwargs)

    from .backends.cuda_exact import _available_host_bytes

    free = _available_host_bytes()
    cap = min(free - free // 8, _WORKER_LIMIT if limit is None else limit)
    if cap <= 0 or os.name != "posix":
        raise RecoveryResourceError("no enforceable host allowance for CPU recovery")
    if worker_memory is not None:
        worker_memory["address_space_limit_bytes"] = cap

    # A fresh interpreter installs the address-space limit before importing
    # NumPy or GDSTK. Never inherit the caller's GPU context or fork a pool.
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with TemporaryDirectory(prefix="gdsdiff-recovery-") as directory:
        root = Path(directory)
        regions = []
        with (root / "request").open("wb") as stream, (root / "arrays").open("wb") as arrays:
            transfer = _LimitedWrite(arrays, cap // 2)

            def store(buffer):
                raw = buffer.raw()
                regions.append((arrays.tell(), len(raw)))
                transfer.write(raw)

            request = _LimitedWrite(stream, cap // _RESULT_EXPANSION)
            pickle.Pickler(request, protocol=5, buffer_callback=store).dump((args, kwargs))
        with (root / "regions").open("wb") as stream:
            pickle.dump(regions, _LimitedWrite(stream, cap // _RESULT_EXPANSION), protocol=5)
        process = subprocess.run(
            [sys.executable, "-B", "-c", _BOOTSTRAP, str(cap), directory,
             target.__module__, target.__name__, str(cap // _RESULT_EXPANSION)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        response = root / "response"
        if worker_memory is not None:
            worker_memory["exit_code"] = process.returncode
        if process.returncode or not response.is_file():
            raise RecoveryResourceError(f"bounded CPU recovery did not complete (worker exit {process.returncode})")
        if response.stat().st_size > cap // _RESULT_EXPANSION:
            raise RecoveryResourceError("CPU recovery evidence exceeds its host transfer allowance")
        with response.open("rb") as stream:
            status, value, attempts, rss = pickle.load(stream)
        if worker_memory is not None:
            worker_memory["host_peak_rss_bytes"] = rss
        from ._boolean_evidence import _CURRENT_DIAGNOSTICS

        diagnostics = _CURRENT_DIAGNOSTICS.get()
        if diagnostics is not None:
            diagnostics.attempts.update(attempts)
        if status != "complete":
            if status in {"_SparseCoverageDeclined", "_SparseCandidateMismatch"}:
                from .sparse_coverage import _SparseCandidateMismatch, _SparseCoverageDeclined

                error = _SparseCandidateMismatch if status == "_SparseCandidateMismatch" else _SparseCoverageDeclined
                raise error(value)
            if status == "boolean":
                from ._boolean_evidence import _BooleanEvidenceError

                raise _BooleanEvidenceError(value)
            raise RecoveryResourceError(value)
        return value


def _serve(directory: str, module: str, name: str, transfer_limit: str) -> None:
    global _IN_WORKER
    _IN_WORKER = True
    from resource import RUSAGE_SELF, getrusage

    from ._boolean_evidence import _BooleanEvidenceError, _collect_boolean_diagnostics, _record_boolean_failure
    from .multiprocessing_support import mark_portable_process_worker

    mark_portable_process_worker()
    root = Path(directory)

    def peak_rss():
        return getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)

    with _collect_boolean_diagnostics() as diagnostics:
        try:
            target = getattr(import_module(module), name)
            # The request consists of a private pickle plus raw read-only
            # NumPy buffers. Avoid pickling a second in-memory copy of a layer.
            with (root / "regions").open("rb") as region_file:
                regions = pickle.load(region_file)
            with (root / "arrays").open("rb") as arrays, (root / "request").open("rb") as stream:
                mapped = mmap.mmap(arrays.fileno(), 0, access=mmap.ACCESS_READ) if os.fstat(arrays.fileno()).st_size else b""
                view = memoryview(mapped)
                buffers = (view[begin : begin + size] for begin, size in regions)
                args, kwargs = pickle.load(stream, buffers=buffers)
                result = target(*args, **kwargs)
            with (root / "response").open("wb") as stream:
                pickle.dump(("complete", result, diagnostics.attempts, peak_rss()),
                            _LimitedWrite(stream, int(transfer_limit)), protocol=5)
        except Exception as exc:
            if isinstance(exc, _BooleanEvidenceError):
                _record_boolean_failure(exc)
            error_type = type(exc).__name__
            status = error_type if error_type in {"_SparseCoverageDeclined", "_SparseCandidateMismatch"} else "failed"
            if isinstance(exc, _BooleanEvidenceError):
                status = "boolean"
            with (root / "response").open("wb") as stream:
                pickle.dump((status, str(exc)[:4096] or type(exc).__name__, diagnostics.attempts, peak_rss()),
                            _LimitedWrite(stream, int(transfer_limit)))
