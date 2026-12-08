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
from threading import RLock

from ._host_memory import available_host_bytes, peak_address_space_bytes, peak_rss_bytes
from ._temp_storage import TempStorageError, disk_temp_directory


class RecoveryResourceError(RuntimeError):
    """Recovery did not have enough resources to return complete evidence."""

    stage = "recovery-memory"


_WORKER_LIMIT = 2 << 30
_RESULT_EXPANSION = 64
_IN_WORKER = False
_BOOTSTRAP = Path(__file__).with_name("_host_memory.py")
_WORKER_SLOT = RLock()


def in_recovery_worker() -> bool:
    return _IN_WORKER


def _high_water_marks():
    samples = {"host_peak_rss_bytes": peak_rss_bytes(), "peak_address_space_bytes": peak_address_space_bytes()}
    return {name: value for name, value in samples.items() if value is not None}


class _LimitedWrite:
    def __init__(self, file, limit):
        self.file = file
        self.remaining = limit

    def write(self, data):
        if len(data) > self.remaining:
            raise RecoveryResourceError("recovery transfer exceeds its host allowance")
        self.remaining -= len(data)
        return self.file.write(data)


def _run_logged_worker(argv, env, stderr, log_path):
    # A separate reader leaves the child's regular stderr descriptor alone
    # (GDSTK diagnostics rely on it). Forward progress, not geometry or an
    # unbounded captured log.
    with log_path.open("rb") as log, subprocess.Popen(
        argv, env=env, stdout=subprocess.DEVNULL, stderr=stderr,
    ) as process:
        try:
            while True:
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
                for _ in range(256):
                    start = log.tell()
                    line = log.readline(4096)
                    if not line:
                        break
                    if not line.endswith(b"\n") and len(line) < 4096:
                        log.seek(start)
                        break
                    if line.startswith(b"gdsdiff: ") and line.endswith(b"\n"):
                        print(line.decode(errors="replace").rstrip(), file=sys.stderr, flush=True)
                if process.returncode is not None:
                    return process.returncode
        except BaseException:
            if process.poll() is None:
                process.kill()
            raise


def run_cpu_recovery(target, *args, limit: int | None = None, worker_memory: dict | None = None, **kwargs):
    if _IN_WORKER:
        result = target(*args, **kwargs)
        if worker_memory is not None:
            worker_memory.update(_high_water_marks(), shared_worker=True)
        return result
    # Two concurrent recoveries must not each reserve the same free memory.
    with _WORKER_SLOT:
        return _run_worker(target, args, kwargs, limit, worker_memory)


def _run_worker(target, args, kwargs, limit, worker_memory):
    free = available_host_bytes()
    cap = min(free - free // 8, _WORKER_LIMIT, _WORKER_LIMIT if limit is None else limit)
    if worker_memory is not None:
        worker_memory["allowance_bytes"] = cap
    if cap <= 0:
        raise RecoveryResourceError("no enforceable host allowance for CPU recovery")

    # A fresh interpreter installs the memory limit before importing
    # NumPy or GDSTK. Never inherit the caller's GPU context or fork a pool.
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if sys.platform == "darwin":
        env["MallocNanoZone"] = "0"
    try:
        base = disk_temp_directory()
    except TempStorageError as exc:
        raise RecoveryResourceError(str(exc)) from exc
    with TemporaryDirectory(prefix="gdsdiff-recovery-", dir=base) as directory:
        if sys.platform == "linux":
            env.update(TMPDIR=directory, SQLITE_TMPDIR=directory)
        root = Path(directory)
        regions = []
        with (root / "request").open("wb") as stream, (root / "arrays").open("wb") as arrays:
            transfer = _LimitedWrite(arrays, cap // 2)

            def store(buffer):
                raw = buffer.raw()
                if len(regions) >= cap // 256:
                    raise RecoveryResourceError("recovery buffer manifest exceeds its host allowance")
                regions.append((arrays.tell(), len(raw)))
                transfer.write(raw)

            request = _LimitedWrite(stream, cap // _RESULT_EXPANSION)
            pickle.Pickler(request, protocol=5, buffer_callback=store).dump((args, kwargs))
        with (root / "regions").open("wb") as stream:
            pickle.dump(regions, _LimitedWrite(stream, cap // _RESULT_EXPANSION), protocol=5)
        # Windows treats NUL as a TTY, which suppresses checked GDSTK stderr
        # capture. Use a regular temporary file for the worker's diagnostics.
        log_path = root / "stderr"
        with log_path.open("w+b") as stderr:
            argv = [sys.executable, "-B", str(_BOOTSTRAP), str(cap), directory,
                    target.__module__, target.__name__, str(cap // _RESULT_EXPANSION)]
            if target.__module__ == "gdsdiff.api" and target.__name__ == "_cpu_job":
                exit_code = _run_logged_worker(argv, env, stderr, log_path)
            else:
                exit_code = subprocess.run(argv, env=env, stdout=subprocess.DEVNULL, stderr=stderr, check=False).returncode
            startup_error = ""
            if exit_code == 71:
                stderr.seek(0)
                startup_error = stderr.read(512).decode(errors="replace").strip()
        response = root / "response"
        if worker_memory is not None:
            worker_memory["exit_code"] = exit_code
        if exit_code or not response.is_file():
            detail = f": {startup_error}" if startup_error else ""
            raise RecoveryResourceError(f"bounded CPU recovery did not complete (worker exit {exit_code}){detail}")
        if response.stat().st_size > cap // _RESULT_EXPANSION:
            raise RecoveryResourceError("CPU recovery evidence exceeds its host transfer allowance")
        with response.open("rb") as stream:
            status, value, attempts, high_water, address_limit = pickle.load(stream)
        if worker_memory is not None:
            if address_limit is None:
                worker_memory["commit_limit_bytes"] = cap
            else:
                worker_memory["address_space_limit_bytes"] = address_limit
                if address_limit > cap:
                    worker_memory["address_space_growth_limit_bytes"] = cap
            worker_memory.update(high_water)
        from ._boolean_evidence import _CURRENT_DIAGNOSTICS

        diagnostics = _CURRENT_DIAGNOSTICS.get()
        if diagnostics is not None:
            diagnostics.attempts.update(attempts)
        if status != "complete":
            if status == "UnsupportedExactComponent":
                from .backends.exact import UnsupportedExactComponent
                raise UnsupportedExactComponent(value)
            if status == "invalid-input":
                raise ValueError(value)
            if status in {"_SparseCoverageDeclined", "_SparseCandidateMismatch"}:
                from .sparse_coverage import _SparseCandidateMismatch, _SparseCoverageDeclined

                error = _SparseCandidateMismatch if status == "_SparseCandidateMismatch" else _SparseCoverageDeclined
                raise error(value)
            if status == "boolean":
                from ._boolean_evidence import _BooleanEvidenceError

                raise _BooleanEvidenceError(value)
            raise RecoveryResourceError(value)
        return value


def _serve(address_limit: int | None, directory: str, module: str, name: str, transfer_limit: str) -> None:
    global _IN_WORKER
    _IN_WORKER = True

    from ._boolean_evidence import _BooleanEvidenceError, _collect_boolean_diagnostics, _record_boolean_failure
    from .multiprocessing_support import mark_portable_process_worker

    mark_portable_process_worker()
    root = Path(directory)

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
                pickle.dump(("complete", result, diagnostics.attempts, _high_water_marks(), address_limit),
                            _LimitedWrite(stream, int(transfer_limit)), protocol=5)
        except Exception as exc:
            if isinstance(exc, _BooleanEvidenceError):
                _record_boolean_failure(exc)
            error_type = type(exc).__name__
            status = error_type if error_type in {"_SparseCoverageDeclined", "_SparseCandidateMismatch",
                                                 "UnsupportedExactComponent"} else "failed"
            if type(exc) is ValueError:
                status = "invalid-input"
            if isinstance(exc, _BooleanEvidenceError):
                status = "boolean"
            with (root / "response").open("wb") as stream:
                pickle.dump((status, str(exc)[:4096] or type(exc).__name__, diagnostics.attempts, _high_water_marks(), address_limit),
                            _LimitedWrite(stream, int(transfer_limit)))
