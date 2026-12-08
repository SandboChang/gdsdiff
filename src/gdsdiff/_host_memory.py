"""Host memory admission and hard limits for isolated recovery."""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path


def available_host_bytes() -> int:
    if sys.platform == "win32":
        return _windows_available()
    if sys.platform == "darwin":
        return _darwin_available()
    candidates = []
    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    else:
        if available >= 0:
            candidates.append(available)
    if os.path.isfile("/proc/self/cgroup"):
        try:
            data = Path("/proc/self/cgroup").read_text()
            path = next((line.split(":", 2)[-1] for line in data.splitlines() if line.startswith("0::")), None)
            if path is not None:
                root = Path("/sys/fs/cgroup")
                bound = root / path.lstrip("/")
                while bound == root or root in bound.parents:
                    limit_file = bound / "memory.max"
                    if limit_file.exists():
                        limit = limit_file.read_text().strip()
                        if limit != "max":
                            remaining = int(limit) - int((bound / "memory.current").read_text())
                            candidates.append(max(0, remaining))
                    if bound == root:
                        break
                    bound = bound.parent
        except (OSError, ValueError):
            pass
    return min(candidates, default=0)


def _darwin_available() -> int:
    lib = C.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_host_self.restype = C.c_uint32
    lib.mach_port_deallocate.argtypes = (C.c_uint32, C.c_uint32)
    lib.host_statistics64.argtypes = (C.c_uint32, C.c_int, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32))
    host = lib.mach_host_self()
    task = C.c_uint32.in_dll(lib, "mach_task_self_").value
    # The versioned HOST_VM_INFO64 payload starts with free, active, and
    # inactive page counts. Allow room for the rest without decoding it.
    storage = (C.c_uint64 * 32)()
    stats = C.cast(storage, C.POINTER(C.c_uint32))
    count = C.c_uint32(C.sizeof(storage) // C.sizeof(C.c_uint32))
    try:
        if lib.host_statistics64(host, 4, stats, C.byref(count)) != 0 or count.value < 3:
            return 0
        return (stats[0] + stats[2]) * os.sysconf("SC_PAGE_SIZE")
    finally:
        lib.mach_port_deallocate(task, host)


def _windows_available() -> int:
    class MemoryStatus(C.Structure):
        _fields_ = [("length", C.c_uint32), ("load", C.c_uint32)] + [
            (name, C.c_uint64) for name in ("total", "available", "commit", "available_commit",
                                          "virtual", "available_virtual", "extended_virtual")
        ]

    query = C.WinDLL("kernel32").GlobalMemoryStatusEx
    query.argtypes = (C.POINTER(MemoryStatus),)
    status = MemoryStatus(length=C.sizeof(MemoryStatus))
    return min(status.available, status.available_commit) if query(C.byref(status)) else 0


def _windows_commit_limit(cap: int) -> None:
    class BasicLimits(C.Structure):
        _fields_ = [
            ("process_time", C.c_int64), ("job_time", C.c_int64), ("flags", C.c_uint32),
            ("min_working_set", C.c_size_t), ("max_working_set", C.c_size_t), ("processes", C.c_uint32),
            ("affinity", C.c_size_t), ("priority", C.c_uint32), ("scheduling", C.c_uint32),
        ]

    class ExtendedLimits(C.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", C.c_uint64 * 6),
            ("process_memory", C.c_size_t), ("job_memory", C.c_size_t),
            ("peak_process_memory", C.c_size_t), ("peak_job_memory", C.c_size_t),
        ]

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (C.c_void_p, C.c_wchar_p)
    kernel.CreateJobObjectW.restype = C.c_void_p
    kernel.GetCurrentProcess.restype = C.c_void_p
    kernel.SetInformationJobObject.argtypes = (C.c_void_p, C.c_int, C.c_void_p, C.c_uint32)
    kernel.AssignProcessToJobObject.argtypes = (C.c_void_p, C.c_void_p)
    kernel.CloseHandle.argtypes = (C.c_void_p,)
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise C.WinError(C.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        limits.process_memory = cap
        if not kernel.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)):
            raise C.WinError(C.get_last_error())
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise C.WinError(C.get_last_error())
    finally:
        kernel.CloseHandle(job)


def _linux_status_bytes(field: bytes) -> int | None:
    try:
        with Path("/proc/self/status").open("rb") as status:
            for line in status:
                if line.startswith(field):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def peak_address_space_bytes() -> int | None:
    return _linux_status_bytes(b"VmPeak:") if sys.platform == "linux" else None


def peak_rss_bytes() -> int | None:
    if sys.platform == "linux":
        # getrusage can include a launcher's pre-exec high-water mark.
        return _linux_status_bytes(b"VmHWM:")
    if sys.platform != "win32":
        from resource import RUSAGE_SELF, getrusage

        return getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)

    class ProcessMemory(C.Structure):
        _fields_ = [("length", C.c_uint32), ("faults", C.c_uint32)] + [
            (name, C.c_size_t) for name in ("peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                                          "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile")
        ]

    kernel = C.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = C.c_void_p
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = (C.c_void_p, C.POINTER(ProcessMemory), C.c_uint32)
    info = ProcessMemory(length=C.sizeof(ProcessMemory))
    return info.peak_working_set if query(kernel.GetCurrentProcess(), C.byref(info), C.sizeof(info)) else None


def _darwin_address_limit(cap: int, resource) -> int:
    kind = resource.RLIMIT_AS
    soft, hard = resource.getrlimit(kind)
    maximum = next((value for value in (soft, hard) if value != resource.RLIM_INFINITY), None)
    if maximum is not None and maximum <= cap:
        return maximum

    def accepts(limit: int) -> bool:
        try:
            resource.setrlimit(kind, (limit, hard))
        except ValueError:
            return False
        resource.setrlimit(kind, (soft, hard))
        return True

    if accepts(cap):
        return cap

    # Darwin refuses RLIMIT_AS below the already-mapped size, which can include
    # large virtual reservations. Find a lower bound without touching pages,
    # then allow at most cap additional bytes beyond the bootstrap mappings.
    step = 1 << 20
    floor = cap // step
    ceiling = (maximum if maximum is not None else 1 << 48) // step
    high = min(ceiling, max(floor + 1, floor * 2))
    while not accepts(high * step):
        if high == ceiling:
            raise OSError("cannot determine the macOS worker's initial address-space size")
        floor, high = high, min(ceiling, high * 2)
    while high - floor > 1:
        mid = (floor + high) // 2
        if accepts(mid * step):
            high = mid
        else:
            floor = mid
    limit = floor * step + cap
    return min(maximum, limit) if maximum is not None else limit


def _limit_process(cap: int) -> int | None:
    if sys.platform == "win32":
        _windows_commit_limit(cap)
        return None

    import errno
    import mmap
    import resource

    if sys.platform == "darwin":
        limit = _darwin_address_limit(cap, resource)
    else:
        current = resource.getrlimit(resource.RLIMIT_AS)
        limit = min((cap, *(n for n in current if n != resource.RLIM_INFINITY)))
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if resource.getrlimit(resource.RLIMIT_AS) != (limit, limit):
        raise OSError("could not set the worker address-space limit")
    try:
        probe = mmap.mmap(-1, cap + mmap.PAGESIZE)
    except OSError as exc:
        if exc.errno != errno.ENOMEM:
            raise
    else:
        probe.close()
        raise OSError("the worker address-space limit was not enforced")
    return limit


if __name__ == "__main__":
    try:
        address_limit = _limit_process(int(sys.argv[1]))
    except (AttributeError, OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(71)
    if sys.argv[2] == "--exec":
        try:
            if sys.platform == "win32":
                # Keep the job member alive while its compiler child runs.
                # Windows exec emulation does not replace the current process.
                import subprocess

                sys.exit(subprocess.call(sys.argv[3:]))
            os.execvpe(sys.argv[3], sys.argv[3:], os.environ)
        except OSError as exc:
            print(exc, file=sys.stderr)
            sys.exit(71)
    from gdsdiff._recovery_worker import _serve

    _serve(address_limit, *sys.argv[2:])
