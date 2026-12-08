"""Storage for private work that must not be charged to RAM."""
from __future__ import annotations

import ctypes as C
import os
import sys
from tempfile import gettempdir


class TempStorageError(OSError):
    pass


def _linux_disk_directory(path: str) -> bool:
    # Linux statfs starts with the filesystem magic (a native word). Use
    # aligned storage for the rest of the platform-specific structure.
    storage = (C.c_long * 64)()
    statfs = C.CDLL(None, use_errno=True).statfs
    statfs.argtypes = (C.c_char_p, C.c_void_p)
    if statfs(os.fsencode(path), C.byref(storage)):
        return False
    kind = storage[0] & 0xFFFF_FFFF
    return kind not in {0x01021994, 0x858458F6, 0x958458F6}  # tmpfs, ramfs, hugetlbfs


def disk_temp_directory() -> str:
    preferred = gettempdir()
    if sys.platform != "linux":
        return preferred
    for path in dict.fromkeys((preferred, "/var/tmp", "/tmp")):
        if os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK) and _linux_disk_directory(path):
            return path
    raise TempStorageError("no disk-backed temporary directory for gdsdiff work; set TMPDIR to writable disk storage")
