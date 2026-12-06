import os
import sys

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
