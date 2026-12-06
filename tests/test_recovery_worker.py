import os
import sys

import pytest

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

        assert memory["address_space_limit_bytes"] == cap
        assert run_cpu_recovery(resource.getrlimit, resource.RLIMIT_AS, limit=cap) == (cap, cap)
    assert 0 < memory["host_peak_rss_bytes"] < cap
    assert run_cpu_recovery(in_recovery_worker, limit=cap)
    assert not in_recovery_worker()


@pytest.mark.skipif(sys.platform not in ("linux", "darwin", "win32"), reason="no tested worker memory limit")
def test_recovery_hard_refusal_does_not_kill_caller():
    with pytest.raises(RecoveryResourceError):
        # Return only the length, so large-result transfer limits cannot make
        # this test pass in the absence of a memory limit.
        run_cpu_recovery(eval, "len(bytearray(300 << 20))", limit=256 << 20)
    assert run_cpu_recovery(os.getpid, limit=256 << 20) != os.getpid()
