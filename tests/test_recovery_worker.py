import os

import pytest

from gdsdiff._recovery_worker import RecoveryResourceError, in_recovery_worker, run_cpu_recovery


@pytest.mark.skipif(os.name != "posix", reason="tests POSIX recovery worker address-space limit")
def test_opaque_recovery_runs_in_fresh_capped_process():
    import resource

    cap = 256 << 20
    assert run_cpu_recovery(resource.getrlimit, resource.RLIMIT_AS, limit=cap) == (cap, cap)
    assert run_cpu_recovery(os.getpid, limit=cap) != os.getpid()
    assert run_cpu_recovery(in_recovery_worker, limit=cap)
    assert not in_recovery_worker()


@pytest.mark.skipif(os.name != "posix", reason="tests POSIX recovery worker address-space limit")
def test_recovery_hard_refusal_does_not_kill_caller():
    with pytest.raises(RecoveryResourceError):
        run_cpu_recovery(bytearray, 300 << 20, limit=256 << 20)
    assert run_cpu_recovery(os.getpid, limit=256 << 20) != os.getpid()
