from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gdsdiff.cuda_setup import inspect_cuda_toolchain


def test_cuda_chunked_candidate_compaction_matches_whole_batch(tmp_path):
    toolchain = inspect_cuda_toolchain()
    if not toolchain.available:
        pytest.skip(toolchain.reason)
    repo = Path(__file__).resolve().parents[1]
    source_dir = repo / "src" / "gdsdiff" / "native_src" / "gdsdiff"
    binary = tmp_path / "test_cuda_memory"

    compile_result = subprocess.run(
        [
            toolchain.nvcc_path,
            "-std=c++20",
            "-O2",
            *toolchain.compile_flags,
            str(source_dir / "core.cpp"),
            str(source_dir / "cuda_assignment.cu"),
            str(source_dir / "cuda_candidates.cu"),
            str(source_dir / "cuda_memory.cu"),
            str(source_dir / "test_cuda_memory.cu"),
            "-I",
            str(source_dir),
            "-o",
            str(binary),
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert compile_result.returncode == 0, compile_result.stderr
    run_result = subprocess.run([str(binary)], check=False, text=True, capture_output=True)
    assert run_result.returncode == 0, run_result.stderr
    assert run_result.stdout == "cuda memory tests passed\n"
