from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_cpp_core_compiles_and_matches_reference_cases(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is not available")
    repo = Path(__file__).resolve().parents[1]
    source_dir = repo / "src" / "gdsdiff" / "native_src" / "gdsdiff"
    binary = tmp_path / "test_core"

    compile_result = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            str(source_dir / "core.cpp"),
            str(source_dir / "test_core.cpp"),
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
    assert run_result.stdout == "cpp core tests passed\n"


def test_dense_clipper_indexes_preserve_the_linked_reference(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is not available")
    tests = Path(__file__).resolve().parent
    source = tests.parent / "src" / "gdsdiff" / "native_src" / "gdsdiff"
    binary = tmp_path / "check_contour_index"
    compile_result = subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-I", str(source),
                                     str(tests / "contour_index_probe.cpp"), "-o", str(binary)],
                                    check=False, capture_output=True, text=True)
    assert compile_result.returncode == 0, compile_result.stderr
    run_result = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert run_result.returncode == 0, run_result.stderr


def test_difference_crossing_decides_winding_and_vertex_events(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is not available")
    tests = Path(__file__).resolve().parent
    source = tests.parent / "src" / "gdsdiff" / "native_src" / "gdsdiff"
    binary = tmp_path / "check_difference_event"
    result = subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-I", str(source),
                             str(tests / "difference_event_probe.cpp"), "-o", str(binary)],
                            check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    run = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RAM-backed filesystems")
def test_native_spill_rejects_tmpfs_before_writing(tmp_path):
    from gdsdiff._temp_storage import _linux_disk_directory, disk_temp_directory

    compiler = shutil.which("g++")
    shared = "/dev/shm"
    if compiler is None or not Path(shared).is_dir() or _linux_disk_directory(shared):
        pytest.skip("requires g++ and a tmpfs")
    source = Path(__file__).resolve().parents[1] / "src/gdsdiff/native_src/gdsdiff"
    binary = tmp_path / "check_native_spill"
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(source), "-x", "c++", "-", "-o", str(binary)],
        input="""
#include "private_spill_file.hpp"
int main(int, char** argv) {
    if (gdsdiff::disk_spill_in(argv[1])) return 1;
    auto* file = gdsdiff::disk_spill_in(argv[2]);
    if (!file) return 2;
    return std::fclose(file);
}
""",
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    completed = subprocess.run([str(binary), shared, disk_temp_directory()], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
