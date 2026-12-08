"""Measure a fresh Linux CLI comparison without loading the geometry in the monitor."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


def command_args(data):
    if not isinstance(data, dict):
        return data
    if "argv" in data:
        argv = data["argv"]
        index = argv.index("-m")
        if argv[index + 1] != "gdsdiff":
            raise ValueError("manifest is not a python -m gdsdiff command")
        return argv[index + 2:]
    return data["command"][1:]


def tree_rss(pid):
    pending, seen, rss = [pid], set(), 0
    while pending:
        child = pending.pop()
        if child in seen:
            continue
        seen.add(child)
        try:
            proc = Path("/proc") / str(child)
            rss += int((proc / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            for children in (proc / "task").glob("*/children"):
                pending.extend(map(int, children.read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rss, seen


def tree_cpu_seconds(pids):
    ticks = 0
    for pid in pids:
        try:
            # The parenthesized process name can contain spaces and ')'.
            fields = (Path("/proc") / str(pid) / "stat").read_text().rpartition(")")[2].split()
            ticks += int(fields[11]) + int(fields[12])
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue
    return ticks / os.sysconf("SC_CLK_TCK")


def device_bytes(pids):
    try:
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                       "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        return sum(int(mib) << 20 for pid, mib in csv.reader(rows.splitlines()) if int(pid) in pids)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def temporary_disk_bytes(pids, workspace, output):
    """Count both staged files and unlinked native spools, once per inode."""
    files = set()
    used = 0

    def add(path, *, unlinked=False):
        nonlocal used
        try:
            info = path.stat()
        except OSError:
            return
        key = info.st_dev, info.st_ino
        if (stat.S_ISREG(info.st_mode) and (not unlinked or not info.st_nlink) and key not in files):
            files.add(key)
            used += info.st_blocks * 512

    for path in workspace.rglob("*"):
        add(path)
    for stage in output.glob(".*"):
        add(stage)
        if stage.is_dir():
            for path in stage.rglob("*"):
                add(path)
    for pid in pids:
        for fd in (Path("/proc") / str(pid) / "fd").glob("*"):
            add(fd, unlinked=True)
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--budget", type=int)
    budget.add_argument("--default-budget", action="store_true", help="Remove the recorded explicit budget.")
    parser.add_argument("--cpu", action="store_true", help="Exercise the normal CPU mode with the same selection and allowances.")
    parser.add_argument("--timeout", type=float, help="Stop the child after this many seconds; never report a verdict on timeout.")
    args = parser.parse_args()
    cmd = command_args(json.loads(args.manifest.read_text()))
    folder = args.output.resolve()
    destinations = {"--diff-gds", "--exact-diff-markdown", "--json-report", "--markdown"}
    if cmd.count("--output-dir") != 1 or any(arg.partition("=")[0] in destinations for arg in cmd):
        parser.error("supply a standard --output-dir command with no separate artifact destinations")
    folder.mkdir(parents=True, exist_ok=False)
    cmd[cmd.index("--output-dir") + 1] = str(folder)
    if args.default_budget and "--memory-budget-bytes" in cmd:
        index = cmd.index("--memory-budget-bytes")
        del cmd[index:index + 2]
    if args.budget is not None:
        if "--memory-budget-bytes" in cmd:
            cmd[cmd.index("--memory-budget-bytes") + 1] = str(args.budget)
        else:
            cmd.extend(("--memory-budget-bytes", str(args.budget)))
    if args.cpu:
        for name in ("--require-gpu", "--require-gpu-diff", "--audit-cpu-oracle"):
            if name in cmd:
                cmd.remove(name)
        for name in ("--backend", "--evidence-engine"):
            if name in cmd:
                index = cmd.index(name)
                del cmd[index:index + 2]
        cmd.extend(("--backend", "cpu"))
    argv = [sys.executable, "-B", "-m", "gdsdiff", *cmd]
    (folder / "command.json").write_text(json.dumps({"cwd": str(args.cwd.resolve()), "argv": argv}, indent=2))
    started, stopped, host_peak, device_peak, temp_peak, cpu_sample_peak = monotonic(), False, 0, None, 0, 0.0
    with TemporaryDirectory(prefix="gdsdiff-measure-") as temp, (folder / "process.log").open("wb") as log, \
            (folder / "samples.csv").open("w") as sample:
        workspace = Path(temp)
        records = csv.writer(sample)
        records.writerow(("elapsed_s", "tree_rss_bytes", "process_gpu_bytes", "temporary_disk_bytes",
                          "process_log_bytes", "live_tree_cpu_s"))
        with subprocess.Popen(argv, cwd=args.cwd, stdout=log, stderr=log, start_new_session=True,
                              env={**os.environ, "TMPDIR": temp}) as child:
            try:
                while child.poll() is None:
                    elapsed = monotonic() - started
                    if args.timeout and elapsed > args.timeout:
                        stopped = True
                        break
                    rss, pids = tree_rss(child.pid)
                    cpu = tree_cpu_seconds(pids)
                    gpu = device_bytes(pids)
                    disk = temporary_disk_bytes(pids, workspace, folder)
                    host_peak = max(host_peak, rss)
                    temp_peak = max(temp_peak, disk)
                    cpu_sample_peak = max(cpu_sample_peak, cpu)
                    if gpu is not None:
                        device_peak = max(device_peak or 0, gpu)
                    records.writerow((round(elapsed, 3), rss, gpu, disk, os.fstat(log.fileno()).st_size, round(cpu, 3)))
                    sample.flush()
                    try:
                        child.wait(2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    import signal
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
    measurements = {"elapsed_s": monotonic() - started, "exit_code": child.returncode, "timed_out": stopped,
                    "sampled_tree_rss_peak_bytes": host_peak, "sampled_process_gpu_peak_bytes": device_peak,
                    "sampled_temporary_disk_peak_bytes": temp_peak, "sampled_live_tree_cpu_peak_s": cpu_sample_peak}
    (folder / "measurement.json").write_text(json.dumps(measurements, indent=2) + "\n")
    print(json.dumps(measurements))
    return 124 if stopped else child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
