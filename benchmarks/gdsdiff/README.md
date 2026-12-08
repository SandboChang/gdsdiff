# gdsdiff benchmarks

Run the benchmark harness from an editable development installation:

```bash
python benchmarks/gdsdiff/run_benchmarks.py \
  --pair tiny:before.gds:after.gds \
  --repeats 7 \
  --output results/benchmark.json
```

The `gdsdiff-benchmark-v1` result measures the API's windowed and exact modes.
It does not include process startup or standard CLI artifact writing.

For CUDA CLI qualification, use a repo-local interpreter (native Linux shown):

```bash
.venv/bin/python -m gdsdiff before.gds after.gds --backend cuda --require-gpu --output-dir .dump/cuda-check
.venv/bin/python -m gdsdiff before.gds after.gds --backend cpu --evidence-engine gdstk-oracle --output-dir .dump/cpu-check
```

Pass the same selection, grid, and policy options and compare full-vertex and
inventory evidence before timing. For large sparse edits with unequal record
layouts, the in-run `--audit-cpu-oracle` also rereads both originals and finds
candidate changes independently. Time the CUDA command in fresh processes:
one warm-up and at least seven measured runs with the same artifacts, device
preparation, and cache conditions. Report the median, the actual coverage
mode, and whether the geometry or OS file cache was warm. An independent CPU
audit and one-time native build are separate measurements. Record native
cache preparation, peak process memory, and GPU event time separately from
end-to-end wall time. Use the [report timing guide](../../docs/gdsdiff_report.md#read-timings)
for non-overlapping stage totals. Keep benchmark results in ignored `results/`.

For strict CUDA memory qualification on Linux, pass the saved CLI arguments
or a report containing `command` to `qualify_cuda_memory.py`. It uses
fresh-process `wait4` RSS and the comparator's allocation high-water marks:

```bash
.venv/bin/python benchmarks/gdsdiff/qualify_cuda_memory.py case.json \
  --cwd /path/to/inputs --output results/strict-cuda \
  --absolute-host-limit 521524540 --device-limit 521524540
```

Use `--gds-dependent-limit` for a paired no-GDS runtime baseline instead of
an absolute RSS cap. Set `CUDA_MODULE_LOADING=EAGER` for both sides of that
measurement so deferred loading of fixed CUDA modules is not mistaken for
GDS-dependent RAM. For a successful comparison on both versions, pass
`--reference-src` pointing to the baseline's `src/` directory to check
exact evidence before interleaved timing. Use `--candidate-src` to keep
the candidate fixed while editing the working tree. Keep independent CPU audits and
CUPTI tracing separate from these steady-state invocations. Use
`nsys profile --trace=cuda --cuda-memory-usage=true --sample=none --export=sqlite`
on a separate run with the same options, then pass its SQLite file as
`--allocation-trace` to cross-check live allocation peaks and cleanup.

For an absolute per-pair latency target, use `--full-wall-limit SECONDS`.
Every measured candidate invocation must pass, not just the median. The
clock includes process startup, comparison, standard artifact writes and
exit. Each process starts with an empty output directory. The harness
removes its prior measured output before starting the next clock and keeps
the final artifacts. `--reference-evidence DIR` checks against retained complete output
without rerunning a slow reference. User and system CPU times are recorded
separately from wall time.
Use `--comparison-wall-limit SECONDS` alongside it to gate the time through
complete native inventory, coverage, and allowance classification. This
reads the measured `cuda_complete_evidence_s`, not a sum of overlapping
task timings. It cannot replace the full-command limit.

Qualify each pair separately. Equal input byte counts do not imply equal
comparison work: the number of overlapping placed edges, rounded
intersections, and vertices that must be emitted can differ by orders of
magnitude. Report artifact bytes alongside the timed result for dense pairs.

### Full-size process sampling

For a one-off comparison too large for repeated timing, pass the recorded
`python -m gdsdiff` argv or a prior report to the Linux sampler:

```bash
.venv/bin/python benchmarks/gdsdiff/measure_process.py case.json \
  --cwd /path/to/inputs --output results/full-size-default --default-budget
```

Keep the original top, layers, and allowances. Use a fresh output directory
for each `--budget BYTES` trial, or add `--cpu` for normal CPU comparison.
The sampler retains the child command, progress, exit code, and absolute
process-tree RSS, process VRAM, and temporary disk peaks. Disk samples include
staged artifacts and open anonymous files; the report's private spill
counter does not include published artifact bytes. Exit 1 with complete
evidence means differences were found, not a failed comparison.

`process_log_bytes` bounds when each native stage became visible: find the
first sample whose offset reaches the end of the progress line in
`process.log`. This gives a sampled wall interval, unlike the potentially
overlapping per-task timings in the report. A warmed CLI performance target
still includes all standard artifact writes and process teardown.

`live_tree_cpu_s` samples user and system CPU time for the still-live
comparator processes, including time spent polling the CUDA driver. It is
not a sum over already-exited workers or a measure of which engine
computed the geometry.
## Exact-rational qualification

Use explicit `--coverage-convention exact-rational --backend cuda --require-gpu-diff`
and the standard expanded artifacts. `measure_process.py` records fresh-process
wall time, exit status, and sampled host/device/disk high water without loading
polygon evidence in the monitor. Measure ordinary performance without an audit,
geometry cache, or first-time CUDA build. Use one warm-up and at least seven
independent full commands per pair for a timing claim. Keep the 512 MiB trial
separate from the normal speed tier.

With rational artifacts, the runner compares a SHA-256 of the complete
expanded sidecar after every fresh command, outside the measured time.
Use this as a repeatability check against an independently certified rational
result, not as a cross-convention accuracy check against rounded output.

For the original MJ2J2 full-wafer artifact, build the independent certificate:

```bash
g++ -O3 -std=c++20 -pthread -Isrc/gdsdiff/native_src \
  benchmarks/gdsdiff/rational_boundary_certificate.cpp -o .tmp/rational-certificate
```

Then use `verify_rational_wafer.py` with the measured `command.json`, artifact
directory, a new disk-backed `--scratch` directory, and the accepted full source
inventory as `--inventory-reference`. The verifier checks both directions in
all discovered layers against a separate exact index, proves this workload's
effectively uniform allowance classes, checks reported areas against the
expanded terms, and compares every original inventory sequence and multiplicity.
It stops rather than certifying an allowance that cuts through a component's
bbox; the independent small-scene tests cover exact allowance cuts. The stock
GDSTK grid and fractional comparisons are in `tests/test_rational_arrangement.py`.
