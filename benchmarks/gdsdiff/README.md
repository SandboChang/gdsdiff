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
exact evidence before interleaved timing. Keep independent CPU audits and
CUPTI tracing separate from these steady-state invocations. Use
`nsys profile --trace=cuda --cuda-memory-usage=true --sample=none --export=sqlite`
on a separate run with the same options, then pass its SQLite file as
`--allocation-trace` to cross-check live allocation peaks and cleanup.
