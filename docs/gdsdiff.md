# gdsdiff

`gdsdiff` is the general-purpose GDS comparison command for this repository.
It reports exact factual differences between two GDS files and does not judge
whether those differences are intended.

## Basic Use

```bash
python -m gdsdiff inspect before.gds
python -m gdsdiff before.gds after.gds --top TOP --layers all --output-dir comparison
```

Use `--old-top OLD --new-top NEW` if the top cell names differ, or
`--layers 1:0,51:0` to select layer/datatype pairs. Omit `--top` only when the
intended selection is unambiguous. From a checkout use the repo-local
interpreter described in [AGENTS.md](../AGENTS.md).

The command writes the standard artifact set:

- `report.json`: machine-readable status, timings, backend details, and artifact paths.
- `exact_diff.md`: compact LLM-readable factual diff report.
- `diff_vertices.jsonl`: full vertices for every changed record referenced by Markdown.

## Backend Selection

By default, `gdsdiff` uses `--backend auto`.

- If a supported CUDA or Metal backend is available, it uses the neutral `gpu-polygon`
  evidence path.
- If no suitable GPU backend is available, it uses the normal CPU path while
  keeping the same neutral evidence contract. `--backend cpu` selects this
  path directly.
- If a requested GPU comparison fails, the command reports the stage and tries
  the exact CPU path. This includes device allocation failures. With
  `--require-gpu`, a CPU-only result still returns
  exit 2. In JSON, `backend.gpu_work_performed` distinguishes actual GPU work
  from runtime availability, and `exact_fallback.cpu_evidence_status` records
  the separate CPU verdict. CPU audit and correction after real GPU work are
  reported separately from CPU-only fallback.

```bash
python -m gdsdiff before.gds after.gds --backend cuda --require-gpu --output-dir cuda_diff
python -m gdsdiff before.gds after.gds --backend cpu --evidence-engine gdstk-oracle --output-dir cpu_diff
```

The first command requires actual device work. The second is an independent
CPU-only reference that reads the original files, not a reuse of native GPU
inputs. Use the same top, layers, and allowed regions for both. Do not mix
`--require-gpu` with `--exact` or `--evidence-engine gdstk-oracle`.

### CPU Hierarchy Path

The normal CPU path tries `cpu-hierarchy` on large inputs, including small GDS
files that expand to large arrays. It builds a compact index of the stored
cells with no compiler or GPU runtime. At matching placements it compares
complete local record payloads and skips proven equal occurrences before
expansion. Remaining vertex sequences and multiplicities are compared exactly
with a disk-backed multiset; the Boolean only sees complete polygons in
closed same-layer contact with the verified inventory delta. GDSTK output has
to certify against the original source fill in that context.

The fast path covers integer-grid boundaries and supported integer reference
transforms and pitches. It can decline on unsupported elements, grids, large
changed contexts, or rounding that needs the full layer sweep. When it
declines, the existing bounded GDSTK reference is tried instead. Its diagnostic
is in `exact_fallback.cpu_hierarchy`. An explicit `--evidence-engine gdstk-oracle`
or `--audit-cpu-oracle` still uses independent GDSTK input normalization, not
the production hierarchy proof.

Use the separate CUDA-only requirement when the comparison itself must stay on
the device:

```bash
python -m gdsdiff.cuda_setup --exact-diff
python -m gdsdiff before.gds after.gds --backend cuda --require-gpu-diff --output-dir cuda_exact
```

`--require-gpu-diff` accepts `--backend cuda` or `auto` (CUDA only). The Python
equivalent is `CompareConfig(..., require_gpu_diff=True)`. It runs full-vertex
inventory comparison, closed same-layer context proof, directional coverage and
holes, and allowance classification on CUDA. Strict ingest indexes cell-local
records and placements and uploads checked DBU batches, not a flattened pair.
Equal definitions at verified placements are compared once; remaining records
are matched by exact normalized vertices and multiplicity even when hierarchies
differ. GDS features outside the integer reader use cell-local GDSTK
normalization, not GDSTK coverage.

For sparse changes, CUDA keeps the complete closed same-layer contact context,
including matched touchers. Orthogonal groups keep their integer arrangement.
Independent diagonal groups can use the general CUDA sweep if their exact
directional boundaries certify its output. This can include matched diagonal
touchers; a bounding box alone is not sufficient. When a local proof cannot
certify the rounding or topology, CUDA replays the original sweep. It splits
work at strict Y gaps between complete input records, while preserving the
full layer's origin and the order of equal-Y events. Within a large band,
strict X gaps allow separate active edge lists that share the scanbeam
schedule and intersection order. It does not slice polygons or substitute a
local sweep with missing events. Large
recovery jobs advance in bounded arenas, reusing intersection scratch. An
indivisible band that needs more workspace fails closed. Failed checks, device
errors, or insufficient memory exit 2 without CPU diff fallback or partial
exact geometry. Allowance windows never crop the comparison.

Set `--memory-budget-bytes BYTES` in strict CUDA mode to cap comparator-owned
host and device working allocations separately. This includes input staging,
sort scratch, coverage, policy, and retained evidence, but not fixed Python
or CUDA driver usage. The default uses bounded batches and available memory
with headroom; the on-disk GDS size is not a universal memory limit. Explicit
CPU and Metal modes do not require CUDA. Automatic CPU recovery and escalation
from a failed window use an isolated host-memory-limited worker on supported
platforms, rather than retrying a larger operation in the caller.

Add `--audit-cpu-oracle` to read the inputs independently after device cleanup
and check directional coverage, allowance classification, and complete source
vertex multisets. It packs one layer at a time, not both flattened layouts
as Python objects. Identical layers require complete normalized vertex and
record-boundary equality. A large sparse edit can use a proved record multiset
reduction: keep all same-layer context touching an unmatched polygon and
certify the GDSTK result by exact winding on the retained source. Oversized
layers can also split at strict gaps between complete polygons, but a changed
region with diagonals still needs an exact fill proof. When rounding cannot
be certified, the audit needs an admissible unsplit checked sweep, not a cropped
comparison. The strict audit supports GDSTK 1.0.1 and
1.0.2. Install `gdsdiff[cuda-audit]` to select 1.0.2 reproducibly. This applies
only to the optional audit, not to ordinary CPU, Metal, or unaudited CUDA use.
The audit records the actual GDSTK version and distinguishes vertex agreement
from filled coverage agreement. When paths differ, it checks winding using
integer orthogonal or exact rational slabs, not just area. The opt-in CPU audit
runs in its own bounded process after CUDA cleanup. An unqualified version,
mismatch, or resource rejection returns exit 2 without replacing CUDA evidence.
The audit worker's memory allowance is at most 2 GiB, separate from
`--memory-budget-bytes` and the CUDA process's own RSS. Recovery uses a
process address-space limit on Linux and macOS and a per-process commit limit
on Windows. On macOS the limit can be relative to startup address-space
reservations. The comparison fails closed if the limit cannot be applied.

The general exact CPU reference uses the layer-at-a-time path for large
layouts. Its limit handles both input and Boolean work; large, indivisible
changes or evidence that cannot fit still fail closed. The legacy CUDA sparse
paths isolate only the retained Boolean context rather than sending both
flattened layouts to a worker. They release the native input buffers before a
separate final CPU audit.

Do not combine the strict requirement with CPU-only evidence options,
geometry caching, or CPU prefilter/guard options. Optional `--diff-gds` uses
device fracture and fails closed if the geometry cannot be encoded at the
diff GDS artifact's existing scale.

Outside strict CUDA, the native GPU evidence path supports translation and unit-magnification
single references rotated by multiples of 90 degrees with no reflection or
absolute transform flags. Array references with nonidentity transforms and
other unsupported records have explicit diagnostics.

On the native GPU evidence path, `timings.native_parse_s` is the wall time to
prepare both inputs, before upload. Per-input `old_native_polygon_*` and
`new_native_polygon_*` fields break down reading, scanning, normalization, layer
mapping, placement planning, and packing. The inputs can be prepared in
parallel, so those times should not be added to get pair wall time. Uncached
CUDA preparation skips host polygon hashes; the CUDA record comparison hashes
the vertices on device. For that comparison, `h2d_upload_s` is the time spent in
host-to-device copy calls and is already included in `gpu_source_record_delta_s`.
The report also separates `layer_summary_s` (layer presence and polygon counts)
from `policy_classification_s` (applying allowed regions).

For sparse edits on large inputs, the CPU coverage audit can use an aligned
record reduction after independently reading both full files with `gdstk`. It
compares integer vertices and retains all common records whose bounds touch a
changed polygon. The exact backend reports when this reduction was used.

On the CUDA source-polygon path, `gpu-polygon-cuda-orthogonal-source-coverage`
uses closed same-layer context and batches independent groups to compute
directional boundaries, trace signed contours, and pack holes on the device.
Both complete selected record multisets are checked against actual vertices
before any match is canceled. Diagonal source edges are retained; the device
path currently requires unambiguous orthogonal output contours on the DBU
grid. It also attempts allowance clipping on CUDA for this coverage mode.
The host still prepares groups, writes evidence, and can execute a fallback.
This mode is not a general GPU-only guarantee, and `--require-gpu` is unchanged.

When an input does not qualify and the existing boundary engine detects
nested loops that require exact hole correction, it can stop assembly early. This
works when sparse edits change polygon counts or vertex offsets: the engine
verifies all omitted records, keeps touching same-layer context, and computes
exact inventory from the retained records. `gdstk` computes coverage on CPU.
The report uses `gpu-polygon-cuda-record-delta-sparse-gdstk` and records the
attempt in `native_sparse_coverage_s`. Other edits, or those that do not
qualify for the exact reduction, keep the normal coverage path.

An explicit `--audit-cpu-oracle` rereads both files independently after GPU
cleanup. For the different-record-layout reduction it checks both full
directional vertices and inventory, not just areas. A mismatch fails closed
and suppresses unverified native inventory.

`gdsdiff` discards a Boolean attempt's entire output if `gdstk` reports a
numerical failure. In the CLI, attempts replaced by verified recovery are
recorded in `exact_fallback.gdstk_boolean_diagnostics` and stay off stderr
when native capture is safe. Use `--output-dir` or `--json-report` to inspect
them. A failed recovery remains visible on stderr even if an independent CPU
fallback completes. If no verified result remains, the comparison exits 2
with `incomplete-evidence` and does not write a geometry sidecar or diff GDS.

`gdsdiff` is the active command name. The earlier GPU-comparator command name
is no longer an active entry point.

### CUDA Setup

On WSL, use the Windows NVIDIA display driver with the WSL CUDA toolkit, not a
Linux display driver. `gdsdiff` looks for `nvcc` in `PATH`, `CUDA_HOME`,
`/usr/local/cuda`, and `/opt/cuda`.

Use `gdsdiff.inspect_cuda_toolchain()` to check for the driver and compiler.
Explicit CUDA requests can prepare the backend on demand. To build and verify
it separately, use `gdsdiff.prepare_cuda()` or
`python -m gdsdiff.cuda_setup --json`. Use `--exact-diff` for the strict engine.
Installation, import, and passive diagnostics never build a backend.

Builds default to `-arch=native`, which emits native SASS for visible GPUs
without PTX. For cross-machine builds, set `GDSDIFF_CUDA_ARCHITECTURES` to
comma-separated compute capabilities without decimal points (for example,
`89,120`). Native artifacts are stored in a private, content-addressed cache
keyed by source, compiler/toolkit identity, build flags, and native GPU identity.
The strict engine ignores `NVCC_PREPEND_FLAGS` and `NVCC_APPEND_FLAGS` to keep
its numerical settings fixed.

The optional geometry cache uses JSON and non-executable NumPy arrays. Legacy
pickle cache entries are ignored and rebuilt.

## Status Values

Default `gdsdiff` statuses are neutral:

- `identical`: no exact differences found.
- `differences-found`: one or more exact differences found.
- `unsupported-input`: unsupported GDS constructs prevented complete evidence.
- `incomplete-evidence`: evidence was generated but is not complete enough for
  acceptance review.
- `internal-mismatch`: GPU evidence disagreed with explicit CPU audit evidence.

Finding a difference is not a failure of the design. It is the comparator's
task. Intent review is left to the user or reviewing LLM.
Default neutral CLI evidence exits 0 when identical, 1 when differences are
found, and 2 when evidence is incomplete, invalid, or does not meet a requested
backend requirement. Running with allowances still reports neutral differences;
the policy-aware CPU oracle can return 0 for allowed-only changes.

## Review Protocol

Start by reading only these sections of `exact_diff.md`:

1. `Comparator Evidence`
2. `Agent Minimal Read`
3. `Layer Summary`

Expand `Polygon Components` for exact changed coverage component bboxes, areas,
hashes, and sidecar ids. Expand `Input Polygon Inventory Delta` when source
polygon formation matters, such as split/merge/refracture or vertex-level input
changes. Read `diff_vertices.jsonl` only for the specific sidecar ids that need
full vertex detail.
