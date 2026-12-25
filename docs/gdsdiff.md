# gdsdiff

`gdsdiff` is the general-purpose GDS comparison command for this repository.
It reports exact factual differences between two GDS files and does not judge
whether those differences are intended.

## Basic Use

```bash
python -m gdsdiff inspect before.gds
python -m gdsdiff before.gds after.gds --top TOP --layers all --json-report report.json
```

Use `--old-top OLD --new-top NEW` if the top cell names differ, or
`--layers 1:0,51:0` to select layer/datatype pairs. Omit `--top` only when the
intended selection is unambiguous. From a checkout use the repo-local
interpreter described in [AGENTS.md](../AGENTS.md).

The command writes a JSON report, not a per-component ledger. Request
`--output-dir comparison` instead for the full artifact set:

- `report.json`: machine-readable status, timings, backend details, and artifact paths.
- `exact_diff.md`: detailed comparison tables.
- `diff_vertices.jsonl`: full vertices for every changed record referenced by Markdown.

## Stream Vertices

When a review needs every changed record but not a permanent export, pair
`--stream-vertices` with `--require-gpu-diff` and `--json-report` on Linux
or WSL. The backend must be CUDA or auto with exact-rational coverage.
Stdout must be a pipe, not a terminal or file. It contains only the
[v2 JSONL records](gdsdiff_report.md#exact-rational-coverage); diagnostics
go to stderr. Do not combine this option with `--output-dir`, either
Markdown flag, or `--diff-gds`.

For example, count both record types while reading one row at a time:

```python
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

report = Path("run/report.json")
report.parent.mkdir()  # fresh destination
cmd = [sys.executable, "-m", "gdsdiff", "before.gds", "after.gds",
       "--backend", "cuda", "--require-gpu-diff", "--stream-vertices",
       "--json-report", str(report)]
counts = Counter()
with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child:
    for line in child.stdout:
        record = json.loads(line)
        counts[record["kind"]] += 1
        # Apply project-specific checks to this record here.
    status = child.wait()
if status not in (0, 1):
    raise RuntimeError("comparison failed")
result = json.loads(report.read_text())
if (not result["exact_verification_complete"] or not result["backend"]["gpu_diff_complete"]
        or counts != Counter(coverage_component=result["coverage_component_count"],
                             source_polygon_inventory=result["inventory_delta_count"])):
    raise RuntimeError("incomplete evidence")
```

Treat rows as provisional until the consumer succeeds and the final report,
counts and exit status agree. Even an identical comparison needs a successful
report; empty stdout alone proves nothing. A broken pipe is a failed comparison.
Counts check delivery, not geometry. Avoid `capture_output=True` or collecting
rows in a list on dense jobs. CUDA can still need private disk-backed scratch.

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
python -m gdsdiff before.gds after.gds --backend cuda --require-gpu --json-report cuda.json
python -m gdsdiff before.gds after.gds --backend cpu --evidence-engine gdstk-oracle --json-report cpu.json
```

The first command requires actual device work. The second is an independent
CPU-only reference that reads the original files, not a reuse of native GPU
inputs. Use the same top, layers, and allowed regions for both. Do not mix
`--require-gpu` with `--exact` or `--evidence-engine gdstk-oracle`.

### Coverage Convention

`--coverage-convention auto` selects order-independent `exact-rational`
coverage with `--require-gpu-diff` and keeps the existing convention on all
other paths. Use `legacy-rounded` to reproduce archived strict CUDA reports.

```bash
python -m gdsdiff before.gds after.gds --backend cuda --require-gpu-diff --json-report rational.json
```

`exact-rational` computes both directions of filled coverage and their
allowance partitions on the normalized input grid. Off-grid intersections
remain exact fractions; they are not rounded, rasterized, or passed to the
legacy Boolean. Strict CUDA discovers contacts and traces the classified
boundaries on CUDA. Host preparation and writing files are not CPU coverage
work. GDSTK may normalize supported non-native elements, such as paths or
nonorthogonal references, in a bounded worker before upload. Strict CUDA
reports incomplete evidence if a context cannot fit the exact coordinate or
workspace limits; it does not substitute a different convention or a CPU
verdict. `--backend cpu --coverage-convention exact-rational` selects the
compiler-free exact CPU implementation. Non-strict CUDA may fall back to
that same bounded implementation.

With `--output-dir`, both conventions write the expanded artifact set. Rational
coverage uses [v2 reports and sidecars](gdsdiff_report.md#exact-rational-coverage);
source inventory still preserves normalized source vertices and counts.
Use a fresh disk-backed output directory for repeated dense comparisons.
Writing the complete evidence can take longer than computing it, and
replacing multi-gigabyte artifacts can add filesystem work.
An optional `--diff-gds` is an integer-grid preview only. On a small scene,
`--audit-cpu-oracle` requests independent exact slab verification; it is not
part of normal comparison. Do not pair `exact-rational` with the rounded
`gdstk-oracle` backend or the geometry cache.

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
is in `exact_fallback.cpu_hierarchy`. Where the host C++ compiler is available
on Linux or macOS, normal CPU comparison can also replay a dense normalized
layer with the same checked rounding and full-layer event order as the
device sweep. It reuses source-edge slots and allocates topology pages as
needed under the same scratch allowance. It runs inside the normal CPU
worker, uses no CUDA, and streams large evidence instead of returning a
giant Python result to the parent. This is an optional production path,
reported as `cpu-streamed-checked`, not an audit. The GDSTK paths do not
require a compiler. An explicit `--evidence-engine gdstk-oracle`
or `--audit-cpu-oracle` still uses independent GDSTK input normalization, not
the production hierarchy proof. CPU selection and automatic CPU fallback run
in a fresh, resource-limited process on supported platforms. The limit is
installed before importing the geometry libraries, not after flattening a
layer. File normalization counts reachable placements and vertices before
expanding arrays and admits room for both inputs and Boolean work. The CLI
returns the report, not a second copy of the full geometry, to the caller.
The legacy tile prefilter also counts total assignments before building its
index. A small file with wide polygons can exceed that limit; the comparison
then uses bounded CPU exact work instead of expanding the tile grid.
Legacy GPU contact searches and rectangle fragment arrays also have limits.
Rectangle output capacity is computed from the input grid rather than
reserving the maximum for every component.

### Strict CUDA

Use the separate CUDA-only requirement when the comparison itself must stay on
the device:

```bash
python -m gdsdiff.cuda_setup --exact-diff
python -m gdsdiff before.gds after.gds --backend cuda --require-gpu-diff --json-report cuda_exact.json
```

`--require-gpu-diff` accepts `--backend cuda` or `auto` (CUDA only). The Python
equivalent is `CompareConfig(..., require_gpu_diff=True)`. It runs full-vertex
inventory comparison, closed same-layer context proof, directional coverage and
holes, and allowance classification on CUDA. Strict ingest indexes cell-local
records and placements and uploads checked DBU batches, not a flattened pair.
Equal definitions at verified placements are compared once. A moved occurrence
of the same definition is **not** skipped. Remaining records
are matched by exact normalized vertices and multiplicity even when hierarchies
differ. GDS features outside the integer reader use cell-local GDSTK
normalization, not GDSTK coverage.

For sparse changes, CUDA keeps the complete closed same-layer contact context,
including matched touchers. The verified surplus bounds are tracked
independently of the inventory writer. On dense layers, fixed-size spatial
bins conservatively enclose the whole surplus polygons without retaining
their vertices or repeating the inventory report. A stored inventory larger
than RAM does not, by itself, require whole-layer coverage. Large admitted
inventory jobs route complete keys to GPU proof batches by world X,
preserving original record order within each batch; equal keys never straddle
batch boundaries.

Rational coverage uses a CUDA index of complete edges, exact contact parameters
and winding predicates. It joins directed boundaries on-device, including
holes and allowance cuts. Work and memory are bounded by admitted batches;
disjoint scopes do not have to share a global sweep order. The amount of
input, actual edge contact work, and expanded evidence still affect runtime.

### Legacy-Rounded Coverage

Orthogonal groups keep their integer arrangement. The indexed GPU path
queries whole edges and exact rational split positions rather than pixels.
For admitted boundary graphs it joins exact directed endpoints on the
device. Unproved contacts or ambiguous joins keep the existing checked
CUDA recovery.
Independent diagonal groups can use the general CUDA sweep if their exact
directional boundaries certify its output. This can include matched diagonal
touchers; a bounding box alone is not sufficient. Some dense bands with
strictly disjoint small groups can run independent rounded jobs on CUDA.
They retain the full band's cleaned beam schedule, including repeated
levels from horizontal promotions, and global minima ranks. Events with a
unique or provably commuting order can run directly. Otherwise a bounded
device tape reconstructs the original crossing order across the whole
band and verifies each group's contacts before applying that order. An
unproved schedule or order returns the whole band to the original sweep.
Adjacent closed Y ranges can be submitted together to this proof when
workspace permits. If the combined proof declines, they keep their
original separate sweep bounds.
When a local proof cannot certify the rounding or topology, CUDA replays
the original sweep. It splits
work at strict Y gaps between complete input records, while preserving the
full layer's origin and the order of equal-Y events. Within a large band,
strict X gaps allow separate active edge lists that share the scanbeam
schedule and intersection order. It does not slice polygons or substitute a
local sweep with missing events. When changed source inventory is too large
to retain, sorted full-vertex records spill to private temporary files and
are merged for the original Markdown/JSONL writer. Large finished coverage,
allowance and fracture packets use the same bounded spill policy. The CLI
reads their small report samples and emits all artifact vertices without
building a Python object for every stored point. This is storage for the
evidence, not swap space for the sweep. The spill has a separate 16 GiB
disk allowance including merge copies. Dense replay ranks minima on
the full layer, then uploads whole paths by band. Within a large band it
reuses source-edge slots after the path and its queued horizontals retire.
The independent parts draw topology pages from the same bounded arena and
index contour repair candidates instead of scanning every output for a
local join. Independent bands can run concurrently when both ledgers admit
the wave; dense bands of similar cost are scheduled together. Tight budgets
use serial bands with the same geometry. An
indivisible band that needs more workspace fails closed. Failed checks, device
errors, or insufficient memory exit 2 without CPU diff fallback or partial
exact geometry. Allowance windows never crop the comparison.

### Workspace Limits And Audit

Set `--memory-budget-bytes BYTES` in strict CUDA mode to cap comparator-owned
host and device working allocations separately. This includes input staging,
sort scratch, coverage, policy, and retained evidence, but not fixed Python
or CUDA driver usage. Without an explicit budget, each workspace is capped
at 2 GiB or seven-eighths of available memory, whichever is smaller. This
is a ceiling, not a reservation or a minimum. Explicit
CPU and Metal modes do not require CUDA. On ordinary CPU comparisons and CPU
recovery the flag can lower the worker's independent safety ceiling (at most
2 GiB); passing more does not lift it. A declined GPU operation releases its
inputs before retrying on CPU. An explicit CPU audit is separate and is never
implicitly added merely because GPU inventory spills. Fixed interpreter and
driver costs, private temporary disk, host RSS and device allocations are
different quantities. Large native jobs emit progress on stderr before the
final report; it is not a comparison verdict.
An uncached native accelerator can also need a one-time compiler run. It is
announced separately. Linux and Windows cap cold compiler processes at up to
4 GiB. The macOS CPU worker's relative address-space limit cannot be applied
to a new compiler image; ordinary CPU geometry remains bounded. Prepare strict
CUDA once with `python -m gdsdiff.cuda_setup --exact-diff` before
measuring a fresh CLI's comparison-only RSS and runtime.
An empty `CUDA_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES=-1` prevents
CUDA preparation and automatic dispatch to an already cached CUDA backend.

With `legacy-rounded`, add `--audit-cpu-oracle` to read the inputs independently after device cleanup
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
geometry caching, or CPU prefilter/guard options. In the rounded convention,
optional `--diff-gds` uses device fracture and fails closed if the geometry
cannot be encoded at the diff GDS artifact's existing scale. In the rational
convention it is an integer preview; the JSONL retains the exact geometry.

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

For rational v2, check the [streamed records](#stream-vertices) against
`report.json`. For a full export, use `Filled Coverage` or `Source
Polygon Inventory` in `exact_diff.md` for the specific changes under review,
then look up their exact coordinates in `diff_vertices.jsonl`.

For rounded v1, start by reading only these sections of `exact_diff.md`:

1. `Comparator Evidence`
2. `Agent Minimal Read`
3. `Layer Summary`

Expand `Polygon Components` for exact changed coverage component bboxes, areas,
hashes, and sidecar ids. Expand `Input Polygon Inventory Delta` when source
polygon formation matters, such as split/merge/refracture or vertex-level input
changes. Read `diff_vertices.jsonl` only for the specific sidecar ids that need
full vertex detail.
