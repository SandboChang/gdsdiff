# GDSDiff Instructions

## Durable Command And Implementation

- Use `gdsdiff` as the durable general-purpose command for arbitrary
  before/after GDS comparisons.
- Durable comparator APIs, backends, native sources, report builders, schemas,
  and reusable workflow helpers belong under `src/gdsdiff/`.
- Root-level scripts may call the library, but must not become the canonical
  implementation.
- The earlier GPU-comparator command name is not the active entry point.

## Invocation

- During agent workflows, do not use console-script shims such as `gdsdiff` or
  `.venv/bin/gdsdiff`; they can point at stale virtual environments.
- Use the repo-local Python module entrypoint:
  - Windows 11 through WSL: `.venv_wsl/bin/python -m gdsdiff`
  - macOS: `.venv_mac/bin/python -m gdsdiff`
  - Native Linux: `.venv/bin/python -m gdsdiff`
- If the matching repo-local interpreter is missing or cannot import
  `gdsdiff`, report the environment problem before relying on comparison
  results.
- Do not install packages, repair shims, or create a new environment unless the
  user explicitly asks.

## Comparison Workflow

- Use `python -m gdsdiff inspect` on each input when top cells, layers, or DBU
  are unknown. Compare the intended files, top cells, layers, and grid. The
  command examples in [the user guide](../docs/gdsdiff.md) use module entrypoints;
  substitute the matching repo-local interpreter above.
- For a GPU-required comparison, pass `--backend cuda --require-gpu` (or
  the requested Metal backend). Use `--json-report report.json` for a
  summary; see below for detailed review. Check `status`, exactness, `backend.gpu_work_performed`,
  `backend.gpu_requirement_met`, and `exact_fallback.failures`. If the GPU
  attempt fails, report it even when the exact CPU evidence is usable.
- The normal CPU path is also the fallback on non-strict GPU resource failure.
  For a large layout, look for `exact_fallback.cpu_hierarchy.used` and check
  `skipped_records`, `residual_records`, `context_records`, and `worker`. A
  declined streamed proof can still be followed by exact GDSTK evidence. Do
  not use the production hierarchy result as an independent GPU audit. Normal
  CPU execution is resource-limited too; check `memory.cpu_comparison_worker`.
  Where the optional dense host sweep is available,
  `exact_fallback.cpu_streamed.used` identifies checked CPU replay, not
  independent audit evidence. Check its scratch high water separately from
  the worker's RSS and its private evidence store.
  A budget refusal is incomplete evidence, not permission to retry by
  flattening in an unprotected process.
- For a fully GPU-computed diff, pass `--backend cuda --require-gpu-diff`.
  Check `backend.gpu_diff_complete`, exactness, and
  `exact_fallback.cuda_resident`. This path cannot fall back to a CPU diff.
  For the default exact-rational convention, check mode
  `cuda-exact-rational`, schema v2, and the rational contact, topology, and
  download counters. Verify exact oriented coverage and allowance classes,
  not GDSTK's rounded vertex list; verify original integer source inventory
  and multiplicities separately. Fraction strings in `rings_dbu` are exact.
  Do not silently substitute the legacy convention, CPU, or a cached verdict.
  To reproduce an archived v1 result, explicitly select `--coverage-convention
  legacy-rounded`. The following sweep and replay diagnostics apply to that
  convention only.
  Check `swept_layers`, the orthogonal and diagonal group counts, and
  `sparse_decline` before inferring the coverage scope. If CUDA replays a
  declined proof, check band counts, the largest arena, and `replay_failure`
  separately from actual peaks. Y-separated replay keeps the source order
  and full-layer rounding convention; do not replace it with cropped input.
  A complete closed-band proof can resolve disjoint groups without replay.
  It retains unchanged polygons' scan levels and repeated levels caused by
  horizontal promotions. Ambiguous subgroup ordering may use a bounded
  device tape with a verified subsequence of the whole band's events.
  A combined projected submission may group several closed Y ranges;
  its decline does not combine those ranges in the fallback sweep.
  If any group remains unproved, the dense path keeps the entire band,
  including the other groups' scanbeams and intersection ordering.
  Source inventory spill is separate from spatial coverage admission.
  The indexed GPU arrangement works from exact contacts, not sampled
  pixels. Its work counters alone do not prove which coverage was used;
  verify the final groups and any rounded-band recovery.
  Use
  `--memory-budget-bytes` for a strict working-allocation limit. A rejected
  request is not an observed peak; distinguish the host/device ledgers from
  fresh-process RSS and fixed CUDA runtime usage.
  Put large final artifacts on a disk-backed output path. Linux private
  spills and CPU recovery reject RAM-backed temporary filesystems and use
  a disk-backed temp directory, or report that none is available.
  For dense jobs capture stderr progress in a fresh output directory. Compare
  per-stage peaks and the private inventory spill separately. On-disk bytes,
  local cell counts and the number of layers edited do not bound the expanded
  source-vertex multiset or the live shared sweep. Do not narrow layers, crop,
  replace the wafer by one instance, or add an audit to make a failing normal
  reproduction appear conclusive.
  For dense performance, distinguish active-edge traversal, contour joins,
  output classification, and serialization. A topology reservation is not
  the amount used. Independent Y bands may overlap in time; use the reported
  band wall time instead of adding overlapped task durations. Horizontal
  interval queries must keep the original join order. CUDA can reuse
  retired sweep-edge storage to index live contour rings during repair;
  it must retain the original directed-edge boundary predicate and may
  return to the linked-ring traversal at tighter budgets. Applying
  already-ordered crossings in parallel across strict X gaps must retain
  each part's subsequence from the shared rounded-Y sort and adjacency repair.
  Cooperative CUDA blocks can distribute these same parts across the
  device without changing their shared beam schedule or using a CPU diff.
  Its optional `--audit-cpu-oracle` rereads and packs one layer at a time after
  GPU cleanup. It uses the checked unsplit GDSTK sweep where needed and skips
  unchanged records or separates work only with an independent exact proof.
  Check `cpu_oracle_audit.reference_scope` and the separate worker RSS. The
  audited versions are 1.0.1 and 1.0.2; the `cuda-audit` extra selects 1.0.2. Check exact filled
  coverage and allowance parity separately from vertex representation; source
  inventory still requires complete vertex and multiplicity agreement. An
  audit mismatch invalidates the strict result instead of substituting CPU
  evidence. See [the MJ2J2 decision](../docs/gdsdiff_report.md#why-filled-coverage-is-separate-from-vertices)
  before changing the qualification criteria or coverage encoding.
- To verify that the CUDA source-polygon path resolved holes, check
  `exact_fallback.cuda_orthogonal_coverage.used`, `hole_kernel_count`,
  `hole_count`, and `unresolved_group_count`. A nonzero hole count there is
  device topology work, not a CPU correction. Check the policy record
  separately if the run uses bbox allowances. Do not infer a GPU-only diff
  from `--require-gpu` or from the hole-stage evidence.
- Check `exact_fallback.gdstk_boolean_diagnostics` when investigating a
  numerical warning. A verified recovery discarded the original output;
  it is not a failed comparison or evidence of malformed GDS. A failed
  attempt remains reportable even when independent CPU evidence is complete.
- To get an independent reference, rerun the same selection and allowances
  with `--backend cpu --evidence-engine gdstk-oracle`, without `--require-gpu`.
  `--audit-cpu-oracle` instead requests an independent read inside the GPU
  run, after device cleanup. On verified sparse edits with different record
  layouts, it derives candidate bounds independently and checks both coverage
  and inventory. Neither is the same as `gdstk` coverage computed from
  already-packed native buffers.

## Comparator Role And Report Semantics

- Treat the GDS comparator as a neutral evidence generator.
- It must report exact factual differences, not decide whether those
  differences are intended or unintended.
- Default user-facing evidence should use neutral statuses and directions such
  as `identical`, `differences-found`, `coverage_before_only`,
  `coverage_after_only`, `inventory_before_only`, and `inventory_after_only`.
- Avoid judgement labels such as expected/unexpected in default compact diff
  Markdown. Classification belongs to the agent's validation analysis, not to
  the comparator evidence itself.

## Exact-Diff Artifacts

- For strict CUDA exact-rational review, use [`--stream-vertices`](../docs/gdsdiff.md#stream-vertices)
  with `--json-report` and a fresh destination. Consume every row in one
  pass, without logging stdout or capturing it in memory. Check both row
  counts, the final report and process status before accepting any evidence.
  A failed consumer or incomplete stream cannot pass review. A summary
  alone cannot prove individual changes or supply missing inventory.
- Use `--output-dir` only for explicit full exports, verification requiring
  saved coordinates, legacy consumers and full-artifact benchmarks.
  `exact_diff.md` and `diff_vertices.jsonl` may each be very large.
- When checking CPU/GPU parity, compare all direction-, layer-, and
  datatype-specific filled boundaries and source inventory multiplicities,
  not just areas. An exact loop may start at a different vertex or run in
  reverse across engines. When conventions differ near off-grid crossings,
  verify the exact boundary against the original geometry, not a rounded
  vertex list. Do not assume equal hashes prove comparison correctness.
- Geometry validation that needs an output diff Markdown file should generate it
  through `gdsdiff`.
- Keep compact results including input locations and hashes, exact command,
  revision, backend, findings and replay instructions. Retain optional
  artifacts (of any type) or a run bundle of 10 MiB or more only after
  explicit approval. Never copy full successful runs to `.dump/`.
- Use fresh, private, disk-backed scratch under `.tmp/`. Release only
  files owned by this run after all verification and summary capture
  succeed. Preserve failures, unresolved investigations, user inputs and
  requested products. Existing files need inventory, recovery proof and
  separate permission for cleanup; never sweep by size or age.

## How To Read Exact-Diff Markdown

- Minimize LLM context by reading staged sections instead of blindly ingesting
  the whole file.
- For rational v2, start with the verdict, layer counts and exact areas in
  `report.json`. Use `Filled Coverage` and `Source Polygon Inventory` for
  targeted review, and the corresponding JSONL records for exact coordinates.
- For rounded v1, first read:
  - `Comparator Evidence`
  - `Agent Minimal Read`
  - `Agent Review Checklist`
  - `Layer Summary`
- Expand into `Polygon Components` only when every coverage component is needed,
  when a changed bbox is outside the intended feature region, or when
  direction/area evidence is too coarse to classify the component.
- Expand into `Input Polygon Inventory Delta` only when coverage is unchanged
  but polygon inventory changed, or when split/merge/refracture evidence is
  under review.

## Acceleration Rules

- `gdsdiff` should default to automatic GPU acceleration when available and CPU
  exact fallback when no suitable GPU backend is present.
- Do not make the fast geometry design CUDA-specific.
- Keep durable accelerator contracts backend-neutral so CUDA, Apple
  Silicon/Metal, and portable CPU/native implementations can share the same
  parser/intermediate representation boundary.
- Treat `gdstk` as the exact CPU oracle and behavior reference.
- Do not rely on `gdstk` flattening as the required fast-path engine when a
  custom native/GPU pipeline is needed.
- For GPU operations, release device memory at the end of each compare
  operation so repeated runs do not accumulate VRAM.
- Reports should include a cleanup timing or explicit cleanup failure field,
  such as `cuda_release_s` for the CUDA backend.
- Optional CPU audit work must run after GPU cleanup, not while retaining the
  GPU context.
- Treat GPU bounds as candidate hints. Before omitting a polygon from exact
  correction, prove the exterior record multiset and keep all touching
  same-layer context for every unmatched polygon. Never accept partial
  Boolean output after a numerical warning. Apply the same checked GDSTK
  boundary to full, windowed, sparse, and allowance Booleans.

## Performance Qualification

- Compare exact evidence before measuring speed. Keep input files, selection,
  policy, output artifacts, and cache conditions the same across variants.
  Warm up once and measure at least seven fresh CLI invocations for a CLI
  wall-time claim.
- For an absolute GPU wall-time target, qualify each input pair separately
  with `--full-wall-limit`. It includes artifact writes and process exit;
  never substitute a chip, a geometry-only timing, or an aggregate over
  multiple file pairs. Report host CPU time separately from wall time.
- Read the coverage mode separately from the backend name. The sparse
  CUDA/`gdstk` route performs real GPU record comparison but computes
  coverage on CPU. Use the [report timing guide](../docs/gdsdiff_report.md#read-timings)
  to avoid double-counting transfers or summing overlapping per-input stages.
- For a memory regression, measure fresh CLI processes, including CPU workers.
  Exercise the audit and CPU fallback separately from device-only execution;
  a native allocation ledger cannot explain all host RSS.
- Keep independent audit time and one-time backend preparation out of
  steady-state performance claims unless intentionally measuring them.

### Full-artifact qualification in private scratch

Use this example from the checkout root with the repo-local Python and
clean source. It runs a full-export self-consistency benchmark on two
local inputs; `--stream-vertices` would change the measured workload.
For an independent reference or further audits, complete them before
releasing scratch. An exception leaves the run directory intact.

```python
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

def digest(path):
    h = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

inputs = [Path("before.gds"), Path("after.gds")]
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
pins = {str(p): digest(p) for p in inputs}
Path(".tmp").mkdir(exist_ok=True)
scratch = Path(mkdtemp(dir=".tmp", prefix="qualify-"))
print("Scratch:", scratch)
case = scratch / "case.json"
case.write_text(json.dumps([*pins, "--backend", "cuda", "--require-gpu-diff",
                            "--output-dir", "replaced-by-qualifier"]))
subprocess.run([sys.executable, "benchmarks/gdsdiff/qualify_cuda_memory.py",
                str(case), "--output", str(scratch)], check=True)
if pins != {str(p): digest(p) for p in inputs}:
    raise RuntimeError("input changed")
record = json.loads((scratch / "qualification.json").read_text())
record.update(revision=revision, input_sha256=pins,
              report=json.loads((scratch / "candidate/report.json").read_text()))
summary = json.dumps(record, indent=2).encode()
if len(summary) >= 10 * 1024**2:
    raise RuntimeError("ask before retaining this bundle")
Path("results").mkdir(exist_ok=True)
with (Path("results") / (scratch.name + ".json")).open("xb") as out:
    out.write(summary)
shutil.rmtree(scratch)
```
