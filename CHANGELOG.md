# Changelog

## 0.6.0

- Add `--stream-vertices` for strict exact-rational CUDA comparisons on
  Linux and WSL. Pipe the same lossless v2 records to a reviewer and keep
  `--json-report` without generating expanded evidence files. Existing
  `--output-dir` exports, report formats and exit codes are unchanged.
- Report the imported source version when running a checkout, not the
  version of an unrelated wheel or an outdated editable installation.

## 0.5.0

- Make exact-rational geometry the default for `--require-gpu-diff`. CUDA
  computes both directional differences, holes, and allowance cuts without
  rounding off-grid crossings or falling back to a CPU comparison.
- Add v2 reports and expanded JSONL with exact fractional coverage rings.
  Source vertices and multiplicities are still reported separately. Use
  `--coverage-convention legacy-rounded` for the previous v1 report format
  and grid-rounded coverage. Ordinary CPU, Metal, and `--require-gpu`
  dispatch are unchanged.
- Bound comparison and artifact staging on both CPU and CUDA. Keep large
  evidence out of flattened Python objects, and fail closed when a complete
  comparison cannot fit the admitted workspace.
- Qualify the complete original MJ2J2 wafer on an RTX 4080. In seven fresh
  strict CUDA runs, the slowest comparison took 1.90 seconds and the slowest
  full command took 6.97 seconds, including the expanded artifacts. The same
  complete evidence passed a separate 512 MiB memory stress test.

## 0.4.0

- Compare large sparse layouts on CPU without flattening matching cells and
  arrays. The hierarchy-first path verifies full polygon vertices and
  multiplicities, then computes coverage with all touching same-layer
  geometry. It runs on CPU-only machines and after a non-strict GPU failure,
  including when a comparison does not fit in VRAM. Inputs that cannot use
  this proof fall back to the checked GDSTK reference.
- Reduce host memory for large GDSTK comparisons and the independent CPU audit
  by reading one layer at a time, packing vertices in batches, and bounding
  recovery workers where supported. The opt-in GPU audit still rereads the
  original files after device cleanup; it does not reuse the production CPU
  proof.
- When a strict CUDA local coverage proof is declined, replay the affected
  sweep in bounded batches where the geometry permits, without cropping
  polygons or changing the full-layer rounding convention. Strict mode still
  never substitutes CPU evidence.
- Report CPU hierarchy reuse, worker memory, and CUDA replay diagnostics.
  Existing exit codes and the distinction between coverage and source
  inventory are unchanged.

## 0.3.0

Strict CUDA comparisons (`--require-gpu-diff`) now stream the GDS hierarchy
instead of flattening both layouts in host memory. Previously, ingest could
use several times the input size in memory, and a sparse diagonal edit could
trigger a full-layer sweep whose scratch request exceeded available VRAM.

- Check complete polygon inventories by placed vertices and multiplicity.
  Reuse cell geometry only at verified matching placements, and keep all
  same-layer contacts needed for coverage, including unchanged polygons.
  Allowance regions still classify differences after coverage is computed.
- Compute certified diagonal changes locally on CUDA. When local coverage
  cannot be certified, retry only the affected layer. A failed or over-budget
  strict comparison returns exit 2 without a partial diff or CPU fallback.
- Add `--memory-budget-bytes` and extend strict
  `CompareConfig.memory_budget_bytes` to cap comparator-owned host and CUDA
  working allocations separately. Reports distinguish rejected requests from
  tracked peaks and process RSS.
- Verify exact filled equivalence in the optional CPU audit when diagonal
  geometry is represented by different fractures or hole bridges. Source
  inventory still requires exact vertices and multiplicity.

See the [command guide](docs/gdsdiff.md#backend-selection) and
[report guide](docs/gdsdiff_report.md#strict-memory). Regular `--require-gpu`,
CPU, and Metal comparisons keep their existing behavior.

## 0.2.0

- Add `--require-gpu-diff` and `CompareConfig(require_gpu_diff=True)` to
  require CUDA for source inventory, directional coverage including holes,
  and allowance classification. Unverified comparisons return exit 2
  without CPU fallback. Existing `--require-gpu` behavior is unchanged.
- In strict CUDA mode, the independent CPU audit checks exact filled coverage
  and allowance classification even when path splits or hole bridges differ.
  Source inventory still requires full vertex and multiplicity agreement.
  The audit supports GDSTK 1.0.1 and 1.0.2; `gdsdiff[cuda-audit]` selects 1.0.2.
- Speed up CUDA comparisons with parallel input preparation and verified
  sparse hole correction, even when polygon counts change. An independent
  CPU audit can check full coverage vertices and source inventory.
- Support unit-scale GDS references rotated by multiples of 90 degrees on
  CUDA and Metal.
- Keep GPU failures visible even when exact CPU fallback succeeds.
  `--require-gpu` returns exit 2 if no GPU comparison ran.
- Reject partial GDSTK Boolean output. Record verified recoveries in the
  report and keep failed recovery visible.
- Add `gdsdiff inspect` to list cells, layers, and stored records without
  flattening.
- Use `GDSDIFF_NATIVE_CACHE_DIR` for cache overrides; the old alias is no
  longer read.

## 0.1.0 - 2026-07-18

- Promote the independently verified `0.1.0rc1` package without behavior or
  dependency changes.
- Record successful OIDC Trusted Publishing, signed attestations, exact
  GitHub/TestPyPI artifact parity, clean indexed installation, and the complete
  Python 3.10/3.14 Ubuntu, macOS, and Windows release-candidate matrix.

## 0.1.0rc1 - 2026-07-17

- Extract `gdsdiff` as an independently installable package while
  preserving its comparator history and public behavior.
- Replaced executable pickle geometry caches with versioned JSON/NumPy caches.
- Added side-effect-free CUDA inspection, explicit preparation, stronger native
  cache identity/permissions, packaged-schema validation, and release workflows.
