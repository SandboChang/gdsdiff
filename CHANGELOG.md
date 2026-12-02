# Changelog

## Unreleased

- Stream strict CUDA input from the hierarchy instead of flattening both
  layouts. Keep certified diagonal changes local, including closed matched
  contacts, without replacing strict coverage with a CPU result.
- Add `--memory-budget-bytes` for strict CUDA comparisons and report planned,
  allocated, rejected, and peak working memory separately for host and device.
- Check exact nonorthogonal filled equivalence when a CPU audit uses different
  fractures or hole bridges.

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
