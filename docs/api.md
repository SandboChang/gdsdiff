# Public Python API

The root `gdsdiff` namespace is the supported import surface. Important
contracts include:

- `CompareConfig`, `compare_gds_files`, and `compare_gds_paths` for complete
  comparisons.
- `extract_gds_polygons`, `ExtractionResult`, `PolygonBuffer`, and `LayerTable`
  for shared, zero-copy downstream geometry processing.
- `LayerSpec`, `parse_layer_selector`, `AllowedRegion`,
  `parse_allowed_region`, and `parse_allowed_whole_layer` for stable selection
  and policy parsing.
- `read_gds_metadata` and `GdsMetadata` for GDS unit/precision metadata.
- `inventory_gds` and `GdsInventory` for the selected cell's reachable geometry
  layers and stored record counts without expanding placements. Labels are
  counted but do not add geometry layers.
- `discover_native_capabilities` and `backend_diagnostics` for CPU-safe runtime
  capability inspection.

Deep modules remain importable for advanced use, but downstream packages
should prefer these root exports. `gdsdiff.__version__` comes from the installed
wheel's own metadata or the source version when running a checkout. Reports
use the same version.

## Compare and verify

```python
from gdsdiff import CompareConfig, compare_gds_files

result = compare_gds_files(
    CompareConfig(
        "before.gds", "after.gds",
        top="TOP", layers="all",
        backend="cuda", evidence_engine="gpu-polygon", require_gpu=True,
    ),
    json_report_path="comparison/report.json",
    exact_diff_markdown_path="comparison/exact_diff.md",
)
print(result.status, result.exit_code, result.report.backend["gpu_work_performed"])
```

`exact_diff_markdown_path` also writes the full-vertex JSONL sidecar.
Use `require_gpu_diff=True` with `backend="cuda"` or `"auto"` to require the
comparison itself to stay on CUDA after input normalization. Unlike
`require_gpu=True`, it does not allow CPU geometry fallback; check
`result.report.backend["gpu_diff_complete"]`. For an independent audit of
legacy-rounded CUDA evidence, install `gdsdiff[cuda-audit]` or use an
already qualified GDSTK version (1.0.1 or 1.0.2). Rational CUDA audits use a
separate exact check limited to small scenes.

Strict CUDA defaults to order-independent `exact-rational` coverage.
`CompareConfig(..., coverage_convention="exact-rational")` selects it
explicitly, including for CPU comparisons. It uses `RationalExactResult` and
`RationalPolicyResult`. Each `RationalComponent` has an exterior and zero or
more holes in `rings`, with Python integers or `fractions.Fraction` DBU
coordinates. The union of each direction's components gives its complete
filled difference; components may be subdivided at an allowance boundary.
The report uses `RationalArea` terms rather than rounded area strings. Use
the CLI artifacts when the complete Python geometry cannot fit the admitted
host budget. `CoverageConvention.LEGACY_ROUNDED` keeps the old result types.

In strict mode, `CompareConfig(..., memory_budget_bytes=limit)` bounds live
comparator-owned host and CUDA allocations separately. Host admission includes
materializing the API's full geometry result. The optional CPU audit and fixed
process/driver costs are outside this allocation budget. Check
`exact_fallback.cuda_resident` for allocation and cleanup evidence.

Use `backend="cpu", evidence_engine="gdstk-oracle"` without `require_gpu` for
an independent CPU reference. Pass `audit_cpu_oracle=True` to
`compare_gds_files` to request a separate read of both inputs after GPU
cleanup. That audit is different from the normal sparse route that runs exact
`gdstk` coverage on native buffers while CUDA compares source records.
When the sparse route verifies different record layouts, the audit compares
coverage and source inventory separately. It does not reuse the GPU's list
of candidate changes.

Use `result.report.to_json_dict()` for schema-validated evidence. A GPU
requirement failure or audit mismatch can return exit 2 even if verified CPU
coverage is available. See the [report guide](gdsdiff_report.md) for provenance,
timings, and artifact comparison.

For a terminal GDSTK Boolean failure, `compare_gds_files` returns
`incomplete-evidence` with no verified geometry artifacts. Compare helpers
that operate below the report layer, such as `run_full_exact_oracle`, still
raise when they cannot produce checked evidence. A serial comparison can
capture recognized native diagnostics for the report; in threaded calls the
native stream remains untouched and the same Boolean checks still apply.
