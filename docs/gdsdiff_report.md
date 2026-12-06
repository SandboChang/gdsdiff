# gdsdiff Report

Reports use schema `gdsdiff-report-v1`.

Important top-level fields:

- `status`: comparator/policy status. Default neutral `gdsdiff` statuses are
  `identical`, `differences-found`, `unsupported-input`,
  `incomplete-evidence`, and `internal-mismatch`; policy-aware flows can also
  report `equivalent`, `expected-differences-only`, `unexpected-differences`,
  `unresolved`, `invalid-input`, `backend-error`, or `artifact-error`.
- `exit_code_category`: the expected process exit code category, `0`, `1`, or
  `2`.
- `exact_verification_complete`: true only when exact verification reached a
  complete verdict.
- `old_input` and `new_input`: source GDS metadata and extraction stats.
- `semantics`: grid, layer, backend, path, and failure-policy settings.
- `selection`: selected top cells and layers.
- `backend`: requested and selected backends, discovered capabilities, and
  whether device work was performed.
- `prefilter`: broad-phase candidate-tile summary.
- `exact_fallback`: coverage method, failures, and CPU fallback or audit details.
- `layers`: per-layer geometry evidence.
- `allowed_policy`: applied expected-difference policy.
- `unexpected_summary`: expected and unexpected total areas.
- `timings`: extraction, exact, and total timings.
- `artifacts`: emitted JSON, diff GDS, Markdown, or workflow artifact paths.

## Check Exactness And GPU Use

Check `exact_verification_complete` together with `status` and
`exit_code_category`. A CPU-only fallback does not satisfy
`--require-gpu`; use `backend.gpu_work_performed` and
`backend.gpu_requirement_met`, not availability alone. The failure stage and
reason appear in `exact_fallback.failures`; `cpu_evidence_status` can record
the CPU verdict when the requested GPU run failed. This is fallback evidence,
not an audit of the failed attempt.

For the production CPU hierarchy path, check `exact_fallback.cpu_hierarchy.used`
and the selected engine `cpu-hierarchy`. `paired_cells` counts paired definitions
at proved equal placements. `skipped_records` counts equal occurrences across
both inputs that were not expanded. `residual_records` counts the remaining
occurrences, while `residual_visits` counts actual record materializations in
the exact disk-backed proof, which can keep zero-pitch repetitions symbolic.
`changed_records` is the complete inventory delta, and `context_records` and
`context_vertices` describe the geometry retained for coverage. `worker`
contains the enforced `address_space_limit_bytes` on Linux/macOS or
`commit_limit_bytes` on Windows, and measured RSS when available. When
macOS needs to account for startup reservations, the limit on additional
address space is also reported as `address_space_growth_limit_bytes`.
`index_accounted_bytes` is a working allocation estimate, not an RSS reading.
If the path is declined, check `decline_reason` and the final engine. A failed
GPU attempt may have an earlier, separate RAM peak before CPU fallback begins.

For `--require-gpu-diff`, check `backend.gpu_diff_complete` and
`exact_verification_complete`. Both must be true. Mode `cuda-exact-resident`
uses device inventory, context proof, directional coverage and policy without
CPU fallback. `exact_fallback.cuda_resident` reports verified cell reuse,
inventory proof batches, `orthogonal_groups`, `diagonal_groups`, and the subset
`mixed_diagonal_groups` that retained context from both inputs. `swept_layers`
counts layers evaluated with the general sweep convention. When replay is
needed, `replay_bands`, `replay_identical_bands`, `replay_largest_vertices`,
and `replay_largest_workspace` describe the admitted work. Bands are separated
by strict Y gaps; no record is cropped at a band boundary. A declined local
proof leaves unrelated certified groups in place when they lie outside the
replayed bands. It cannot publish a partial result. `coverage_batches` counts
emission launches. `policy_tasks` counts clipping jobs, and `policy_contained`
counts components classified directly by a containing allowance. Strict
failures get exit 2 and no exact geometry artifact references.

### Strict Memory

- `host_memory` and `device_memory` in `cuda_resident` describe separate
  working allocations. `limit_bytes` is the admitted cap; `planned_peak_bytes`
  can include a rejected request. `peak_live_bytes` is the maximum live
  tracked allocation sum, including CUDA library sort and scan scratch.
  `allocated_total_bytes` sums allocations over the run, not a peak.
- `rejected_bytes` is a request, not an allocation or RSS measurement.
  Numeric `rejected_stage` values identify input (1), inventory (2), context (3),
  coverage (4), policy (5), fracture (6), and download (7).
  Host admission for Python evidence is separately planned, not CUDA
  allocation telemetry. The compatibility normalizer reserves for GDSTK
  cell-local allocations that its native ledger cannot measure.
- `sparse_declined_groups` and `sparse_fractional_groups` count group
  diagnostics observed before recovery. `sparse_witness` describes a
  representative declined group; `replay_failure` identifies a terminal
  replay job when one was selected. Scope bounds are integer DBU.
- `memory.host_peak_rss_bytes` is process RSS through report creation where
  supported, including fixed runtime costs and earlier work in the same
  process. A separate audit worker's memory limit and observed RSS are
  in `memory.cpu_audit_worker`. For RSS through exit use a fresh CLI process
  and capture the no-GDS runtime separately. Fixed driver and sampled board usage are not part
  of the comparator-owned CUDA allocation peak.
- On the large CPU reference path, `exact_fallback.exact_component_backend`
  describes the reference scope and `reference_worker` records the worker when
  started there. A worker started for CPU fallback is reported separately under
  `exact_fallback.cpu_recovery_worker`. A separate legacy CUDA audit reports its
  worker under `exact_fallback.cpu_oracle_audit_worker`. Per-process peaks are
  not additive; to measure concurrent RAM, sample the process tree.
- `cleanup_status=0` and `device_memory.live_bytes=0` indicate released
  comparator buffers. `cuda_release_s` reports completion of cleanup;
  a strict failure still records its cleanup status.

`exact_fallback.mode` tells you where coverage came from. In
`gpu-polygon-cuda-orthogonal-source-coverage`, CUDA resolves both directional
boundaries, signed contours, and holes. `exact_fallback.cuda_orthogonal_coverage`
records whether the result was used, the exterior multiset proof backend,
batch and group counts, contours, holes, and reasons for any rejected groups.
`exact_fallback.cuda_orthogonal_policy.used` tells you whether CUDA allowance
classification supplied the final mask results when allowances were requested.
`exact_fallback.surplus_bbox_grouping` and `cuda_orthogonal_coverage.bbox_grouping`
distinguish CUDA grouping tasks from host fallback. These are stage-specific
claims, not a guarantee that everything ran on GPU.

In
`gpu-polygon-cuda-record-delta-sparse-gdstk`, CUDA compares source polygons
and `gdstk` computes exact coverage. This is not a CPU-only fallback.
`exact_fallback.sparse_coverage.coverage_scope` distinguishes the aligned
shortcut from `full-layout-verified-context-reduction`. The latter reports
the exterior record proof, retained polygon counts, and the counts of
partitioned directions and reflected components. Recovery requires exact loop
agreement; a declined reduction is not itself a failed GPU stage.

`exact_fallback.gdstk_boolean_diagnostics` is present when a comparison
encounters a GDSTK numerical diagnostic. Each entry identifies the stage,
layer, datatype, Boolean operation, and message. `count` counts occurrences
of the recorded message, not polygons; a single failed attempt can log
several native messages. `outcome: "verified-recovery"` identifies an attempt
whose output was discarded and replaced by evidence verified within that
stage. `recovery` names that method. A failed attempt has `outcome: "failed"`
and `recovery: null`. Check the final status and `exact_verification_complete`
separately: the independent CPU oracle can complete even when the earlier
local recovery failed. The CLI keeps those failures visible on stderr.

For the verified-context route, `cpu_oracle_audit.coverage_match` and
`cpu_oracle_audit.inventory_match` report the two independent checks.
`internal-mismatch` is an audit failure, even when verified CPU coverage is
available. Unverified native inventory is withheld.

## Why Filled Coverage Is Separate From Vertices

Source inventory answers which normalized records changed. It keeps complete
vertex sequences and multiplicities. Coverage answers where the layout became
filled or empty. A Boolean engine can split a filled region into several paths
or attach a hole by traversing a bridge in both directions without changing
coverage. Those choices can change component counts, IDs and sidecar vertices;
they do not change what is filled. The sidecar still stores every vertex of the
chosen representation, including the bridge.

We chose this distinction during MJ2J2 qualification. The archived A-to-B and
B-to-C results each contained 2,943 components; the unreduced GDSTK 1.0.1
sweep emitted 2,997 and 4,435, respectively. The full-layer sweep processes
joins in a different order from bounded contexts. Exact integer coverage XOR
in every window was zero, including the band around every hole. The checked
CUDA context path preserves the archived representation. Matching the raw
GDSTK vertex list instead would change the evidence without improving the diff.

The strict CPU audit checks `coverage_match` by layer and direction and
`policy_match` by layer, direction, and classification. Equal total area is
not enough. `coverage_vertices_match` and `policy_vertices_match` retain the
representation comparison, and `inventory_vertices_match` remains required.
`cpu_oracle_audit.engine` includes the installed qualified GDSTK version,
for example `gdstk-1.0.2-unsplit-checked`. The `winding-certified` and
`partition-checked` engine suffixes identify audits that also used a bounded
reference proof. `cpu_oracle_audit.reference_scope` counts `identical_record_layers`,
`winding_certified_layers`, `partition_exact_layers`, and `unsplit_layers`.
The winding certificate compares directional fill against the original retained
source, not against the GPU output. It rejects overlapping output fragments and
does not permit a fractional change just because two rounded sweeps agree.
If vertices differ, equivalence must still be proved by exact winding. The
nonorthogonal check splits rational slabs at segment crossings, without
resnapping. If equivalence cannot be proved, the audit fails.

## Read Timings

- `native_parse_s`: wall time to prepare both inputs. For strict streaming it
  measures initial hierarchy indexing; transforms and batch delivery appear
  in the CUDA input stage. In other modes, per-input native stage timings
  can overlap; do not add them together.
- `gpu_source_record_delta_s`: wall time for record comparison, including
  host packing and transfers. `h2d_upload_s` is already inside it on this
  route; CUDA event times are not process wall time.
- `native_sparse_coverage_s`: time spent trying the sparse `gdstk` route,
  including declines. Use the mode to check whether its result was used.
- `native_sparse_proof_s` and `native_sparse_boolean_s`: proof (including
  retained inventory) and coverage on the verified-context route. Both are
  already included in `native_sparse_coverage_s`.
- `layer_summary_s`, `policy_classification_s`, `polygon_inventory_delta_s`,
  and `markdown_format_s`: host work after extraction, including the full
  vertex sidecar in the Markdown timing.
- `cuda_orthogonal_coverage_s` includes host packing, grouping, result
  assembly, and the device run. `cuda_orthogonal_policy_s` covers the device
  allowance attempt, separately from the host policy timing. The coverage
  and policy records report arrangement, trace, and hole CUDA event times
  and explicit stage kernel launches. These scoped kernel counts are not
  included in `backend.cuda_kernel_count`; library sort launches are not
  counted as explicit stage kernels.
- For `cuda-exact-resident`, the `cuda_input_s`, `cuda_inventory_s`,
  `cuda_context_s`, `cuda_coverage_s`, `cuda_policy_s`, `cuda_gds_s`, and
  `cuda_download_s` values separate the resident stages. The transfer stage
  downloads finished evidence, not intermediate polygon context.
- `cpu_oracle_audit_s` is separate from GPU work; `cuda_release_s` or
  `metal_release_s` reports device cleanup. Measure CLI wall time externally
  to include startup, JSON report writing, and process teardown.

## Review Geometry

Layer entries include:

- `layer`, `datatype`
- `present_old`, `present_new`
- `polygon_count_old`, `polygon_count_new`
- `candidate_tile_count`, `exact_window_count`
- `xor_area_dbu2`
- `old_minus_new_area_dbu2`
- `new_minus_old_area_dbu2`
- `expected_area_dbu2`
- `unexpected_area_dbu2`
- `components`

Component entries include direction, bbox, exact area, and classification. Use
component bboxes and areas for local review; total layer area alone is only
triage.

In `diff_vertices.jsonl`, check coverage separately from the source-polygon
inventory, including multiplicity. The sidecar is authoritative for vertices.
Different exact engines may start a loop at another vertex or reverse it;
that can change a vertex hash without changing any geometry. When comparing
engines, compare full vertex sequences modulo cyclic rotation or reversal,
grouped by direction, layer, and datatype. Do not treat matching areas alone
as proof of equal geometry or discard meaningful vertices.

For vertex parity, use the same allowed-region settings in both runs.
Classification can split coverage into new fragments. The unclassified
sidecar is the best reference for the underlying directional coverage.

Exact diff Markdown files are intended for staged LLM review, not linear
full-file reading. The default read protocol for agents is:

1. Read only `Comparator Evidence`, `Agent Minimal Read`, `Agent Review Checklist`,
   and `Layer Summary`.
   These sections are the minimum factual digest: verdict, exactness, total
   coverage area, inventory-change count, affected layers, union bboxes, and
   the largest changed coverage components.
2. Read `Polygon Components` only when the digest shows coverage changed and
   the agent needs every component bbox, area, direction, hash, and vertex
   preview.
3. Read `Input Polygon Inventory Delta` only when exact coverage area is zero
   but `polygon_inventory_delta_count` is nonzero, or when split, merge,
   fracture, or vertex-order changes are specifically under review.
4. Do not ingest full Markdown files blindly. If the digest is enough to judge
   intent, stop there and cite the sections used.

Workflow wrapper reports use a separate `result.json` around the comparator
report. It records one CI/agent verdict, artifact paths, rebuild command
result, archived backup path, optional assembly profile results, and any error.
