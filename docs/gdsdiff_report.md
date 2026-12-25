# gdsdiff Report

Rounded comparison reports use `gdsdiff-report-v1`. Exact-rational
comparisons use `gdsdiff-report-v2`.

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
`commit_limit_bytes` on Windows, and measured RSS when available. On Linux,
`peak_address_space_bytes` measures virtual mappings, not physical RAM. When
macOS needs to account for startup reservations, the limit on additional
address space is also reported as `address_space_growth_limit_bytes`.
`index_accounted_bytes` is a working allocation estimate, not an RSS reading.
If the path is declined, check `decline_reason` and the final engine. A failed
GPU attempt may have an earlier, separate RAM peak before CPU fallback begins.
Large normal comparisons can also report `exact_fallback.cpu_streamed.used`
and engine `cpu-streamed-checked`. This is a checked host replay after GDSTK
normalization, not the independent audit. Its `peak_scratch_bytes` and
`largest_scratch_allocation_bytes` exclude geometry already packed by the
worker. `evidence_spill_peak_bytes` measures the private disk store, not RSS.

For `--require-gpu-diff`, check `backend.gpu_diff_complete` and
`exact_verification_complete`. Both must be true. The default is
[`cuda-exact-rational`](#exact-rational-coverage). Legacy-rounded mode
`cuda-exact-resident` also uses CUDA for source inventory, directional coverage
and policy without CPU fallback. Its `exact_fallback.cuda_resident` reports verified cell reuse,
inventory proof batches, `orthogonal_groups`, `diagonal_groups`, and the subset
`mixed_diagonal_groups` that retained context from both inputs.
`routed_inventory_records` counts occurrences sent to complete world-X
proof batches after one hierarchy walk. `indexed_contact_vertices` and
`boundary_graph_arcs` count work submitted to the GPU edge index and
endpoint graph, respectively. They include attempted work; check the
completed coverage groups and replay telemetry for the final path.
`projected_groups` counts independent rounded groups completed against
the original band schedule; `projected_declines` counts rejected attempts
to use a subgroup's local crossing order. A decline can be resolved by the
device's shared crossing tape; it does not by itself imply a replay or CPU
fallback.
During replay, `replay-paired-crossing-beams` counts part/beam pairs whose
disjoint adjacent swaps were verified in parallel. Those contacts still use
the shared rounded intersection order; the counter is not a whole-band proof.
`swept_layers`
counts layers evaluated with the general sweep convention. When replay is
needed, `replay_bands`, `replay_identical_bands`, `replay_largest_vertices`,
and `replay_largest_workspace` describe the admitted work. Bands are separated
by strict Y gaps; no record is cropped at a band boundary. A declined local
proof leaves unrelated certified groups in place when they lie outside the
replayed bands. `streamed_directions` counts dense directional sweeps that
recycle input edge slots as whole polygons leave the active Y range.
`replay_largest_edge_pool` and `replay_largest_topology_reservation` are
separate byte reservations; `replay_largest_topology_used` shows the
allocator bytes actually used by the contours, apart from unused reserve.
They are not process memory measurements.
The horizontal join index has separate admitted scratch. When there is
room, CUDA reuses retired input-edge storage for an index of the finished
contour rings, so successive joins do not repeatedly walk an entire ring
just to determine its bounds or ownership. These indexes do not change
the ordered joins or the directed-edge tests used for containment.
On supported CUDA devices, large streamed bands can dispatch strict
X-separated parts in cooperative blocks. They keep the common scanbeam
schedule and the same rounded-crossing order. The dense progress message
`replay-distributed-parts` identifies that schedule; otherwise the same
sweep can run in a single block.
`dense_parallel_bands` is the
largest wave of independent bands; `dense_band_wall_s` is the elapsed band
stage time and its individual task timings can overlap. These
sweeps count and emit from the same finished contours, even when the output
is larger than the initial estimate. They cannot publish a partial result. `coverage_batches` counts
emission launches. `policy_tasks` counts clipping jobs, and `policy_contained`
counts components classified directly by a containing allowance. Strict
failures get exit 2 and no exact geometry artifact references.

### Strict Memory

- `host_memory` and `device_memory` in `cuda_resident` describe separate
  working allocations. `limit_bytes` is the admitted cap; `planned_peak_bytes`
  can include a rejected request. `peak_live_bytes` is the maximum live
  tracked allocation sum, including CUDA library sort and scan scratch.
  `allocated_total_bytes` sums allocations over the run, not a peak.
  `largest_allocation_bytes` is the largest individual tracked allocation and
  `stage_peak_bytes` is peak live memory while each stage was active,
  including buffers retained from earlier stages. Do not sum these peaks.
  `inventory_spill_peak_bytes` measures private temporary disk including
  simultaneous merge runs, not RAM or the final artifacts. Equal bounding
  boxes and equal vertex counts are not identity proofs: a large ambiguous
  bucket uses external sorting and full-vertex device verification.
  `evidence_spill_peak_bytes` includes both inventory and completed
  coverage/policy/GDS packet spills.
- On Linux, private CUDA and CPU spill rejects tmpfs, ramfs, and hugetlbfs.
  Use a writable disk-backed `TMPDIR` if the system temporary directories
  do not provide one. Final artifacts use the requested output directory;
  use a disk-backed path there for large reports as well.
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
  `memory.cpu_comparison_worker` describes the enclosing worker for a normal
  CPU comparison or fallback. Nested reference calls can share its OS limit.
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

## Exact-Rational Coverage

`semantics.coverage_convention` is `exact-rational` in v2. `cuda-exact-rational`
uses an exact CUDA arrangement for both directions and allowance states.
`cpu-exact-rational` uses the same mathematical convention without CUDA.
For a strict device comparison, check `backend.gpu_diff_complete`,
`exact_verification_complete`, and `exact_fallback.mode`. A resource failure
never blends rounded and rational coverage, and an independent audit does
not substitute CPU output for the strict result.

For a grid-rounding witness, compare the square `[0,9] x [0,9]` with the
triangle `(1,1), (11,2), (1,10)`. The sloping edge crosses `x=9` at
`y=9/5`. Stock GDSTK at one DBU precision uses `y=2` there. The rational
partition retains the intersection on the original edge. The independent
slab test rejects the rounded partition for this example.

The [strict CUDA vertex stream](gdsdiff.md#stream-vertices) emits the same
records as `diff_vertices.jsonl`, coverage first, then source inventory.
No vertex file is staged: `vertex_sidecar_path` is null and `artifacts`
lists just the JSON report. Reconcile the respective row counts with
`coverage_component_count` and `inventory_delta_count`. Do not accept a
partial stream even if complete rows were read before the failure.

- Coverage rows use `rings_dbu`. The first ring is
  the counterclockwise exterior; later rings are clockwise holes. A vertex
  coordinate is a JSON integer or a reduced signed `numerator/denominator`
  string, with positive denominator. `bbox_dbu` rounds bounds outward to
  integers. `points_sha256` hashes the compact ASCII JSON of `rings_dbu`,
  without spaces or a trailing newline. Rows are expanded, including every
  occurrence of a translated component.
- Source inventory rows still use `vertices_dbu`: complete integer source
  sequences and multiplicities, not coverage outlines or raster pixels.
- Area fields use `{"twice_dbu2_terms":[["n","d"],...]}`. The first pair
  has denominator `1`. To recover DBU squared, sum `n/d` and divide by two.
  Keep the terms exact, including for zero tests. Coverage and allowance
  partitions may differ from stock GDSTK near off-grid crossings; matching
  rounded vertices is not an accuracy criterion there.
- An optional integer `diff.gds` rounds to nearest, ties away from zero.
  `exact_fallback.diff_gds_preview` identifies it as nonauthoritative and
  records collapsed rings. Use the JSONL for lossless review.
- `exact_fallback.cuda_resident.rational` separates exact contacts, deferred
  edge continuations, topology, downloads, and in-command translated reuse.
  A reused band requires full normalized input equality at a translation;
  allowances are evaluated at every site. It is not a cached prior verdict.
  `gpu_prepared_bands` counts bands decoded from resident raw coordinates on
  CUDA. `inventory_reference_rows` still count expanded source records; each
  reference keeps access to an immutable copy of the original vertex bytes.
  When `pooled_device_peak_bytes` is nonzero, it measures reserved backing
  pages in the private CUDA allocation pool, included in the device high
  water. Per-stage allocation counters remain logical allocation counts.
  When requested and passed, `exact_fallback.independent_cpu_audit` records the
  separate small-scene check (`rational_cpu_audit_s`).

## Read Timings

- `native_parse_s`: wall time to prepare both inputs. For strict streaming it
  measures initial hierarchy indexing; transforms and batch delivery appear
  in the CUDA input stage. In other modes, per-input native stage timings
  can overlap; do not add them together.
- `cuda_complete_evidence_s`: non-overlapping wall time from entering strict
  input preparation through complete native inventory, coverage, and
  allowance packets. Includes device setup and transfers; excludes optional
  independent audit and final report formatting.
- `rational_coverage_render_s` and `rational_inventory_render_s` measure
  expanded coverage and source record output after native comparison. Both are
  included in `markdown_format_s` and in full process wall time. Stream
  timings include waiting for the reader and are not full-export timings.
- `rational_artifact_publish_s` measures moving completed staged artifacts
  into place. A filesystem may take longer to replace existing large files
  than to publish into a fresh output directory. This is also inside
  `markdown_format_s` and the full process wall time.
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
- Strict CUDA can serialize completed evidence on the host in bounded
  batches. Host CPU time and `markdown_format_s` therefore do not establish
  CPU Boolean work. Use `gpu_diff_complete` and the reported evidence mode
  to identify a fully device-computed diff, and keep artifact writing in
  any full-command latency measurement.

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
Classification can split coverage into new fragments. For rational evidence,
the union of both allowance classes gives the unclassified directional
coverage.

For a rational v2 report, start with the counts, layers, exact areas and
backend status in `report.json`. Consult `Filled Coverage` or `Source Polygon
Inventory` in `exact_diff.md` only for a component or record under review.
Read the corresponding JSONL record for exact coordinates.

For a legacy v1 report, use the following staged Markdown read protocol:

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
