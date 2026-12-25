# gdsdiff

`gdsdiff` compares the geometry and hierarchy of two GDSII layouts and emits
neutral, machine-readable evidence. The CLI automatically uses a prepared CUDA
or Metal backend when available and otherwise compares on CPU. For large sparse
changes, the CPU path skips matching hierarchy without flattening it. GDSTK
provides the general CPU reference and the optional independent GPU audit.

The package is usable on CPU-only machines. CUDA, Metal, CMake, and compiler
toolchains are runtime capabilities, not mandatory Python dependencies.

## Install

```bash
python -m pip install gdsdiff
```

## Command line

```bash
python -m gdsdiff before.gds after.gds --json-report report.json
```

`--json-report` saves the verdict without detailed files. When you need
every coordinate, `--output-dir comparison` writes `report.json`,
`exact_diff.md`, and the lossless `diff_vertices.jsonl` sidecar. The latter
two can be several GiB. Coverage and source-polygon inventory are
separate, so a split or merge can be reported even if coverage is unchanged.
The default neutral comparison returns `0` for identical evidence, `1` for
differences to review, and `2` when the requested comparison cannot be verified.

To check a single file's units, cells, and geometry layers before comparing:

```bash
python -m gdsdiff inspect layout.gds
python -m gdsdiff inspect layout.gds --top TOP --json
```

Inspection counts stored records without expanding reference arrays. Use `--top`
when the file has more than one top-level cell.

## GPU acceleration

CUDA on Linux or WSL requires an NVIDIA GPU, a compatible driver, the CUDA
toolkit (`nvcc`), and a host compiler. Metal on Apple Silicon requires the
Xcode command-line tools. Installing or importing `gdsdiff` does not compile
either backend.

Prepare the CUDA backend once, then run an exact GPU diff:

```bash
python -m gdsdiff.cuda_setup --exact-diff
python -m gdsdiff before.gds after.gds \
  --backend cuda --require-gpu-diff --json-report report.json
```

`--require-gpu-diff` computes coverage (including holes), source-polygon
inventory, and allowance clipping on CUDA using exact rational coverage.
Use `--coverage-convention legacy-rounded` to reproduce the old grid-rounded
representation. Input preparation and report writing
stay on the host. A completed GPU diff sets `backend.gpu_diff_complete` to `true`
in `report.json`. If CUDA cannot complete the comparison, the command exits `2`
instead of falling back to a CPU diff.

For per-component review, [stream the vertex records][stream] to a pipe
with `--stream-vertices`. This preserves the exact coordinates and source
multiplicities without staging Markdown or a vertex file.

Use `--backend cuda --require-gpu` when GPU work is required but CPU coverage or
correction is acceptable. The [backend guide][backends] covers supported inputs
and optional independent CPU verification.

## Python API

```python
from gdsdiff import CompareConfig, compare_gds_files

result = compare_gds_files(
    CompareConfig("before.gds", "after.gds", backend="cpu")
)
print(result.status, result.exit_code)
```

Polygon extraction is public so downstream tools such as `ebeamtime` can share
the same zero-copy `PolygonBuffer` representation:

```python
from gdsdiff import extract_gds_polygons

extraction = extract_gds_polygons("layout.gds", layers="1:0,2:0")
print(extraction.buffer.polygon_count)
```

See the [command guide][commands], [Python API][api], [report guide][reports],
[changelog][changelog], and [agent instructions][agents].

## Development

For local development from this checkout, use the `uv` version pinned in
`pyproject.toml`. On WSL:

```bash
UV_PROJECT_ENVIRONMENT=.venv_wsl UV_LINK_MODE=copy uv sync --locked --no-dev
UV_PROJECT_ENVIRONMENT=.venv_wsl_test UV_LINK_MODE=copy uv sync --locked --extra dev
TMPDIR=/tmp .venv_wsl_test/bin/python -m pytest
```

On WSL, `.venv_wsl` is the clean runtime environment and `.venv_wsl_test` owns
all test tooling. On native Linux, run `uv sync --locked --extra dev` and
`.venv/bin/python -m pytest`. On macOS, set `UV_PROJECT_ENVIRONMENT=.venv_mac`
for the sync and run tests with `.venv_mac/bin/python -m pytest`.

## License

GPL-3.0-only. See `LICENSE`.

[commands]: https://github.com/SandboChang/gdsdiff/blob/main/docs/gdsdiff.md
[stream]: https://github.com/SandboChang/gdsdiff/blob/main/docs/gdsdiff.md#stream-vertices
[backends]: https://github.com/SandboChang/gdsdiff/blob/main/docs/gdsdiff.md#backend-selection
[api]: https://github.com/SandboChang/gdsdiff/blob/main/docs/api.md
[reports]: https://github.com/SandboChang/gdsdiff/blob/main/docs/gdsdiff_report.md
[changelog]: https://github.com/SandboChang/gdsdiff/blob/main/CHANGELOG.md
[agents]: https://github.com/SandboChang/gdsdiff/blob/main/agents/gdsdiff.md
