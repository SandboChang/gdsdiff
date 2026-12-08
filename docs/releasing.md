# Releasing

Releases use GitHub OIDC Trusted Publishing. Never add a PyPI API token to the
repository or an Actions secret.

## One-time setup

1. For a first publication, check project-name availability on both indexes;
   a pending publisher does not reserve a name. For `gdsdiff`, verify the
   existing publishers instead of creating pending publishers again.
2. Enable two-factor authentication on the separate PyPI and TestPyPI accounts
   and retain their recovery codes securely.
3. Create GitHub environments `testpypi` and `pypi`. Protect `pypi` with a
   required manual approval while allowing the repository owner to approve.
4. Configure pending Trusted Publishers with these exact values:

   - Owner: `SandboChang`
   - Repository: `gdsdiff`
   - Workflow: `release.yml`
   - Environment: `testpypi` on TestPyPI and `pypi` on PyPI

## Before tagging

- Confirm the version is unused on both package indexes and the intended
  commit is green in the hosted CPU matrix and packaging jobs. Update
  `pyproject.toml` and the source fallback in `src/gdsdiff/_version.py`, put
  the release notes under that version in `CHANGELOG.md`, and verify
  `uv lock --check`.
- Build and inspect the wheel and sdist and run strict Twine checks. Test
  the plain wheel outside the checkout with `scripts/installed_smoke.py`,
  with no toolchain in `PATH`. This includes a sparse edit in a million-instance
  array to verify that the installed CPU hierarchy path is used. Test the same
  wheel with the `cuda-audit` extra and `--cpu-audit` to exercise the independent
  oracle without CUDA.
- On an NVIDIA host with a CUDA toolchain, run the smoke script from a clean
  install of the wheel with the `cuda-audit` extra. Build the optional CUDA
  backend and require the device during the smoke test:

  ```bash
  uv pip install --python "$SMOKE_PYTHON" --index-url https://pypi.org/simple "${WHEEL}[cuda-audit]" jsonschema
  "$SMOKE_PYTHON" -m gdsdiff.cuda_setup --exact-diff
  "$SMOKE_PYTHON" "$CHECKOUT/scripts/installed_smoke.py" --cuda-exact
  ```

  Run outside the source checkout using absolute paths. The smoke test
  checks the default rational and explicit legacy conventions, including the
  ring, allowance clipping, and source inventory with and without an audit.
  It also checks an off-grid crossing. CUDA unavailability is a failure,
  not a skip.

## After publication is authorized

- The tag must match `pyproject.toml` exactly. `vX.Y.ZrcN` publishes to
  TestPyPI only; only `vX.Y.Z` can enter the production job. Never reuse a
  published version to replace files.
- The workflow builds once, records both SHA-256 hashes, and uploads to
  TestPyPI. It downloads both files, checks the hashes on the actual bytes,
  then installs the verified wheel in clean environments. Dependencies are
  resolved only from production PyPI; both base and audit-oracle smoke tests
  must pass.
- A stable tag then pauses at the protected `pypi` environment. Before
  approving, download the exact TestPyPI wheel, verify it against the build's
  `SHA256SUMS`, and repeat `--cuda-exact` on that wheel. A failed check means
  do not approve. The approved job publishes the same build files to PyPI,
  then creates the GitHub release.
