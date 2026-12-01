import hashlib
import json
from urllib.error import HTTPError

import pytest

from scripts import verify_release


@pytest.mark.parametrize(("tag", "version", "channel"), (
    ("v0.2.0", "0.2.0", "stable"),
    ("v0.2.0rc1", "0.2.0rc1", "testpypi"),
))
def test_release_channel_only_enables_production_for_stable_tags(tag, version, channel):
    assert verify_release.release_channel(tag, version) == channel


@pytest.mark.parametrize("version", ("0.2.0a1", "0.2.0b1", "0.2.0.dev1", "0.2.0+test", "00.2.0"))
def test_release_rejects_other_tag_shapes(version):
    with pytest.raises(ValueError, match="vX.Y.Z"):
        verify_release.release_channel(f"v{version}", version)


def test_release_rejects_tag_metadata_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        verify_release.release_channel("v0.2.0", "0.2.1")


@pytest.fixture
def staged(tmp_path):
    data = {"gdsdiff-0.2.0-py3-none-any.whl": b"wheel", "gdsdiff-0.2.0.tar.gz": b"sdist"}
    files = []
    manifest = tmp_path / "SHA256SUMS"
    with manifest.open("w", encoding="ascii") as stream:
        for name, payload in data.items():
            digest = hashlib.sha256(payload).hexdigest()
            stream.write(f"{digest}  {name}\n")
            files.append({"filename": name, "digests": {"sha256": digest},
                          "url": f"https://test-files.pythonhosted.org/packages/ab/{name}"})
    return manifest, data, files, tmp_path / "verified"


def _metadata(files):
    return json.dumps({"info": {"name": "gdsdiff", "version": "0.2.0"}, "urls": files}).encode()


def test_release_waits_for_both_files_and_verifies_actual_downloads(monkeypatch, staged):
    manifest, data, files, output = staged
    published = iter((files[:1], files))
    delays = []

    def read_url(url):
        if url == "https://test.pypi.org/pypi/gdsdiff/0.2.0/json":
            assert not output.exists()
            return _metadata(next(published))
        return data[url.rsplit("/", 1)[-1]]

    monkeypatch.setattr(verify_release, "_read_url", read_url)
    monkeypatch.setattr(verify_release, "sleep", delays.append)
    verify_release.verify_testpypi("0.2.0", manifest, output)
    assert delays == [10]
    assert {path.name: path.read_bytes() for path in output.iterdir()} == data


@pytest.mark.parametrize("fault", ("metadata", "download", "host"))
def test_release_stops_before_install_when_testpypi_bytes_are_not_verified(monkeypatch, staged, fault):
    manifest, data, files, output = staged
    if fault == "metadata":
        files[1]["digests"]["sha256"] = "00" * 32
    elif fault == "host":
        files[1]["url"] = files[1]["url"].replace("test-files.pythonhosted.org", "files.pythonhosted.org")
    else:
        data[files[1]["filename"]] = b"corrupt sdist"

    def read_url(url):
        if url.endswith("/json"):
            return _metadata(files)
        return data[url.rsplit("/", 1)[-1]]

    monkeypatch.setattr(verify_release, "_read_url", read_url)
    with pytest.raises(ValueError, match="SHA-256|download URL"):
        verify_release.verify_testpypi("0.2.0", manifest, output)
    assert not output.exists()


def test_release_requires_a_build_digest_for_both_artifacts(monkeypatch, staged):
    manifest, _, _, output = staged
    manifest.write_text(manifest.read_text().splitlines()[0] + "\n", encoding="ascii")

    def forbidden(url):
        pytest.fail(f"queried TestPyPI without the complete build manifest: {url}")

    monkeypatch.setattr(verify_release, "_read_url", forbidden)
    with pytest.raises(ValueError, match="exactly the release wheel and sdist"):
        verify_release.verify_testpypi("0.2.0", manifest, output)
    assert not output.exists()


def test_release_bounds_index_retries(monkeypatch, staged):
    manifest, _, _, output = staged
    delays = []

    def read_url(url):
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(verify_release, "_read_url", read_url)
    monkeypatch.setattr(verify_release, "sleep", delays.append)
    with pytest.raises(ValueError, match="could not retrieve"):
        verify_release.verify_testpypi("0.2.0", manifest, output)
    assert delays == [10, 20, 30, 40, 50] and not output.exists()
