"""Classify release tags and verify published TestPyPI bytes before approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen


_NUMBER = r"(?:0|[1-9][0-9]*)"
_VERSION = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}(?P<candidate>rc{_NUMBER})?")
_PROJECT = "gdsdiff"


class _PendingRelease(RuntimeError):
    pass


def release_channel(tag: str, version: str) -> str:
    if tag != f"v{version}":
        raise ValueError(f"tag {tag!r} does not match package version {version!r}")
    match = _VERSION.fullmatch(version)
    if match is None:
        raise ValueError("release tags must be vX.Y.Z or vX.Y.ZrcN")
    return "testpypi" if match["candidate"] else "stable"


def _read_manifest(path: Path, version: str) -> dict[str, str]:
    names = {f"{_PROJECT}-{version}-py3-none-any.whl", f"{_PROJECT}-{version}.tar.gz"}
    digests: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        digest, name = line.split(maxsplit=1)
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None or name not in names or name in digests:
            raise ValueError(f"invalid SHA-256 manifest entry for {name!r}")
        digests[name] = digest
    if digests.keys() != names:
        raise ValueError("SHA-256 manifest must contain exactly the release wheel and sdist")
    return digests


def _read_url(url: str) -> bytes:
    with urlopen(url, timeout=20) as response:
        return response.read()


def _testpypi_urls(version: str, digests: dict[str, str]) -> dict[str, str]:
    metadata = json.loads(_read_url(f"https://test.pypi.org/pypi/{_PROJECT}/{version}/json"))
    if (metadata["info"]["name"], metadata["info"]["version"]) != (_PROJECT, version):
        raise ValueError(f"TestPyPI metadata does not describe {_PROJECT} {version}")
    urls: dict[str, str] = {}
    for item in metadata["urls"]:
        name = item["filename"]
        if name not in digests or name in urls or item["digests"]["sha256"] != digests[name]:
            raise ValueError(f"unexpected file or SHA-256 in TestPyPI metadata: {name}")
        url = item["url"]
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "test-files.pythonhosted.org" or Path(parsed.path).name != name:
            raise ValueError(f"unexpected TestPyPI download URL for {name}")
        urls[name] = url
    if urls.keys() != digests.keys():
        raise _PendingRelease(f"TestPyPI has not indexed {', '.join(sorted(digests.keys() - urls.keys()))}")
    return urls


def verify_testpypi(version: str, manifest: Path, output_dir: Path) -> None:
    release_channel(f"v{version}", version)
    digests = _read_manifest(manifest, version)
    attempts = 6
    for attempt in range(1, attempts + 1):
        try:
            payloads = {}
            for name, url in _testpypi_urls(version, digests).items():
                data = _read_url(url)
                if hashlib.sha256(data).hexdigest() != digests[name]:
                    raise ValueError(f"SHA-256 mismatch for TestPyPI download: {name}")
                payloads[name] = data
            break
        except (URLError, TimeoutError, _PendingRelease) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (404, 429) and not 500 <= exc.code < 600:
                raise
            if attempt == attempts:
                raise ValueError(f"could not retrieve {_PROJECT} {version} from TestPyPI: {exc}") from exc
            print(f"Waiting for TestPyPI ({attempt}/{attempts}): {exc}", flush=True)
            sleep(attempt * 10)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (output_dir / name).write_bytes(data)
        print(f"Verified {name}: {digests[name]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag")
    tag.add_argument("tag")
    tag.add_argument("pyproject", type=Path)
    index = commands.add_parser("testpypi")
    index.add_argument("version")
    index.add_argument("manifest", type=Path)
    index.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "tag":
            import tomllib

            with args.pyproject.open("rb") as config:
                version = tomllib.load(config)["project"]["version"]
            print(f"channel={release_channel(args.tag, version)}")
        else:
            verify_testpypi(args.version, args.manifest, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
