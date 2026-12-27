"""The scripts that write the published results accept only the snapshot these rest on."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from conftest import forecast_file, tuple_records, write_snapshot
from dutchbook import forecastbench as fb

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture
def common(tmp_path, monkeypatch):
    """The helpers of the scripts, pointed at an empty copy of the folders they use."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _common

    monkeypatch.setattr(_common, "RAW", tmp_path / "raw")
    monkeypatch.setattr(_common, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results.json")
    return _common


def options(common, *argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    common.snapshot_options(parser)
    return parser.parse_args(argv)


def publish(common, **snapshot) -> str:
    text = json.dumps({"forecastbench": {"snapshot": snapshot}})
    common.RESULTS.write_text(text, encoding="utf-8")
    return text


def full_snapshot(common) -> Path:
    records = tuple_records(("a1", "b1"), [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    names = (common.HERO_MODEL, *common.GRAPH_MODELS)
    files = {
        f"2024-07-21/{k}.json": forecast_file(name, "Acme", "2024-07-21", records)
        for k, name in enumerate(names)
    }
    return write_snapshot(common.RAW, files)


def test_the_published_snapshot_is_accepted(common):
    path = full_snapshot(common)
    publish(common, sha256=fb.file_sha256(path), size=path.stat().st_size, downloaded="2026-10-04")
    manifest, table = common.open_snapshot(options(common))
    assert manifest["downloaded"] == "2026-10-04"
    assert len(table) == 4


def test_another_snapshot_stops_before_anything_is_written(common):
    path = full_snapshot(common)
    text = publish(common, sha256="0" * 64, size=132_635_538)
    before = path.read_bytes()
    with pytest.raises(SystemExit) as stop:
        common.open_snapshot(options(common))
    message = str(stop.value.code)
    assert (
        "is not the one behind docs/results.json (132,635,538 bytes, SHA-256 00000000)" in message
    )
    assert "cannot be reproduced from it; nothing was written" in message
    assert common.RESULTS.read_text(encoding="utf-8") == text
    assert path.read_bytes() == before
    assert not common.CACHE.exists()
    # unless told to
    manifest, table = common.open_snapshot(options(common, "--replace-published"))
    assert manifest["sha256"] == fb.file_sha256(path)
    assert len(table) == 4


def test_a_snapshot_without_the_named_configurations_stops(common, freeze_tar):
    common.RAW.mkdir()
    (common.RAW / fb.SNAPSHOT_NAME).write_bytes(freeze_tar.read_bytes())
    text = publish(common, sha256="0" * 64)
    with pytest.raises(SystemExit, match=r"has no forecasts of GPT-4o \(zero shot\), Claude"):
        common.open_snapshot(options(common, "--replace-published"))
    assert common.RESULTS.read_text(encoding="utf-8") == text


def test_another_snapshot_online_is_not_downloaded(common, monkeypatch):
    calls = []

    headers = {
        "ETag": '"new"',
        "Last-Modified": "Sat, 26 Dec 2026 08:48:07 GMT",
        "Content-Length": "95189761",
    }

    @contextmanager
    def urlopen(request, timeout=0):
        calls.append(request.get_method())
        yield SimpleNamespace(headers=headers)

    monkeypatch.setattr(fb.urllib.request, "urlopen", urlopen)
    publish(common, etag='"old"', sha256="0" * 64)
    with pytest.raises(SystemExit, match=r"\(2026-12-26, 95,189,761 bytes\) is not the one"):
        common.open_snapshot(options(common))
    assert calls == ["HEAD"]
    assert not common.RAW.exists()

    def offline(request, timeout=0):
        raise URLError("offline")

    monkeypatch.setattr(fb.urllib.request, "urlopen", offline)
    with pytest.raises(SystemExit, match=r"no connection to .* \(offline\); nothing was written"):
        common.open_snapshot(options(common))
    with pytest.raises(SystemExit, match="run without --no-download"):
        common.open_snapshot(options(common, "--no-download"))
    assert calls == ["HEAD"]
