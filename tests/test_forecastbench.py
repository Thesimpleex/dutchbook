import json

import numpy as np
import pytest

from conftest import forecast_file, tuple_records, write_snapshot
from dutchbook import forecastbench as fb


def test_read_tuples_extracts_complete_tuples_and_counts_the_rest(snapshot_tar):
    table = fb.read_tuples(snapshot_tar)
    s = table.stats
    assert s["files"] == 5
    assert s["files_with_combinations"] == 4  # the 2025-10-26 file has no combination questions
    assert table.rounds == ("2024-07-21", "2025-03-02")
    # model A: good, incoherent, unresolved in round 1; one more in round 2; model B: two; base: one
    assert len(table) == 3 + 1 + 2 + 1
    assert s["dropped_imputed_cells"] == 1
    assert s["dropped_missing_marginals"] == 1
    assert s["dropped_incomplete_cells"] == 1
    assert s["dropped_invalid_forecast"] == 1
    assert table.q.shape == (7, 6)
    kinds = {m[1]: m[2] for m in table.models}
    assert kinds["Always 0.5"] == "reference"
    assert kinds["Model-A (zero shot)"] == "model"


def test_tuple_contents_and_resolution(snapshot_tar):
    table = fb.read_tuples(snapshot_tar)
    a = next(i for i, m in enumerate(table.models) if m[1] == "Model-A (zero shot)")
    rows = np.where((table.model_idx == a) & (table.round_idx == 0))[0]
    first = rows[0]
    np.testing.assert_allclose(table.q[first], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    np.testing.assert_array_equal(table.outcome[first], [1, 0, 1, 0, 0, 0])
    assert table.pair[first] == "a1|b1"
    assert table.resolution_date[first] == "2024-12-31"
    assert table.source[first] == "manifold"
    assert table.resolved[first]
    unresolved = rows[2]
    assert not table.resolved[unresolved]
    assert np.isnan(table.outcome[unresolved]).all()


def test_table_round_trips_through_the_cache(snapshot_tar, tmp_path):
    table = fb.read_tuples(snapshot_tar)
    path = tmp_path / "t.npz"
    table.save(path)
    back = fb.TupleTable.load(path)
    assert back.rounds == table.rounds
    assert back.models == table.models
    np.testing.assert_array_equal(back.q, table.q)
    np.testing.assert_array_equal(back.pair, table.pair)
    assert back.stats == table.stats
    sub = table.select(table.round_idx == 1)
    assert len(sub) == 1


def test_load_tuples_caches_by_snapshot_digest(snapshot_tar, tmp_path):
    raw = snapshot_tar.parent
    cache = tmp_path / "cache"
    first = fb.load_tuples(raw, cache)
    files = list(cache.glob("tuples-*.npz"))
    assert len(files) == 1
    second = fb.load_tuples(raw, cache)
    np.testing.assert_array_equal(first.q, second.q)
    with pytest.raises(FileNotFoundError, match="download_snapshot"):
        fb.load_tuples(tmp_path / "missing", cache)


class _Response:
    def __init__(self, body: bytes, headers: dict[str, str]):
        self._body, self.headers, self._pos = body, headers, 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._body[self._pos :] if n < 0 else self._body[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Server:
    """Stands in for the ForecastBench server; ``body`` is the archive it offers."""

    def __init__(self, body: bytes, day: int = 3):
        self.calls: list[str] = []
        self.offer(body, day)

    def offer(self, body: bytes, day: int) -> None:
        self.body, self.day = body, day

    def __call__(self, request, timeout=0):
        self.calls.append(request.get_method())
        headers = {
            "ETag": f'"{fb.hashlib.md5(self.body).hexdigest()}"',
            "Last-Modified": f"Sat, {self.day:02d} Oct 2026 07:03:22 GMT",
            "Content-Length": str(len(self.body)),
        }
        return _Response(self.body if request.get_method() == "GET" else b"", headers)


@pytest.fixture
def server(monkeypatch):
    out = _Server(b"x" * 3000)
    monkeypatch.setattr(fb.urllib.request, "urlopen", out)
    return out


def test_download_pins_the_snapshot(tmp_path, server):
    seen = []
    manifest = fb.download_snapshot(
        tmp_path, progress=lambda done, total: seen.append((done, total))
    )
    assert server.calls == ["HEAD", "GET"]
    assert manifest["size"] == 3000
    assert len(manifest["sha256"]) == 64
    assert manifest["license"] == "CC BY-SA 4.0"
    assert fb.snapshot_date(manifest) == "2026-10-03"
    assert seen == [(0, 3000), (3000, 3000)]
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert fb.snapshot_digest(tmp_path) == manifest["sha256"]


def test_a_local_archive_is_kept_whatever_the_server_offers(tmp_path, server):
    manifest = fb.download_snapshot(tmp_path)
    server.offer(b"z" * 2000, 24)
    server.calls.clear()
    assert fb.download_snapshot(tmp_path) == manifest
    assert server.calls == []
    assert (tmp_path / fb.SNAPSHOT_NAME).read_bytes() == b"x" * 3000


def test_an_archive_without_manifest_is_kept_and_described(tmp_path, server):
    (tmp_path / fb.SNAPSHOT_NAME).write_bytes(b"mine")
    found = fb.download_snapshot(tmp_path)
    assert server.calls == []
    assert found["size"] == 4
    assert found["sha256"] == fb.snapshot_digest(tmp_path)
    assert fb.snapshot_date(found) == ""
    # a manifest that describes another file is not used
    fb.snapshot_manifest_path(tmp_path).write_text(json.dumps({"size": 5, "sha256": "0" * 64}))
    assert fb.describe_snapshot(tmp_path) == found


def test_update_fetches_only_a_changed_snapshot_and_keeps_the_old_one(tmp_path, server):
    old = fb.download_snapshot(tmp_path)
    server.calls.clear()
    assert fb.download_snapshot(tmp_path, update=True) == old
    assert server.calls == ["HEAD"]  # unchanged
    server.offer(b"z" * 2000, 24)
    new = fb.download_snapshot(tmp_path, update=True)
    assert server.calls == ["HEAD", "HEAD", "GET"]
    assert (tmp_path / fb.SNAPSHOT_NAME).read_bytes() == b"z" * 2000
    assert fb.read_manifest(tmp_path) == new
    kept = tmp_path / "processed_forecast_sets-2026-10-03.tar.gz"
    assert kept.read_bytes() == b"x" * 3000
    assert json.loads((tmp_path / "manifest-2026-10-03.json").read_text()) == old


def test_a_kept_archive_is_never_overwritten(tmp_path, server):
    kept = tmp_path / "processed_forecast_sets-2026-10-03.tar.gz"
    kept.write_bytes(b"another file of that day")
    fb.download_snapshot(tmp_path)
    server.offer(b"z" * 2000, 24)
    fb.download_snapshot(tmp_path, update=True)
    assert kept.read_bytes() == b"another file of that day"
    second = tmp_path / "processed_forecast_sets-2026-10-03-2.tar.gz"
    assert second.read_bytes() == b"x" * 3000
    # the same file under its dated name is not stored twice
    server.offer(b"x" * 3000, 3)
    fb.download_snapshot(tmp_path, update=True)
    server.offer(b"z" * 2000, 24)
    fb.download_snapshot(tmp_path, update=True)
    names = sorted(p.name for p in tmp_path.glob("processed_forecast_sets*"))
    assert names == [
        "processed_forecast_sets-2026-10-03-2.tar.gz",
        "processed_forecast_sets-2026-10-03.tar.gz",
        "processed_forecast_sets-2026-10-24.tar.gz",
        "processed_forecast_sets.tar.gz",
    ]


def test_force_fetches_again_and_keeps_a_different_old_file(tmp_path, server):
    fb.download_snapshot(tmp_path)
    fb.download_snapshot(tmp_path, force=True)
    assert server.calls == ["HEAD", "GET", "HEAD", "GET"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json", fb.SNAPSHOT_NAME]


def test_a_failed_update_leaves_the_local_archive(tmp_path, server, monkeypatch):
    manifest = fb.download_snapshot(tmp_path)

    def broken(request, timeout=0):
        headers = {"ETag": '"new"', "Content-Length": "5000"}
        return _Response(b"y" * 100 if request.get_method() == "GET" else b"", headers)

    monkeypatch.setattr(fb.urllib.request, "urlopen", broken)
    with pytest.raises(OSError, match="incomplete"):
        fb.download_snapshot(tmp_path, update=True)
    assert (tmp_path / fb.SNAPSHOT_NAME).read_bytes() == b"x" * 3000
    assert fb.read_manifest(tmp_path) == manifest


def test_file_names_do_not_decide_the_configuration(freeze_tar):
    table = fb.read_tuples(freeze_tar)
    rows = {
        name: sorted(table.pair[table.model_idx == i].tolist())
        for i, (_, name, _) in enumerate(table.models)
    }
    assert rows == {
        "Model-A (scratchpad with freeze values)": ["a1|b1", "a2|b2"],
        "Model-A (zero shot with freeze values)": ["a1|b1"],
        "Model-A (scratchpad with news)": ["a1|b1"],
        "Model-A (scratchpad with SECOND news)": ["a2|b2"],
    }
    assert "dropped_duplicates" not in table.stats


def test_a_tuple_held_by_two_files_counts_once(tmp_path):
    one = tuple_records(("a1", "b1"), [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    two = tuple_records(("a2", "b2"), [0.5] * 6)
    name, due = "Model-A (zero shot)", "2024-07-21"
    files = {
        f"{due}/{due}.Acme.a_zero_shot.json": forecast_file(name, "Acme", due, one),
        f"{due}/a_zero_shot_{due}.json": forecast_file(name, "Acme", due, one + two),
        f"{due}/{due}.Beta.a_zero_shot.json": forecast_file(name, "Beta", due, one),
    }
    table = fb.read_tuples(write_snapshot(tmp_path, files))
    assert len(table) == 3
    assert table.stats["dropped_duplicates"] == 1
    assert table.stats["tuples"] == 3


def test_incomplete_download_is_rejected(tmp_path, monkeypatch):
    def fake_urlopen(request, timeout=0):
        headers = {"ETag": '"abc"', "Content-Length": "5000"}
        return _Response(b"y" * 100 if request.get_method() == "GET" else b"", headers)

    monkeypatch.setattr(fb.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(OSError, match="incomplete"):
        fb.download_snapshot(tmp_path)
    assert not (tmp_path / fb.SNAPSHOT_NAME).exists()


def test_question_texts_from_a_question_set(tmp_path, monkeypatch):
    doc = {
        "questions": [
            {
                "id": ["a1", "b1"],
                "question": "combo",
                "combination_of": [
                    {"id": "a1", "question": "Will A happen?"},
                    {"id": "b1", "question": "Will B happen?"},
                ],
            },
            {"id": "z", "question": "Single", "combination_of": "N/A"},
        ]
    }
    (tmp_path / "2024-07-21-llm.json").write_text(json.dumps(doc))
    assert fb.question_texts("2024-07-21", "a1|b1", tmp_path) == [
        "Will A happen?",
        "Will B happen?",
    ]
    assert fb.question_texts("2024-07-21", "a1|zz", tmp_path) == ["Will A happen?", "zz"]
    calls = []

    def fake_urlopen(request, timeout=0):
        calls.append(request.full_url)
        return _Response(json.dumps(doc).encode(), {})

    monkeypatch.setattr(fb.urllib.request, "urlopen", fake_urlopen)
    fb.question_texts("2025-03-02", "a1|b1", tmp_path)
    assert calls == [fb.QUESTION_SET_URL.format(round="2025-03-02")]
