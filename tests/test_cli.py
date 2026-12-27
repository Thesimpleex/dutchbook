import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from dutchbook.cli import main
from dutchbook.spec import load_spec, parse_probability, read_forecasts

SPEC = """\
title = "Linda"

[atoms]
F = "Linda is a feminist"
B = "Linda is a bank teller"

[formulas]
bank_teller = "B"
feminist_bank_teller = "F & B"
"""

CSV = """\
group,id,forecast
fallacy,bank_teller,0.15
fallacy,feminist_bank_teller,0.35
sound,bank_teller,0.15
sound,feminist_bank_teller,0.10
"""


@pytest.fixture
def files(tmp_path):
    spec, data = tmp_path / "spec.toml", tmp_path / "f.csv"
    spec.write_text(SPEC)
    data.write_text(CSV)
    return spec, data


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_spec_and_forecast_parsing(files):
    spec_path, data_path = files
    spec = load_spec(spec_path)
    assert spec.ids == ("bank_teller", "feminist_bank_teller")
    assert str(spec.formula("feminist_bank_teller")) == "F ∧ B"
    assert spec.atoms["F"] == "Linda is a feminist"
    sets = read_forecasts(data_path, spec)
    assert [s.group for s in sets] == ["fallacy", "sound"]
    assert sets[0].values.tolist() == [0.15, 0.35]
    with pytest.raises(KeyError):
        spec.formula("nope")


def test_parse_probability_formats():
    assert parse_probability("0.3") == 0.3
    assert parse_probability(" 30% ") == pytest.approx(0.3)
    assert parse_probability(".5") == 0.5
    for bad in ("1.2", "-0.1", "abc", "nan", "150%"):
        with pytest.raises(ValueError, match=r"outside|could not convert"):
            parse_probability(bad)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[formulas]\n", "empty"),
        ("[formulas]\nx = 3\n", "must be a string"),
        ('[formulas]\nx = "A &"\n', "formula 'x'"),
        ("not toml [", "invalid TOML"),
        ("title = 'x'\n", "formulas"),
    ],
)
def test_bad_specs(tmp_path, content, message):
    path = tmp_path / "s.toml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_spec(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("id,value\nx,1\n", "needs the columns"),
        ("id,forecast\nunknown,0.5\n", "not defined"),
        ("id,forecast\nbank_teller,0.5\nbank_teller,0.6\n", "duplicate"),
        ("id,forecast\nbank_teller,2\n", "outside"),
        ("id,forecast\n", "no forecasts"),
    ],
)
def test_bad_forecast_tables(files, tmp_path, content, message):
    spec = load_spec(files[0])
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_forecasts(path, spec)


def test_audit_incoherent_prints_the_dutch_book_and_exits_one(files, capsys):
    spec, data = files
    code, out, _ = run(capsys, "audit", data, "--spec", spec, "--group", "fallacy", "--width", 100)
    assert code == 1
    assert "INCOHERENT" in out
    assert "guarantees 0.100" in out
    assert "BUY" in out
    assert "SELL" in out
    assert "F ∧ B" in out
    assert "Linda is a bank teller" in out
    assert "Guaranteed in every world" in out


def test_audit_coherent_prints_a_witness_and_exits_zero(files, capsys):
    spec, data = files
    code, out, _ = run(capsys, "audit", data, "--spec", spec, "--group", "sound", "--width", 100)
    assert code == 0
    assert "COHERENT" in out
    assert "probability measure" in out


def test_audit_multiple_groups_shows_leaderboard(files, capsys):
    spec, data = files
    code, out, _ = run(capsys, "audit", data, "--spec", spec, "--width", 100)
    assert code == 1
    assert "fallacy" in out
    assert "sound" in out
    assert out.index("fallacy") < out.index("sound")  # worst first


def test_audit_json_html_and_stake_scaling(files, tmp_path, capsys):
    spec, data = files
    js, page = tmp_path / "out" / "a.json", tmp_path / "out" / "a.html"
    code, _, _ = run(
        capsys,
        "audit",
        data,
        "--spec",
        spec,
        "--stake",
        100,
        "--json",
        js,
        "--html",
        page,
        "--width",
        100,
    )
    assert code == 1
    payload = json.loads(js.read_text(encoding="utf-8"))
    group = {g["group"]: g for g in payload["groups"]}["fallacy"]
    assert group["guaranteed_profit"] == pytest.approx(10.0)
    assert not group["coherent"]
    assert {o["side"] for o in group["orders"]} == {"BUY", "SELL"}
    assert all(w["net_payoff"] >= 10.0 - 1e-6 for w in group["payoffs"])
    html = page.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert "fallacy" in html
    assert "Guaranteed profit by forecast set" in html

    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack, self.errors = [], 0

        def handle_starttag(self, tag, attrs):
            if tag not in {"meta", "br", "img"}:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if tag in {"meta", "br", "img"}:
                return
            if not self.stack or self.stack.pop() != tag:
                self.errors += 1

    parser = Check()
    parser.feed(html)
    assert parser.errors == 0
    assert parser.stack == []


def test_html_report_of_quotes_with_knowledge(tmp_path, capsys):
    spec, data, page = tmp_path / "s.toml", tmp_path / "q.csv", tmp_path / "q.html"
    spec.write_text('[formulas]\na = "A"\nboth = "A & B"\n[knowledge]\nalways = ["B -> A"]\n')
    data.write_text("id,bid,ask\na,0.20,0.25\nboth,0.40,0.50\n")
    code, _, _ = run(capsys, "audit", data, "--spec", spec, "--html", page)
    assert code == 1
    html = page.read_text(encoding="utf-8")
    assert "A bettor gains 0.075 whatever happens" in html
    assert "buy at the ask and sell at the bid" in html
    assert "Known in advance: B → A" in html
    assert "bid 0.40" in html
    assert "nan" not in html


@pytest.mark.parametrize("norm", ["l1", "linf", "l2"])
def test_audit_stake_norms(files, capsys, norm):
    spec, data = files
    expected = {"l1": "0.100", "linf": "0.200", "l2": "0.141"}[norm]
    code, out, _ = run(
        capsys,
        "audit",
        data,
        "--spec",
        spec,
        "--group",
        "fallacy",
        "--stake-norm",
        norm,
        "--width",
        100,
    )
    assert code == 1
    assert f"guarantees {expected}" in out


def test_repair_writes_a_coherent_file_and_certificate(files, tmp_path, capsys):
    spec, data = files
    out_csv, cert = tmp_path / "r.csv", tmp_path / "c.json"
    code, out, _ = run(
        capsys,
        "repair",
        data,
        "--spec",
        spec,
        "--out",
        out_csv,
        "--certificate",
        cert,
        "--width",
        100,
    )
    assert code == 0
    assert "IMPROVED" in out
    rows = list(csv.DictReader(out_csv.open()))
    assert {r["group"] for r in rows} == {"fallacy", "sound"}
    # the repaired file passes the audit
    code, _, _ = run(capsys, "audit", out_csv, "--spec", spec)
    assert code == 0
    certificate = {c["group"]: c for c in json.loads(cert.read_text(encoding="utf-8"))}
    assert certificate["fallacy"]["holds"]
    assert (
        certificate["fallacy"]["min_improvement"]
        >= certificate["fallacy"]["guaranteed_improvement"] - 1e-9
    )
    assert certificate["sound"]["guaranteed_improvement"] == pytest.approx(0.0, abs=1e-12)


def test_repair_kl(files, capsys):
    spec, data = files
    code, out, _ = run(
        capsys,
        "repair",
        data,
        "--spec",
        spec,
        "--group",
        "fallacy",
        "--divergence",
        "kl",
        "--width",
        100,
    )
    assert code == 0
    assert "log loss" in out


def test_bounds_command(files, tmp_path, capsys):
    spec, data = files
    code, out, _ = run(
        capsys, "bounds", data, "--spec", spec, "--group", "sound", "--formula", "F", "--width", 100
    )
    assert code == 0
    assert "[0.1000, 0.9500]" in out
    code, out, _ = run(
        capsys, "bounds", data, "--spec", spec, "--group", "fallacy", "--formula", "F"
    )
    assert code == 1
    assert "INCOHERENT" in out
    # without --group every forecast set gets a line, and an incoherent one sets the exit code
    code, out, _ = run(capsys, "bounds", data, "--spec", spec, "--formula", "F")
    assert code == 1
    lines = {ln.split()[0]: ln.split()[1:] for ln in out.splitlines() if ln.strip()}
    assert lines["fallacy"] == ["incoherent"]
    assert lines["sound"] == ["0.1000", "0.9500", "0.8500"]
    assert "1 of 2 forecast sets are incoherent" in out


def test_errors_exit_with_code_two(files, capsys, tmp_path):
    spec, data = files
    code, _, err = run(capsys, "audit", data, "--spec", spec, "--group", "missing")
    assert code == 2
    assert "no forecast set named" in err
    code, _, err = run(capsys, "audit", tmp_path / "nope.csv", "--spec", spec)
    assert code == 2
    assert "dutchbook: error" in err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "dutchbook" in capsys.readouterr().out


def test_forecastbench_command_on_a_local_snapshot(snapshot_tar, tmp_path, capsys):
    raw = snapshot_tar.parent
    page = tmp_path / "fb.html"
    argv = [
        "forecastbench",
        "--round",
        "2024-07-21",
        "--raw-dir",
        raw,
        "--cache-dir",
        tmp_path / "c",
        "--no-download",
        "--workers",
        "1",
        "--min-tuples",
        "1",
        "--html",
        page,
        "--width",
        140,
    ]
    code, out, _ = run(capsys, *argv)
    assert code == 0
    assert "round 2024-07-21" in out
    assert "elicitation artefact" in out
    assert "Model-A (zero shot)" in out
    assert "Model-B (zero shot)" in out
    assert "Always 0.5" not in out
    html = page.read_text(encoding="utf-8")
    assert "Mean guaranteed profit per model configuration" in html
    assert "separate prompt" in html
    code, out, err = run(capsys, *argv[:-4], "--json")
    payload = json.loads(out)
    assert code == 0
    assert err == ""
    assert payload["rounds"] == ["2024-07-21"]
    assert payload["overall"]["n_models"] == 2
    names = [r["model"] for r in payload["configurations"]]
    assert sorted(names) == ["Model-A (zero shot)", "Model-B (zero shot)"]
    code, _, err = run(
        capsys,
        "forecastbench",
        "--round",
        "2025-10-26",
        "--raw-dir",
        raw,
        "--cache-dir",
        tmp_path / "c",
        "--no-download",
    )
    assert code == 2
    assert "no combination questions" in err
    code, _, err = run(capsys, "forecastbench", "--raw-dir", tmp_path / "empty", "--no-download")
    assert code == 2
    assert "--no-download" in err


def test_forecastbench_says_what_it_downloads(snapshot_tar, tmp_path, capsys, monkeypatch):
    from urllib.error import URLError

    from dutchbook import forecastbench as fb

    def offline(raw, progress, update):
        raise URLError("offline")

    def online(raw, progress, update):
        progress(0, 140_000_000)
        progress(140_000_000, 140_000_000)
        kept = raw / "processed_forecast_sets-2026-10-03.tar.gz"
        kept.write_bytes((raw / fb.SNAPSHOT_NAME).read_bytes())
        return {"sha256": "0" * 64}

    monkeypatch.setattr(fb, "download_snapshot", offline)
    code, out, err = run(capsys, "forecastbench", "--raw-dir", tmp_path / "new")
    assert (code, out.strip()) == (2, "")
    assert "dutchbook: error: no connection to" in err
    assert "has no snapshot yet" in err
    argv = ("forecastbench", "--raw-dir", snapshot_tar.parent, "--cache-dir", tmp_path / "c")
    err = run(capsys, *argv, "--update")[2]
    assert "run without --update to use the snapshot in" in err
    monkeypatch.setattr(fb, "download_snapshot", online)
    code, _, err = run(capsys, *argv, "--workers", 1, "--min-tuples", 1, "--update")
    assert code == 0
    assert err.count("downloading the ForecastBench snapshot, 140 MB, from") == 1
    assert "the earlier snapshot is kept as" in err


def test_forecastbench_uses_the_local_archive_without_a_request(
    snapshot_tar, tmp_path, capsys, monkeypatch
):
    from dutchbook import forecastbench as fb

    def no_request(*args, **kwargs):
        raise AssertionError("request to the server")

    monkeypatch.setattr(fb.urllib.request, "urlopen", no_request)
    before = snapshot_tar.read_bytes()
    argv = ("forecastbench", "--raw-dir", snapshot_tar.parent, "--cache-dir", tmp_path / "c")
    code, out, err = run(capsys, *argv, "--workers", 1, "--min-tuples", 1)
    assert (code, err) == (0, "")
    assert "most coherent first (zero shot, 1+ tuples)" in out
    assert "Variant" not in out
    assert snapshot_tar.read_bytes() == before


def test_forecastbench_without_the_default_variant(freeze_tar, tmp_path, capsys):
    argv = ("forecastbench", "--raw-dir", freeze_tar.parent, "--cache-dir", tmp_path / "c")
    argv = (*argv, "--workers", 1)
    page = tmp_path / "page.html"
    code, out, err = run(capsys, *argv, "--min-tuples", 1, "--html", page, "--width", 100)
    text = " ".join(out.split())
    assert (code, err) == (0, "")
    assert (
        "this snapshot has no 'zero shot' forecasts; the table lists 'zero shot with freeze values'"
    ) in text
    assert "Others: scratchpad with freeze values, scratchpad with" in text
    assert "1 of 1 configurations, most coherent first (zero shot with freeze values" in text
    assert "Prompt variant: zero shot with freeze values." in page.read_text(encoding="utf-8")
    payload = json.loads(run(capsys, *argv, "--min-tuples", 1, "--json")[1])
    assert payload["variant"] == "zero shot with freeze values"
    assert payload["variants"][0] == "scratchpad with freeze values"  # most tuples first
    assert payload["notes"]
    assert [r["n_tuples"] for r in payload["configurations"]] == [1]
    # an explicit choice is taken as it is, without a remark
    code, out, _ = run(
        capsys, *argv, "--min-tuples", 1, "--variant", "scratchpad with freeze values"
    )
    assert code == 0
    assert "this snapshot has no" not in out
    # and an absent one is an error that lists what there is
    code, out, err = run(capsys, *argv, "--min-tuples", 1, "--variant", "zero shot")
    assert (code, out.strip()) == (2, "")
    assert err.count("\n") == 1
    assert "no variant 'zero shot' in round 2024-07-21; available: scratchpad with freeze" in err


def test_forecastbench_never_prints_an_empty_ranking(freeze_tar, tmp_path, capsys):
    argv = ("forecastbench", "--raw-dir", freeze_tar.parent, "--cache-dir", tmp_path / "c")
    code, out, err = run(capsys, *argv, "--workers", 1)
    assert (code, out.strip()) == (2, "")
    assert "no configuration has 500 tuples, the largest has 1; choose a smaller" in err


def test_example_files_are_valid():
    root = Path(__file__).resolve().parent.parent / "examples"
    spec = load_spec(root / "linda.toml")
    sets = read_forecasts(root / "linda.csv", spec)
    assert len(sets) == 2


def test_column_generation_method_on_the_command_line(files, capsys):
    spec, data = files
    code, out, _ = run(
        capsys,
        "audit",
        data,
        "--spec",
        spec,
        "--group",
        "fallacy",
        "--method",
        "column-generation",
        "--width",
        100,
    )
    assert code == 1
    assert "guarantees 0.100" in out
    assert "generated worlds" in out
    code, out, _ = run(
        capsys,
        "repair",
        data,
        "--spec",
        spec,
        "--group",
        "fallacy",
        "--method",
        "column-generation",
        "--width",
        100,
    )
    assert code == 0
    assert "IMPROVED" in out


# --- report ----------------------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["l1", "linf", "l2"])
def test_report_with_generated_worlds(files, tmp_path, capsys, norm):
    spec, data = files
    page = tmp_path / "a.html"
    argv = ("audit", data, "--spec", spec, "--group", "fallacy", "--stake-norm", norm)
    code, _, err = run(capsys, *argv, "--method", "column-generation", "--html", page)
    assert code == 1, err
    html = page.read_text(encoding="utf-8")
    assert "Net payoff in the generated worlds" in html
    assert "Net payoff in every world" not in html


def test_report_says_what_the_terminal_says(files, tmp_path, capsys):
    spec, data = files
    page = tmp_path / "a.html"
    run(capsys, "audit", data, "--spec", spec, "--stake", 100, "--html", page)
    html = page.read_text(encoding="utf-8")
    assert "a set of bets at the stated prices that wins in every possible outcome" in html
    assert "loses" not in html
    assert "total stake at most 100" in html
    assert "total stake at most 1)" not in html
    assert "Largest first" in html
    table = html.split("All forecast sets")[1]
    assert table.index("fallacy") < table.index("sound")
    out = run(capsys, "audit", data, "--spec", spec, "--group", "fallacy", "--stake", 100)[1]
    assert "guarantees 10.000 with total stake at most 100" in out


@pytest.mark.parametrize(
    ("items", "sentence"),
    [
        (("A & ~A = 0.2", "B = 0.5"), "This forecast is impossible on its own."),
        (("A = 0.4", "A & B = 0.5"), "The 2 forecasts cannot both hold."),
        (("A = 0.4", "A & B = 0.5", "C = 0.1"), "These 2 of 3 forecasts cannot both hold."),
        (("A = 0.5", "B = 0.5", "A | B = 0.1"), "cannot"),
    ],
)
def test_conflict_sentence_of_the_report(tmp_path, items, sentence):
    from dutchbook import audit, minimal_conflict
    from dutchbook.inline import parse_items
    from dutchbook.report import audit_report_html

    spec, s = parse_items(items)
    a = audit(spec.formulas, s.values)
    html = audit_report_html([("x", a)], conflict=minimal_conflict(spec.formulas, s.values))
    assert sentence in html


def test_repair_reports_a_tiny_conflict(tmp_path, capsys):
    """The squared distance is 1e-14 here, the audit still finds a book."""
    spec, data = tmp_path / "s.toml", tmp_path / "f.csv"
    spec.write_text('[formulas]\na = "A"\nb = "A & B"\n')
    data.write_text("id,forecast\na,0.3\nb,0.3000001\n")
    assert run(capsys, "audit", data, "--spec", spec)[0] == 1
    out = run(capsys, "repair", data, "--spec", spec)[1]
    assert "nothing to repair" not in out
    assert re.search(r"IMPROVED .* at least [45]\.\de-15 better", " ".join(out.split()))


def test_kl_repair_states_what_it_compares_with(tmp_path, capsys):
    spec, data = tmp_path / "s.toml", tmp_path / "f.csv"
    spec.write_text('[formulas]\na = "A"\nb = "A & B"\n')
    data.write_text("id,forecast\na,0\nb,0.3\n")
    out = run(capsys, "repair", data, "--spec", spec, "--divergence", "kl")[1]
    assert "compared with the given forecasts limited to 1e-06.." in out
