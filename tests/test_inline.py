"""Forecasts typed on the command line, bundled examples, starter files and error messages."""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from dutchbook import audit, coherent_quotes, repair
from dutchbook.cli import main
from dutchbook.commands import DEMOS
from dutchbook.inline import join_tokens, parse_given, parse_item, parse_items
from dutchbook.logic import parse
from dutchbook.render import make_console
from dutchbook.spec import load_spec, parse_probability, parse_quote, read_forecasts
from dutchbook.suggest import looks_like_a_typo, read_text

WEEKEND = ("rain = 0.7", "wind = 40%", "rain & wind = 0.55")


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- parsing ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "formula", "quote"),
    [
        ("rain = 0.7", "rain", (0.7, 0.7)),
        ("rain=70%", "rain", (0.7, 0.7)),
        ("rain == .7", "rain", (0.7, 0.7)),
        ('"rain & wind = 0.55"', "rain & wind", (0.55, 0.55)),
        ("“rain” = 0.55", "rain", (0.55, 0.55)),
        ("A => B = 0.9", "A -> B", (0.9, 0.9)),
        ("A <=> B=90%", "A <-> B", (0.9, 0.9)),
        ("A=>B=0.9", "A -> B", (0.9, 0.9)),
        ("(A <=> B) => ~C = 1", "(A <-> B) -> ~C", (1.0, 1.0)),
        ("A = 0.55..0.60", "A", (0.55, 0.60)),
        ("A = 55% .. 60%", "A", (0.55, 0.60)),
        ("A = ..0.60", "A", (None, 0.60)),
        ("A = 0.55..", "A", (0.55, None)),
        ("home = odds 2.5", "home", (None, 0.4)),
        ("exactly_one(A, B) = 1", "exactly_one(A, B)", (1.0, 1.0)),
    ],
)
def test_items(text, formula, quote):
    _, parsed, sides = parse_item(text)
    assert parsed == parse(formula)
    for side, expected in zip(sides, quote, strict=True):
        if expected is None:
            assert np.isnan(side)
        else:
            assert side == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("rain", "no probability given"),
        ("A => B", "no probability given"),
        ("A <=> B", "no probability given"),
        ("= 0.7", "event is missing"),
        ("rain =", "probability is missing"),
        ("rain = 70", "write 70% for a percentage"),
        ("rain = 0,7", "use a decimal point: 0.7"),
        ("rain = maybe", "write 0.4 or 40%"),
        ("rain today = 0.7", "join words with '_'"),
        ("rain & = 0.7", "unexpected end of formula"),
        ("A = 0.7 = 0.8", "unexpected character '='"),
        ("P(rain) = 0.7", "without P"),
        ("B given A = 0.7", "conditional forecasts"),
        ("A = 0.6..0.5", "above the ask"),
        ("A = ..", "neither a bid nor an ask"),
        ("A = odds two", "write odds 2.10"),
        ("A = odds 0.5", "at least 1"),
    ],
)
def test_bad_items(text, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(")) as exc:
        parse_item(text)
    assert "\n" not in str(exc.value)


def test_unquoted_items_are_joined_again():
    assert join_tokens(["rain", "=", "0.7", "wind=0.4"]) == ["rain = 0.7", "wind=0.4"]
    assert join_tokens(["rain=", "0.7", "wind", "=0.4"]) == ["rain= 0.7", "wind =0.4"]
    assert join_tokens(["rain", "wind = 0.4"]) == ["rain", "wind = 0.4"]
    spec, forecasts = parse_items(["rain", "=", "0.7", "rain = 0.6"])
    assert spec.ids == ("rain", "rain (2)")  # the same event twice, e.g. from two venues
    assert forecasts.values.tolist() == [0.7, 0.6]


def test_given_options():
    known = parse_given(["B -> A"], ["A, B, C & D"], ["exactly_one(A, B), C"])
    assert [str(f) for f in known] == [
        "B → A",
        "exactly_one(A, B, C ∧ D)",
        "at_most_one(exactly_one(A, B), C)",
    ]
    with pytest.raises(ValueError, match=r"--exactly-one 'A B'.*commas"):
        parse_given(one=["A B"])


def test_probabilities_and_quotes():
    assert parse_probability("40%") == pytest.approx(0.4)
    assert parse_quote("0.3") == (0.3, 0.3)
    bid, ask = parse_quote("odds 4")
    assert np.isnan(bid)
    assert ask == 0.25


# --- check -----------------------------------------------------------------------------------


def test_check_prints_verdict_conflict_bets_and_repair(capsys):
    code, out, err = run(capsys, "check", *WEEKEND)
    assert code == 1
    assert err == ""
    assert "guarantees 0.075" in out
    assert "these 2 of 3 forecasts cannot both hold" in out
    assert "Guaranteed in every world" in out
    rows = {ln.split("  ")[0]: ln.split() for ln in out.split("Closest coherent")[1].splitlines()}
    assert rows["wind"][-3:] == ["0.40", "0.475", "+0.0750"]
    assert rows["rain ∧ wind"][-3:] == ["0.55", "0.475", "-0.0750"]
    assert max(len(line) for line in out.splitlines()) <= 80


def test_check_equals_the_file_based_audit(tmp_path, capsys):
    assert run(capsys, "init", tmp_path)[0] == 0
    files = [tmp_path / "forecasts.csv", "--spec", tmp_path / "events.toml"]
    code_a, out_a, _ = run(capsys, "audit", *files, "--json")
    code_c, out_c, _ = run(capsys, "check", *WEEKEND, "--json")
    a, c = json.loads(out_a)["groups"][0], json.loads(out_c)["groups"][0]
    assert code_a == code_c == 1
    assert a["guaranteed_profit"] == c["guaranteed_profit"]
    assert a["payoffs"] == c["payoffs"]
    assert a["conflict"]["ids"] == ["wind", "both"]
    assert c["conflict"]["ids"] == ["wind", "rain & wind"]
    r = repair(["rain", "wind", "rain & wind"], [0.7, 0.4, 0.55])
    assert list(c["repaired"].values()) == pytest.approx(r.repaired.tolist())


def test_check_exit_codes_and_knowledge(capsys):
    pair = ("final = 0.25", "title = 0.30")
    assert run(capsys, "check", *pair)[0] == 0
    code, out, _ = run(capsys, "check", *pair, "--given", "title -> final")
    assert code == 1
    assert "title → final" in out
    assert "cannot both hold given what is known" in out
    code, out, _ = run(capsys, "check", "A = 0.5", "B = 0.4", "C = 0.3", "--exactly-one", "A,B,C")
    assert code == 1
    assert "guarantees 0.067" in out
    assert run(capsys, "check", "A = .5", "B = .4", "--at-most-one", "A, B")[0] == 0


def test_check_with_quotes(capsys):
    items = ("yes = 0.45..0.47", "no = 0.42..0.45")
    code, out, _ = run(capsys, "check", *items, "--exactly-one", "yes, no")
    assert code == 1
    assert "buy at the ask, sell at the bid" in out
    assert "widening every quote by 0.0400" in out
    assert "the smallest uniform change that removes the Dutch book" in out.splitlines()[-1]
    code, out, _ = run(capsys, "check", "A = 0.5..0.6", "B = ..0.3", "A | B = 0.1..", "--json")
    assert code == 0
    group = json.loads(out)["groups"][0]
    assert group["quotes"]["B"] == {"bid": None, "ask": 0.3}
    assert group["forecasts"] == {"A": None, "B": None, "A | B": None}
    tight = coherent_quotes(["A", "B", "A | B"], [(0.5, 0.6), (None, 0.3), (0.1, None)])
    assert group["coherent_quotes"]["A | B"]["ask"] == pytest.approx(tight.ask[2])
    assert group["widening"] == 0.0


def test_check_beyond_enumeration(capsys):
    items = [f"x{i} = 0.5" for i in range(24)] + ["x0 & x1 = 0.7"]
    code, out, _ = run(capsys, "check", *items)
    assert code == 1
    assert "these 2 of 25 forecasts" in out
    code, out, _ = run(capsys, "check", *[f"x{i} = 0.4..0.5" for i in range(24)], "x0 & x1 = ..1")
    assert code == 0
    assert "NO DUTCH BOOK" in out
    assert out.splitlines()[-3].split()[-2:] == ["0.00", "0.50"]


def test_json_goes_to_stdout_alone_or_to_a_file(tmp_path, capsys):
    for argv in (["--json", *WEEKEND], [*WEEKEND, "--json"], [*WEEKEND, "--json", "-"]):
        code, out, _ = run(capsys, "check", *argv)
        assert code == 1
        assert len(json.loads(out)["groups"][0]["forecasts"]) == 3
    path = tmp_path / "r.json"
    code, out, _ = run(capsys, "check", *WEEKEND, "--json", path)
    assert "INCOHERENT" in out
    assert json.loads(path.read_text(encoding="utf-8"))["given"] == []


# --- start screen, demo, init ----------------------------------------------------------------


def test_start_screen_shows_working_examples(capsys):
    code, out, err = run(capsys)
    assert code == 0
    assert err == ""
    assert "dutchbook demo" in out
    assert max(len(line) for line in out.splitlines()) <= 80


@pytest.mark.parametrize("name", DEMOS)
def test_demos_run_and_print_an_equivalent_command(name, capsys):
    import shlex

    code, out, _ = run(capsys, "demo", name)
    assert code == 0
    assert "INCOHERENT" in out
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("dutchbook check"))
    code, again, _ = run(capsys, *shlex.split(line)[1:])
    assert code == 1
    verdict = next(ln for ln in out.splitlines() if "INCOHERENT" in ln)
    assert verdict in again


def test_init_writes_valid_files_and_does_not_overwrite(tmp_path, capsys):
    code, out, _ = run(capsys, "init", tmp_path / "new")
    assert code == 0
    assert "dutchbook audit" in out
    spec = load_spec(tmp_path / "new" / "events.toml")
    assert len(read_forecasts(tmp_path / "new" / "forecasts.csv", spec)[0].ids) == 3
    (tmp_path / "new" / "forecasts.csv").write_text("mine")
    code, _, err = run(capsys, "init", tmp_path / "new")
    assert code == 2
    assert "already exist" in err
    assert (tmp_path / "new" / "forecasts.csv").read_text(encoding="utf-8") == "mine"
    assert run(capsys, "init", tmp_path / "new", "--force")[0] == 0
    assert (
        (tmp_path / "new" / "forecasts.csv").read_text(encoding="utf-8").startswith("id,forecast")
    )


# --- files: knowledge, quotes, weights -------------------------------------------------------

SPEC = """\
[formulas]
a = "A"
b = "B"
c = "C"
both = "A & B"

[knowledge]
always = ["C -> A"]
exactly_one = [["A & B", "~(A & B)"]]
at_most_one = [["B", "C"]]
"""


@pytest.fixture
def spec_path(tmp_path):
    path = tmp_path / "spec.toml"
    path.write_text(SPEC)
    return path


def write(tmp_path, text, name="f.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_knowledge_table(spec_path):
    spec = load_spec(spec_path)
    assert [str(f) for f in spec.given] == [
        "C → A",
        "exactly_one(A ∧ B, ¬(A ∧ B))",
        "at_most_one(B, C)",
    ]


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('[knowledge]\nalwys = ["A"]\n', "did you mean 'always'"),
        ('[knowledge]\nalways = ["A &"]\n', "knowledge. always: unexpected end"),
        ("[knowledge]\nalways = 3\n", "must be a list"),
        ('[knowledge]\nexactly_one = "A"\n', "list of lists"),
        ("[knowledge]\nat_most_one = [[]]\n", "empty list"),
        ("knowledge = 3\n", "must be a table"),
        ('[knowlege]\nalways = ["A"]\n', r"did you mean \[knowledge\]"),
    ],
)
def test_bad_knowledge(tmp_path, table, message):
    path = tmp_path / "s.toml"
    head = table if table.startswith("knowledge =") else ""
    path.write_text(head + '[formulas]\na = "A"\n' + ("" if head else table))
    with pytest.raises(ValueError, match=message):
        load_spec(path)


def test_quotes_and_weights_in_a_table(tmp_path, spec_path):
    spec = load_spec(spec_path)
    data = write(tmp_path, "id;bid;ask;weight\na;50%;0.6;2\nb;;odds 4;\nboth;0.1;;1\n")
    (s,) = read_forecasts(data, spec)
    assert s.ids == ("a", "b", "both")
    np.testing.assert_allclose(s.quotes.bid, [0.5, np.nan, 0.1])
    np.testing.assert_allclose(s.quotes.ask, [0.6, 0.25, np.nan])
    np.testing.assert_allclose(s.weights, [2, 1, 1])
    # equal sides are a point forecast; a byte-order mark and blank lines are ignored
    data = write(tmp_path, "\ufeffid,forecast,bid,ask\na,0.5,,\n\nb,,0.2,0.2\n")
    (s,) = read_forecasts(data, spec)
    assert s.quotes is None
    assert s.values.tolist() == [0.5, 0.2]
    (s,) = read_forecasts(write(tmp_path, "id,forecast\na,0.4..0.5\n"), spec)
    assert (s.quotes.bid[0], s.quotes.ask[0]) == (0.4, 0.5)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("id,forecast\nbth,0.5\n", ":2: id 'bth' is not defined.*did you mean 'both'"),
        ("id,forecast,bid\na,0.5,0.4\n", ":2: a: give either"),
        ("id,forecast\n\na,\n", ":3: a: no forecast given"),
        ("id,forecast,weight\na,0.5,0\n", "must be a positive number"),
        ("id,forecast,weight\na,0.5,x\n", "could not read the weight"),
        ("id,forecast,wieght\na,0.5,2\n", "unknown column 'wieght'; did you mean 'weight'"),
        ("id,bid,ask\na,0.6,0.5\n", "above the ask"),
        # a decimal comma adds a column; the forecast would otherwise be read as 0
        ("id,forecast\na,0,7\n", ":2: 3 cells, but the header has 2; write decimals with a point"),
        ("id,forecast,weight\na,0,7,\n", ":2: 4 cells, but the header has 3; write decimals"),
        ("id,forecast,\na,0,7\n", ":2: the value '7' has no column name; write decimals"),
        ("id;forecast\na;0.7;x\n", ":2: 3 cells, but the header has 2; check the separators"),
        ("id,forecast,forecast\na,0.5,0.6\n", "'forecast' appears more than once"),
        ("id,forcast\na,0.5\n", "unknown column 'forcast'; did you mean 'forecast'"),
        ("name,value\na,0.5\n", "needs the columns id and forecast .*; found name, value"),
    ],
)
def test_bad_tables_name_the_line(tmp_path, spec_path, content, message):
    with pytest.raises(ValueError, match=message):
        read_forecasts(write(tmp_path, content), load_spec(spec_path))


def test_weighted_repair_says_which_score_it_guarantees(tmp_path, spec_path, capsys):
    data = write(tmp_path, "id,forecast,weight\na,0.3,1\nboth,0.6,4\n")
    out_csv, cert = tmp_path / "r.csv", tmp_path / "c.json"
    argv = ("repair", data, "--spec", spec_path, "--out", out_csv, "--certificate", cert)
    code, out, _ = run(capsys, *argv, "--width", 100)
    assert code == 0
    assert "the weighted Brier score is at least 0.0720 better in every world" in out
    assert "not for the unweighted Brier score" in out
    (entry,) = json.loads(cert.read_text(encoding="utf-8"))
    assert entry["scoring"] == "weighted brier"
    assert entry["weights"] == {"a": 1.0, "both": 4.0}
    rows = {r["id"]: r for r in csv.DictReader(out_csv.open())}
    # both must not exceed a: they meet at the weighted mean (0.3 + 4 * 0.6) / 5
    assert float(rows["a"]["forecast"]) == pytest.approx(0.54)
    assert float(rows["both"]["forecast"]) == pytest.approx(0.54)
    assert rows["both"]["weight"] == "4"
    code, _, err = run(capsys, "repair", data, "--spec", spec_path, "--divergence", "kl")
    assert code == 2
    assert "Brier score only" in err


def test_weights_of_one_give_the_unweighted_output(tmp_path, spec_path, capsys):
    plain = write(tmp_path, "id,forecast\na,0.3\nboth,0.6\n", "p.csv")
    ones = write(tmp_path, "id,forecast,weight\na,0.3,1\nboth,0.6,1\n", "o.csv")
    texts = [run(capsys, "repair", f, "--spec", spec_path, "--json")[1] for f in (plain, ones)]
    first, second = (json.loads(t)["groups"] for t in texts)
    assert first == second


def test_repair_of_quotes_writes_a_file_that_passes_the_audit(tmp_path, spec_path, capsys):
    text = "group,id,forecast,bid,ask\nx,a,,0.2,0.25\nx,both,,0.4,0.5\ny,a,0.3,,\ny,both,0.2,,\n"
    data, fixed = write(tmp_path, text), tmp_path / "fixed.csv"
    assert run(capsys, "audit", data, "--spec", spec_path)[0] == 1
    code, out, _ = run(capsys, "repair", data, "--spec", spec_path, "--out", fixed)
    assert code == 0
    assert "Tightest quotes" in out
    code, out, _ = run(capsys, "audit", fixed, "--spec", spec_path, "--json")
    groups = {g["group"]: g for g in json.loads(out)["groups"]}
    assert groups["x"]["guaranteed_profit"] < 1e-7
    assert groups["y"]["coherent"]
    code, _, err = run(capsys, "repair", data, "--spec", spec_path, "--divergence", "kl")
    assert code == 2
    assert "single forecasts" in err


# --- many forecast sets ----------------------------------------------------------------------


def many_groups(tmp_path, rng):
    lines = ["group,id,forecast,bid,ask"]
    for g in range(30):
        a, b, c = np.round(rng.random(3), 2)
        lines += [f"g{g},a,{a},,", f"g{g},b,{b},,"]
        lines.append(f"g{g},both,,{c * 0.8:.2f},{c:.2f}" if g % 3 else f"g{g},both,{c},,")
        if g % 4 == 0:
            lines.append(f"g{g},c,{1 - a:.2f},,")
    return write(tmp_path, "\n".join(lines) + "\n")


@pytest.mark.parametrize("norm", ["l1", "linf", "l2"])
def test_stacked_overview_equals_single_audits(tmp_path, spec_path, capsys, rng, norm):
    data, spec = many_groups(tmp_path, rng), load_spec(spec_path)
    argv = ("audit", data, "--spec", spec_path, "--stake-norm", norm, "--width", 100)
    code, fast, _ = run(capsys, *argv)
    code_json, full, _ = run(capsys, *argv, "--json", tmp_path / "a.json")
    assert code == code_json == 1
    assert fast == full
    payload = {
        g["group"]: g
        for g in json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["groups"]
    }
    for s in read_forecasts(data, spec):
        fs = [spec.formula(i) for i in s.ids]
        point = s.values if s.quotes is None else None
        a = audit(fs, point, quotes=s.quotes, given=spec.given, stake_norm=norm)
        entry = payload[s.group]
        assert entry["guaranteed_profit"] == pytest.approx(a.book.profit, abs=1e-9)
        assert entry["coherent"] is a.coherent
        assert bool(entry["conflict"]["ids"]) is not a.coherent
        for key, value in a.distances.items():
            assert entry["distances"][key] == pytest.approx(value, abs=1e-9)


def test_bounds_for_all_groups_as_json(tmp_path, spec_path, capsys):
    data = write(tmp_path, "group,id,forecast\nx,a,0.5\nx,b,0.4\ny,a,0.2\ny,both,0.6\n")
    argv = ("bounds", data, "--spec", spec_path, "--json")
    code, out, _ = run(capsys, *argv, "--formula", "A | B")
    assert code == 1
    x, y = json.loads(out)["groups"]
    assert (x["lower"], x["upper"]) == (pytest.approx(0.5), pytest.approx(0.9))
    assert y["coherent"] is False
    assert y["lower"] is None
    # the id of a formula works as well, and an unknown event is an error, not a free variable
    code, out, _ = run(capsys, *argv, "--formula", "both", "--group", "x")
    assert code == 0
    assert json.loads(out)["formula"] == "A & B"


# --- errors ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["chek"], "did you mean 'check'"),
        (["check"], "nothing to check"),
        (["check", "a = .5", "--gven", "x"], "did you mean '--given'"),
        (["check", "a = .5", "--stake-norm", "l3"], "unknown value 'l3' for --stake-norm"),
        (["check", "a = .5", "--given", "a", "--given", "~a"], "cannot hold together: a; ~a"),
        (["demo", "wekend"], "did you mean 'weekend'"),
        (["audit", "F"], "--spec is missing"),
        (["audit", "missing.csv", "--spec", "S"], "file not found"),
        (["audit", "D", "--spec", "S"], "is a folder"),
        (["audit", "F", "--spec", "S", "--group", "forcasts"], "did you mean 'forecasts'"),
        (["bounds", "F", "--spec", "S", "--formula", "bth"], "did you mean 'both'"),
        (["bounds", "F", "--spec", "S", "--formula", "A &"], "--formula: unexpected end"),
    ],
)
def test_errors_are_one_line_with_a_next_step(tmp_path, spec_path, capsys, argv, message):
    data = write(tmp_path, "id,forecast\na,0.5\nboth,0.2\n")
    argv = [{"F": data, "S": spec_path, "D": tmp_path}.get(a, a) for a in argv]
    try:
        code, out, err = run(capsys, *argv)
    except SystemExit as exc:
        captured = capsys.readouterr()
        code, out, err = exc.code, captured.out, captured.err
    assert code == 2
    assert out.count("\n") <= 1
    assert message in err
    assert err.count("\n") == 1
    assert err.startswith("dutchbook: error: ")
    assert "Errno" not in err


def test_a_similar_file_name_is_suggested(tmp_path, spec_path, capsys):
    write(tmp_path, "id,forecast\na,0.5\n", "forecasts.csv")
    code, _, err = run(capsys, "audit", tmp_path / "forecast.csv", "--spec", spec_path)
    assert code == 2
    assert "forecasts.csv'?" in err
    (tmp_path / "latin.csv").write_bytes("id,forecast\nä,0.5\n".encode("latin-1"))
    code, _, err = run(capsys, "audit", tmp_path / "latin.csv", "--spec", spec_path)
    assert code == 2
    assert "UTF-8" in err


def test_a_typo_in_the_knowledge_is_noted(capsys):
    argv = ("check", "rain = .5", "wind = .4", "--given", "rian -> wind", "--json")
    code, out, err = run(capsys, *argv)
    assert code == 0
    assert json.loads(out)["given"] == ["rian -> wind"]
    assert "did you mean 'rain'" in err


@pytest.mark.parametrize(
    "command", ["check", "demo", "init", "audit", "repair", "bounds", "forecastbench"]
)
def test_every_command_has_help_with_an_example(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "examples:" in out
    assert f"dutchbook {command}" in out.split("examples:")[1]


# --- narrow terminals ------------------------------------------------------------------------


def test_no_table_is_cut_at_80_columns(tmp_path, capsys):
    long = [f"a_rather_long_event_name_{k}" for k in range(4)]
    atoms = "".join(f'{n} = "What the event {n} stands for, in a sentence"\n' for n in long)
    formulas = "".join(f'f{k} = "{n}"\n' for k, n in enumerate(long))
    joint = " & ".join(long)
    spec = tmp_path / "s.toml"
    spec.write_text(
        f'title = "A title that is long enough to break the line of a narrow terminal"\n'
        f'[atoms]\n{atoms}[formulas]\n{formulas}joint = "{joint}"\nnone = "~({joint})"\n'
    )
    rows = "".join(f"g{g},f{k},0.{3 + k + g}5\n" for g in range(2) for k in range(4))
    rows += "g0,joint,0.4\ng0,none,0.8\ng1,joint,0.7\ng1,none,0.45\n"
    data = write(tmp_path, "group,id,forecast\n" + rows)
    files = [data, "--spec", spec, "--width", 80]
    outputs = [
        run(capsys, "audit", *files)[1],
        run(capsys, "audit", *files, "--group", "g1", "--stake-norm", "linf")[1],
        run(capsys, "repair", *files)[1],
        run(capsys, "repair", *files, "--group", "g1")[1],
        run(capsys, "bounds", *files, "--formula", f"{long[0]} | {long[1]}")[1],
        *(run(capsys, "demo", name, "--width", 80)[1] for name in DEMOS),
    ]
    for out in outputs:
        assert "…" not in out
        lines = [ln for ln in out.splitlines() if not ln.strip().startswith("dutchbook ")]
        assert max(len(ln) for ln in lines) <= 80


@pytest.mark.skipif(os.name == "nt", reason="a closed pipe is reported differently on Windows")
def test_files_are_written_when_the_reader_closes_the_pipe(tmp_path):
    assert main(["init", str(tmp_path)]) == 0
    code = "import sys; from dutchbook.cli import main; sys.exit(main(sys.argv[1:]))"
    files = [str(tmp_path / "forecasts.csv"), "--spec", str(tmp_path / "events.toml")]
    argv = [sys.executable, "-c", code, "audit", *files, "--json", str(tmp_path / "a.json")]
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process.stdout.close()  # as `| head` does
    err = process.stderr.read()
    process.stderr.close()
    assert process.wait(timeout=60) == 1
    assert (
        json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["groups"][0]["coherent"]
        is False
    )
    assert b"Traceback" not in err


def test_unnamed_empty_columns_and_empty_rows_are_ignored(tmp_path, spec_path):
    (s,) = read_forecasts(
        write(tmp_path, "id,forecast,,\na,0.5,,\nb,0.4\n,,,,,\n"), load_spec(spec_path)
    )
    assert s.values.tolist() == [0.5, 0.4]


@pytest.mark.parametrize("table", ['atoms = "x"', "atoms = [1, 2]", "[atoms]\na = [1]"])
def test_malformed_atoms_are_an_error_message(tmp_path, table):
    path = tmp_path / "s.toml"
    rest = '[formulas]\na = "A"\n'
    path.write_text(f"{table}\n{rest}")
    with pytest.raises(ValueError, match=r"\[atoms\] must be a table"):
        load_spec(path)


# --- names that look misspelt ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "other", "typo"),
    [
        ("wnd", "wind", True),
        ("rian", "rain", True),
        ("Rain", "rain", True),
        ("reccesion", "recession", True),
        ("rain", "wind", False),
        ("team_1", "team_2", False),
        ("team_10", "team_9", False),
        ("planA", "planB", False),
        ("yes", "yet", False),
        ("A", "a", True),
        ("likely", "unlikely", False),
        ("A_wins", "B_wins", False),
        ("player_a_wins", "player_b_wins", False),
        ("alpha", "alpha2", False),
        ("strong_growth", "strong_growth_eu", False),
        ("wind", "wind_", True),
        ("win", "wind", True),
        ("june_cut", "july_cut", False),
    ],
)
def test_looks_like_a_typo(name, other, typo):
    assert looks_like_a_typo(name, other) is typo
    assert looks_like_a_typo(other, name) is typo


def test_a_misspelt_event_is_pointed_out(tmp_path, capsys):
    code, out, err = run(capsys, "check", "rain = 0.7", "wind = 0.4", "rain & wnd = 0.55", "--json")
    assert code == 0  # three different events: nothing conflicts
    assert "'wnd' and 'wind' are treated as different events" in err
    assert json.loads(out)["notes"] == [err.strip().removeprefix("dutchbook: note: ")]
    # a difference in case only, also for single letters
    err = run(capsys, "check", "A = 0.7", "B = 0.4", "A & b = 0.55")[2]
    assert "'b' and 'B' are treated as different events" in err
    err = run(capsys, "check", "a & b = 0.4", "A | B = 0.5", "a = 0.3", "a | b = 0.8")[2]
    assert err.count("note: 'A' and 'a' are") == err.count("note: 'B' and 'b' are") == 1
    # used more than once, or an ordinary set of names: no note
    assert run(capsys, "check", "wind = .4", "wing = .3", "wind | wing = .5", "wing = .3")[2] == ""
    assert run(capsys, "check", "team_1 = .4", "team_2 = .3", "north = .1", "south = .2")[2] == ""


@pytest.mark.parametrize(
    "names", ["win wind", "rain train", "war warm", "rate_cut rate_cuts", "Mo mo", "even event"]
)
def test_events_with_forecasts_of_their_own_are_different(names, tmp_path, capsys):
    a, b = names.split()
    assert run(capsys, "check", f"{a} = 0.5", f"{b} = 0.4", f"{a} & {b} = 0.2")[2] == ""
    assert "different events" in run(capsys, "check", f"{a} = 0.5", f"{a} & {b} = 0.2")[2]
    # with an [atoms] table the missing entry is named, without a guess
    text = f'[atoms]\n{a} = "x"\n[formulas]\np = "{a}"\nq = "{b}"\n'
    spec = write(tmp_path, text, "s.toml")
    err = run(capsys, "audit", write(tmp_path, "id,forecast\np,0.5\n"), "--spec", spec)[2]
    assert f"event '{b}' is not listed in [atoms]; check the spelling" in err


def test_events_missing_from_the_atoms_table_are_pointed_out(tmp_path, capsys):
    data = write(tmp_path, "id,forecast\na,0.7\nb,0.4\n")
    text = '[atoms]\nrain = "r"\nwind = "w"\n[formulas]\na = "rain"\nb = "rain & wnd"\n'
    spec = write(tmp_path, text, "s.toml")
    err = run(capsys, "audit", data, "--spec", spec)[2]
    assert "event 'wnd' is not listed in [atoms]; did you mean 'wind'?" in err
    spec.write_text(text.replace("wnd", "snow | hail"))
    err = run(capsys, "audit", data, "--spec", spec)[2]
    assert "events 'snow', 'hail' are not listed in [atoms]" in err
    spec.write_text(text.replace("wnd", "wind") + '[knowledge]\nalways = ["wind -> rian"]\n')
    err = run(capsys, "audit", data, "--spec", spec)[2]
    assert (
        "'rian' occurs in the background knowledge but in no forecast; did you mean 'rain'" in err
    )
    spec.write_text(text.replace("wnd", "wind"))
    assert run(capsys, "audit", data, "--spec", spec)[2] == ""


# --- output ----------------------------------------------------------------------------------


def test_brackets_and_colons_are_printed_as_they_are(tmp_path, capsys):
    spec = write(
        tmp_path,
        'title = "[red]T[/x]"\n[atoms]\nA = "Rain [Munich] [/b] :x:"\n'
        '[formulas]\n"a[1]" = "A"\n"b[/b]" = "~A"\n',
        "s.toml",
    )
    data = write(tmp_path, "group,id,forecast\n[bold]g,a[1],0.6\n[bold]g,b[/b],0.6\nh,a[1],0.5\n")
    html = tmp_path / "[x].html"
    code, out, _ = run(capsys, "audit", data, "--spec", spec, "--html", html)
    assert code == 1
    assert "Rain [Munich] [/b] :x:" in out
    assert "[bold]g" in out
    assert html.exists()
    for command in ("repair", "bounds"):
        extra = ("--formula", "A") if command == "bounds" else ("--out", tmp_path / "[/b].csv")
        assert "[bold]g" in run(capsys, command, data, "--spec", spec, *extra)[1]
    code, _, err = run(capsys, "audit", data, "--spec", spec, "--group", "[/x]")
    assert code == 2
    assert "[/x]" in err


@pytest.mark.parametrize(
    "option", [("--stake", "-5"), ("--stake", "nan"), ("--stake", "0"), ("--width", "0")]
)
def test_stake_and_width_are_validated(capsys, option):
    with pytest.raises(SystemExit) as exc:
        main(["check", *WEEKEND, *option])
    assert exc.value.code == 2
    assert f"argument {option[0]}: '{option[1]}' is not a" in capsys.readouterr().err


def test_errors_of_the_argument_parser_are_specific(capsys):
    cases = {
        (
            "audit",
            "--json",
            "f.csv",
            "--spec",
            "e.toml",
        ): "--json took 'f.csv' as the file",
        ("audit", "--spec", "e.toml"): "the CSV file with the forecasts is missing",
        ("demo", "--json"): "unknown argument '--json' (see dutchbook demo --help)",
        ("check", "a = .5", "--jsn"): "did you mean '--json'?",
    }
    for argv, message in cases.items():
        with pytest.raises(SystemExit):
            main(list(argv))
        assert message in capsys.readouterr().err


def test_a_missing_file_only_suggests_a_similar_name(tmp_path):
    write(tmp_path, "x", "t.csv")
    write(tmp_path, "x", "forecasts.csv")
    with pytest.raises(FileNotFoundError, match=r"did you mean .*forecasts\.csv"):
        read_text(tmp_path / "forecast.csv")
    with pytest.raises(FileNotFoundError, match="check the path"):
        read_text(tmp_path / "nope.csv")


def test_a_small_conflict_is_not_printed_as_zero(capsys):
    items = ("A = 0.333", "B = 0.333", "C = 0.333")
    code, out, _ = run(capsys, "check", *items, "--exactly-one", "A,B,C")
    assert code == 1
    assert "guarantees 0.00033 per unit" in out
    assert "within rounding of the inputs: changes of at most 0.00033 remove it" in out
    assert "+0.00033" in out.split("Guaranteed in every world")[1]
    assert max(len(line) for line in out.splitlines()) <= 80
    assert "within rounding" not in run(capsys, "check", *WEEKEND)[1]


def test_numbers_of_the_repair_agree_with_each_other(tmp_path, capsys):
    run(capsys, "init", tmp_path)
    files = (tmp_path / "forecasts.csv", "--spec", tmp_path / "events.toml")
    code, out, _ = run(capsys, "repair", *files, "--certificate", tmp_path / "c.json")
    assert code == 0
    assert "IMPROVED" in out
    assert f"Certificate written to {tmp_path / 'c.json'}" in out
    worst = [ln.split() for ln in out.splitlines() if "≥" in ln]
    assert min(row[-3] for row in worst) == worst[0][-1]  # smallest improvement = guarantee


def test_quotes_get_a_verdict_of_their_own(tmp_path, spec_path, capsys):
    code, out, _ = run(capsys, "check", "A = 0.5..0.9", "A & B = 0.6..0.7")
    assert code == 0
    assert "NO DUTCH BOOK" in out
    assert "COHERENT" not in out
    row = next(ln for ln in out.split("Tightest quotes")[1].splitlines() if ln.startswith("A "))
    assert row.split() == ["A", "0.50", "0.90", "0.60", "0.90"]
    data = write(tmp_path, "group,id,forecast\nx,a,0.5..0.6\ny,a,0.5\n")
    lines = run(capsys, "audit", data, "--spec", spec_path)[1].splitlines()
    assert "no Dutch book" in next(ln for ln in lines if ln.startswith("x "))
    assert "coherent" in next(ln for ln in lines if ln.startswith("y "))


def test_counts_are_singular_for_one(tmp_path, capsys):
    spec = write(tmp_path, '[formulas]\na = "A"\n', "s.toml")
    out = run(capsys, "audit", write(tmp_path, "id,forecast\na,0.5\n"), "--spec", spec)[1]
    assert "1 forecast  ·  1 basic event  ·  2 worlds" in out


def test_generated_worlds_show_only_the_events_of_the_bets(capsys):
    items = [f"x{i} = 0.5" for i in range(20)] + ["x0 & x1 = 0.7"]
    _, out, _ = run(capsys, "check", *items, "--stake", "100")
    assert "guarantees 10.000 with total stake at most 100" in out
    table = out.split("Net payoff in the generated worlds")[1].split("certified")[0]
    assert "x0 ∧" in table
    assert "x2" not in table


def test_redirected_output_does_not_depend_on_the_system(monkeypatch):
    """On Windows rich takes a file or a pipe for an old console, with one column less."""
    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: True)
    assert not make_console().legacy_windows


@pytest.mark.parametrize("as_json", [False, True])
def test_output_that_cannot_encode_the_symbols(as_json):
    """Redirected output on Windows often uses cp1252, which has no logical symbols."""
    argv = [sys.executable, "-m", "dutchbook.cli", "check", *WEEKEND, *["--json"] * as_json]
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    done = subprocess.run(argv, capture_output=True, env=env, check=False)
    assert done.returncode == 1, done.stderr
    text = done.stdout.decode("cp1252")
    if as_json:
        assert json.loads(text)["groups"][0]["conflict"]["ids"] == ["wind", "rain & wind"]
    else:
        assert "rain & wind" in text
        assert "?" not in text
