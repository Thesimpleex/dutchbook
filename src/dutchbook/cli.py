"""Command line interface: ``dutchbook check | demo | init | audit | repair | bounds | ...``.

This module only defines the arguments and the start screen, so that ``--help`` answers at
once; the commands live in :mod:`dutchbook.commands`.
"""

from __future__ import annotations

import argparse
import codecs
import math
import re
import sys
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, NoReturn

from dutchbook import __version__
from dutchbook.inline import looks_like_item
from dutchbook.suggest import closest

STDOUT = "-"
"""Value of ``--json`` that prints to standard output."""

START = f"""\
dutchbook {__version__}: can a set of probability forecasts all be true at once?

If not, bets at the stated prices win in every outcome (a Dutch book).
dutchbook finds those bets, names the forecasts that conflict, and computes the
closest forecasts that fit together.

Try it:
  dutchbook demo
  dutchbook check "rain = 0.7" "wind = 40%" "rain & wind = 0.55"
  dutchbook check "yes = 0.55..0.60" "no = 0.30..0.35" --exactly-one "yes, no"

Work with files:
  dutchbook init                                    (writes the two files below)
  dutchbook audit forecasts.csv --spec events.toml
  dutchbook repair forecasts.csv --spec events.toml

All commands: dutchbook --help. One command: dutchbook check --help.
"""

SYNTAX = """\
events:     one word each; combine them with & (and), | (or), ~ (not), -> (implies), <-> (iff),
            and exactly_one(A, B, C), at_most_one(A, B, C)
values:     0.7 or 70%; 0.55..0.60 for a bid and an ask; ..0.60 for an ask only;
            odds 2.10 for decimal odds
exit code:  0 no Dutch book, 1 a Dutch book exists, 2 bad input"""


class _Parser(argparse.ArgumentParser):
    """Argument parser whose errors are one line with a suggestion."""

    given: Sequence[str] = ()

    def parse_known_args(self, args: Any = None, namespace: Any = None) -> Any:
        self.given = sys.argv[1:] if args is None else list(args)
        return super().parse_known_args(args, namespace)

    def error(self, message: str) -> NoReturn:
        text = " ".join(message.split())
        parser: argparse.ArgumentParser = self
        choice = re.search(r"invalid choice: '([^']*)' \(choose from (.*)\)", text)
        if choice:
            name, known = choice[1], re.findall(r"[\w-]+", choice[2])
            hit = closest(name, known)
            option = re.search(r"argument (--[\w-]+)", text)
            where = f" for {option[1]}" if option else ""
            tail = f"did you mean '{hit}'?" if hit else f"available: {', '.join(known)}"
            text = f"unknown {'value' if option else 'command'} '{name}'{where}; {tail}"
        elif "unrecognized arguments" in text:
            name, parser = text.split(": ", 1)[1].split()[0], self._chosen()
            options = [o for a in parser._actions for o in a.option_strings]
            hit = closest(name, options) if name.startswith("-") else None
            text = f"unknown argument '{name}'" + (f"; did you mean '{hit}'?" if hit else "")
        elif text.endswith("required: --spec"):
            text = "--spec is missing: a TOML file with the formulas; 'dutchbook init' writes one"
        elif "required: forecasts" in text:
            text = "the CSV file with the forecasts is missing; 'dutchbook init' writes one"
            after = [b for a, b in pairwise(self.given) if a == "--json" and not b.startswith("-")]
            if after:
                text = (
                    f"--json took '{after[0]}' as the file to write; "
                    "name the CSV file first and put --json last"
                )
        self.exit(2, f"dutchbook: error: {text} (see {parser.prog} --help)\n")

    def _chosen(self) -> argparse.ArgumentParser:
        """The parser of the command that was typed."""
        for action in self._actions:
            if isinstance(action, argparse._SubParsersAction):
                for word in self.given:
                    if word in action.choices:
                        return action.choices[word]  # type: ignore[no-any-return]
        return self


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"'{text}' is not a positive number")
    return value


def _whole(least: int) -> Callable[[str], int]:
    """Argument type for whole numbers of at least ``least``."""

    def convert(text: str) -> int:
        if not text.strip().isdigit() or int(text) < least:
            raise argparse.ArgumentTypeError(f"'{text}' is not a whole number of at least {least}")
        return int(text)

    return convert


MIN_WIDTH = 40


def _command(sub: Any, name: str, summary: str, description: str, examples: str) -> _Parser:
    parser: _Parser = sub.add_parser(
        name,
        help=summary,
        description=description,
        epilog=f"examples:\n{examples}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return parser


def _add_files(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "forecasts",
        type=Path,
        help="CSV with columns id and forecast (or bid, ask); optional: group, weight",
    )
    p.add_argument("--spec", type=Path, required=True, help="TOML file defining the formulas")
    p.add_argument("--group", help="only this forecast set (default: all, detail for the worst)")


def _add_knowledge(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("background knowledge (each option may be repeated)")
    g.add_argument(
        "--given", action="append", default=[], metavar="FORMULA", help="holds in every world"
    )
    g.add_argument(
        "--exactly-one",
        action="append",
        default=[],
        metavar="'A, B, C'",
        help="exactly one of these events happens",
    )
    g.add_argument(
        "--at-most-one",
        action="append",
        default=[],
        metavar="'A, B'",
        help="no two of these events happen together",
    )


def _add_method(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--method",
        choices=("auto", "enumerate", "column-generation"),
        default="auto",
        help="list all worlds, or generate them with an integer program (auto: above 16 events)",
    )


def _add_stake(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--stake-norm",
        choices=("l1", "linf", "l2"),
        default="l1",
        help="bound on the stakes: their sum (l1, default), each one (linf), Euclidean (l2)",
    )
    p.add_argument(
        "--stake",
        type=_positive,
        default=1.0,
        help="size of that bound in contracts of payoff 1; scales stakes and profit (default 1)",
    )


def _add_output(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--json",
        nargs="?",
        const=STDOUT,
        metavar="FILE",
        help="machine-readable result: to standard output, or to FILE",
    )
    _add_width(p)


def _add_width(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--width", type=_whole(MIN_WIDTH), help="console width (default: terminal width)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="dutchbook",
        description="Find the Dutch book in probability forecasts over logically related events, "
        "price it exactly, and repair the forecasts.",
        epilog="Run 'dutchbook' without arguments for a short introduction.",
    )
    parser.add_argument("--version", action="version", version=f"dutchbook {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    c = _command(
        sub,
        "check",
        "check a few forecasts typed on the command line",
        "Check forecasts typed on the command line, without files: the conflict, the bets that\n"
        "win in every outcome, and the closest coherent forecasts.\n\n" + SYNTAX,
        '  dutchbook check "rain = 0.7" "wind = 40%" "rain & wind = 0.55"\n'
        '  dutchbook check "final = 0.25" "title = 0.30" --given "title -> final"\n'
        '  dutchbook check "home = odds 2.10" "away = odds 2.10" --exactly-one "home, away"',
    )
    c.add_argument("items", nargs="*", metavar="'EVENT = VALUE'", help="one forecast each")
    _add_knowledge(c)
    _add_stake(c)
    _add_method(c)
    _add_output(c)

    d = _command(
        sub,
        "demo",
        "run a bundled example",
        "Run a bundled example with hypothetical numbers: weekend (three forecasts), election\n"
        "(exclusive outcomes and weights) or market (bid and ask).",
        "  dutchbook demo\n  dutchbook demo market",
    )
    d.add_argument("name", nargs="?", default="weekend", help="weekend, election or market")
    _add_width(d)

    i = _command(
        sub,
        "init",
        "write a starter CSV and TOML",
        "Write forecasts.csv and events.toml as a starting point. Existing files are kept\n"
        "unless --force is given.",
        "  dutchbook init\n  dutchbook init my-forecasts",
    )
    i.add_argument("folder", nargs="?", type=Path, default=Path(), help="default: this folder")
    i.add_argument("--force", action="store_true", help="overwrite existing files")

    a = _command(
        sub,
        "audit",
        "test forecasts for coherence and price the Dutch book",
        "Test the forecasts of a CSV file for coherence, name the conflicting forecasts and\n"
        "price the Dutch book. Exit code: 0 no Dutch book, 1 a Dutch book exists, 2 bad\n"
        "input.",
        "  dutchbook audit forecasts.csv --spec events.toml\n"
        "  dutchbook audit forecasts.csv --spec events.toml --stake 100 --html report.html\n"
        "  dutchbook audit forecasts.csv --spec events.toml --json | jq '.groups[].conflict'",
    )
    _add_files(a)
    _add_knowledge(a)
    _add_stake(a)
    _add_method(a)
    a.add_argument("--html", type=Path, help="write a self-contained HTML report")
    _add_output(a)

    r = _command(
        sub,
        "repair",
        "compute the closest coherent forecasts and certify the improvement",
        "Project the forecasts onto the coherent set. The Brier score of the whole set improves\n"
        "in every world that the background knowledge allows, by at least the squared distance\n"
        "moved. With a weight column the distance and the guarantee refer to the weighted Brier\n"
        "score. Quotes with a bid and an ask are tightened to the range that all quotes together\n"
        "leave.",
        "  dutchbook repair forecasts.csv --spec events.toml --out repaired.csv\n"
        "  dutchbook repair forecasts.csv --spec events.toml --certificate certificate.json",
    )
    _add_files(r)
    _add_knowledge(r)
    r.add_argument(
        "--divergence",
        choices=("brier", "kl"),
        default="brier",
        help="score to improve: Brier score (default) or log score (kl)",
    )
    _add_method(r)
    r.add_argument("--out", type=Path, help="write the repaired forecasts as CSV")
    r.add_argument("--certificate", type=Path, help="write the dominance certificate as JSON")
    _add_output(r)

    b = _command(
        sub,
        "bounds",
        "range of a further event implied by coherent forecasts",
        "Smallest and largest probability of a further event that is consistent with the\n"
        "forecasts, for every forecast set. Exit code 1 if a set is incoherent.",
        '  dutchbook bounds forecasts.csv --spec events.toml --formula "rain | wind"',
    )
    _add_files(b)
    _add_knowledge(b)
    b.add_argument("--formula", required=True, help="formula, or the id of one in the TOML file")
    _add_output(b)

    f = _command(
        sub,
        "forecastbench",
        "audit the ForecastBench combination questions (downloads the data once)",
        "Audit the forecasts of language models for pairs of related questions (ForecastBench,\n"
        "CC BY-SA 4.0). The first run downloads the published snapshot into --raw-dir (95 MB in\n"
        "December 2026) and takes a few minutes per round. Later runs use the snapshot on disk,\n"
        "which is never replaced without --update.",
        "  dutchbook forecastbench --round 2024-07-21\n"
        '  dutchbook forecastbench --round 2024-07-21 --variant "scratchpad with freeze values"\n'
        "  dutchbook forecastbench --round 2024-07-21 --html report.html",
    )
    f.add_argument("--round", dest="round_date", help="forecast due date, e.g. 2024-07-21")
    f.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    f.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    fetch = f.add_mutually_exclusive_group()
    fetch.add_argument("--no-download", action="store_true", help="fail instead of downloading")
    fetch.add_argument(
        "--update",
        action="store_true",
        help="fetch the published snapshot if it differs from the one on disk, which is kept "
        "under a name with its date",
    )
    f.add_argument("--workers", type=_whole(1), help="processes for the LPs (default: all cores)")
    f.add_argument(
        "--variant",
        help="prompt variant to list (default: zero shot, or the closest one in the snapshot)",
    )
    f.add_argument("--all-variants", action="store_true", help="list every configuration")
    f.add_argument(
        "--min-tuples", type=_whole(1), default=500, help="tuples a listed configuration needs"
    )
    f.add_argument("--top", type=_whole(1), default=15, help="rows to print (most coherent first)")
    f.add_argument("--html", type=Path, help="write the HTML audit report with the leaderboard")
    _add_output(f)
    return parser


ASCII = str.maketrans(
    {"∧": "&", "∨": "|", "¬": "~", "→": "->", "↔": "<->", "≤": "<=", "≥": ">=", "⊤": "true"}
    | {"⊥": "false", "ℓ": "l", "₁": "1", "₂": "2", "·": "-", "×": "x", "…": "...", "─": "-"}
)


def _spell_out(error: UnicodeError) -> tuple[str, int]:
    """Error handler for streams that cannot encode a symbol, e.g. a redirected cp1252 output."""
    if not isinstance(error, UnicodeEncodeError):
        raise error
    text = error.object[error.start : error.end].translate(ASCII)
    return text.encode("ascii", "replace").decode(), error.end


def _tolerant_streams() -> None:
    codecs.register_error("dutchbook", _spell_out)
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "utf-8").lower()
        if not encoding.startswith("utf") and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="dutchbook")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    if args.command is None:
        print(START, end="")
        return 0
    if args.command == "check" and args.json not in (None, STDOUT) and looks_like_item(args.json):
        # "check --json 'rain = 0.7' ...": the value is the first forecast, not a file name
        args.items.insert(0, args.json)
        args.json = STDOUT
    from dutchbook import commands

    try:
        return commands.run(args)
    except KeyboardInterrupt:
        print("dutchbook: interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        sys.stderr.close()  # the reader (head, less) has gone; nothing left to report
        return 0
    except OSError as exc:
        reason = (exc.strerror or str(exc)).lower() if exc.errno else str(exc)
        name = f"{exc.filename}: " if exc.errno and exc.filename else ""
        return _fail(f"{name}{reason}")
    except KeyError as exc:
        return _fail(str(exc.args[0]) if exc.args else "unknown key")
    except (ValueError, RuntimeError) as exc:
        return _fail(str(exc))


def _fail(message: str) -> int:
    from rich.console import Console

    err = Console(stderr=True, highlight=False, soft_wrap=True, markup=False, emoji=False)
    err.print(f"dutchbook: error: {' '.join(message.split())}", style="red")
    return 2


if __name__ == "__main__":
    sys.exit(main())
