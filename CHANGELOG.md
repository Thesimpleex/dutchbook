# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] - Unreleased

### Added

- `dutchbook check "rain = 0.7" "wind = 40%" "rain & wind = 0.55"` audits forecasts typed on the
  command line and prints the repaired values. `dutchbook demo` runs one of three bundled examples,
  `dutchbook init` writes a starter CSV and TOML.
- Background knowledge: statements that hold for certain restrict the possible worlds. In Python
  `given=` with `exactly_one` and `at_most_one`, in TOML the table `[knowledge]` with `always`,
  `exactly_one` and `at_most_one`, on the command line `--given`, `--exactly-one` and
  `--at-most-one`. It works with enumeration, column generation and the projections.
  Contradictory knowledge is an error that names the statements in conflict.
- Quotes with a bid and an ask, one of which may be missing: `quotes=` in Python, columns `bid` and
  `ask`, `0.55..0.60` on the command line. The Dutch book buys at the ask and sells at the bid.
  `coherent_quotes` computes the tightest coherent quotes, `price_from_decimal_odds` converts
  decimal odds. With bid equal to ask the results are those for single forecasts.
- `minimal_conflict` names forecasts that cannot all hold and is minimal by inclusion. `audit` and
  `check` show them below the verdict.
- Weighted repair: `weights=` and a `weight` column. The guarantee is then in the weighted Brier
  score. Weights of one give the unweighted result exactly.
- `--json` for `check`, `audit`, `repair`, `bounds` and `forecastbench`, to standard output or a file.
- `--out` and `--certificate` of `repair` cover quotes and weights.
- `docs/guide.md` and `docs/forecastbench.md`; methodology sections on background knowledge, quotes,
  minimal conflicts and weights.
- The section `extensions` of `docs/results.json` with the validation of the new features and the
  number of ForecastBench tuples that lie exactly at the 1%, 5% and 10% thresholds.
- Type checking with mypy, in the `dev` extra and in continuous integration, and a test of the
  installed wheel outside the repository.

### Changed

- `dutchbook` without arguments prints commands to try and exits with status 0.
- `bounds` without `--group` answers for every forecast set; before, it required one.
- Error messages are one line, name file and line, and suggest a name for misspelt ids, columns,
  tables, commands and options. Unknown columns and tables that resemble a known one are errors.
- Tables show every number at 80 columns.
- Figures, HTML report and terminal pictures use one style. The chart of incoherence by model shows
  bars from zero instead of connected dots.
- Audits of many forecast sets solve their linear programs in stacks. For 2,000 sets of 6 forecasts
  the processor time falls from 8.8 to 1.6 seconds, with JSON output from 8.2 to 3.5. scipy is loaded
  only when needed: `dutchbook --version` takes 0.2 instead of 0.7 seconds.

### Fixed

- A conditional forecast whose condition is impossible ended in an internal solver error. It is now an
  error that says the probability is undefined.

Published results are unchanged from 0.1.0.

## [0.1.0] - 2026-10-04

First release: Dutch books for any propositional formulas in three stake norms, Brier and log-score
repair with a dominance certificate, extension bounds, conditional forecasts, column generation, graphs
of pairwise forecasts, the HTML report, and the audit of the ForecastBench combination questions.
