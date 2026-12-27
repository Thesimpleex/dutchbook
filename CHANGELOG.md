# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] - Unreleased

### Corrected

Two errors of 0.1.0. The first changes published numbers, the second does not. Every other number in
`docs/results.json` is unchanged, except for absolute differences below 3e-11 in the profits of the
question-graph experiment.

- **Shares of ForecastBench tuples with a profit of at least 1%, 5% or 10%.** Forecasts are round
  numbers, so many tuples lie exactly on a threshold (14,120 at 5% as stated, 8,253 after
  renormalising). The solver output, which is off by about 1e-17, was compared with the threshold
  directly, and part of these tuples was not counted. They now count, with a tolerance of 1e-9; exact
  arithmetic on fractions confirms the ties. Old and new values:
  - at least 5%, as stated: 87.3% is now 88.3% (95% interval 86.7% to 88.0%, now 87.7% to 88.9%)
  - at least 5%, renormalised: 52.4% is now 52.9% (51.8% to 53.0%, now 52.4% to 53.5%)
  - at least 10%: 77.1% is now 78.1% as stated, 24.1% is now 24.4% renormalised
  - at least 1%: 96.7% is now 96.9% as stated, 90.0% stays 90.0% renormalised
  - below 0.005: 1.7% is now 1.6% as stated, 5.5% stays 5.5% renormalised
  - single configurations: up to 5.6 percentage points more at 5% (Qwen2.5-72B-Instruct-Turbo, zero
    shot); the shares by round, source and prompt variant and the distribution chart change
    accordingly
- **False Dutch books for more than 16 basic events with Euclidean stakes.** The integer program that
  generates worlds ran with absolute tolerances and could return a world that was not the best one when
  the coefficients were small. `audit(..., stake_norm="l2")` then reported a Dutch book against
  coherent forecasts: in 39 of 150 random cases with 17 to 25 independent events, now in none.
  Directions are scaled before the program is solved, the returned world is evaluated by the formulas,
  and the guaranteed profit and the gap of a repair use the lower bound of the program less its
  tolerances. The published experiment on question graphs used the same program and was repeated: all
  counts are the same and the profits differ by less than 3e-11.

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
  `coherent_quotes` computes the tightest quotes that all quotes together imply,
  `price_from_decimal_odds` converts decimal odds. With bid equal to ask the results are those for
  single forecasts. The verdict for quotes is "no Dutch book" instead of "coherent".
- `minimal_conflict` names forecasts that cannot all hold and is minimal by inclusion. `audit` and
  `check` show them below the verdict.
- Weighted repair: `weights=` and a `weight` column. The guarantee is then in the weighted Brier
  score. Weights of one give the unweighted result exactly.
- `--json` for `check`, `audit`, `repair`, `bounds` and `forecastbench`, to standard output or a file.
- `--out` and `--certificate` of `repair` cover quotes and weights.
- `docs/guide.md` and `docs/forecastbench.md`; methodology sections on background knowledge, quotes,
  minimal conflicts and weights.
- Notes on standard error, and under `notes` in the JSON output, for event names that look misspelt,
  differ from another one in upper and lower case only, or are missing from the `[atoms]` table. A
  misspelt name is a new event and can hide a conflict.
- Small profits are printed with two significant digits instead of 0.000, with a remark when the
  conflict is within the rounding of the inputs.
- The section `extensions` of `docs/results.json` with the validation of the new features, and
  `thresholds` in the ForecastBench section with the number of tuples exactly at 1%, 5% and 10%.
- `--update` for `dutchbook forecastbench` and the scripts that read ForecastBench data: fetches the
  archive offered online and keeps the earlier file under a name with its date.
- `--no-download` and `--replace-published` for `scripts/reproduce_all.py`, and
  `scripts/compare_snapshots.py`, which writes the section `snapshot_comparison` of
  `docs/results.json`.
- Type checking with mypy, in the `dev` extra and in continuous integration, a test of the installed
  wheel outside the repository, the comparison of the documentation with the results file, and a run on
  Windows.

### Changed

- `dutchbook` without arguments prints commands to try and exits with status 0.
- `bounds` without `--group` answers for every forecast set; before, it required one.
- Error messages are one line, name file and line, and suggest a name for misspelt ids, columns,
  tables, commands and options. Unknown columns and tables that resemble a known one are errors.
- Tables show every number at 80 columns.
- `bounds` and `extension_bounds` generate worlds above 16 basic events instead of listing them, and no
  longer stop at 22. With 20 events the time falls from 28 seconds to one and the memory from 3.8 GB to
  below 0.1.
- `repair` reports "IMPROVED" instead of "DOMINATED" when the repaired forecasts score better, and the
  terms "basic event" and "integer program" replace "atom" and "MILP" in all output.
- `--stake` has to be positive and `--width` at least 40.
- The ForecastBench archive offered for download has changed. The published numbers rest on the
  snapshot of 2026-10-03. The public archive as of 2026-12-26 no longer contains the prompt variants
  "zero shot" and "scratchpad", so numbers that include them cannot be reproduced from it.
  `docs/forecastbench.md` compares the 165 configurations that both archives have. No published
  number changes.
- `forecastbench` lists "zero shot with freeze values" and says so if the snapshot has no "zero shot"
  forecasts. A `--variant` that the snapshot lacks, or a `--min-tuples` that no configuration reaches,
  is an error instead of an empty table.
- `forecastbench` states the source and the size of a download before it starts. Its header shows the
  date of the snapshot instead of the date of the download, as do the figures.
- `scripts/reproduce_all.py` and the scripts that read ForecastBench data stop before they write a file
  if the snapshot is not the one behind `docs/results.json`.
- Figures, HTML report and terminal pictures use one style. The chart of incoherence by model shows
  bars from zero instead of connected dots.
- Audits of many forecast sets solve their linear programs in stacks. For 2,000 sets of 6 forecasts
  the processor time falls from 8.8 to 1.6 seconds, with JSON output from 8.2 to 3.5. scipy is loaded
  only when needed: `dutchbook --version` takes 0.2 instead of 0.7 seconds.

### Fixed

- `forecastbench`, `scripts/reproduce_all.py` and `download_snapshot` replaced the archive in
  `data/raw` as soon as the server offered another one. A local archive is now used as it is.
- A row such as `rain,0,7` in a comma-separated file, a decimal comma, was read as the forecast 0
  without a message, and the audit could report "coherent". A row with more cells than the header is
  now an error that names the line, and so is a column name that appears twice.
- `repair` said "nothing to repair" for conflicts below a change of about 1e-6 in a single forecast,
  although `audit` reported them.
- The HTML report described a Dutch book as losing bets, and with `--stake 100` it stated the stake as
  "at most 1" next to profits for 100. Both now match the terminal output.
- Square brackets in titles, event names and file names disappeared from the output or stopped it with
  an error.
- A malformed `[atoms]` table ended in a traceback.
- Output redirected to a file with an encoding such as cp1252, common on Windows, stopped with an error.
  Symbols that the encoding lacks are now spelled out, and JSON on standard output is plain ASCII.
- In the methodology, an inequality in the proof of de Finetti's theorem had the wrong sign.
- A conditional forecast whose condition is impossible ended in an internal solver error. It is now an
  error that says the probability is undefined.

## [0.1.0] - 2026-10-04

First release: Dutch books for any propositional formulas in three stake norms, Brier and log-score
repair with a dominance certificate, extension bounds, conditional forecasts, column generation, graphs
of pairwise forecasts, the HTML report, and the audit of the ForecastBench combination questions.
