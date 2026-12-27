# Guide

- [Commands](#commands)
- [Writing events](#writing-events)
- [Files](#files)
- [Background knowledge](#background-knowledge)
- [Prices with a spread](#prices-with-a-spread)
- [Weights](#weights)
- [Reading the output](#reading-the-output)
- [JSON output](#json-output)
- [Python](#python)

## Commands

- `dutchbook check "EVENT = VALUE" ...` audits forecasts typed on the command line and prints the closest coherent ones.
- `dutchbook demo [weekend|election|market]` runs a bundled example with hypothetical numbers.
- `dutchbook init [FOLDER]` writes `forecasts.csv` and `events.toml` to start from.
- `dutchbook audit FORECASTS --spec EVENTS` finds the conflict and the bets; `--html` writes a report.
- `dutchbook repair FORECASTS --spec EVENTS` computes the closest coherent forecasts; `--out` writes them as CSV and `--certificate` the improvement per world as JSON. `--divergence kl` repairs in the log score.
- `dutchbook bounds FORECASTS --spec EVENTS --formula FORMULA` gives the range of coherent probabilities for one more event, for every forecast set in the file.
- `dutchbook forecastbench` audits the ForecastBench combination questions, see [forecastbench.md](forecastbench.md).

`check` and `audit` exit with status 0 when the forecasts are coherent, 1 when a Dutch book exists and 2 on bad input. `bounds` exits with 1 if any set is incoherent, since then no range exists. `--stake-norm l1|linf|l2` selects how stakes are bounded (their sum, each one, or their Euclidean length) and `--stake 100` scales them. `--method column-generation` generates worlds with an integer program instead of listing them; this is chosen automatically above 16 basic events. Every command has `--help` with examples.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="animations/check-dark.svg">
  <img alt="Animated terminal session of dutchbook check with three forecasts for rain, wind and both" src="animations/check-light.svg" width="760">
</picture>

## Writing events

An event name is one word (`rain`, `GDP_growth`). A name that is not a formula itself is a *basic event*. Events are combined with

- `&` and, `|` or, `~` not, `->` implies, `<->` if and only if (also `¬ ∧ ∨ → ↔`, `=>`, `<=>` and the words `not and or implies iff`),
- `exactly_one(A, B, C)` and `at_most_one(A, B, C)`.

Every new name is a new event, so a misspelt one can hide a conflict. The commands print a note when a name resembles another one or differs from it in upper and lower case only, and when it is missing from the `[atoms]` table described below. Two events that each have a forecast of their own are taken as different.

Values are `0.7` or `70%`. A shell needs quotation marks around each item, because `&`, `|` and `>` have a meaning of their own there.

## Files

The forecasts are a table with one row per forecast, separated by comma, semicolon or tab ([example](../examples/linda.csv)). The columns are

- `id`: which formula the row refers to; required
- `forecast`: a probability, or a price range such as `0.55..0.60`
- `bid`, `ask`: a price with a spread, instead of `forecast`; one side may be empty
- `weight`: confidence in the forecast, used by `repair`
- `group`: name of the forecast set, if the file holds several

Decimals need a point: a row with more cells than the header, as `rain,0,7` has, is an error.

The events file maps every id to a formula and may describe the basic events in the table `[atoms]`. If it describes some, names missing there are pointed out:

```toml
title = "The Linda problem"

[atoms]
F = "Linda is active in the feminist movement"
B = "Linda is a bank teller"

[formulas]
feminist = "F"
bank_teller = "B"
feminist_bank_teller = "F & B"
```

With several groups, `audit` prints one line per group, largest profit first, and the worst group in detail. `--group NAME` selects one.

Runnable examples are in [`examples/`](../examples): the Linda problem as a CSV audit, a real ForecastBench tuple, `frustrated_triangle.py` (coherent in every pair but not as a whole) and `conditional.py` (the chain rule as a Dutch book with a called-off bet).

## Background knowledge

Facts that hold for certain rule out worlds. They catch conflicts that the formulas alone do not show:

```bash
dutchbook check "final = 0.25" "title = 0.30" --given "title -> final"
```

A team cannot win the title without reaching the final, so the two forecasts conflict with a guaranteed profit of 0.025. In a file the same is written as

```toml
[knowledge]
always = ["title -> final"]
exactly_one = [["A", "B", "C"], ["D", "E"]]
at_most_one = [["F", "G"]]
```

Options on the command line are added to the table in the file. Knowledge that contradicts itself is an error that names the statements in conflict. All guarantees then hold in the worlds that the knowledge allows, and only there.

## Prices with a spread

A bettor buys at the ask and sells at the bid. Two hypothetical prices for the two sides of one question:

```bash
dutchbook check "yes = 0.45..0.47" "no = 0.42..0.45" --exactly-one "yes, no"
```

Buying both sides costs 0.92 and returns 1, a profit of 0.040 per unit of total stake (0.5 contracts on each side). `..0.60` gives only an ask and `0.55..` only a bid.

Decimal odds of 2.10 return 2.10 per unit of money, so a contract that pays 1 costs 1/2.10 = 0.476. `"home = odds 2.10"` enters that price as an ask without a bid, because a bookmaker sells such contracts and does not buy them; in Python the helper is `price_from_decimal_odds`.

The verdict for quotes is `NO DUTCH BOOK` when some coherent forecast fits inside all of them. That does not make every quote sensible on its own: with 0.50 to 0.90 for A and 0.60 to 0.70 for A & B, a bid of 0.50 for A is lower than it could be. The tool therefore also prints the *tightest quotes*: the lowest and highest probability each event can have in any coherent forecast that respects all quotes, here 0.60 to 0.90 for A. Outside that range the other contracts offer at least the same payoff at a better price. If a Dutch book exists, no such forecast exists; then every quote is first widened by the same amount on both sides, the smallest one that removes the Dutch book.

## Weights

`repair` moves all forecasts equally willingly. A column `weight` changes that: with weights 1 and 4, moving the second forecast costs four times as much. The guarantee then refers to the Brier score with the same weights. The unweighted score can rise in some worlds, and the output says so. Only ratios of weights matter, and weights of one reproduce the unweighted result exactly.

## Reading the output

- **Guaranteed profit** is what the bets win in the worst world, per unit of total stake. A stake of 1 on an event is one contract that pays 1 if the event happens.
- **Conflict** lists forecasts that cannot all hold and of which every smaller selection can. It is minimal in that sense, not necessarily the smallest one, and a file can contain further conflicts. The search prefers forecasts with a large guaranteed profit, so that a conflict of substance is shown rather than one that only comes from rounding.
- **Distance to coherence** is the same incoherence measured by the largest change (sup-norm), the sum of changes (ℓ1) and the Euclidean length of the change.
- **Within rounding of the inputs** means that changes smaller than the last printed digit of the forecasts remove the conflict.
- **Net payoff in the generated worlds** appears above 16 basic events. The table then lists only worlds that the search came across, by the events of the bets. The guaranteed profit still holds in all worlds, up to the tolerance of the integer program ([methodology, section 8](methodology.md#8-column-generation-for-many-events)).
- **Closest coherent forecasts** minimise the squared change. The line below states the improvement of the Brier score that is certain.

## JSON output

`--json` prints one JSON document and nothing else to standard output; `--json FILE` writes it to a file and keeps the normal output. For `audit` and `check` every entry of `groups` has

- `coherent`, `guaranteed_profit`, `stake_norm`, `distances` (`linf`, `l1`, `l2`; above 16 basic events only `l2` and the one that equals the profit). For quotes `coherent` means that no Dutch book exists, not that every quote is as tight as possible
- `forecasts` by id, and `quotes` with `bid` and `ask` if a spread was given (`null` for a missing side)
- `conflict` with `ids` and `profit_per_unit_stake`
- `orders` with `side`, `price` and `stake`, and `payoffs` per world; `all_worlds_listed` is false when these are only the generated ones

The document also has `notes`, the remarks on event names that are printed to standard error. `check` adds `repaired`, or for quotes `coherent_quotes` (the tightest quotes) and `widening`. `repair`, `bounds` and `forecastbench` follow the same pattern.

For `repair` two fields state the improvement of the score. `guaranteed_improvement` is the divergence between repaired and given forecasts, by which the score improves in every world if the repair is exact. `min_improvement` is the figure to rely on: the smallest improvement over all worlds, or, when worlds are generated, the divergence less `duality_gap`, the most by which the repair can miss the exact one.

## Python

```python
import dutchbook as db

# Weights, and the certificate of the repair.
r = db.repair(["rain", "wind", "rain & wind"], [0.70, 0.40, 0.55], weights=[1, 1, 4])
print(r.repaired.round(3).tolist(), f"{r.certificate.min_improvement:.4f}")

# Exactly one of three candidates wins; quotes are (bid, ask), None for a missing side.
race = ["A", "B", "C"]
quotes = [(0.44, 0.46), (0.30, 0.33), (None, 0.15)]
m = db.audit(race, quotes=quotes, given=[db.exactly_one(race)])
print("profit against the quotes:", round(m.book.profit, 3))
for o in m.book.orders(m.forecasts, race):
    print(f"  {o.side} {o.label} at {o.price:.2f}, stake {o.stake:.3f}")

# The Linda problem: a conjunction priced above one of its conjuncts.
a = db.audit(["B", "F & B"], [0.15, 0.35], labels=["bank teller", "feminist and bank teller"])
print(f"Linda: profit {a.book.profit:.3f}")
```

```text
[0.7, 0.52, 0.52] 0.0180
profit against the quotes: 0.02
  BUY A at 0.46, stake 0.333
  BUY B at 0.33, stake 0.333
  BUY C at 0.15, stake 0.333
Linda: profit 0.100
```

- `audit`, `repair`, `extension_bounds`, `find_dutch_book_cg` and the conditional functions take `given=[...]`; `audit` and `extension_bounds` take `quotes=[...]`.
- `minimal_conflict` returns the positions of the conflicting forecasts, `coherent_quotes` the tightest quotes, for any number of events.
- Conditional events are written `"B given A"`; `check_conditional_coherence` and `find_conditional_dutch_book` take them.
- Formula sets over more than 16 basic events are handled by column generation automatically (`method="auto"`); `extension_bounds` and `coherent_quotes` generate worlds as well when there are too many to list.
