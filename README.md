# dutchbook

Checks whether a set of probability forecasts can all be true at once, shows which of them conflict, and computes the closest forecasts that fit together. For evaluation researchers, forecasting teams and students who work with probabilities of related events.

[![CI](https://github.com/Thesimpleex/dutchbook/actions/workflows/ci.yml/badge.svg)](https://github.com/Thesimpleex/dutchbook/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Try it in one minute

Rain is forecast at 70%, wind at 40%, and rain with wind at 55%. Rain with wind cannot be more likely than wind alone:

```bash
pip install git+https://github.com/Thesimpleex/dutchbook
dutchbook check "rain = 0.7" "wind = 40%" "rain & wind = 0.55"
```

```text
INCOHERENT  a Dutch book guarantees 0.075 per unit of total stake
  a Dutch book is a set of bets that wins in every possible world

Conflict: these 2 of 3 forecasts cannot both hold
  wind         0.40
  rain ∧ wind  0.55

Bets at the forecaster's own prices
#   Side   Contract on   Price   Stake   Cash now
─────────────────────────────────────────────────
1   BUY    wind           0.40   0.500     -0.200
2   SELL   rain ∧ wind    0.55   0.500     +0.275

Closest coherent forecasts
Forecast of   Given   Repaired    Change
────────────────────────────────────────
rain           0.70       0.70    0.0000
wind           0.40      0.475   +0.0750
rain ∧ wind    0.55      0.475   -0.0750
Brier score: better by at least 0.0112 in every world
```

The output is shortened: the full one also lists the payoff of the bets in every world. The Brier score is the squared error of a forecast, so lower is better. Hence the last line: whatever the weather, the repaired forecasts score better than the original ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/coherent-range-dark.png">
  <img alt="Line chart: with rain at 70% and wind at 40%, the guaranteed profit is zero while the forecast for both lies between 10% and 40% and rises outside that range; at 55% it is 0.075" src="docs/figures/coherent-range-light.png" width="860">
</picture>

## What you can do with it

- **See a complete example:** `dutchbook demo`, also `dutchbook demo election` and `dutchbook demo market`
- **Check a few forecasts without files:** `dutchbook check "A = 0.6" "A & B = 0.7"`
- **State what is certain:** `dutchbook check "final = 0.25" "title = 0.30" --given "title -> final"`, or `--exactly-one "A, B, C"`
- **Check prices with a spread:** `dutchbook check "yes = 0.55..0.60" "no = 0.30..0.35" --exactly-one "yes, no"`; betting odds are written `odds 2.10`
- **Work with files:** `dutchbook init` writes a starter CSV and TOML; then `dutchbook audit forecasts.csv --spec events.toml`
- **Repair forecasts,** trusting some more than others (`weight` column): `dutchbook repair forecasts.csv --spec events.toml --out repaired.csv`
- **Bound a further event:** `dutchbook bounds repaired.csv --spec events.toml --formula "rain | wind"`; the forecasts have to be coherent, hence the repaired file
- **Audit language-model forecasts:** `dutchbook forecastbench --round 2024-07-21` (downloads the data on first use)
- **Process the result elsewhere:** `--json` prints machine-readable output; `audit` and `check` exit with 0 (no Dutch book), 1 (Dutch book found) or 2 (bad input)

From Python:

```python
import dutchbook as db

formulas = ["rain", "wind", "rain & wind"]
q = [0.70, 0.40, 0.55]

a = db.audit(formulas, q)
print(a.coherent, round(a.book.profit, 3))
print("conflict:", [formulas[j] for j in db.minimal_conflict(formulas, q)])
print("repaired:", db.repair(formulas, q).repaired.round(3).tolist())

b = db.extension_bounds(["rain", "wind"], [0.70, 0.40], "rain & wind")
print(f"rain & wind must lie in [{b.lower:.2f}, {b.upper:.2f}]")
```

```text
False 0.075
conflict: ['wind', 'rain & wind']
repaired: [0.7, 0.475, 0.475]
rain & wind must lie in [0.10, 0.40]
```

File formats, quotes, weights, conditional forecasts and the JSON fields are described in the [guide](docs/guide.md).

## Key results

The main experiment audits [ForecastBench](https://www.forecastbench.org/) (Karger et al. 2025), a public benchmark in which language models forecast real events. For pairs of questions A and B the models gave six numbers: A, B and the four joint outcomes. One such set of six is a *tuple*. The audit covers 841,393 tuples from 268 model configurations in 13 rounds; 800,583 of them are resolved, meaning the outcome is known.

**CAVEAT, READ FIRST: part of this incoherence comes from the way the questions were asked.** ForecastBench asked for each of the four joint outcomes in a separate prompt. A model that answers every prompt on its own will not make the four sum to one; their mean sum is 1.61. The *renormalised* values rescale the four outcomes to sum to one and keep A and B as stated. What remains after that is the more robust finding, although A and B were also asked for in prompts of their own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/incoherence-by-model-dark.png">
  <img alt="Bar chart of the mean guaranteed profit per unit of total stake for 53 zero-shot model configurations, as stated and after renormalising" src="docs/figures/incoherence-by-model-light.png" width="860">
</picture>

- **None of the 53 zero-shot configurations shown is coherent.** Over all tuples the mean guaranteed profit is **0.211** per unit of total stake (95% interval 0.209 to 0.214) as stated and **0.073** (0.072 to 0.074) after renormalising.
- **Most of it is material.** Forecasts are rounded, so 99.93% of the tuples are formally incoherent. A profit of at least 5% is available on 88.3% of them as stated and on 52.9% after renormalising. Version 0.1.0 gave 87.3% and 52.4%, see the [changelog](CHANGELOG.md).
- **The repair improves accuracy without using outcomes.** The Brier score falls from **0.2054** to **0.1640** (gain 0.0414, interval 0.0406 to 0.0421); renormalising reaches 0.1699. The repair makes the score worse in none of the resolved tuples, renormalising in 25.4%.
- **The guarantee held everywhere:** no violation in any of the 841,393 tuples and each of its four possible worlds.

Ranges by model, distributions, the graph experiment (coherent in every pair, incoherent as a whole) and the full data description are in [docs/forecastbench.md](docs/forecastbench.md); the self-contained report is [docs/forecastbench-report.html](docs/forecastbench-report.html).

## Method

Each *world* is one combination of true and false events that logic, and stated background knowledge, allows. A set of forecasts is *coherent* if some mixture of worlds produces all of them.

- **Finding the bets.** A linear program looks for stakes that win in every world. By de Finetti's theorem they exist exactly when the forecasts are incoherent, and by linear-programming duality the largest profit per unit of total stake equals the distance to the nearest coherent forecasts, measured by the largest single change. With a spread, the bets buy at the ask and sell at the bid.
- **Repairing.** The repaired forecasts are the coherent ones with the smallest squared distance to the original. By the theorem of Joyce (1998) and Predd et al. (2009) their Brier score, summed over all forecasts, is lower in every world. Each repair is checked against that claim, world by world; above 16 basic events this covers the generated worlds, and a bound covers the others.
- **Naming the conflict.** Forecasts are dropped one at a time as long as the rest stays incoherent. What is left cannot be reduced further; it need not be the smallest conflict by count.
- **Many events.** Above 16 basic events (single names such as `rain`) an integer program generates the worlds that matter instead of listing all of them. Guarantees then rest on its lower bound, and so on the tolerances of the solver.

Derivations, and which parts are standard and which are not, are in [docs/methodology.md](docs/methodology.md).

## Validation

The extremes over seeded random instances are stored in [docs/results.json](docs/results.json). Two checks compare programs of the package that reach the same value in different ways:

- Profit against distance (duality), 2,000 instances: largest difference 1.3e-13
- Program for quotes against program for single forecasts, bid equal to ask, 1,000 instances: largest difference 5.5e-15

The others use references that share no code with the package: closed forms, enumeration of all vertices or supports, and a separately written linear program over truth tables from plain Python.

- Repair, 1,449 instances against exact enumeration: largest difference 1.6e-14
- Profit against quotes, 1,000 instances against vertex enumeration: largest difference 1.0e-16
- Background knowledge, 300 instances, with listed and with generated worlds: largest difference 3.3e-11
- Conflicts, 500 instances: every one is incoherent and becomes coherent when any single forecast is dropped
- 17 to 25 basic events, 100 instances with a known answer: no false Dutch book; largest error of profit and tightest quotes 2.9e-13

## Limitations

- **Coherent is not accurate.** Forecasts can fit together and still be poor. The repair lowers the total Brier score in every world; it does not say that each single forecast improves or that the result is calibrated.
- **Knowledge is taken as true.** The guarantees hold in the worlds that the stated knowledge allows. If it turns out to be wrong, they are void.
- **Weights change the guarantee.** A weighted repair is guaranteed in the weighted Brier score only. In 303 of 1,000 random instances the unweighted score rises in some world. Weights are not available for the log score.
- **Quotes.** "No Dutch book" means that no bets win for sure, not that every quote is as tight as it could be. The profit counts contracts of payoff 1, not money, and ignores fees and depth.
- **Size.** Time depends on how the events are linked. For 30 events and the 29 pairs of neighbours, `check` with quotes took about 5 seconds on a laptop. Random audits of 21 to 30 events with background knowledge, quotes and mixed connectives took up to about half a minute; deeply nested formulas can take longer. The largest question graphs audited had 30 events.
- **ForecastBench.** The caveat above applies to every number of that experiment, and configurations saw different rounds, so the ranking is descriptive.

## Reproducing

```bash
git clone https://github.com/Thesimpleex/dutchbook && cd dutchbook
pip install -e ".[dev,docs]"
pytest                             # no network needed
python scripts/reproduce_all.py    # needs the ForecastBench snapshot of 2026-10-03, see below
```

The published numbers rest on the ForecastBench snapshot of 2026-10-03 (downloaded 2026-10-04, checksum in `docs/results.json`). **The public archive as of 2026-12-26 cannot reproduce them:** it no longer contains the prompt variants "zero shot" and "scratchpad", 103 of the 268 configurations. With any snapshot other than the published one the script stops before it writes a file; `--skip forecastbench pairwise screenshots` runs the steps that need no ForecastBench data. The 165 configurations in both archives give nearly the same shares in both, see [what the current download reproduces](docs/forecastbench.md#what-the-current-download-reproduces).

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

**Licence.** Code: MIT. The ForecastBench data are licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and are not part of this repository; the results, figures and the example derived from them are shared under the same licence, with attribution to the ForecastBench authors.

## References

- de Finetti, B. (1937). La prévision: ses lois logiques, ses sources subjectives. *Annales de l'Institut Henri Poincaré* 7, 1-68.
- Joyce, J. M. (1998). A nonpragmatic vindication of probabilism. *Philosophy of Science* 65(4), 575-603.
- Karger, E. et al. (2025). ForecastBench: A dynamic benchmark of AI forecasting capabilities. *ICLR 2025*.
- Predd, J. B. et al. (2009). Probabilistic coherence and proper scoring rules. *IEEE Transactions on Information Theory* 55(10), 4786-4792.
- Walley, P. (1991). *Statistical Reasoning with Imprecise Probabilities*. Chapman and Hall.

The complete list is in [docs/methodology.md](docs/methodology.md#references).
