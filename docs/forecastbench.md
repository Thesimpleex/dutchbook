# The ForecastBench audit

The main experiment audits the combination questions of [ForecastBench](https://www.forecastbench.org/) (Karger et al., ICLR 2025): pairs of binary questions $A,B$ for which language models gave the two marginals $P(A), P(B)$ and the four joint cells $P(A\wedge B)$, $P(A\wedge\neg B)$, $P(\neg A\wedge B)$, $P(\neg A\wedge\neg B)$. One such set of six forecasts is called a tuple. All numbers below come from `scripts/reproduce_all.py` on the snapshot pinned in [`results.json`](results.json): 841,393 tuples from 268 model configurations over 13 rounds (800,583 of them resolved), after dropping imputed forecasts and incomplete tuples. How tuples are built, which configuration is excluded and how each metric is defined is described in [methodology, section 10](methodology.md#10-the-forecastbench-audit).

**CAVEAT, READ FIRST: part of the incoherence is an elicitation artefact.** ForecastBench elicited each of the four joint cells in a *separate prompt* (the code that selected one of four prompts per cell is `combo_index` in `src/helpers/model_eval.py`; combination questions were removed in commits `83c0661` and `20ea01f`, issue [#149](https://github.com/forecastingresearch/forecastbench/issues/149), because they were not being scored). A model that forecasts every cell on its own will not make them sum to one, so part of the incoherence below is a property of the protocol and not of what the model believes. The mean sum of the four cells is 1.61. The **renormalised baseline** rescales the four cells to sum to one and keeps the marginals; the marginal-versus-joint inconsistency that remains is the more robust finding. The marginals were also elicited in their own prompts, so even that is robust only to the sum-to-one artefact.

## Incoherence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/incoherence-by-model-dark.png">
  <img alt="Bar chart of the mean guaranteed profit per unit of total stake for 53 zero-shot model configurations, as stated and after renormalising the four joint cells" src="figures/incoherence-by-model-light.png" width="860">
</picture>

*Mean guaranteed profit per unit of total stake (the sup-norm distance to the coherent polytope), one row per zero-shot configuration with at least 1,000 tuples, sorted by the value as stated.*

- Pooled over all tuples the mean guaranteed profit is **0.211** per unit of total stake (95% bootstrap interval over question pairs 0.209 to 0.214) as stated and **0.073** (0.072 to 0.074) after renormalising: about two thirds of it disappears once the cells are forced to sum to one.
- Forecasts are rounded, so nearly every tuple (99.93%) is formally incoherent. Counting only material profits: 87.3% of tuples admit at least 5% per unit of stake and 77.1% at least 10%. After renormalising, 52.4% (51.8% to 53.0%) still admit at least 5% and 24.1% at least 10%.
- Across the 53 zero-shot configurations with at least 1,000 tuples the mean profit ranges from 0.100 (GPT-5-2025-08-07, one round) to 0.504 (GPT-3.5-Turbo-0125, one round), with a median of 0.231. Configurations differ in rounds and question mix, so the ranking is descriptive and not a controlled comparison.
- After renormalising, none of those configurations reaches zero: the mean profit lies between 0.031 and 0.146 across those 53.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/arbitrage-distribution-dark.png">
  <img alt="Share of tuples above a given guaranteed profit, as stated and after renormalising" src="figures/arbitrage-distribution-light.png" width="860">
</picture>

**Tuples exactly at a threshold.** Many tuples have a profit of exactly 1%, 5% or 10%, because forecasts are round numbers. The shares above compare the output of the linear program with the threshold directly, so rounding in the last bits decides whether such a tuple counts. They are therefore slightly too low. With every tie counted (tolerance $10^{-9}$; section `extensions.threshold_ties` of the results file):

- At least 1%: 96.7% becomes 96.9% as stated, and 90.0% stays at 90.0% renormalised
- At least 5%: 87.3% becomes 88.3% as stated (14,120 tuples lie exactly at 5%), and 52.4% becomes 52.9% renormalised
- At least 10%: 77.1% becomes 78.1% as stated, and 24.1% becomes 24.4% renormalised

Means, medians and Brier scores are not affected.

## Repair

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/brier-before-after-dark.png">
  <img alt="Brier score of all six forecasts and of the four joint cells, as stated, renormalised and repaired" src="figures/brier-before-after-light.png" width="860">
</picture>

*Brier score on the 800,583 resolved tuples (mean squared error over the forecasts).*

- Replacing every tuple by its Euclidean projection onto the coherent polytope lowers the pooled Brier score from **0.2054** to **0.1640** (gain 0.0414, interval 0.0406 to 0.0421). Renormalising only reaches 0.1699, and makes the whole vector worse in 25.4% of tuples; the projection makes it worse in none.
- **Dominance certificate: zero violations.** For every one of the 841,393 tuples and each of its four possible worlds, $\mathrm{Brier}(q,w)-\mathrm{Brier}(p^{\ast},w)\ge\|p^{\ast}-q\|^2$ holds up to $2\cdot10^{-15}$. The 0.08% of resolved tuples (623) whose score does not improve by more than $10^{-12}$ are coherent or lie within $2\cdot10^{-6}$ of the coherent set.
- The guarantee is for the vector as a whole. The Brier score of the four joint cells alone falls on average (0.2154 to 0.1529) but rises for 13.8% of tuples; the [methodology](methodology.md#the-accuracy-dominance-certificate) has a two-line example.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="animations/repair-path-dark.gif">
  <img alt="Animation: the pooled Brier score falls as every forecast moves toward its repaired value" src="animations/repair-path-light.gif" width="760">
</picture>

*Moving every forecast a fraction of the way to its projection: the pooled Brier score falls along the whole path, and no tuple scores worse than unrepaired at any of the 21 points computed.*

## One tuple in detail

The files [`examples/forecastbench_tuple.csv`](../examples/forecastbench_tuple.csv) and [`.toml`](../examples/forecastbench_tuple.toml) hold a real tuple. The four joint outcomes sum to 1.44, so a bettor who sells all four contracts at the stated prices collects 1.44 and pays 1 in every world.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/audit-dark.png">
  <img alt="Terminal output of dutchbook audit for one ForecastBench tuple: verdict, conflict, bets and payoff in every world" src="screenshots/audit-light.png" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/repair-dark.png">
  <img alt="Terminal output of dutchbook repair for the same tuple: forecasts before and after, and the improvement in every world" src="screenshots/repair-light.png" width="860">
</picture>

## The leaderboard from the command line

`dutchbook forecastbench` runs the audit for one round (`--round 2024-07-21`) or all of them. It downloads the snapshot (133 MB) into `data/raw/` below the current directory on first use; `--raw-dir` and `--cache-dir` choose other places and `--no-download` works with an existing copy. `--html report.html` writes a self-contained report; the one for the full audit is [`forecastbench-report.html`](forecastbench-report.html).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/leaderboard-dark.png">
  <img alt="Terminal output of dutchbook forecastbench for round 2024-07-21: model configurations sorted by mean guaranteed profit" src="screenshots/leaderboard-light.png" width="860">
</picture>

<img alt="First page of the HTML report: key figures, caveat and the chart of guaranteed profit by model configuration" src="screenshots/report-light.png" width="720">

## Local versus global coherence

The tuples of one model configuration, round and resolution date also form a graph: questions are nodes, pairs are edges. To isolate global effects, every pair table was first replaced by the closest joint table with the model's own marginals (so each pair is coherent and pairs agree on shared marginals), and the whole graph was then audited against one joint distribution over all its questions, by column generation for components above 10 atoms.

For three zero-shot configurations (Claude-3-5-Sonnet-20240620, GPT-4o-2024-05-13, Llama-3.3-70B-Instruct-Turbo; 2,415 components with at most 30 questions, 461 larger components skipped for runtime), the **1,948 components that are trees admit no Dutch book at all**, as the theorem requires, while **37 of the 467 components with a cycle (7.9%)** do, with a guaranteed profit of up to 0.088 per unit of total stake. Local coherence therefore does not imply global coherence on real forecasts, but the effect is small next to the pairwise incoherence above.

## Limits of this experiment

- **Elicitation.** The caveat above applies to every number; the renormalised baseline controls for one artefact only. A joint elicitation (all four cells in one prompt) would be needed to separate belief from protocol, and this repository does not run any model.
- **Rounding and materiality.** The thresholds of 1%, 5% and 10% per unit of stake are conventions, not tests; 1.7% of raw and 5.5% of renormalised tuples lie below 0.005, the largest distance that rounding to two decimals can produce.
- **Dependence.** The same question pair is forecast by many configurations, in several rounds and at several horizons. Intervals are bootstrapped over pairs, but pooled means weight configurations by their number of tuples, and the leaderboard compares configurations that saw different rounds.

## Reproducing and data licence

`python scripts/reproduce_all.py` downloads the snapshot, solves the exact linear program and the projection for every tuple, and rewrites `docs/results.json`, the figures, the animations, the report and the screenshots. A cold run, download included, took about 10 minutes on a ten-core laptop (fewer cores take proportionally longer); results are cached under `data/cache/`. The run is deterministic given the snapshot: the results file records the snapshot's URL, ETag, size, SHA-256 and download date (2026-10-04), the last resolution date observed (2026-08-31), package versions and the seed of the bootstrap. A newer snapshot has later resolutions and will give slightly different numbers. Individual steps are in `scripts/`; `python scripts/check_readme.py` compares the numbers quoted in the documentation with the results file.

ForecastBench processed forecast sets and question sets: Karger et al., [forecastbench.org](https://www.forecastbench.org/) and [github.com/forecastingresearch/forecastbench-datasets](https://github.com/forecastingresearch/forecastbench-datasets), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The data are downloaded at run time into the gitignored `data/raw/` and are not part of this repository. The numbers in `docs/results.json`, the figures, the report and the example tuple under `examples/` (the question texts are quoted from the question set) are derived from that data and are shared under the same licence with attribution to the ForecastBench authors. Questions about real events appear only as forecasting examples, not as a statement about those events.
