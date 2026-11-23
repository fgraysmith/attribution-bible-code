# The Marketing Attribution Bible — Code Companion

Working Python code for the technical chapters of *The Marketing Attribution Bible*.

Every script runs standalone, generates its own synthetic data, and recovers a **known ground truth** — so you can check that an estimator actually works before you trust it on data where you will never find out.

No API keys, no credentials, no proprietary data. Clone it and run it.

---

## Quick start

```bash
git clone https://github.com/fgraysmith/attribution-bible-code.git
cd attribution-bible-code
pip install -r requirements.txt

python ch12-experiments/01_power_and_mde.py
```

Python 3.10 or later.

---

## What's here

### `ch12-experiments/` — Evaluating a controlled experiment

| Script | What it covers |
|---|---|
| `01_power_and_mde.py` | Minimum detectable effect; the detectable-vs-plausible comparison that decides whether a test is worth running |
| `02_difference_in_differences.py` | DiD by hand, by regression with fixed effects, cluster-robust standard errors, and randomisation inference |
| `03_synthetic_control.py` | Weighted donor pools, why you aggregate treated markets, pre-period fit diagnostics, placebo inference |
| `04_cuped.py` | Variance reduction from pre-period data — the precision of a 1.25x larger experiment, free |
| `05_peeking_problem.py` | Why "stop when significant" quadruples your false positive rate, and two corrections that fix it |

### `ch13-mta/` — Implementing multi-touch attribution

| Script | What it covers |
|---|---|
| `mta_models.py` | Ten models: heuristics, Markov removal effects (exact and simulated), discrete Shapley (exact and sampled), Aumann-Shapley |
| `01_path_construction.py` | The path data model, non-converting paths, and the confounding visible in raw data |
| `02_heuristic_models.py` | Last/first/linear/time-decay/position-based, and how much the choice of rule moves the answer |
| `03_markov_removal.py` | Transition matrices, removal effects, exact solve vs simulation, and why the best-founded MTA model still misattributes |
| `04_shapley.py` | Coalition values, exact vs sampled, Aumann-Shapley by the diagonal formula — and the v() choice that makes Shapley identical to linear |
| `05_validate_against_experiment.py` | All ten models against simulated-holdout ground truth; calibration |

### `ch14-mmm/` — Implementing a marketing mix model

| Script | What it covers |
|---|---|
| `mmm_model.py` | A Bayesian MMM in PyMC, hand-rolled so every assumption is visible |
| `01_adstock_saturation.py` | Geometric adstock, Hill saturation, and marginal vs average ROI |
| `02_collinearity.py` | The Chapter 4 trap: identical fit, 24x worse parameter recovery, and the VIF that warns you |
| `03_fit_and_check.py` | Bayesian fit, convergence, posterior predictive checks — and why they all pass on a wrong model |
| `04_experiment_priors.py` | Converting an experimental iROAS into a prior; 64% error reduction from two holdouts |
| `05_budget_optimization.py` | Optimising allocation, and the 10% revenue destroyed by acting on a collinear model |

### `ch15-identity-resolution/` — Implementing identity resolution

| Script | What it covers |
|---|---|
| `idr_matching.py` | Five similarity measures and seven blocking strategies, implemented from scratch |
| `01_deterministic_vs_probabilistic.py` | Why exact matching finds 9% of genuine pairs, and normalisation 45% |
| `02_similarity_measures.py` | What each measure misses; why Jaro-Winkler's prefix bonus backfires on company names |
| `03_blocking.py` | 5.9M pairs, the recall ceiling blocking imposes, and why unioning cheap keys beats intersecting them |
| `04_classifier_and_threshold.py` | Learned weights, base-rate correction, and the precision plateau no threshold can beat |
| `05_downstream_impact.py` | Identity errors propagated into MTA: the bias, its direction, and why last touch is immune |

### `shared/synthetic_data.py`

Data generators used across chapters. Each returns `(dataframe, truth_dict)` where `truth_dict` contains the real parameter values.

The generators are deliberately realistic in the ways that matter for the methods being demonstrated:

- **AR(1) noise within each market.** Real weekly sales are autocorrelated, which is exactly why standard errors must be clustered. Independent noise would make clustering look unnecessary.
- **Latent common factors with market-specific loadings.** This is what makes some markets genuinely resemble others, which is what synthetic control exploits. Set `n_factors=0` and watch synthetic control stop working.
- **Seasonal ramp in the post period.** So the naive pre/post comparison is actively misleading, not merely imprecise.
- **Zero-inflated, right-skewed revenue.** Real revenue is not normally distributed, and some estimators behave differently when it isn't.
- **Exposure frequency with diminishing returns.** Journey data carries exposure *counts*, not just flags, with effects scaling on log frequency. Binary exposure would make the continuous methods (Aumann-Shapley) inapplicable and would overstate how well the discrete ones do.
- **Entity names that collide on purpose.** `make_entity_data()` reuses root words across different companies, so `Northgate Logistics` and `Northgate Holdings` are genuinely different firms. Without hard negatives, every matching method looks excellent. A small residue of names is identical after normalisation while belonging to different companies, which is what puts a real ceiling on precision.
- **Media plans that are collinear on request.** `make_mmm_data(collinear=True)` flights every channel on one shared seasonal pattern, taking mean absolute spend correlation from 0.05 to 0.83 while leaving the true contribution shares unchanged. It is the cleanest way to see that identifiability is a property of your media plan, not your estimator.

---

## A note on the numbers

Results are printed with the true value alongside the estimate, so you can see how close each method gets.

They do not match exactly, and that's the point. These estimators are unbiased, not psychic. A single run lands a couple of points either side of the truth, and the confidence intervals are there to tell you how far. If you want to see this directly, change the `seed` argument and run again.

Where a script's commentary quotes a specific number from its own output, that number comes from the default seed.

---

## Chapters

| # | Chapter | Code |
|---|---|---|
| 12 | Evaluating a Controlled Experiment | `ch12-experiments/` |
| 13 | Implementing a Multi-Touch Attribution Model | `ch13-mta/` |
| 14 | Implementing an MMM | `ch14-mmm/` |
| 15 | Implementing Identity Resolution | `ch15-identity-resolution/` |

The full series is on [LinkedIn](https://www.linkedin.com/in/frasergraysmith/).

---

## Licence

MIT. Use it, adapt it, ship it. Attribution appreciated but not required.
