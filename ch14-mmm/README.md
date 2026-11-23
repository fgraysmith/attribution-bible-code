# Chapter 14 — Implementing an MMM

```bash
python 01_adstock_saturation.py    # the transformations, and marginal vs average ROI
python 02_collinearity.py          # the Chapter 4 trap, quantified (OLS)
python 03_fit_and_check.py         # Bayesian fit + diagnostics          (~2 min)
python 04_experiment_priors.py     # experiment -> prior -> better model (~2 min)
python 05_budget_optimization.py   # what the model is for, and what it costs to be wrong
```

Scripts 03 and 04 need PyMC and take a couple of minutes each; the other three are near-instant. `mmm_model.py` holds the model.

## The setup

Four channels (TV, video, paid search, paid social), 156 weeks, with **known** adstock decay, saturation parameters and response scale per channel. Marketing accounts for roughly 40% of revenue.

Two variants of the same underlying truth:

- **staggered** — each channel on its own flighting cycle, mean absolute spend correlation **0.05**
- **collinear** — every channel ramping and cutting together on one seasonal pattern, mean absolute spend correlation **0.83**

Identical response parameters, identical true contribution shares. The only difference is the media plan — which is the point.

A note on honesty: `mmm_model.py` estimates response scale and adstock decay but **fixes the saturation parameters at their true values**. A production MMM estimates those jointly, and separating adstock decay from saturation curvature is a known identifiability problem. Every result here is therefore a best case.

## What each one establishes

**01 — Adstock and saturation.** Where the modeller's judgement lives. Geometric decay at 0.15 versus 0.75 is the difference between a channel that's finished in a fortnight and one still working two months later. Hill saturation is why a model has an opinion about where extra money stops working.

The section worth reading twice is marginal versus average ROI. Marginal sits below average for three of four channels — that's what saturation means — but paid search comes out at parity, because a Hill curve with slope above 1 is S-shaped, and a channel sitting near the inflection has a locally straight response curve. **Budget decisions need the marginal number**, and an experiment measures something closer to marginal than average. So a lift test coming in below your MMM's reported ROI may not be a contradiction at all.

**02 — The collinearity trap.** Same estimator, same truth, two media plans:

| | R² | mean share error | VIF range |
|---|---|---|---|
| staggered | 0.958 | **0.57 pp** | 1.0 |
| collinear | 0.960 | **13.58 pp** | 4.4 – 18.3 |

The collinear model fits *slightly better* and gets TV and video close to backwards — TV is the largest true contributor and is reported at half its share; video is the smallest and is reported at more than double. Standard errors inflate 6–12×, and dropping the seasonal controls moves contributions by 220% versus 69%.

VIF takes one line of code and almost nobody reports it next to their contribution chart.

**03 — Fitting and checking.** The Bayesian version, and the sharpest demonstration of Chapter 4's falsifiability problem:

| | PPC coverage | PPC MAPE | worst R-hat | params covering truth | share error |
|---|---|---|---|---|---|
| staggered | 94.9% | 1.30% | 1.004 | 8/8 | **1.55 pp** |
| collinear | 94.2% | 1.33% | 1.008 | 6/8 | **10.39 pp** |

Every standard diagnostic is effectively identical. The parameters differ by a factor of seven. Posterior predictive checks test whether a model can *describe* its data; they say nothing about whether its parameters mean anything.

One subtlety: in the collinear fit, the `beta_tv` interval **excludes** the true value, while the posterior SD is enormous and the contribution-level intervals are wide enough to cover truth. The model is simultaneously honestly uncertain and badly wrong — the interval is the only part of the output telling the truth.

**04 — Experiment to prior.** Chapter 6 argued one experiment should improve every estimate a model produces, and was explicit that its evidence transferred priors between *markets*, not from an *experiment*. This closes that gap.

Two simulated eight-week geo holdouts on the collinear dataset, converted to priors via `beta_implied = (iROAS × test_spend) / D`, where D depends only on the spend path and response shape:

| | mean share error | intervals covering truth |
|---|---|---|
| default priors | 9.78 pp | 3 of 4 |
| informed priors (2 channels) | **3.47 pp** | **4 of 4** |

**A 64% error reduction from two experiments** — and the coverage failure on TV was repaired. Note that the untested channels improved too: shares sum to one, so pinning down two constrains the others by arithmetic.

Both measured iROAS values came in *above* the truth, and the implied betas inherited that error. The prior doesn't have to be right to help; it has to beat "anything goes."

**05 — Budget optimisation.** What an MMM is for, and what it costs when it's wrong.

Optimising against the true parameters gains **+4.7% revenue on the same budget**, with marginal ROIs converging to ~1.52 across all channels — the signature of an allocation that's stopped leaving money on the table.

Optimising against the collinear model's beliefs **destroys 2.78M of annual revenue, 10.1% worse than doing nothing.** It floors TV and more than doubles video, with complete conviction. The optimiser cannot distinguish a well-identified parameter from a badly identified one.
