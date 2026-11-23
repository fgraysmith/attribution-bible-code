# Chapter 13 — Implementing a Multi-Touch Attribution Model

```bash
python 01_path_construction.py           # the data, and the problem in it
python 02_heuristic_models.py            # last/first/linear/decay/position
python 03_markov_removal.py              # the best-founded MTA model
python 04_shapley.py                     # game theory, and a trap
python 05_validate_against_experiment.py # the one that matters
```

All five run in a few seconds. `mta_models.py` holds the implementations; the numbered scripts import from it. Ten models across four families: five heuristics, Markov removal effects (exact solve and simulated), discrete Shapley (exact and Monte Carlo), and Aumann-Shapley over continuous exposure volume.

## The setup

200,000 simulated users. Five channels, each with a **known** true causal effect on conversion. Every user has a latent purchase intent that drives both their exposure and their outcome — which is the attribution problem in one sentence, because intent is never in the path data.

The exposure model is a cascade. Upper-funnel channels are untargeted. Retargeting requires a prior site visit, which depends on intent *and* earlier exposure. Branded search depends heavily on intent and on prior awareness. So lower-funnel presence is partly a *consequence* of intent rather than a cause of the sale.

Ground truth comes from simulated holdouts: for each channel, the world with it minus the world without it, averaged over 10 replications. Suppressing display also reduces how many people later get retargeted and search the brand, so the holdout captures the whole cascade — exactly as a real geo test would, and exactly as an attribution model cannot.

## What each one establishes

**01 — Path construction.** The data model, why non-converting paths have to be in it, and the confounding visible before any model runs. The presence table is the chapter in miniature: ranking channels by their observational signal gives almost the exact inverse of ranking them by true effect. Branded search has the strongest signal (1.9× over-representation in converting paths) and the weakest true effect.

**02 — Heuristics.** Five rules, five different answers. The channel most sensitive to the choice moves across a 12× range depending on which rule you pick — same data, same journeys, one modelling choice nobody outside the analytics team ever sees.

**03 — Markov removal effects.** The best-founded model here, and the one worth deploying. It reproduces the observed conversion rate to several decimals, which is the implementation check. It still gives branded search the *largest* removal effect of any channel, against the smallest true effect — because deleting a node from a graph fitted on confounded data is not the same experiment as switching a channel off in the world.

**04 — Shapley values.** Three findings. First, a trap: define v(S) as a count of conversions from subset journeys and Shapley becomes *mathematically identical to linear attribution* — verified to 7.7e-15 here. Each journey reduces to a unanimity game, whose Shapley value is provably an equal split. So one defensible-sounding choice buys you linear attribution at 2^n times the cost. Ask any vendor what their characteristic function is.

Second, Aumann-Shapley — the continuous analogue, for volume rather than presence, computed by the diagonal formula. Efficiency verifies to numerical integration error. It is also the *worst* of the ten models, because it needs a fitted response surface rather than just observed coalitions, and the regression hands branded search a coefficient twenty times display's. The more a method relies on a response model, the more of the confounding it absorbs.

Third: fairness is not accuracy. All four Shapley axioms hold in both implementations, and three of them are among the four worst performers.

**05 — Validation.** The payoff. Every model against ground truth:

| | upper funnel | branded search | mean abs error |
|---|---|---|---|
| truth | 50.3% | 3.7% | — |
| Aumann-Shapley | 8.3% | 53.4% | 23.9 pp |
| last touch | 16.1% | 59.1% | 23.2 pp |
| Shapley (exact) | 14.8% | 44.1% | 20.1 pp |
| Markov (exact) | 39.0% | 26.6% | 11.7 pp |
| first touch | 73.5% | 4.7% | 9.7 pp |

Three things fall out of it:

- **The ranking is close to the inverse of methodological sophistication.** Aumann-Shapley is worst of ten, discrete Shapley third and fourth worst, and linear attribution — which consults the data about nothing — places second. Last touch overstates branded search 16×, Aumann-Shapley 14×, discrete Shapley 12×, Markov 7×.
- **Only 23.6% of conversions were caused by marketing at all**, yet every model allocates 100% of credit. That is a separate error from getting the ratios wrong, and it is why MTA output cannot be read as ROI.
- **One holdout on one channel cuts mean error by 47%** (11.7 → 6.2 pp). Credit is a fixed pie, so scaling down the channel that was stealing it hands the rest back. That is the cheapest measurement upgrade most organisations have available.

`first_touch` scores best and deserves no credit for it: branded search is almost always the last touch here, and first-touch structurally cannot credit a last touch. It is right about one channel by construction and 21 points wrong about paid social in exchange.

The exact and simulated Markov versions agree to within 0.3 pp, which is the calibration check between them.
