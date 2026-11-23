"""
Chapter 14 - Fitting the model, and checking it properly.

Script 02 showed collinearity with ordinary least squares. This is the
Bayesian version, with the diagnostics that should accompany any MMM you
present.

The finding to watch for: the model fitted on collinear data passes its
posterior predictive check. It reproduces the observed revenue series
faithfully, its convergence statistics are acceptable, and its parameters are
substantially wrong.

Posterior predictive checks test whether the model can describe the data.
They do not test whether its parameters mean anything.

Run:  python 03_fit_and_check.py     (about a minute)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import MMM_CHANNELS, banner, kv, make_mmm_data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmm_model import fit_mmm, recovered_contributions

DRAWS, TUNE, CHAINS = 600, 800, 2


def posterior_predictive_check(idata, model, df: pd.DataFrame) -> dict:
    """
    Sample from the posterior predictive and compare to the observed series.

    Three things worth reporting:
      coverage  : share of weeks where the observed value falls inside the
                  94% predictive interval. Should be near 0.94. Much lower
                  means the model is overconfident; much higher means it is
                  so vague it cannot be wrong.
      mape      : average absolute percentage error of the predictive mean.
      interval  : mean width of the predictive interval, relative to revenue.
    """
    import pymc as pm

    with model:
        ppc = pm.sample_posterior_predictive(
            idata, progressbar=False, random_seed=1
        )

    predicted = ppc.posterior_predictive["obs"].to_numpy().reshape(-1, len(df))
    observed = df["revenue"].to_numpy()

    lower = np.percentile(predicted, 3, axis=0)
    upper = np.percentile(predicted, 97, axis=0)
    mean = predicted.mean(axis=0)

    return {
        "coverage": float(((observed >= lower) & (observed <= upper)).mean()),
        "mape": float(np.mean(np.abs(mean - observed) / observed)),
        "interval_width_pct": float(np.mean(upper - lower) / observed.mean()),
    }


def report(label: str, df: pd.DataFrame, truth: dict, seed: int) -> dict:
    banner(f"{label.upper()}")
    idata, model, diagnostics = fit_mmm(
        df, truth, draws=DRAWS, tune=TUNE, chains=CHAINS, seed=seed
    )

    print("Parameter recovery:\n")
    table = diagnostics.copy()
    table["true"] = [truth["params"][c]["beta"] for c in MMM_CHANNELS] + [
        truth["params"][c]["alpha"] for c in MMM_CHANNELS
    ]
    table["covers"] = (table["ci_low"] <= table["true"]) & (
        table["true"] <= table["ci_high"]
    )
    print(table[["mean", "sd", "ci_low", "ci_high", "true", "covers", "r_hat"]].to_string())

    print()
    worst_rhat = float(table["r_hat"].max())
    kv("Worst R-hat", f"{worst_rhat:.4f}")
    kv("Parameters whose interval covers truth", f"{int(table['covers'].sum())} of {len(table)}")

    checks = posterior_predictive_check(idata, model, df)
    print()
    print("Posterior predictive check:\n")
    kv("  94% interval coverage", f"{checks['coverage']:.1%}  (target ~94%)")
    kv("  MAPE of predictive mean", f"{checks['mape']:.2%}")
    kv("  Mean interval width", f"{checks['interval_width_pct']:.1%} of revenue")

    contributions = recovered_contributions(idata, df, truth)
    error = float(
        (contributions["est_share"] - contributions["true_share"]).abs().mean() * 100
    )
    print()
    print("Contribution shares:\n")
    out = contributions[
        ["channel", "true_share", "est_share", "covers_truth"]
    ].copy()
    out["true_share"] = (out["true_share"] * 100).round(1)
    out["est_share"] = (out["est_share"] * 100).round(1)
    print(out.to_string(index=False))
    print()
    kv("Mean absolute share error", f"{error:.2f} pp")

    return {
        "label": label,
        "mean_abs_error_pp": error,
        "ppc": checks,
        "worst_rhat": worst_rhat,
        "covers": int(table["covers"].sum()),
        "n_params": len(table),
    }


def main() -> None:
    staggered, truth_s = make_mmm_data(collinear=False)
    together, truth_t = make_mmm_data(collinear=True)

    results = [
        report("Staggered flighting", staggered, truth_s, seed=11),
        report("All channels flighted together", together, truth_t, seed=12),
    ]

    banner("THE COMPARISON THAT MATTERS")
    summary = pd.DataFrame(
        [
            {
                "model": r["label"],
                "ppc_coverage": f"{r['ppc']['coverage']:.1%}",
                "ppc_mape": f"{r['ppc']['mape']:.2%}",
                "worst_r_hat": round(r["worst_rhat"], 3),
                "params_covering_truth": f"{r['covers']}/{r['n_params']}",
                "share_error_pp": round(r["mean_abs_error_pp"], 2),
            }
            for r in results
        ]
    )
    print(summary.to_string(index=False))
    print()
    print(
        "Read the first three columns, then the last two.\n\n"
        "The predictive checks and convergence statistics are close to\n"
        "indistinguishable between the two models. Both describe their data\n"
        "well. Both sampled acceptably.\n\n"
        "The parameters are a different story, and nothing in the first three\n"
        "columns would have told you.\n\n"
        "This is the falsifiability problem from Chapter 4, stated precisely.\n"
        "An MMM tells you TV contributed some share of revenue. How would you\n"
        "know if that were wrong? Not from fit. Not from the posterior\n"
        "predictive check. Not from R-hat. Those all test whether the model is\n"
        "internally coherent and can describe what it has already seen.\n\n"
        "To find out whether a parameter is right, you need information from\n"
        "outside the time series. That is script 04."
    )

    banner("WHAT THE CHECKS ARE STILL GOOD FOR")
    print(
        "None of this makes the diagnostics useless - it makes them necessary\n"
        "and insufficient.\n\n"
        "R-HAT AND ESS tell you whether the sampler explored the posterior. A\n"
        "model that failed to converge is not a model, whatever it reports.\n"
        "Check these first; they are a gate, not evidence.\n\n"
        "POSTERIOR PREDICTIVE COVERAGE near the nominal level tells you the\n"
        "uncertainty is honestly calibrated against the data. Far below it and\n"
        "you are reporting intervals that are too narrow to be believed.\n\n"
        "OUT-OF-SAMPLE PREDICTION on held-back weeks catches overfitting,\n"
        "which the in-sample checks here cannot.\n\n"
        "Pass all three and you have a competently fitted model. Whether it\n"
        "has identified the right parameters is a separate question, with a\n"
        "separate answer."
    )


if __name__ == "__main__":
    main()
