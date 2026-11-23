"""
Chapter 14 - The collinearity trap, diagnosed.

Chapter 4 called this the most common and most invisible MMM failure: when
channels move together, the model cannot separate their effects, and it will
not tell you it is confused. It returns coefficients. They have numbers in
them. Someone puts them in a deck.

This script runs the same model on two datasets that differ in one respect -
whether the media plan was flighted on staggered schedules or all at once -
and shows what that does to the estimates.

Deliberately frequentist. The point is to see the problem in its raw form
before priors are brought in to constrain it, which is script 04.

Run:  python 02_collinearity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import (
    MMM_CHANNELS,
    MMM_TRUTH,
    banner,
    geometric_adstock,
    hill_saturation,
    kv,
    make_mmm_data,
)


def build_features(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Transform spend into adstocked, saturated features.

    Note the generous assumption being made here: we use the TRUE adstock and
    saturation parameters. A real MMM has to estimate those jointly with the
    coefficients, which is strictly harder. Everything below is therefore a
    best case, and the collinearity problem is worse in practice.
    """
    out = pd.DataFrame(index=df.index)
    for channel in MMM_CHANNELS:
        p = params[channel]
        adstocked = geometric_adstock(df[f"{channel}_spend"].to_numpy(), p["alpha"])
        out[channel] = hill_saturation(adstocked, p["k"], p["s"])
    return out


def add_controls(features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Seasonality and trend controls, as any honest specification would have."""
    out = features.copy()
    weeks = df["week"].to_numpy()
    out["trend"] = weeks / len(weeks)
    out["sin52"] = np.sin(2 * np.pi * weeks / 52.0)
    out["cos52"] = np.cos(2 * np.pi * weeks / 52.0)
    # The Q4 lift is in the data-generating process, so a correctly specified
    # model has to control for it. Chapter 4's warning about omitted controls
    # applies here: leave this out and its effect gets reassigned to whichever
    # channel happened to be running in Q4.
    out["q4"] = (((weeks % 52) >= 44) & ((weeks % 52) <= 50)).astype(float)
    return out


def variance_inflation(design: pd.DataFrame) -> pd.Series:
    """
    VIF per column: 1 / (1 - R^2) from regressing each column on the others.

    Rule of thumb: above 5 is worth investigating, above 10 means the
    coefficient is barely identified. It is the cheapest diagnostic available
    and almost nobody reports it.
    """
    vifs = {}
    for col in design.columns:
        others = design.drop(columns=[col])
        model = sm.OLS(design[col], sm.add_constant(others)).fit()
        vifs[col] = 1.0 / max(1.0 - model.rsquared, 1e-12)
    return pd.Series(vifs)


def fit_and_report(df: pd.DataFrame, truth: dict) -> dict:
    """Fit the regression and return recovered contribution shares."""
    features = add_controls(build_features(df, truth["params"]), df)
    y = df["revenue"].to_numpy()
    model = sm.OLS(y, sm.add_constant(features)).fit()

    est_contribution = {}
    for channel in MMM_CHANNELS:
        est_contribution[channel] = float(
            model.params[channel] * features[channel].sum()
        )
    total = sum(est_contribution.values())
    shares = {c: est_contribution[c] / total for c in MMM_CHANNELS}

    return {
        "model": model,
        "features": features,
        "est_contribution": est_contribution,
        "est_share": shares,
        "r_squared": float(model.rsquared),
        "coef": {c: float(model.params[c]) for c in MMM_CHANNELS},
        "se": {c: float(model.bse[c]) for c in MMM_CHANNELS},
    }


def main() -> None:
    staggered, truth_s = make_mmm_data(collinear=False)
    together, truth_t = make_mmm_data(collinear=True)

    banner("TWO MEDIA PLANS, SAME UNDERLYING TRUTH")
    for label, frame in [("staggered flighting", staggered), ("all at once", together)]:
        spend_cols = [f"{c}_spend" for c in MMM_CHANNELS]
        corr = frame[spend_cols].corr().to_numpy()
        off_diagonal = np.abs(corr[np.triu_indices(len(MMM_CHANNELS), 1)])
        kv(f"{label}: mean |spend correlation|", f"{off_diagonal.mean():.3f}")
        kv(f"{label}: max |spend correlation|", f"{off_diagonal.max():.3f}")
    print()
    print(
        "Identical response parameters, identical true contribution shares.\n"
        "The only difference is whether the channels were flighted on their own\n"
        "schedules or ramped and cut together on one seasonal pattern.\n\n"
        "The second one is what most real media plans look like."
    )

    banner("BOTH MODELS FIT BEAUTIFULLY")
    results_s = fit_and_report(staggered, truth_s)
    results_t = fit_and_report(together, truth_t)
    kv("R-squared, staggered", f"{results_s['r_squared']:.4f}")
    kv("R-squared, all at once", f"{results_t['r_squared']:.4f}")
    print()
    print(
        "Here is the problem in one line. Both models explain the historical\n"
        "data almost perfectly, the collinear one very slightly BETTER, and\n"
        "R-squared gives you no warning whatsoever about which one you can\n"
        "trust.\n\n"
        "This is why Chapter 10 treats model fit as a red-flag answer to 'how\n"
        "do you know the model is right?'"
    )

    banner("BUT ONLY ONE RECOVERS THE TRUTH")
    comparison = pd.DataFrame(
        {
            "true_share": pd.Series(truth_s["contribution_share"]),
            "staggered": pd.Series(results_s["est_share"]),
            "all_at_once": pd.Series(results_t["est_share"]),
        }
    ).reindex(MMM_CHANNELS)
    print((comparison * 100).round(1).to_string())
    print()
    err_s = float((comparison["staggered"] - comparison["true_share"]).abs().mean() * 100)
    err_t = float((comparison["all_at_once"] - comparison["true_share"]).abs().mean() * 100)
    kv("Mean abs error, staggered", f"{err_s:.2f} pp")
    kv("Mean abs error, all at once", f"{err_t:.2f} pp")
    print()
    print(
        "Same truth, same estimator, same quality of fit. The media plan alone\n"
        "determines whether the model can see what it is looking for.\n\n"
        "Look at what the collinear model did to TV and video specifically:\n"
        "it has very nearly swapped them. TV is the largest true contributor\n"
        "and gets reported at half its real share; video is the smallest and\n"
        "gets reported at more than double. A budget built on that table would\n"
        "move money in precisely the wrong direction, and the fit statistics\n"
        "would raise no objection."
    )

    banner("THE DIAGNOSTIC THAT WOULD HAVE WARNED YOU")
    vif_s = variance_inflation(results_s["features"][MMM_CHANNELS])
    vif_t = variance_inflation(results_t["features"][MMM_CHANNELS])
    vif = pd.DataFrame({"staggered": vif_s.round(1), "all_at_once": vif_t.round(1)})
    print(vif.to_string())
    print()
    print(
        "Variance inflation factors. Above 5 deserves investigation, above 10\n"
        "means the coefficient is barely identified by the data.\n\n"
        "The right-hand column is screaming. The left-hand column is fine. The\n"
        "R-squared figures above were indistinguishable.\n\n"
        "VIF takes one line of code and almost nobody reports it alongside\n"
        "their contribution chart."
    )

    banner("STANDARD ERRORS TELL THE SAME STORY")
    se = pd.DataFrame(
        {
            "coef_staggered": pd.Series(results_s["coef"]),
            "se_staggered": pd.Series(results_s["se"]),
            "coef_together": pd.Series(results_t["coef"]),
            "se_together": pd.Series(results_t["se"]),
        }
    ).reindex(MMM_CHANNELS)
    se["se_ratio"] = (se["se_together"] / se["se_staggered"]).round(1)
    print(se.round(0).to_string())
    print()
    print(
        "Standard errors inflate by a large multiple under collinearity, which\n"
        "is the model telling you - in the one place people tend not to look -\n"
        "that it cannot pin these coefficients down.\n\n"
        "Report intervals rather than point estimates and this problem becomes\n"
        "visible to anyone reading the output. Report point estimates and it\n"
        "stays invisible until a budget decision goes wrong."
    )

    banner("SPECIFICATION SENSITIVITY: THE REAL TELL")
    print(
        "Chapter 4 claimed that under high collinearity, dropping one control\n"
        "variable can move a channel's contribution by a third. Here is that\n"
        "test: refit each model without the seasonal terms and see how far the\n"
        "contribution shares move.\n"
    )
    rows = []
    for label, frame, truth_d, full in [
        ("staggered", staggered, truth_s, results_s),
        ("all_at_once", together, truth_t, results_t),
    ]:
        features = build_features(frame, truth_d["params"])
        features["trend"] = frame["week"].to_numpy() / len(frame)
        model = sm.OLS(frame["revenue"].to_numpy(), sm.add_constant(features)).fit()
        contribution = {
            c: float(model.params[c] * features[c].sum()) for c in MMM_CHANNELS
        }
        total = sum(contribution.values())
        reduced = {c: contribution[c] / total for c in MMM_CHANNELS}
        shift = max(
            abs(reduced[c] - full["est_share"][c]) / full["est_share"][c]
            for c in MMM_CHANNELS
        )
        rows.append({"dataset": label, "largest_relative_shift": f"{shift:.0%}"})
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "Dropping genuine controls hurts any model - seasonality is a real\n"
        "driver here, so removing it is a serious misspecification either way,\n"
        "and even the well-identified model moves substantially.\n\n"
        "But the collinear model moves roughly three times as far, into\n"
        "territory where a channel's contribution can more than triple on a\n"
        "specification choice nobody outside the analytics team would ever see.\n\n"
        "That is the practical definition of an unidentified model: the answer\n"
        "depends more on your modelling decisions than on your data."
    )

    banner("WHAT TO ACTUALLY DO")
    print(
        "The defences, in order of how much they help.\n\n"
        "UPSTREAM, AND BY FAR THE BEST. Stagger your channel flights. Vary\n"
        "regionally. Build holdouts into the media plan as standing practice.\n"
        "The best thing you can do for next year's model is create variation in\n"
        "this year's media plan - which is the deeper reason the supply chain\n"
        "crisis in Chapter 4 turned out to be useful.\n\n"
        "PRIORS. Bayesian estimation constrains the space of plausible answers,\n"
        "so the model is not free to put a channel anywhere the data permits.\n"
        "This is script 04, and it is the best available fix for data you have\n"
        "already collected.\n\n"
        "DIAGNOSTICS AND HONEST INTERVALS. VIF and wide credible intervals will\n"
        "not fix the estimate, but they stop you presenting a number as though\n"
        "it were pinned down. That is worth a great deal on its own.\n\n"
        "What does not work: a more sophisticated model on the same\n"
        "uninformative data. If two channels always moved together, no\n"
        "estimator can tell you which one did the work. The information is not\n"
        "in the data, and nothing recovers information that was never there."
    )


if __name__ == "__main__":
    main()
