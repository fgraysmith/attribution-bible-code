"""
Chapter 13 - Validating MTA against experimental ground truth.

This is the script that matters.

Every model in 02, 03 and 04 produced a confident table of credit shares.
None of them had any way to check itself. Here we check all of them at once,
against the only thing that can settle it: what actually happens when you
switch a channel off.

In a simulation you get to run the perfect holdout. For each channel, we
simulate the world with it and the world without it, and take the difference
in conversions. That difference includes the whole cascade - suppressing an
upper-funnel channel also means fewer people get retargeted and fewer people
search the brand, because those exposures depended on the earlier ones.

A real geo holdout measures that cascade too. An attribution model, looking
only at the paths that did happen, cannot.

Run:  python 05_validate_against_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import (
    CHANNELS,
    banner,
    kv,
    make_journey_data,
    true_incremental_contribution,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mta_models import all_models

N_USERS = 200_000
N_REPS = 10


def main() -> None:
    banner("THE GROUND TRUTH")
    print(
        f"Running {N_REPS} simulated holdout experiments on "
        f"{N_USERS:,} users per arm.\n"
        "For each channel: the world with it, minus the world without it.\n"
    )
    truth_table = true_incremental_contribution(n_users=N_USERS, n_reps=N_REPS)

    display = truth_table.copy()
    display["incremental_mean"] = display["incremental_mean"].round(0).astype(int)
    display["incremental_se"] = display["incremental_se"].round(0).astype(int)
    display["true_share_pct"] = (display["true_share"] * 100).round(1)
    print(
        display[["channel", "incremental_mean", "incremental_se", "true_share_pct"]]
        .to_string(index=False)
    )
    print()
    kv("Total incremental conversions", f"{int(truth_table.incremental_mean.sum()):,}")
    kv("Total conversions observed", f"{int(truth_table.base_total.iloc[0]):,}")
    share_incremental = (
        truth_table.incremental_mean.sum() / truth_table.base_total.iloc[0]
    )
    kv("Share of conversions marketing caused", f"{share_incremental:.1%}")
    print()
    print(
        "Worth pausing on that last number. Most conversions in this business\n"
        "would have happened without any marketing at all. Every model in this\n"
        "chapter allocates 100% of credit across the channels, which means they\n"
        "are dividing up a quantity several times larger than the one marketing\n"
        "actually produced.\n\n"
        "That is a separate error from getting the ratios wrong, and it is the\n"
        "reason MTA output cannot be read as ROI."
    )

    banner("WHAT EVERY MODEL SAID")
    df, _ = make_journey_data(n_users=N_USERS)
    models = all_models(df, CHANNELS, seed=5)

    truth_share = truth_table.set_index("channel")["true_share"]
    combined = models.copy()
    combined.loc["TRUE (experiment)"] = truth_share

    print((combined * 100).round(1).to_string())
    print()
    print("The bottom row is the answer. Every row above it is a guess.")

    banner("ERROR BY MODEL")
    errors = []
    for name in models.index:
        est = models.loc[name]
        err = est - truth_share
        errors.append(
            {
                "model": name,
                "mean_abs_error_pp": round(float(err.abs().mean() * 100), 2),
                "max_abs_error_pp": round(float(err.abs().max() * 100), 2),
                "worst_channel": str(err.abs().idxmax()),
            }
        )
    error_table = pd.DataFrame(errors).sort_values("mean_abs_error_pp")
    print(error_table.to_string(index=False))
    print()
    best = error_table.iloc[0]
    print(
        f"Best performer here: {best['model']}, and its average channel is "
        f"still off by {best['mean_abs_error_pp']:.1f} percentage points.\n\n"
        "No model in this comparison is usable as a measure of incrementality.\n"
        "The ranking between them is close to irrelevant next to the gap\n"
        "between all of them and the truth."
    )

    banner("THE BRANDED SEARCH PROBLEM, QUANTIFIED")
    bs_truth = float(truth_share["branded_search"])
    rows = []
    for name in models.index:
        est = float(models.loc[name, "branded_search"])
        rows.append(
            {
                "model": name,
                "says_pct": round(est * 100, 1),
                "truth_pct": round(bs_truth * 100, 1),
                "overstated_by": f"{est / bs_truth:.0f}x" if bs_truth > 0 else "n/a",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "This is the single most expensive error in applied attribution, and\n"
        "every model makes it except the one that cannot structurally make it.\n\n"
        "first_touch looks respectable on this channel for a reason that gives\n"
        "it no credit: branded search is almost always the LAST touch in these\n"
        "paths, and first_touch assigns nothing to a last touch. It is right\n"
        "here by construction and badly wrong about the first touch in\n"
        "exchange. A broken clock.\n\n"
        "The practical consequence: an organisation reading any of these tables\n"
        "would conclude branded search is among its best-performing channels,\n"
        "and would fund it accordingly. The money would be almost entirely\n"
        "wasted, and nothing in the reporting would ever say so."
    )

    banner("WHICH WAY EACH MODEL IS WRONG")
    upper = ["display", "video"]
    lower = ["retargeting", "branded_search"]
    direction = pd.DataFrame(
        {
            "upper_funnel_pct": (models[upper].sum(axis=1) * 100).round(1),
            "lower_funnel_pct": (models[lower].sum(axis=1) * 100).round(1),
        }
    )
    direction.loc["TRUE (experiment)"] = [
        round(float(truth_share[upper].sum() * 100), 1),
        round(float(truth_share[lower].sum() * 100), 1),
    ]
    print(direction.to_string())
    print()
    print(
        "The bias has a consistent direction. Every model except first_touch\n"
        "understates the upper funnel and overstates the lower funnel, because\n"
        "lower-funnel channels are targeted at people who already intend to\n"
        "buy, so they appear in converting paths far more often than they\n"
        "deserve credit for.\n\n"
        "This is the Chapter 3 display problem, measured. An organisation\n"
        "optimising on MTA will cut upper-funnel spend, watch lower-funnel\n"
        "performance degrade some months later, and have no way to connect the\n"
        "two events."
    )

    banner("CALIBRATION: WHAT ONE EXPERIMENT BUYS YOU")
    print(
        "You cannot hold out every channel every quarter. The realistic\n"
        "question is what a SINGLE experiment is worth.\n\n"
        "So: run one holdout on branded search - the channel with the most\n"
        "money and the most doubt attached - derive one scaling factor, apply\n"
        "it, and renormalise. Nothing else gets touched.\n"
    )

    # Use the Markov model as the base. It scores mid-table above, but it is
    # the model worth deploying: its question has the right shape, and unlike
    # first_touch it is not accidentally right about one channel. Calibrating
    # the model you would actually run is the useful demonstration.
    base_model = "markov_removal"
    est = models.loc[base_model]

    factor = float(truth_share["branded_search"] / est["branded_search"])
    one_cal = est.copy()
    one_cal["branded_search"] = est["branded_search"] * factor
    one_cal = one_cal / one_cal.sum()

    out = pd.DataFrame(
        {
            "raw_pct": (est * 100).round(1),
            "after_one_holdout_pct": (one_cal * 100).round(1),
            "truth_pct": (truth_share * 100).round(1),
        }
    )
    print(f"Base model: {base_model}. One holdout, on branded search only.\n")
    print(out.to_string())
    print()
    kv("Scaling factor derived for branded search", f"{factor:.3f}")
    raw_err = float((est - truth_share).abs().mean() * 100)
    cal_err = float((one_cal - truth_share).abs().mean() * 100)
    kv("Mean abs error before", f"{raw_err:.2f} pp")
    kv("Mean abs error after", f"{cal_err:.2f} pp")
    kv("Improvement", f"{(1 - cal_err / raw_err):.0%}")
    print()
    print(
        "One experiment, on one channel, and the whole table improves - because\n"
        "credit is a fixed pie. Scaling down the channel that was stealing it\n"
        "hands the rest back to the channels that earned it.\n\n"
        "That is the cheapest measurement upgrade available to most\n"
        "organisations, and it is the practical form of the Chapter 6 argument."
    )

    banner("THE CEILING, AND WHY YOU WILL NOT REACH IT")
    full = est * (truth_share / est)
    full = full / full.sum()
    ceiling = pd.DataFrame(
        {
            "scaling_factor": (truth_share / est).round(3),
            "fully_calibrated_pct": (full * 100).round(1),
            "truth_pct": (truth_share * 100).round(1),
        }
    )
    print(ceiling.to_string())
    print()
    print(
        "Calibrate every channel and you recover the truth exactly - which is\n"
        "circular, because the factors were derived FROM the truth. Read this\n"
        "table as the shape of the correction, not as an achievable result.\n\n"
        "The shape is the useful part. Branded search needs scaling down by\n"
        f"roughly {1 / float(truth_share['branded_search'] / est['branded_search']):.0f}x. "
        "Paid social and display need scaling up. Any\n"
        "organisation running MTA uncalibrated is making decisions on numbers\n"
        "distorted in that direction, by roughly that much.\n\n"
        "Two real constraints. Getting every factor needs a holdout on every\n"
        "channel, which nobody can afford - so you calibrate the two or three\n"
        "where the money and the doubt are largest. And a factor is only valid\n"
        "near the spend level you tested at, because response curves are\n"
        "non-linear. An experiment run at one budget tells you little about\n"
        "performance at triple it."
    )

    banner("THE HONEST POSITION")
    print(
        "MTA is a budgeting and pacing tool, not an incrementality measure.\n\n"
        "It is genuinely good at relative comparison WITHIN a channel - which\n"
        "campaign, which creative, which audience is pulling its weight against\n"
        "the others. Those comparisons share the same bias, so it largely\n"
        "cancels.\n\n"
        "It is not reliable for deciding what a channel is worth in total, and\n"
        "it should never be the basis for cutting a channel entirely. The error\n"
        "bars above are the reason.\n\n"
        "Run it for the daily decisions. Calibrate it against experiments.\n"
        "Never let it set the budget envelope on its own."
    )


if __name__ == "__main__":
    main()
