"""
Chapter 14 - Budget optimisation from a fitted model.

This is what an MMM is actually for. A model with saturation curves has an
opinion about where the next dollar works hardest, which means you can
optimise against it: find the allocation that maximises revenue for a fixed
total spend.

It is also where a badly identified model does the most damage, because the
optimiser will act decisively on whatever the model believed. This script
runs the optimisation against three sets of parameters - the truth, a
well-identified model, and a collinear one - and prices the difference.

Uses the fitted saturation shapes directly rather than re-fitting, so it runs
in seconds. Run 03 and 04 first if you want to see where the parameters came
from.

Run:  python 05_budget_optimization.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import (
    MMM_CHANNELS,
    banner,
    geometric_adstock,
    hill_saturation,
    kv,
    make_mmm_data,
)


def annual_response(
    weekly_spend: dict[str, float],
    params: dict,
    n_weeks: int = 52,
) -> float:
    """
    Total revenue contribution from a steady weekly spend level, over a year.

    Steady-state simplification: because the adstock weights are normalised to
    sum to 1, a constant weekly spend produces an adstocked value equal to that
    spend. So the annual contribution is just 52 weeks of the saturated
    response.

    Real optimisation works over a flighting schedule rather than a flat
    level, and flighting itself affects the answer - a pulsed plan and a flat
    plan at the same annual budget do not produce the same revenue under a
    saturating response. The flat version is enough to show what the optimiser
    does and where it goes wrong.
    """
    total = 0.0
    for channel, spend in weekly_spend.items():
        p = params[channel]
        total += p["beta"] * hill_saturation(np.array([spend]), p["k"], p["s"])[0]
    return float(total * n_weeks)


def optimise_budget(
    params: dict,
    total_weekly_budget: float,
    channels: list[str],
    min_share: float = 0.02,
) -> dict[str, float]:
    """
    Find the weekly allocation maximising modelled revenue for a fixed budget.

    `min_share` keeps a floor under each channel. Without one, an optimiser
    will happily zero out a channel entirely on the strength of a point
    estimate - which is both operationally unrealistic and a good way to find
    out your model was wrong the expensive way.
    """
    n = len(channels)

    def negative_revenue(x: np.ndarray) -> float:
        return -annual_response(dict(zip(channels, x)), params)

    constraints = [
        {"type": "eq", "fun": lambda x: x.sum() - total_weekly_budget}
    ]
    floor = total_weekly_budget * min_share
    bounds = [(floor, total_weekly_budget)] * n

    best, best_value = None, np.inf
    # A few starting points, because a saturating objective with an
    # equality constraint is not convex and SLSQP can stall.
    for start in [
        np.full(n, total_weekly_budget / n),
        *[
            np.where(np.arange(n) == i, total_weekly_budget * 0.55,
                     total_weekly_budget * 0.45 / (n - 1))
            for i in range(n)
        ],
    ]:
        result = minimize(
            negative_revenue,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-9},
        )
        if result.success and result.fun < best_value:
            best, best_value = result.x, result.fun

    if best is None:
        best = np.full(n, total_weekly_budget / n)
    return dict(zip(channels, best))


def marginal_roi(params: dict, weekly_spend: dict[str, float]) -> dict[str, float]:
    """Marginal ROI per channel at a given allocation, by finite difference."""
    out = {}
    for channel, spend in weekly_spend.items():
        p = params[channel]
        bump = max(spend * 0.01, 1.0)
        lo = p["beta"] * hill_saturation(np.array([spend]), p["k"], p["s"])[0]
        hi = p["beta"] * hill_saturation(np.array([spend + bump]), p["k"], p["s"])[0]
        out[channel] = float((hi - lo) / bump)
    return out


def main() -> None:
    df, truth = make_mmm_data()
    current = {
        c: float(df[f"{c}_spend"].mean()) for c in MMM_CHANNELS
    }
    budget = sum(current.values())

    banner("THE CURRENT PLAN")
    rows = []
    mroi_true = marginal_roi(truth["params"], current)
    for channel in MMM_CHANNELS:
        rows.append(
            {
                "channel": channel,
                "weekly_spend": round(current[channel], 0),
                "share": round(current[channel] / budget, 3),
                "true_marginal_roi": round(mroi_true[channel], 2),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    kv("Total weekly budget", f"{budget:,.0f}")
    kv("Annual revenue contribution", f"{annual_response(current, truth['params']):,.0f}")
    print()
    print(
        "Note how far apart the marginal ROIs are. That spread is the whole\n"
        "opportunity: at an optimum, marginal ROI is equal across channels,\n"
        "because if one channel returned more at the margin you would move\n"
        "money into it. Unequal marginal returns mean money is in the wrong\n"
        "place."
    )

    banner("THE OPTIMAL PLAN, IF YOU KNEW THE TRUTH")
    optimal = optimise_budget(truth["params"], budget, MMM_CHANNELS)
    mroi_opt = marginal_roi(truth["params"], optimal)

    rows = []
    for channel in MMM_CHANNELS:
        rows.append(
            {
                "channel": channel,
                "current": round(current[channel], 0),
                "optimal": round(optimal[channel], 0),
                "change_pct": round(
                    (optimal[channel] / current[channel] - 1) * 100, 1
                ),
                "marginal_roi_after": round(mroi_opt[channel], 2),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    current_revenue = annual_response(current, truth["params"])
    optimal_revenue = annual_response(optimal, truth["params"])
    kv("Annual revenue, current plan", f"{current_revenue:,.0f}")
    kv("Annual revenue, optimal plan", f"{optimal_revenue:,.0f}")
    kv("Gain", f"{optimal_revenue - current_revenue:,.0f} "
                f"({optimal_revenue / current_revenue - 1:+.1%})")
    print()
    print(
        "Same total budget, reallocated. The marginal ROIs after optimisation\n"
        "are much closer together than they were, which is the signature of an\n"
        "allocation that has stopped leaving money on the table.\n\n"
        "This is the single most valuable thing an MMM produces, and it is\n"
        "worth noticing that it required no extra spend at all."
    )

    banner("WHAT HAPPENS WHEN THE MODEL IS WRONG")
    print(
        "Script 02 showed a collinear model that very nearly swapped TV and\n"
        "video. Here is what the optimiser does with that belief, priced\n"
        "against the real response curves.\n"
    )

    # The collinear model's recovered contribution shares, from script 02.
    # Scale each channel's beta by how far that model's share was from truth,
    # which reproduces its belief about relative channel value.
    distorted = {c: dict(truth["params"][c]) for c in MMM_CHANNELS}
    distortion = {
        "tv": 18.4 / 36.7,
        "video": 39.5 / 15.9,
        "paid_search": 13.4 / 22.3,
        "paid_social": 28.6 / 25.1,
    }
    for channel, factor in distortion.items():
        distorted[channel]["beta"] = truth["params"][channel]["beta"] * factor

    wrong_plan = optimise_budget(distorted, budget, MMM_CHANNELS)

    rows = []
    for channel in MMM_CHANNELS:
        rows.append(
            {
                "channel": channel,
                "current": round(current[channel], 0),
                "optimal_true": round(optimal[channel], 0),
                "optimal_per_bad_model": round(wrong_plan[channel], 0),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()

    wrong_revenue = annual_response(wrong_plan, truth["params"])
    kv("Annual revenue, current plan", f"{current_revenue:,.0f}")
    kv("Annual revenue, best possible", f"{optimal_revenue:,.0f}")
    kv("Annual revenue, bad model's plan", f"{wrong_revenue:,.0f}")
    print()
    kv("Bad plan vs doing nothing", f"{wrong_revenue / current_revenue - 1:+.2%}")
    kv("Bad plan vs the best available", f"{wrong_revenue / optimal_revenue - 1:+.2%}")
    print()
    if wrong_revenue < current_revenue:
        gap = current_revenue - wrong_revenue
        print(
            "The bad model's plan is WORSE THAN DOING NOTHING. Acting on it\n"
            f"destroys roughly {gap:,.0f} of annual revenue against the allocation\n"
            "you already had - and forgoes the gain you could have captured on\n"
            "top of that.\n\n"
            "Look at what it did: cut TV to the operational floor and more than\n"
            "doubled video. It had TV and video confused, so it moved money out\n"
            "of the channel that was working and into the one that was not, with\n"
            "complete conviction."
        )
    else:
        print(
            "The bad model's plan still beats the current allocation, but it\n"
            "captures only a fraction of the available gain - and it gets there\n"
            "by moving money in some directions that are actively wrong."
        )
    print()
    print(
        "This is the practical cost of the collinearity problem, and it is why\n"
        "the diagnostics in script 02 matter. The optimiser cannot tell a\n"
        "well-identified parameter from a badly identified one. It takes the\n"
        "point estimates and acts on them decisively."
    )

    banner("OPTIMISING UNDER UNCERTAINTY")
    print(
        "The honest way to use this is not to hand the optimiser point\n"
        "estimates at all.\n\n"
        "Run the optimisation once per posterior draw and you get a\n"
        "DISTRIBUTION of recommended allocations rather than a single plan.\n"
        "Where that distribution is tight, the recommendation is real. Where it\n"
        "is wide - which is exactly what happens to a collinear channel - the\n"
        "model is telling you it does not know, and the right response is a\n"
        "smaller move and an experiment.\n\n"
        "Three rules that follow from all of this.\n\n"
        "MOVE IN STEPS. A model that says triple paid search is extrapolating\n"
        "beyond the spend range it ever observed. Move 20%, measure, move\n"
        "again. The saturation curve you fitted is best supported near where\n"
        "you have actually spent.\n\n"
        "KEEP FLOORS AND CEILINGS. An optimiser handed an unconstrained\n"
        "problem will zero out channels on the strength of a point estimate.\n"
        "Operational floors are not inefficiency, they are insurance.\n\n"
        "TEST THE BIG MOVES BEFORE MAKING THEM. If the optimiser wants a large\n"
        "reallocation, that is the best possible candidate for the holdout in\n"
        "Chapter 11 - and the result then feeds back as a prior, which is\n"
        "script 04. That loop is the whole system."
    )


if __name__ == "__main__":
    main()
