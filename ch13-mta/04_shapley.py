"""
Chapter 13 - Shapley values.

Borrowed from cooperative game theory. Treat each channel as a player, and
ask how much it adds on average across every coalition it could join. It is
the unique allocation satisfying efficiency, symmetry, dummy and additivity,
which is a real fairness guarantee and the reason Shapley has the prestige it
does in this field.

Two things this script shows, and the first one is a trap:

  1. The result depends entirely on how you define the characteristic
     function v(). One natural definition makes Shapley mathematically
     IDENTICAL to linear attribution.
  2. Fairness is not accuracy. A perfectly fair division of a biased quantity
     is still biased.

Run:  python 04_shapley.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import CHANNELS, banner, kv, make_journey_data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mta_models import (
    _coalition_values,
    aumann_shapley_credit,
    heuristic_credit,
    shapley_credit_exact,
    shapley_credit_sampled,
)


def main() -> None:
    df, truth = make_journey_data(n_users=200_000)
    paths = df["path"].tolist()
    converted = df["converted"].to_numpy()

    banner("THE CHARACTERISTIC FUNCTION DECIDES EVERYTHING")
    print(
        "Shapley needs v(S): the value achievable by the coalition S. Two\n"
        "definitions both look entirely reasonable.\n\n"
        "  rate  : v(S) = conversion RATE among users reachable with only the\n"
        "          channels in S\n"
        "  count : v(S) = NUMBER of conversions from journeys whose channel set\n"
        "          is a subset of S\n"
    )

    rate = shapley_credit_exact(paths, converted, CHANNELS, mode="rate")
    count = shapley_credit_exact(paths, converted, CHANNELS, mode="count")
    linear = heuristic_credit(paths, converted, CHANNELS, rule="linear")

    comparison = pd.DataFrame(
        {
            "shapley_rate_pct": (rate * 100).round(2),
            "shapley_count_pct": (count * 100).round(2),
            "linear_pct": (linear * 100).round(2),
        }
    )
    print(comparison.to_string())
    print()
    max_gap = float((count - linear).abs().max())
    print(
        f"Look at the last two columns. Largest difference anywhere: "
        f"{max_gap:.2e}.\n\n"
        "They are the same model.\n\n"
        "This is not a coincidence or an artefact of this dataset. Under the\n"
        "count definition, each converting journey is a unanimity game on its\n"
        "own channel set - the coalition only has value once every channel in\n"
        "the path is present. The Shapley value of a unanimity game is provably\n"
        "an equal split among its members. Summed over journeys, that is linear\n"
        "attribution exactly.\n\n"
        "So one defensible-sounding choice of v() buys you linear attribution\n"
        "at 2^n times the computational cost, with the word 'Shapley' attached\n"
        "to it. If a vendor tells you they use Shapley values, the useful\n"
        "follow-up question is what their characteristic function is."
    )

    banner("EXACT VERSUS SAMPLED")
    start = time.perf_counter()
    exact = shapley_credit_exact(paths, converted, CHANNELS, mode="rate")
    exact_time = time.perf_counter() - start

    rows = []
    for n_perm in [50, 200, 1000, 5000]:
        start = time.perf_counter()
        sampled = shapley_credit_sampled(
            paths, converted, CHANNELS, n_permutations=n_perm, seed=7, mode="rate"
        )
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "permutations": n_perm,
                "max_abs_error_pp": round(float((sampled - exact).abs().max() * 100), 3),
                "seconds": round(elapsed, 3),
            }
        )
    print(f"Exact (2^{len(CHANNELS)} = {2 ** len(CHANNELS)} coalitions): "
          f"{exact_time:.3f}s\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "The sampled version converges to the exact one, which is the check\n"
        "that both are implemented correctly.\n\n"
        "With five channels you would never bother sampling - exact is instant.\n"
        "The cost is 2^n coalitions, so twenty channels is about a million and\n"
        "still fine, thirty is a billion and not. Sampling is what you reach\n"
        "for past that point, and the error falls as the square root of the\n"
        "number of permutations."
    )

    banner("THE COALITION VALUES THEMSELVES")
    values = _coalition_values(paths, converted, CHANNELS, mode="rate")
    bit = {c: 1 << i for i, c in enumerate(CHANNELS)}

    interesting = [
        ("(no channels)", 0),
        ("display only", bit["display"]),
        ("branded_search only", bit["branded_search"]),
        ("display + branded_search", bit["display"] | bit["branded_search"]),
        ("display + paid_social", bit["display"] | bit["paid_social"]),
        ("everything", (1 << len(CHANNELS)) - 1),
    ]
    rows = [
        {"coalition": label, "conversion_rate": round(values[mask], 4)}
        for label, mask in interesting
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "The empty coalition is the conversion rate among users no campaign\n"
        "touched, and it is not zero - some people buy anyway. Shapley\n"
        "allocates only v(everything) minus v(nothing), so that baseline is\n"
        "excluded from the split rather than handed out as marketing credit.\n"
        "Models that skip this step credit marketing for the whole base.\n\n"
        "Notice that 'branded_search only' has a high conversion rate on its\n"
        "own. The users in that cell selected themselves into it by searching\n"
        "the brand. The coalition value is high because of who they are, not\n"
        "what the ad did - and Shapley has no way to separate the two."
    )

    banner("AUMANN-SHAPLEY: THE CONTINUOUS ANALOGUE")
    print(
        "Everything above treats a channel as a binary player: present in the\n"
        "path, or not. But you do not control presence, you control VOLUME -\n"
        "spend, impressions, frequency. A user who saw display six times is not\n"
        "in the same position as one who saw it once.\n\n"
        "Aumann-Shapley is the Shapley value for infinitely divisible inputs.\n"
        "It asks what the marginal unit of a channel's volume contributed,\n"
        "via the diagonal formula:\n\n"
        "    phi_i = x_i * integral[0..1] dv/dx_i (t * x) dt\n\n"
        "Walk from the origin out to the observed volume vector along a\n"
        "straight ray, accumulate each channel's marginal contribution on the\n"
        "way, scale by its volume.\n\n"
        "Note this is NOT what shapley_credit_sampled does. That approximates\n"
        "the DISCRETE value and converges to the exact figure above.\n"
        "Aumann-Shapley answers a different question.\n"
    )
    aumann, diagnostics = aumann_shapley_credit(
        df, CHANNELS, return_diagnostics=True
    )
    kv("Allocated total", f"{diagnostics['allocated']:,.1f}")
    kv("v(x) - v(0)", f"{diagnostics['v_x_minus_v_0']:,.1f}")
    kv("Efficiency error", f"{diagnostics['efficiency_error']:.2e}")
    print()
    print(
        "Efficiency holds to numerical integration error, which is the\n"
        "correctness check - the diagonal formula guarantees the values sum to\n"
        "v(x) - v(0), so a large discrepancy means a bug in the gradient.\n"
    )
    side_by_side = pd.DataFrame(
        {
            "discrete_shapley_pct": (rate * 100).round(2),
            "aumann_shapley_pct": (aumann * 100).round(2),
        }
    )
    print(side_by_side.to_string())
    print()
    print("Fitted response coefficients (on log1p of frequency):\n")
    for channel, beta in diagnostics["coefficients"].items():
        print(f"  {channel:16s} {beta:+.4f}")
    print()
    print(
        "Those coefficients are where the whole thing comes apart.\n\n"
        "Aumann-Shapley needs v() evaluable at volumes you never observed, so\n"
        "it needs a RESPONSE MODEL rather than just the observed coalitions -\n"
        "here a logistic regression on log frequency. Fitting that surface on\n"
        "observational data is precisely where the confounding enters, and it\n"
        "enters harder than it does for discrete Shapley.\n\n"
        "The model gives branded search a coefficient roughly twenty times\n"
        "display's, because branded search volume genuinely does predict\n"
        "conversion in this data. It predicts it because people who search your\n"
        "brand repeatedly have already decided to buy. The regression cannot\n"
        "tell prediction from causation, and the integral faithfully propagates\n"
        "whatever the regression believed.\n\n"
        "So the more sophisticated estimand ends up MORE biased, not less.\n"
        "Script 05 puts a number on it."
    )

    banner("FAIRNESS IS NOT ACCURACY")
    print(
        "The Shapley axioms are genuinely attractive. Efficiency: the shares\n"
        "add up. Symmetry: two channels that contribute identically get equal\n"
        "credit. Dummy: a channel that adds nothing gets nothing. Additivity:\n"
        "the allocation composes sensibly across periods.\n\n"
        "All four hold here, and in the Aumann-Shapley version too. The\n"
        "results are still wrong, and script 05 shows by how much.\n\n"
        "The axioms govern how credit is divided given v(). They say nothing\n"
        "about whether v() measures what a channel caused. Here v() is\n"
        "estimated from data in which exposure is confounded with intent, so\n"
        "Shapley divides a biased quantity impeccably fairly.\n\n"
        "Sophistication in the allocation step cannot repair a bias in the\n"
        "quantity being allocated. That is the single most useful thing to\n"
        "understand about MTA."
    )


if __name__ == "__main__":
    main()
