"""
Chapter 13 - Markov chain removal effects.

A better-founded model than the heuristics, and the one I would reach for if
I had to run MTA. It treats the journey as a state machine fitted from the
data, then asks a counterfactual question: if this channel were removed from
the graph, how much would total conversion probability fall?

That is at least the right SHAPE of question. The gap between "removed from
the graph" and "removed from the world" is what script 05 measures.

Run:  python 03_markov_removal.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import CHANNELS, banner, kv, make_journey_data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mta_models import (
    _build_transition_matrix,
    _conversion_probability,
    markov_removal_credit,
    markov_removal_credit_approx,
)


def main() -> None:
    df, truth = make_journey_data(n_users=200_000)
    paths = df["path"].tolist()
    converted = df["converted"].to_numpy()

    banner("THE TRANSITION MATRIX")
    matrix, states = _build_transition_matrix(paths, converted, CHANNELS)
    frame = pd.DataFrame(matrix, index=states, columns=states)
    print("P(next state | current state), rows sum to 1:\n")
    print((frame * 100).round(1).to_string())
    print()
    print(
        "Every journey contributes START -> touch -> touch -> ... -> CONV or\n"
        "NULL. Journeys with no touchpoints at all go straight from START,\n"
        "which matters: those are the conversions that happened with no\n"
        "marketing, and leaving them out would inflate every channel's credit."
    )

    banner("THE MODEL REPRODUCES THE DATA")
    baseline = _conversion_probability(matrix, states)
    kv("P(conversion) from the fitted chain", f"{baseline:.4f}")
    kv("Actual conversion rate", f"{df.converted.mean():.4f}")
    kv("Difference", f"{abs(baseline - df.converted.mean()):.6f}")
    print()
    print(
        "These match to several decimal places, which is the implementation\n"
        "check: a first-order chain fitted this way reproduces the overall\n"
        "conversion rate exactly. If yours does not, the transition counts are\n"
        "wrong somewhere - usually dropped non-converting journeys or a\n"
        "mishandled empty path."
    )

    banner("REMOVAL EFFECTS")
    shares, raw, _ = markov_removal_credit(paths, converted, CHANNELS)
    out = pd.DataFrame(
        {
            "removal_effect": raw.round(4),
            "credit_share_pct": (shares * 100).round(2),
            "true_effect_logodds": [truth["true_effects"][c] for c in CHANNELS],
        }
    )
    print(out.to_string())
    print()
    print(
        "The removal effect is the proportional drop in conversion probability\n"
        "when every path into that channel is redirected to a dead end. They do\n"
        "not sum to 1 and are not meant to - channels overlap, so removing any\n"
        "one of them breaks more than its own share of journeys. Normalising\n"
        "them gives usable credit shares.\n\n"
        "Now compare the first and last columns. The channel with the LARGEST\n"
        "removal effect has the SMALLEST true causal effect."
    )

    banner("WHY THE BEST MTA MODEL STILL GETS IT WRONG")
    worst = raw.idxmax()
    print(
        f"{worst} has the biggest removal effect here, and its true effect is\n"
        f"the smallest of any channel in the simulation.\n\n"
        "The mechanism is worth being precise about, because it is not a bug in\n"
        "the model.\n\n"
        "Branded search sits near the end of most converting journeys. Delete\n"
        "it from the transition graph and a large share of the paths that led\n"
        "to conversion are cut off, so the computed conversion probability\n"
        "collapses. The model concludes the channel was load-bearing.\n\n"
        "But those journeys did not convert BECAUSE of the branded search ad.\n"
        "They passed through branded search because the user had already\n"
        "decided to buy and was looking for the brand. Remove the ad in the\n"
        "real world and most of those people arrive anyway, through organic or\n"
        "direct.\n\n"
        "The Markov model cannot know that. It was fitted on a graph in which\n"
        "presence and intent are tangled together, and deleting a node from\n"
        "that graph is not the same experiment as switching the channel off."
    )

    banner("EXACT SOLVE VERSUS SIMULATION")
    print(
        "Two ways to get the removal effect. Solve the absorbing chain\n"
        "directly - (I - Q)x = R, which is what markov_removal_credit does -\n"
        "or simulate random walks through the matrix and count how many reach\n"
        "CONV.\n"
    )
    approx_shares, approx_raw, approx_base = markov_removal_credit_approx(
        paths, converted, CHANNELS, n_walks=200_000, seed=0
    )
    compare = pd.DataFrame(
        {
            "exact_pct": (shares * 100).round(2),
            "simulated_pct": (approx_shares * 100).round(2),
            "diff_pp": ((approx_shares - shares) * 100).round(3),
        }
    )
    print(compare.to_string())
    print()
    kv("P(conversion), exact solve", f"{baseline:.4f}")
    kv("P(conversion), 200k simulated walks", f"{approx_base:.4f}")
    print()
    print(
        "They agree to a fraction of a percentage point, which is the\n"
        "calibration check: if the simulation and the solve disagree by more\n"
        "than sampling error, one of them is implemented wrong.\n\n"
        "Use the exact solve whenever you can build the matrix. It is instant,\n"
        "deterministic, and has no sampling error to argue about.\n\n"
        "Simulation earns its place when the state space gets too large to\n"
        "build explicitly - which happens as soon as you go higher-order. Make\n"
        "a state the last TWO touchpoints instead of the last one and the space\n"
        "goes from n to n-squared; three and it is n-cubed. At that point you\n"
        "simulate, and you accept sampling error in exchange for being able to\n"
        "model order at all."
    )

    banner("WHAT A FIRST-ORDER CHAIN ALSO MISSES")
    print(
        "Two limitations worth stating if you deploy this.\n\n"
        "ORDER. A first-order chain assumes the next touchpoint depends only on\n"
        "the current one, not the whole history before it. Higher-order chains\n"
        "relax that and need far more data for each additional step, because\n"
        "the state space multiplies.\n\n"
        "ABSENCE. The chain only contains channels it observed. Anything\n"
        "untracked - offline, word of mouth, a consideration stage that\n"
        "happened inside an AI assistant - is not modelled as missing. It is\n"
        "absent, and its effect gets absorbed by whichever tracked channel\n"
        "happened to be nearby."
    )


if __name__ == "__main__":
    main()
