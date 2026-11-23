"""
Chapter 13 - Heuristic attribution rules.

Last touch, first touch, linear, time decay, position based. Each applies a
fixed formula to distribute conversion credit across the touchpoints in a
path.

The objection is not that the rules are unreasonable. Several are plausible.
It is that they are ASSUMPTIONS, chosen before the data is consulted, and the
data never gets asked whether they hold. Then the output arrives in a table
with two decimal places and gets read as a finding.

Run:  python 02_heuristic_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import CHANNELS, banner, kv, make_journey_data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mta_models import heuristic_credit

RULES = ["last_touch", "first_touch", "linear", "time_decay", "position_based"]


def main() -> None:
    df, truth = make_journey_data(n_users=200_000)
    paths = df["path"].tolist()
    converted = df["converted"].to_numpy()

    banner("WHAT EACH RULE ASSUMES")
    print(
        "last_touch     : only the final touchpoint mattered\n"
        "first_touch    : only the first touchpoint mattered\n"
        "linear         : every touchpoint contributed equally\n"
        "time_decay     : influence fades, so later touches matter more\n"
        "position_based : first and last matter most (40/40/20)\n\n"
        "Each of those is a theory of how marketing works, written as\n"
        "arithmetic. Not one of them is estimated from anything."
    )

    banner("CREDIT SHARE BY RULE (%)")
    table = pd.DataFrame(
        {rule: heuristic_credit(paths, converted, CHANNELS, rule=rule) for rule in RULES}
    ).T
    print((table * 100).round(2).to_string())

    banner("HOW MUCH DOES THE CHOICE OF RULE MATTER?")
    spread = pd.DataFrame(
        {
            "min_pct": (table.min() * 100).round(2),
            "max_pct": (table.max() * 100).round(2),
            "ratio_max_to_min": (table.max() / table.min()).round(1),
        }
    )
    print(spread.to_string())
    print()
    worst = spread["ratio_max_to_min"].idxmax()
    print(
        f"The channel most sensitive to the choice is {worst}: the rules put it\n"
        f"anywhere from {spread.loc[worst, 'min_pct']:.1f}% to "
        f"{spread.loc[worst, 'max_pct']:.1f}% of all credit, a "
        f"{spread.loc[worst, 'ratio_max_to_min']:.0f}x range.\n\n"
        "Same data. Same journeys. One modelling choice nobody outside the\n"
        "analytics team ever sees, and a channel's apparent value moves by an\n"
        "order of magnitude.\n\n"
        "This is why switching from last touch to position based does not make\n"
        "your attribution more accurate. It makes it differently wrong, in a\n"
        "direction you picked."
    )

    banner("WHERE THE RULES PUT CREDIT IN THE FUNNEL")
    upper = ["display", "video"]
    lower = ["retargeting", "branded_search"]
    funnel = pd.DataFrame(
        {
            "upper_funnel_pct": (table[upper].sum(axis=1) * 100).round(1),
            "mid_pct": (table[["paid_social"]].sum(axis=1) * 100).round(1),
            "lower_funnel_pct": (table[lower].sum(axis=1) * 100).round(1),
        }
    )
    print(funnel.to_string())
    print()
    print(
        "The rules are really arguing about one thing: how much credit belongs\n"
        "at the end of the journey. Last touch puts most of it there; first\n"
        "touch puts none. Everything else sits in between.\n\n"
        "That argument cannot be settled from path data, because path data\n"
        "contains no information about what would have happened otherwise. It\n"
        "can only be settled by removing a channel and looking, which is\n"
        "05_validate_against_experiment.py."
    )

    banner("ONE RULE IS ACCIDENTALLY CLOSE, FOR THE WRONG REASON")
    print(
        "Keep an eye on first_touch when you get to script 05.\n\n"
        "It will turn out to give branded search roughly the right share -\n"
        "not because it understands that branded search captures existing\n"
        "demand, but because branded search is almost always last in these\n"
        "paths and first_touch structurally cannot credit a last touch.\n\n"
        "It gets one channel right by construction and badly overstates the\n"
        "first touch in exchange. A broken clock, not a working model."
    )


if __name__ == "__main__":
    main()
