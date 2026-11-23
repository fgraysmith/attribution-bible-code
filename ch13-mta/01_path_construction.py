"""
Chapter 13 - Building the path dataset, and seeing the problem in it.

Before any model, the data. Multi-touch attribution needs, for every user,
the ordered sequence of marketing touchpoints they were exposed to, and
whether they converted.

Two things this script establishes:

  1. What the path data model looks like, and why non-converting paths have
     to be in it.
  2. The confounding, visible directly in the raw data - before any model
     has had a chance to make it worse.

Run:  python 01_path_construction.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import CHANNELS, TRUE_EFFECTS, banner, kv, make_journey_data


def main() -> None:
    df, truth = make_journey_data(n_users=200_000)

    banner("THE PATH DATA MODEL")
    kv("Users", f"{len(df):,}")
    kv("Conversions", f"{int(df.converted.sum()):,}")
    kv("Conversion rate", f"{truth['conversion_rate']:.2%}")
    print()
    print("A few journeys, in time order:\n")
    sample = df.sample(n=8, random_state=3)
    for _, row in sample.iterrows():
        path = " -> ".join(row["path"]) if row["path"] else "(no touchpoints)"
        outcome = "CONVERTED" if row["converted"] else "did not convert"
        print(f"  {path}")
        print(f"      {outcome}")
    print()
    print(
        "Each journey is a sequence plus an outcome. That is the whole input.\n"
        "Assembling it from real data is the hard part - you need to recognise\n"
        "the same person across devices and sessions, which is Chapter 8's\n"
        "subject, and you need impressions rather than just clicks, since most\n"
        "exposure is never clicked."
    )

    banner("WHY NON-CONVERTING PATHS MATTER")
    converting = df[df.converted]
    kv("Journeys that converted", f"{len(converting):,}")
    kv("Journeys that did not", f"{len(df) - len(converting):,}")
    kv("Share that converted", f"{len(converting) / len(df):.1%}")
    print()
    print(
        "Fit a model on converting journeys alone and it has never seen an\n"
        "ineffective path. Every sequence it knows about ended in a sale, so it\n"
        "has no way to learn that some sequences usually don't.\n\n"
        "The heuristics in 02 only touch converting paths, by construction -\n"
        "they distribute credit for conversions that happened. The Markov and\n"
        "Shapley models in 03 and 04 use both, which is most of why they are\n"
        "better founded."
    )

    banner("PATH LENGTH")
    lengths = df["n_touches"].value_counts().sort_index()
    conv_by_length = df.groupby("n_touches")["converted"].agg(["mean", "size"])
    table = pd.DataFrame(
        {
            "journeys": lengths,
            "share": (lengths / len(df)).round(4),
            "conversion_rate": conv_by_length["mean"].round(4),
        }
    )
    print(table.to_string())
    print()
    print(
        "Conversion rate rises steeply with path length, and it is worth being\n"
        "careful about what that does and does not mean. Some of it is\n"
        "marketing working. Much of it is that interested people generate more\n"
        "touchpoints - they visit the site, so they get retargeted; they want\n"
        "the product, so they search the brand.\n\n"
        "Causation runs both ways here, and no model in this chapter can tell\n"
        "the two apart from this data alone."
    )

    banner("THE MOST COMMON PATHS")
    counts = Counter(df["path"])
    rows = []
    for path, n in counts.most_common(10):
        subset = df[df["path"].apply(lambda p: p == path)]
        rows.append(
            {
                "path": " -> ".join(path) if path else "(none)",
                "journeys": n,
                "conv_rate": round(float(subset["converted"].mean()), 4),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    banner("THE CONFOUNDING, VISIBLE IN THE RAW DATA")
    rows = []
    for channel in CHANNELS:
        overall = float(df[channel].mean())
        among_converters = float(df.loc[df.converted, channel].mean())
        rows.append(
            {
                "channel": channel,
                "share_of_all_journeys": round(overall, 3),
                "share_of_converting": round(among_converters, 3),
                "ratio": round(among_converters / overall, 2),
                "true_effect_logodds": TRUE_EFFECTS[channel],
            }
        )
    presence = pd.DataFrame(rows)
    print(presence.to_string(index=False))
    print()
    print(
        "Read the last two columns together, because they are in conflict.\n\n"
        "Branded search has the strongest observational signal of any channel -\n"
        "it shows up in a far larger share of converting journeys than of\n"
        "journeys overall. It also has by far the SMALLEST true causal effect.\n"
        "People who search your brand name had already decided to find you.\n\n"
        "Display is the reverse: a real effect, and a presence ratio close to 1,\n"
        "because it was shown broadly rather than aimed at people already\n"
        "intending to buy.\n\n"
        "Every model in this chapter is fitted on the third column. The thing\n"
        "we want is the fourth. Nothing in the data says which is which."
    )

    banner("WHAT THE SIMULATION KNOWS AND REAL DATA DOESN'T")
    print(
        "In this dataset each user has a latent purchase intent that drives\n"
        "both their exposure and their conversion. Targeted channels reach\n"
        "high-intent users, so their presence in a path is partly a\n"
        "CONSEQUENCE of intent rather than a cause of the sale.\n\n"
        "Intent is never in the path data. It is not in your real path data\n"
        "either. That is the attribution problem in one sentence, and it is why\n"
        "05_validate_against_experiment.py exists: the only way to find out\n"
        "what a channel caused is to remove it and look."
    )


if __name__ == "__main__":
    main()
