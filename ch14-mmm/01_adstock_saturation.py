"""
Chapter 14 - Adstock and saturation.

Two transformations stand between raw weekly spend and a usable MMM, and
between them they carry most of the modeller's judgement. Chapter 4 said that
anyone presenting MMM results who cannot tell you their adstock and saturation
assumptions is presenting someone else's assumptions as findings. This script
is what those assumptions look like.

  ADSTOCK    : advertising has memory. This week's exposure affects future
               weeks, with geometric decay.
  SATURATION : advertising has diminishing returns. The tenth million does
               less than the first.

Neither is optional. A model without adstock assumes a TV spot stops working
the moment the week ends. A model without saturation recommends infinite
spend on anything profitable.

Run:  python 01_adstock_saturation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


def sparkline(values: np.ndarray, width: int = 40, height: int = 7) -> list[str]:
    """Tiny ASCII chart, so the shapes are visible without a plotting library."""
    v = np.asarray(values, dtype=float)
    if len(v) > width:
        idx = np.linspace(0, len(v) - 1, width).astype(int)
        v = v[idx]
    lo, hi = float(v.min()), float(v.max())
    span = hi - lo if hi > lo else 1.0
    rows = []
    for r in range(height, 0, -1):
        threshold = lo + span * (r - 0.5) / height
        rows.append("".join("#" if x >= threshold else " " for x in v))
    return rows


def main() -> None:
    banner("ADSTOCK: ADVERTISING HAS MEMORY")
    print(
        "A single week of spend, followed by nothing. Here is the effective\n"
        "advertising pressure that results, at three decay rates.\n"
    )
    impulse = np.zeros(20)
    impulse[2] = 100.0

    for alpha in [0.15, 0.45, 0.75]:
        decayed = geometric_adstock(impulse, alpha, max_lag=12)
        bar = " ".join(f"{v:4.0f}" for v in decayed[2:12])
        print(f"  alpha={alpha:.2f}  weeks 0-9 after the burst:  {bar}")
    print()
    print(
        "alpha is the share of this week's effect that carries into next week.\n"
        "At 0.15 the channel is essentially done within a fortnight. At 0.75\n"
        "it is still working two months later.\n\n"
        "The weights are normalised to sum to 1, which matters for\n"
        "interpretation: it keeps beta a response scale rather than something\n"
        "that moves around whenever you change alpha. If your implementation\n"
        "does not normalise, beta and alpha are entangled and neither\n"
        "coefficient means what you think."
    )

    banner("WHAT ADSTOCK LOOKS LIKE ON REAL FLIGHTING")
    df, truth = make_mmm_data()
    spend = df["tv_spend"].to_numpy()[:52]
    adstocked = geometric_adstock(spend, MMM_TRUTH["tv"]["alpha"])[:52]

    print("Raw TV spend, first year (each column is one week):\n")
    for row in sparkline(spend):
        print(f"  |{row}|")
    print()
    print(f"Adstocked at alpha={MMM_TRUTH['tv']['alpha']}:\n")
    for row in sparkline(adstocked):
        print(f"  |{row}|")
    print()
    print(
        "Adstock smooths and lags. The peaks move right and flatten, because\n"
        "pressure accumulates while a flight runs and decays after it stops.\n\n"
        "This is also the first identification problem. A smooth adstocked\n"
        "series looks a lot like a trend, and a trend looks a lot like\n"
        "seasonality - which is why a model needs genuine variation in\n"
        "flighting to tell the three apart."
    )

    banner("SATURATION: DIMINISHING RETURNS")
    print(
        "The Hill function:   f(x) = x^s / (x^s + k^s)\n\n"
        "k is the half-saturation point - spend k and you get half the\n"
        "channel's maximum response. s controls how sharp the bend is.\n"
    )
    k = MMM_TRUTH["tv"]["k"]
    grid = np.linspace(0, 4 * k, 9)
    rows = []
    for s in [1.0, 1.3, 2.0]:
        response = hill_saturation(grid, k, s)
        rows.append({"s": s, **{f"{x/k:.1f}k": round(float(r), 3)
                                for x, r in zip(grid, response)}})
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "Read along any row: doubling spend never doubles response. Past\n"
        "about 2k the curve is nearly flat, which is what makes the model\n"
        "usable for budget questions - it has an opinion about where extra\n"
        "money stops working."
    )

    banner("MARGINAL VERSUS AVERAGE ROI")
    print(
        "This distinction causes more arguments than any other number in MMM,\n"
        "and saturation is the reason for it.\n"
    )
    rows = []
    for channel in MMM_CHANNELS:
        p = MMM_TRUTH[channel]
        spend_series = df[f"{channel}_spend"].to_numpy()
        adstocked_series = geometric_adstock(spend_series, p["alpha"])
        contribution = p["beta"] * hill_saturation(adstocked_series, p["k"], p["s"])

        average_roi = contribution.sum() / spend_series.sum()

        # Marginal: response to a 1% lift in spend across the whole period.
        bumped = spend_series * 1.01
        bumped_contribution = p["beta"] * hill_saturation(
            geometric_adstock(bumped, p["alpha"]), p["k"], p["s"]
        )
        marginal_roi = (bumped_contribution.sum() - contribution.sum()) / (
            bumped.sum() - spend_series.sum()
        )

        rows.append(
            {
                "channel": channel,
                "mean_weekly_spend": round(float(spend_series.mean()), 0),
                "spend_vs_k": round(float(adstocked_series.mean() / p["k"]), 2),
                "average_roi": round(float(average_roi), 2),
                "marginal_roi": round(float(marginal_roi), 2),
                "ratio": round(float(marginal_roi / average_roi), 2),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print()

    below = table[table["ratio"] < 1.0]
    above = table[table["ratio"] >= 1.0]
    print(
        f"Marginal ROI sits below average ROI for {len(below)} of the {len(table)} channels.\n"
        "That is not a modelling artefact - it is what saturation means. The\n"
        "money already spent bought the cheap conversions; the next dollar buys\n"
        "a more expensive one.\n"
    )
    if len(above):
        names = ", ".join(above["channel"])
        print(
            f"The exception is instructive: for {names} the two are\n"
            "essentially equal. A Hill curve with slope s > 1 is S-shaped rather\n"
            "than purely concave - convex at low spend, concave past the\n"
            "inflection point. A channel flighted so that it sits near that\n"
            "inflection has a locally straight response curve, so the next dollar\n"
            "does about as well as the average of the dollars before it.\n\n"
            "Sitting below the inflection is where it gets genuinely\n"
            "counterintuitive: there, returns INCREASE with spend, and the\n"
            "marginal figure exceeds the average. That is a strong argument for\n"
            "funding the channel further, and it is easy to mistake for a model\n"
            "error because it contradicts the rule of thumb everyone carries.\n"
        )
    print(
        "Two consequences worth holding onto.\n\n"
        "A budget decision needs the MARGINAL number. 'Our TV ROI is 1.6' does\n"
        "not tell you whether the next million in TV is worth spending; the\n"
        "marginal figure does, and here they differ by about 20%.\n\n"
        "And an experiment measures something closer to marginal than average,\n"
        "because a holdout perturbs spend around its current level rather than\n"
        "from zero. So when a lift test comes back below the MMM's reported\n"
        "ROI, that is not necessarily a contradiction - it may be the two\n"
        "methods answering two different questions. Check which number you are\n"
        "holding before calling it a disagreement."
    )

    banner("WHERE THE JUDGEMENT LIVES")
    print(
        "Four parameters per channel - beta, alpha, k and s - and in this\n"
        "simulation I set all of them. In a real MMM they are estimated, and\n"
        "they are estimated from a short, noisy, correlated time series.\n\n"
        "The functional forms are choices too. Geometric adstock versus a\n"
        "delayed-peak Weibull; Hill versus logistic versus a simple log\n"
        "transform. Reasonable practitioners pick differently and get\n"
        "materially different contribution numbers from identical data.\n\n"
        "This is why Chapter 10 puts 'who set the assumptions, and what are\n"
        "they?' on the audit list, and why 'the standard approach' is not an\n"
        "acceptable answer."
    )


if __name__ == "__main__":
    main()
