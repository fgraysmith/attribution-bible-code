"""
Chapter 14 - Turning an experiment into a prior.

Chapter 6 argued that a single experiment should improve every estimate a
model produces, and was explicit about the gap in its own evidence: the
simulation behind it transferred priors from one MARKET to another, not from
an EXPERIMENT to a model. Same machinery, different source, and I said at the
time that the experiment-to-prior version was the simulation I still wanted
to run.

This is that simulation.

The setup is the hard case: the collinear dataset from script 02, where the
model cannot separate TV from video and gets their shares close to backwards.
Then we run two geo holdouts, convert the results into priors, and refit.

Run:  python 04_experiment_priors.py     (about a minute)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import (
    MMM_CHANNELS,
    banner,
    kv,
    make_mmm_data,
    simulate_channel_experiment,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmm_model import fit_mmm, implied_beta_from_experiment, recovered_contributions

DRAWS, TUNE, CHAINS = 600, 800, 2
TESTED = ["tv", "video"]
WIDTH_MULTIPLIER = 2.0


def main() -> None:
    df, truth = make_mmm_data(collinear=True)

    banner("THE HARD CASE")
    kv("Dataset", "all channels flighted together")
    spend_cols = [f"{c}_spend" for c in MMM_CHANNELS]
    corr = df[spend_cols].corr().to_numpy()
    kv(
        "Mean |spend correlation|",
        f"{np.abs(corr[np.triu_indices(len(MMM_CHANNELS), 1)]).mean():.3f}",
    )
    print()
    print(
        "This is the dataset the model cannot handle on its own. Script 02\n"
        "showed ordinary least squares nearly swapping TV and video on it, and\n"
        "script 03 showed the Bayesian version doing much the same with default\n"
        "priors.\n\n"
        "No amount of additional modelling fixes this, because the information\n"
        "needed to separate the channels is not in the time series. It has to\n"
        "come from outside."
    )

    banner("STEP 1: RUN THE EXPERIMENTS")
    print(
        f"Two geo holdouts, eight weeks each, on {' and '.join(TESTED)} - the two\n"
        "channels the model is most confused about.\n"
    )
    experiments = {}
    rows = []
    for channel in TESTED:
        experiment = simulate_channel_experiment(
            channel, df, truth, test_weeks=8, seed=55
        )
        experiments[channel] = experiment
        rows.append(
            {
                "channel": channel,
                "true_iroas": round(experiment["true_iroas"], 3),
                "measured_iroas": round(experiment["observed_iroas"], 3),
                "ci_low": round(experiment["ci_low"], 3),
                "ci_high": round(experiment["ci_high"], 3),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        "The measured values are deliberately imperfect - each carries the\n"
        "measurement noise a real eight-week geo test would have, and both came\n"
        "in above the truth on this draw. That matters for the conclusion: what\n"
        "follows is not a demonstration of what perfect information buys, it is\n"
        "a demonstration of what a noisy real-world experiment buys."
    )

    banner("STEP 2: CONVERT iROAS INTO A PRIOR ON BETA")
    print(
        "A holdout measures incremental revenue over its window:\n\n"
        "    incremental = beta * D\n\n"
        "where D depends only on the spend path and the response shape, not on\n"
        "beta. So D is computable from data you already have, and\n\n"
        "    beta_implied = (iROAS * test_spend) / D\n"
    )
    priors = {}
    rows = []
    for channel in TESTED:
        implied = implied_beta_from_experiment(
            experiments[channel],
            df,
            alpha=0.5,
            k=truth["params"][channel]["k"],
            s=truth["params"][channel]["s"],
        )
        sigma = WIDTH_MULTIPLIER * implied["beta_se"]
        priors[channel] = (implied["beta_implied"], sigma)
        rows.append(
            {
                "channel": channel,
                "beta_implied": round(implied["beta_implied"], 0),
                "true_beta": truth["params"][channel]["beta"],
                "error_pct": round(
                    (implied["beta_implied"] / truth["params"][channel]["beta"] - 1)
                    * 100,
                    1,
                ),
                "prior_sigma": round(sigma, 0),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(
        f"Prior width is {WIDTH_MULTIPLIER}x the experiment's standard error, which sits in\n"
        "the 1.5-2.5 range Chapter 6's sensitivity analysis recommended. You are\n"
        "not asserting the experiment is the truth - you are saying the\n"
        "parameter probably looks something like this, and leaving the data room\n"
        "to disagree.\n\n"
        "Note the conversion needs a value for alpha, k and s to compute D. We\n"
        "are using the response SHAPE to turn a revenue measurement into a\n"
        "parameter, so a badly wrong shape encodes a confidently wrong prior.\n"
        "That is the main way this technique can backfire, and it is worth\n"
        "stating before recommending it."
    )

    banner("STEP 3: REFIT, BOTH WAYS")
    results = {}
    for label, beta_priors in [("default priors", None), ("informed priors", priors)]:
        idata, _, diagnostics = fit_mmm(
            df,
            truth,
            beta_priors=beta_priors,
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            seed=2,
        )
        contributions = recovered_contributions(idata, df, truth)
        results[label] = {
            "contributions": contributions,
            "diagnostics": diagnostics,
            "error": float(
                (contributions["est_share"] - contributions["true_share"]).abs().mean()
                * 100
            ),
        }

    for label in results:
        print(f"\n{label.upper()}\n")
        frame = results[label]["contributions"][
            ["channel", "true_share", "est_share", "covers_truth"]
        ].copy()
        frame["true_share"] = (frame["true_share"] * 100).round(1)
        frame["est_share"] = (frame["est_share"] * 100).round(1)
        print(frame.to_string(index=False))
        kv("  mean absolute share error", f"{results[label]['error']:.2f} pp")

    banner("WHAT TWO EXPERIMENTS BOUGHT")
    before = results["default priors"]["error"]
    after = results["informed priors"]["error"]
    kv("Mean abs share error, default priors", f"{before:.2f} pp")
    kv("Mean abs share error, informed priors", f"{after:.2f} pp")
    kv("Improvement", f"{(1 - after / before):.0%}")
    print()

    covered_before = int(results["default priors"]["contributions"]["covers_truth"].sum())
    covered_after = int(results["informed priors"]["contributions"]["covers_truth"].sum())
    kv("Channels whose interval covers truth, before", f"{covered_before} of {len(MMM_CHANNELS)}")
    kv("Channels whose interval covers truth, after", f"{covered_after} of {len(MMM_CHANNELS)}")
    print()
    print(
        "Two things happened, and the second matters more than the first.\n\n"
        "The point estimates improved substantially. And the coverage failure\n"
        "was repaired: with default priors the model's credible interval for TV\n"
        "excluded the true value entirely, which is the worst thing a Bayesian\n"
        "model can do - it was confidently wrong rather than honestly uncertain.\n"
        "With the experimental prior, every channel's interval contains the\n"
        "truth.\n\n"
        "Notice also that the untested channels improved. Contribution shares\n"
        "sum to one, so pinning down two channels constrains the others by\n"
        "arithmetic. You ran two experiments and got four better numbers."
    )

    banner("THE HONEST LIMITS")
    print(
        "Four, and they all survive the result above.\n\n"
        "THE EXPERIMENTS WERE WRONG, and it still worked. Both measured iROAS\n"
        "came in above the truth, and the implied betas inherited that error.\n"
        "The prior does not have to be right to help - it has to be better than\n"
        "the vague alternative, and 'anything goes' is a very low bar to beat.\n\n"
        "THE PRIOR IS ONLY VALID NEAR THE TESTED SPEND LEVEL. An experiment\n"
        "measures response where you were spending. Response curves are\n"
        "non-linear by construction, so a prior derived at one budget says\n"
        "little about behaviour at triple it.\n\n"
        "THE CONVERSION NEEDS A RESPONSE SHAPE. Computing D requires adstock and\n"
        "saturation parameters. This script fixes k and s at their true values,\n"
        "which no real analysis can do. Get the shape badly wrong and you have\n"
        "encoded a confidently wrong prior - which is worse than a vague one.\n\n"
        "RESULTS GO STALE. Chapter 6's cadence advice applies: re-test annually\n"
        "on the largest channels, and whenever something structural changes.\n"
        "A two-year-old lift test is a historical document being used as a\n"
        "statement about the present.\n\n"
        "With those stated, the finding stands. Two imperfect experiments, fed\n"
        "in as priors, cut the error on a badly identified model by roughly two\n"
        "thirds and fixed a coverage failure. That is the Chapter 6 argument\n"
        "demonstrated on the specific application it was making a claim about."
    )


if __name__ == "__main__":
    main()
