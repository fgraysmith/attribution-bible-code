"""
A Bayesian marketing mix model in PyMC, hand-rolled.

Written out rather than imported from a library so that every assumption is
visible. If you use PyMC-Marketing or Meridian in production - and you
probably should, they are better tested than anything you write yourself -
this is what they are doing underneath.

The model:

    revenue_t = intercept
              + b_trend * trend_t
              + b_sin * sin52_t + b_cos * cos52_t + b_q4 * q4_t
              + sum over channels of beta_c * hill(adstock(spend_c, alpha_c))
              + noise

Estimated: intercept, the control coefficients, beta_c and alpha_c per
channel, and the noise scale.

FIXED at their true values: the saturation parameters k and s.

That simplification is worth being honest about. A production MMM estimates
saturation jointly with everything else, and separating adstock decay from
saturation curvature is a known identifiability problem - the two can trade
off against each other almost freely when spend is smooth. Fixing k and s
here makes the model sample in seconds instead of hours, and it makes the
experiment-to-prior comparison in script 04 a clean test of one thing rather
than a muddle of several. It also means every result below is a BEST CASE.

Imported by the numbered scripts in this directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import (
    MMM_CHANNELS,
    MMM_TRUTH,
    geometric_adstock,
    hill_saturation,
)

MAX_LAG = 12


def lagged_matrix(spend: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """
    Precompute the (n_weeks, max_lag + 1) matrix of lagged spend.

    With this in hand, adstock is a single matrix-vector product against the
    decay weights - which keeps the tensor graph small and the sampler fast,
    instead of running a scan over time inside the model.
    """
    padded = np.concatenate([np.zeros(max_lag), spend])
    return np.stack(
        [padded[t : t + max_lag + 1][::-1] for t in range(len(spend))]
    )


def control_matrix(df: pd.DataFrame) -> np.ndarray:
    """Trend, annual seasonality and the Q4 dummy."""
    weeks = df["week"].to_numpy()
    return np.column_stack(
        [
            weeks / len(weeks),
            np.sin(2 * np.pi * weeks / 52.0),
            np.cos(2 * np.pi * weeks / 52.0),
            (((weeks % 52) >= 44) & ((weeks % 52) <= 50)).astype(float),
        ]
    )


def implied_beta_from_experiment(
    experiment: dict,
    df: pd.DataFrame,
    alpha: float,
    k: float,
    s: float,
) -> dict:
    """
    Convert an experimental iROAS result into a prior on that channel's beta.

    This is the mechanic Chapter 6 argued for and did not demonstrate. The
    algebra is short and worth following, because the whole chapter turns on
    it being right.

    A holdout measures incremental revenue over its test window:

        incremental = sum_test[ beta * hill(adstock(spend)) ]
                    - sum_test[ beta * hill(adstock(suppressed)) ]
                    = beta * D

    where D depends only on the spend path and the response shape, not on
    beta. So D is computable from data you already have, and:

        beta_implied = incremental / D = (iROAS * test_spend) / D

    The standard error carries across the same way, because the map from
    iROAS to beta is linear in iROAS.

    Note what this requires: a value for alpha, k and s in order to compute
    D. We are using the response SHAPE to convert a revenue measurement into
    a parameter, so the prior is only as good as that shape. Get the shape
    badly wrong and you will encode a confidently wrong prior - which is one
    way the calibration advice in Chapter 6 can backfire.
    """
    channel = experiment["channel"]
    spend = df[f"{channel}_spend"].to_numpy()
    test_weeks = experiment["test_weeks"]
    test_start = len(spend) - test_weeks

    suppressed = spend.copy()
    suppressed[test_start:] = 0.0

    with_channel = hill_saturation(geometric_adstock(spend, alpha), k, s)
    without_channel = hill_saturation(geometric_adstock(suppressed, alpha), k, s)
    denominator = float(
        with_channel[test_start:].sum() - without_channel[test_start:].sum()
    )

    incremental_revenue = experiment["observed_iroas"] * experiment["test_spend"]
    beta_implied = incremental_revenue / denominator
    beta_se = (experiment["se"] * experiment["test_spend"]) / denominator

    return {
        "channel": channel,
        "beta_implied": float(beta_implied),
        "beta_se": float(abs(beta_se)),
        "denominator": denominator,
    }


def fit_mmm(
    df: pd.DataFrame,
    truth: dict,
    beta_priors: dict | None = None,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    seed: int = 0,
    progressbar: bool = False,
):
    """
    Fit the MMM and return (inference_data, model, diagnostics).

    beta_priors
        None  -> DEFAULT priors. A weak HalfNormal on each beta, with the
                 scale set from total revenue so it is unit-aware but
                 otherwise uninformative. This is roughly what you get from a
                 library default, and it is the comparison point.

        dict  -> INFORMED priors: {channel: (mu, sigma)}. A TruncatedNormal
                 centred on the experimentally implied value. Channels absent
                 from the dict keep the default prior, which is the realistic
                 case - you will have tested two or three channels, not all
                 of them.
    """
    channels = truth["channels"]
    lagged = {c: lagged_matrix(df[f"{c}_spend"].to_numpy()) for c in channels}
    controls = control_matrix(df)
    y = df["revenue"].to_numpy()

    # Unit-aware but uninformative scale for the default prior.
    default_scale = float(y.sum() / len(y))

    lag_index = np.arange(MAX_LAG + 1)

    with pm.Model() as model:
        intercept = pm.Normal("intercept", mu=y.mean(), sigma=y.std())
        control_coefs = pm.Normal(
            "control_coefs", mu=0.0, sigma=y.std(), shape=controls.shape[1]
        )

        mu = intercept + pt.dot(controls, control_coefs)

        for channel in channels:
            p = truth["params"][channel]

            # Adstock decay. Beta(2, 2) is mildly informative: it prefers
            # mid-range decay to the extremes, which is defensible for any
            # advertising channel and keeps the sampler out of the corners.
            alpha = pm.Beta(f"alpha_{channel}", alpha=2.0, beta=2.0)

            weights = alpha**lag_index
            weights = weights / pt.sum(weights)
            adstocked = pt.dot(lagged[channel], weights)

            saturated = adstocked ** p["s"] / (
                adstocked ** p["s"] + p["k"] ** p["s"]
            )

            if beta_priors and channel in beta_priors:
                prior_mu, prior_sigma = beta_priors[channel]
                beta = pm.TruncatedNormal(
                    f"beta_{channel}",
                    mu=prior_mu,
                    sigma=prior_sigma,
                    lower=0.0,
                )
            else:
                beta = pm.HalfNormal(f"beta_{channel}", sigma=default_scale)

            mu = mu + beta * saturated

        sigma = pm.HalfNormal("sigma", sigma=y.std())
        pm.Normal("obs", mu=mu, sigma=sigma, observed=y)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=progressbar,
            compute_convergence_checks=True,
        )

    diagnostics = convergence_summary(idata, channels)
    return idata, model, diagnostics


def convergence_summary(idata, channels: list[str]) -> pd.DataFrame:
    """R-hat and effective sample size for the parameters that matter."""
    import arviz as az

    names = [f"beta_{c}" for c in channels] + [f"alpha_{c}" for c in channels]
    summary = az.summary(idata, var_names=names, round_to=4)

    # ArviZ renamed its interval columns between major versions (hdi_3%/hdi_97%
    # in 0.x, eti89_lb/eti89_ub in 1.x). Pick whichever this install has.
    lower = next((c for c in ("hdi_3%", "eti89_lb") if c in summary.columns), None)
    upper = next((c for c in ("hdi_97%", "eti89_ub") if c in summary.columns), None)
    wanted = ["mean", "sd"] + [c for c in (lower, upper) if c] + ["r_hat", "ess_bulk"]
    out = summary[wanted].copy()
    return out.rename(columns={lower: "ci_low", upper: "ci_high"})


def recovered_contributions(
    idata, df: pd.DataFrame, truth: dict
) -> pd.DataFrame:
    """
    Posterior contribution per channel, with credible intervals.

    Contribution is computed per posterior draw, using that draw's own beta
    and alpha, then summarised. Taking the posterior mean of each parameter
    and computing one contribution from those would understate the
    uncertainty, because the transformation is non-linear.
    """
    channels = truth["channels"]
    posterior = idata.posterior
    lagged = {c: lagged_matrix(df[f"{c}_spend"].to_numpy()) for c in channels}
    lag_index = np.arange(MAX_LAG + 1)

    rows = []
    for channel in channels:
        p = truth["params"][channel]
        betas = posterior[f"beta_{channel}"].to_numpy().ravel()
        alphas = posterior[f"alpha_{channel}"].to_numpy().ravel()

        # Thin for speed; the interval is stable well before the full set.
        step = max(len(betas) // 400, 1)
        betas, alphas = betas[::step], alphas[::step]

        totals = []
        for beta, alpha in zip(betas, alphas):
            weights = alpha**lag_index
            weights = weights / weights.sum()
            adstocked = lagged[channel] @ weights
            totals.append(
                beta * (hill_saturation(adstocked, p["k"], p["s"])).sum()
            )
        totals = np.array(totals)

        rows.append(
            {
                "channel": channel,
                "true_contribution": truth["contribution"][channel],
                "est_contribution": float(totals.mean()),
                "ci_low": float(np.percentile(totals, 3)),
                "ci_high": float(np.percentile(totals, 97)),
                "draws": totals,
            }
        )

    frame = pd.DataFrame(rows)
    est_total = frame["est_contribution"].sum()
    true_total = frame["true_contribution"].sum()
    frame["est_share"] = frame["est_contribution"] / est_total
    frame["true_share"] = frame["true_contribution"] / true_total
    frame["covers_truth"] = (frame["ci_low"] <= frame["true_contribution"]) & (
        frame["true_contribution"] <= frame["ci_high"]
    )
    return frame
