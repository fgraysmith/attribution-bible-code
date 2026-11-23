"""
Synthetic data generators for The Marketing Attribution Bible code companion.

Every generator returns data with a KNOWN ground truth, so you can check
whether an estimator recovers the right answer. That is the whole point: on
real data you never find out, which is why it is worth practising on data
where you do.

All generators take a `seed` so results are reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_geo_experiment(
    n_markets: int = 40,
    n_weeks_pre: int = 26,
    n_weeks_post: int = 8,
    true_lift: float = 0.06,
    treated_fraction: float = 0.5,
    market_sd: float = 0.35,
    week_sd: float = 0.05,
    noise_sd: float = 0.08,
    ar1: float = 0.6,
    n_factors: int = 3,
    factor_sd: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Panel of markets x weeks for a geo holdout experiment.

    Structure of the data-generating process, in logs:

        log(sales) = market_effect + week_effect + treatment_effect + noise

    - market_effect  : markets differ persistently in size (big city vs small)
    - week_effect    : shared seasonality, hits treated and control alike
    - factor_effect  : latent common factors with market-specific loadings
    - treatment_effect: log1p(true_lift) applied to treated markets, post only
    - noise          : AR(1) within each market, not independent across weeks

    The latent factors are what make some markets genuinely resemble others -
    shared regional economic conditions, category trends, competitor activity.
    Markets with similar loadings track each other over time. This matters
    because synthetic control (03_synthetic_control.py) works by finding donor
    markets that resemble the treated one, and with no factor structure there
    is nothing for it to find. Set `n_factors=0` to switch it off and watch
    synthetic control stop working.

    The AR(1) noise matters. Real weekly sales in a market are correlated with
    last week's sales, which means market-weeks are not independent
    observations. That is precisely why standard errors have to be clustered
    at the market level, and generating independent noise would make this
    dataset quietly understate how much clustering matters.

    Because the week effect is shared, it cancels in a difference-in-differences
    comparison. That is the mechanism Chapter 2 describes: the holiday hits both
    groups, so it drops out of the comparison without being modelled.

    Parameters
    ----------
    n_markets : number of geographic units
    n_weeks_pre / n_weeks_post : weeks before and after treatment starts
    true_lift : the effect you are trying to recover (0.06 = 6% lift)
    treated_fraction : share of markets assigned to treatment
    market_sd : SD of persistent market-level differences (log scale)
    week_sd : SD of shared week effects (log scale)
    noise_sd : SD of idiosyncratic noise (log scale)

    Returns
    -------
    (df, truth)
        df : long panel with columns
             market, week, treated, post, sales
        truth : dict of the parameters used, including `true_lift`
    """
    rng = np.random.default_rng(seed)

    n_treated = int(round(n_markets * treated_fraction))
    # Random assignment. Note this is assignment by coin flip, not "the East
    # region is the control" - see Chapter 11 on why that distinction matters.
    assignment = np.zeros(n_markets, dtype=int)
    assignment[rng.permutation(n_markets)[:n_treated]] = 1

    market_effect = rng.normal(10.0, market_sd, size=n_markets)
    n_weeks = n_weeks_pre + n_weeks_post

    # Latent common factors: smooth but MEAN-REVERTING paths, so markets
    # loading on the same factor move together in a way a weighted blend can
    # reproduce.
    #
    # Mean reversion matters here. A pure random walk diverges without bound,
    # which creates persistent pre-to-post drift that differs by market
    # loading - and with only a few dozen markets, random assignment cannot
    # balance those loadings well enough for difference-in-differences to be
    # reliable on any single draw. Real shared trends (category demand,
    # regional conditions) wander but revert; modelling them as random walks
    # overstates how badly geo experiments are confounded.
    if n_factors > 0:
        factors = np.empty((n_weeks, n_factors))
        factors[0] = rng.normal(0.0, 1.0, size=n_factors)
        phi = 0.85  # AR(1) persistence of each factor
        for w in range(1, n_weeks):
            factors[w] = phi * factors[w - 1] + rng.normal(
                0.0, np.sqrt(1 - phi**2), size=n_factors
            )
        loadings = rng.normal(0.0, 1.0, size=(n_markets, n_factors))
        # (n_markets, n_weeks)
        factor_effect = factor_sd * (loadings @ factors.T)
    else:
        factor_effect = np.zeros((n_markets, n_weeks))

    week_effect = rng.normal(0.0, week_sd, size=n_weeks)
    # Add a seasonal ramp in the post period so a naive pre/post comparison
    # is actively misleading - this is the trap the direct mail team fell into.
    week_effect[n_weeks_pre:] += np.linspace(0.04, 0.10, n_weeks_post)

    rows = []
    for m in range(n_markets):
        # AR(1) noise path for this market. Scaled so the marginal SD of the
        # noise stays at `noise_sd` regardless of the autocorrelation, which
        # keeps `ar1` and `noise_sd` independent knobs.
        innov_sd = noise_sd * np.sqrt(max(1.0 - ar1**2, 1e-12))
        eps = np.empty(n_weeks)
        eps[0] = rng.normal(0.0, noise_sd)
        for w in range(1, n_weeks):
            eps[w] = ar1 * eps[w - 1] + rng.normal(0.0, innov_sd)

        for w in range(n_weeks):
            post = int(w >= n_weeks_pre)
            treat_now = assignment[m] * post
            log_sales = (
                market_effect[m]
                + week_effect[w]
                + factor_effect[m, w]
                + np.log1p(true_lift) * treat_now
                + eps[w]
            )
            rows.append(
                {
                    "market": f"M{m:03d}",
                    "week": w,
                    "treated": assignment[m],
                    "post": post,
                    "sales": float(np.exp(log_sales)),
                }
            )

    df = pd.DataFrame(rows)
    truth = {
        "true_lift": true_lift,
        "n_markets": n_markets,
        "n_treated": n_treated,
        "n_weeks_pre": n_weeks_pre,
        "n_weeks_post": n_weeks_post,
        "market_sd": market_sd,
        "noise_sd": noise_sd,
        "ar1": ar1,
        "n_factors": n_factors,
        "factor_sd": factor_sd,
        "seed": seed,
    }
    return df, truth


def make_user_experiment(
    n_users: int = 80_000,
    holdout_fraction: float = 0.5,
    baseline_revenue: float = 42.0,
    revenue_sd: float = 65.0,
    true_lift: float = 0.03,
    pre_period_correlation: float = 0.6,
    seed: int = 7,
) -> tuple[pd.DataFrame, dict]:
    """
    User-level holdout experiment with a pre-period covariate.

    The pre-period revenue column is what makes CUPED possible (see 04_cuped.py).
    `pre_period_correlation` is a knob on how strongly past behaviour predicts
    future behaviour, which is what determines how much variance CUPED can
    remove.

    Note: it is a knob, not an exact target. Poisson count sampling and
    per-order noise put a ceiling on the achievable correlation, so asking for
    0.6 yields a realised correlation of roughly 0.46. The realised value is
    returned in `truth["observed_pre_post_corr"]` - always read it from there
    rather than assuming you got what you asked for. Realised values land in
    the 0.3-0.5 range, which is typical of real consumer businesses.

    Revenue is generated as a spend-or-not mixture rather than a plain normal,
    because real revenue is zero-inflated and right-skewed, and estimators
    that look fine on normal data sometimes behave differently on realistic
    revenue distributions.

    Returns
    -------
    (df, truth)
        df : columns user_id, treated, pre_revenue, revenue
        truth : dict including `true_lift`
    """
    rng = np.random.default_rng(seed)

    treated = (rng.random(n_users) > holdout_fraction).astype(int)

    # Each user has a persistent purchase rate and a persistent basket size.
    # Both periods are drawn conditional on those, which is what creates the
    # pre/post correlation CUPED exploits. This is a standard NBD-style setup:
    # heterogeneous rates across users, Poisson counts within a user.
    #
    # `persistence` controls how much of the user's rate carries into the post
    # period. It is calibrated below so the realised correlation lands near the
    # requested `pre_period_correlation`.
    persistence = float(np.clip(pre_period_correlation, 0.0, 0.95)) ** 0.5

    rate = rng.gamma(shape=0.8, scale=1.1, size=n_users)
    basket = rng.gamma(shape=3.0, scale=baseline_revenue / 3.0, size=n_users)

    rate_post = persistence * rate + (1.0 - persistence) * rng.gamma(
        shape=0.8, scale=1.1, size=n_users
    )
    basket_post = persistence * basket + (1.0 - persistence) * rng.gamma(
        shape=3.0, scale=baseline_revenue / 3.0, size=n_users
    )

    pre_orders = rng.poisson(rate, size=n_users)
    post_orders = rng.poisson(rate_post * (1.0 + true_lift * treated), size=n_users)

    # Multiply orders by basket size, with a little per-order noise so revenue
    # is not a deterministic function of the count.
    pre_revenue = pre_orders * basket * rng.lognormal(0.0, 0.25, size=n_users)
    post_revenue = post_orders * basket_post * rng.lognormal(0.0, 0.25, size=n_users)

    df = pd.DataFrame(
        {
            "user_id": np.arange(n_users),
            "treated": treated,
            "pre_revenue": pre_revenue,
            "revenue": post_revenue,
        }
    )
    truth = {
        "true_lift": true_lift,
        "n_users": n_users,
        "holdout_fraction": holdout_fraction,
        "revenue_sd": float(df["revenue"].std()),
        "observed_pre_post_corr": float(df["pre_revenue"].corr(df["revenue"])),
        "seed": seed,
    }
    return df, truth


def banner(title: str, width: int = 72) -> None:
    """Consistent section headers so script output is readable."""
    print()
    print("=" * width)
    print(title)
    print("=" * width)


def kv(label: str, value, width: int = 44) -> None:
    """Aligned label/value printing."""
    print(f"{label:<{width}} {value}")


# ---------------------------------------------------------------------------
# Chapter 13: multi-touch attribution
# ---------------------------------------------------------------------------

# Channel order is the funnel order: upper-funnel first, demand capture last.
CHANNELS = ["display", "video", "paid_social", "retargeting", "branded_search"]

# TRUE causal effect of exposure on conversion, as an increment to the
# log-odds. These are the numbers every MTA model in Chapter 13 is trying to
# recover, and mostly failing to.
#
# The shape is the point. Upper-funnel channels have real effects. Branded
# search has almost none - people searching your brand name had already
# decided to find you, and would have arrived through organic or direct if
# the ad had not been there. It is pure demand capture.
TRUE_EFFECTS = {
    "display": 0.30,
    "video": 0.22,
    "paid_social": 0.40,
    "retargeting": 0.12,
    "branded_search": 0.04,
}

# Mean number of exposures, given that a user is exposed at all. Upper-funnel
# channels hit people repeatedly; branded search is usually a single search.
MEAN_FREQUENCY = {
    "display": 6.0,
    "video": 3.0,
    "paid_social": 4.0,
    "retargeting": 5.0,
    "branded_search": 1.4,
}

# Nominal position of each channel in time, used to order touchpoints within
# a journey. Upper funnel lands early, demand capture lands last.
_CHANNEL_TIME = {
    "display": 0.0,
    "video": 0.5,
    "paid_social": 1.0,
    "retargeting": 2.0,
    "branded_search": 3.0,
}


def _simulate_exposures_and_conversions(
    rng: np.random.Generator,
    n_users: int,
    suppress: str | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    One simulation of the exposure cascade and conversion outcome.

    `suppress` switches a channel off entirely, as a holdout would. This is
    what makes the ground truth honest: suppressing an upper-funnel channel
    also reduces how many people later get retargeted and later search the
    brand, because those exposures depend on earlier ones. A real holdout
    captures that whole cascade. An attribution model, looking only at the
    paths that did happen, cannot.

    Returns (exposure flags per channel, intent, converted flags, exposure
    counts per channel).
    """
    # Latent purchase intent. Everything downstream keys off this, and it is
    # never observable - which is the root of the attribution problem.
    intent = rng.normal(0.0, 1.0, size=n_users)

    exposed: dict[str, np.ndarray] = {}

    def draw(channel: str, prob: np.ndarray | float) -> np.ndarray:
        if suppress == channel:
            return np.zeros(n_users, dtype=bool)
        p = np.clip(prob, 0.0, 1.0)
        return rng.random(n_users) < p

    # Upper funnel: broad reach, essentially untargeted. Exposure is
    # independent of intent, which is what makes these channels honest.
    exposed["display"] = draw("display", 0.45)
    exposed["video"] = draw("video", 0.30)

    # Paid social: lightly targeted, so mildly correlated with intent.
    exposed["paid_social"] = draw(
        "paid_social", 1.0 / (1.0 + np.exp(-(0.3 * intent - 0.6)))
    )

    # Retargeting requires a prior site visit, which depends on both intent
    # and prior upper-funnel exposure. This is the first cascade link.
    upper = (
        exposed["display"].astype(float)
        + exposed["video"].astype(float)
        + exposed["paid_social"].astype(float)
    )
    p_visit = 1.0 / (1.0 + np.exp(-(0.9 * intent + 0.5 * upper - 2.0)))
    visited = rng.random(n_users) < p_visit
    exposed["retargeting"] = draw("retargeting", 0.75 * visited)

    # Branded search: the user has to know the brand exists and want it.
    # Strongly driven by intent and by prior exposure - so it is heavily
    # self-selected, and it sits at the end of the path.
    p_brand = 1.0 / (
        1.0 + np.exp(-(1.4 * intent + 0.6 * upper + 0.8 * visited - 2.2))
    )
    exposed["branded_search"] = draw("branded_search", p_brand)

    # Exposure FREQUENCY, not just presence. A user who sees display six times
    # is not in the same position as one who saw it once, and advertising has
    # diminishing returns in frequency - the seventh impression does less than
    # the first.
    #
    # This is what makes Aumann-Shapley meaningful: there is a continuous
    # volume per channel to integrate over, rather than a binary flag.
    counts: dict[str, np.ndarray] = {}
    for channel in CHANNELS:
        lam = max(MEAN_FREQUENCY[channel] - 1.0, 0.0)
        drawn = 1 + rng.poisson(lam, size=n_users)
        counts[channel] = np.where(exposed[channel], drawn, 0)

    # Conversion. Baseline is driven by intent; each channel contributes its
    # true effect scaled by log1p(frequency), normalised so that a user at the
    # channel's MEAN frequency receives exactly TRUE_EFFECTS[channel]. That
    # keeps the effect sizes interpretable while making volume matter.
    logit = -2.3 + 1.5 * intent
    for channel in CHANNELS:
        norm = np.log1p(MEAN_FREQUENCY[channel])
        logit = logit + TRUE_EFFECTS[channel] * np.log1p(counts[channel]) / norm

    converted = rng.random(n_users) < 1.0 / (1.0 + np.exp(-logit))
    return exposed, intent, converted, counts


def make_journey_data(
    n_users: int = 200_000,
    seed: int = 21,
) -> tuple[pd.DataFrame, dict]:
    """
    User-level journey data for multi-touch attribution.

    Each row is one user: which channels touched them, in what order, and
    whether they converted. Non-converting journeys are included, because a
    model fitted only on journeys that converted has no idea what an
    ineffective path looks like.

    Returns
    -------
    (df, truth)
        df : columns user_id, path (tuple of channels in time order),
             n_touches, converted, one boolean column per channel, and
             one <channel>_count column giving exposure frequency
        truth : dict with TRUE_EFFECTS, the baseline conversion rate, and
                the channel order
    """
    rng = np.random.default_rng(seed)
    exposed, intent, converted, counts = _simulate_exposures_and_conversions(
        rng, n_users
    )

    order = sorted(CHANNELS, key=lambda c: _CHANNEL_TIME[c])
    paths = [
        tuple(c for c in order if exposed[c][i])
        for i in range(n_users)
    ]

    df = pd.DataFrame({"user_id": np.arange(n_users)})
    for channel in CHANNELS:
        df[channel] = exposed[channel]
        df[f"{channel}_count"] = counts[channel]
    df["path"] = paths
    df["n_touches"] = [len(p) for p in paths]
    df["converted"] = converted

    truth = {
        "true_effects": dict(TRUE_EFFECTS),
        "channels": list(CHANNELS),
        "n_users": n_users,
        "conversion_rate": float(converted.mean()),
        "mean_frequency": dict(MEAN_FREQUENCY),
        "seed": seed,
    }
    return df, truth


def true_incremental_contribution(
    n_users: int = 200_000,
    n_reps: int = 12,
    seed: int = 101,
) -> pd.DataFrame:
    """
    Ground truth: what each channel ACTUALLY caused.

    For each channel, simulate the world with it and the world without it,
    and take the difference in conversions. This is a perfect holdout
    experiment - the kind you can only run in a simulation, because here you
    get to observe both worlds.

    Repeated `n_reps` times to average out simulation noise, and reported
    with a standard error so you can see which differences are real.

    The cascade is what makes these numbers interesting. Suppressing display
    removes display's direct effect AND reduces the number of people who go
    on to be retargeted or to search the brand. The holdout measures all of
    it, which is exactly what an attribution model cannot see.
    """
    rows = []
    for rep in range(n_reps):
        rng_base = np.random.default_rng(seed + rep)
        _, _, base_conv, _ = _simulate_exposures_and_conversions(rng_base, n_users)
        base_total = int(base_conv.sum())

        for channel in CHANNELS:
            # Same seed for the counterfactual, so the two worlds share the
            # same users and the same random draws wherever they can. This is
            # variance reduction, not cheating: it isolates the channel's
            # effect from simulation noise.
            rng_cf = np.random.default_rng(seed + rep)
            _, _, cf_conv, _ = _simulate_exposures_and_conversions(
                rng_cf, n_users, suppress=channel
            )
            rows.append(
                {
                    "rep": rep,
                    "channel": channel,
                    "incremental": base_total - int(cf_conv.sum()),
                    "base_total": base_total,
                }
            )

    raw = pd.DataFrame(rows)
    out = (
        raw.groupby("channel")
        .agg(
            incremental_mean=("incremental", "mean"),
            incremental_se=("incremental", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
            base_total=("base_total", "mean"),
        )
        .reindex(CHANNELS)
        .reset_index()
    )
    total_incremental = out["incremental_mean"].sum()
    out["true_share"] = out["incremental_mean"] / total_incremental
    return out


# ---------------------------------------------------------------------------
# Chapter 14: marketing mix modelling
# ---------------------------------------------------------------------------

MMM_CHANNELS = ["tv", "video", "paid_search", "paid_social"]

# True parameters. These are what the models in Chapter 14 try to recover.
#
#   beta    : revenue contribution scale at full saturation
#   alpha   : geometric adstock decay - how much of this week's exposure
#             carries into next week. High for brand formats, low for
#             performance channels near the point of purchase.
#   k       : saturation half-point, in the same units as weekly spend.
#             Spend at k produces half the channel's maximum response.
#   s       : Hill slope. Higher means a sharper transition into saturation.
MMM_TRUTH = {
    "tv":          {"beta": 520_000.0, "alpha": 0.70, "k": 180_000.0, "s": 1.3},
    "video":       {"beta": 240_000.0, "alpha": 0.55, "k":  90_000.0, "s": 1.4},
    "paid_search": {"beta": 300_000.0, "alpha": 0.15, "k":  60_000.0, "s": 1.8},
    "paid_social": {"beta": 360_000.0, "alpha": 0.35, "k": 110_000.0, "s": 1.5},
}


def geometric_adstock(spend: np.ndarray, alpha: float, max_lag: int = 12) -> np.ndarray:
    """
    Geometric adstock: advertising has memory.

    Each week's exposure carries forward with decay `alpha`, so this week's
    effective pressure is a weighted sum of recent spend. Weights are
    normalised to sum to 1, which keeps `beta` interpretable as a response
    scale rather than something that moves with alpha.

    alpha = 0.7 means 70% of the effect carries to next week - a long tail,
    typical of brand formats. alpha = 0.15 means it is essentially gone by
    the following week, typical of search.
    """
    weights = alpha ** np.arange(max_lag + 1)
    weights = weights / weights.sum()
    padded = np.concatenate([np.zeros(max_lag), spend])
    return np.array(
        [np.dot(weights, padded[t : t + max_lag + 1][::-1]) for t in range(len(spend))]
    )


def hill_saturation(x: np.ndarray, k: float, s: float) -> np.ndarray:
    """
    Hill saturation: diminishing returns.

        f(x) = x^s / (x^s + k^s)

    Returns a value in [0, 1), so beta * f(x) is the revenue response. At
    x = k the response is exactly half of beta - which is what makes k
    interpretable and a good thing to put a prior on.

    Without a curve like this, a model's advice for any profitable channel is
    always "spend infinity".
    """
    x = np.maximum(x, 0.0)
    return x**s / (x**s + k**s)


def make_mmm_data(
    n_weeks: int = 156,
    collinear: bool = False,
    seed: int = 314,
    noise_frac: float = 0.02,
) -> tuple[pd.DataFrame, dict]:
    """
    Weekly aggregate time series for marketing mix modelling.

    revenue = base + trend + seasonality
              + sum over channels of beta_c * hill(adstock(spend_c))
              + noise

    `collinear` is the Chapter 4 trap, made concrete. When False, channels
    are flighted on deliberately staggered schedules with independent
    variation - the kind of media plan that makes a model identifiable. When
    True, every channel ramps and cuts together on one shared seasonal
    pattern, which is how most real media plans actually look and which
    leaves the model with no way to tell the channels apart.

    Returns
    -------
    (df, truth)
        df : week, revenue, and one <channel>_spend column per channel
        truth : per-channel parameters, true weekly contributions, true
                total contribution and true ROI, plus the base
    """
    rng = np.random.default_rng(seed)
    weeks = np.arange(n_weeks)

    # Shared seasonality: a yearly cycle plus a mild Q4 lift.
    yearly = np.sin(2 * np.pi * weeks / 52.0)
    q4 = ((weeks % 52) >= 44) & ((weeks % 52) <= 50)
    season = 1.0 + 0.12 * yearly + 0.18 * q4

    spends: dict[str, np.ndarray] = {}
    base_levels = {"tv": 150_000.0, "video": 70_000.0,
                   "paid_search": 55_000.0, "paid_social": 95_000.0}

    for i, channel in enumerate(MMM_CHANNELS):
        level = base_levels[channel]
        if collinear:
            # Everything follows the same seasonal pattern. Channel spends
            # end up highly correlated with each other, and the model cannot
            # attribute revenue between them.
            path = level * season * (1.0 + rng.normal(0, 0.04, n_weeks))
        else:
            # Staggered flighting: each channel has its own on/off cycle at a
            # different period and phase, plus independent week-to-week
            # variation. This is what deliberate variation looks like.
            period = [17, 11, 7, 13][i]
            phase = [0, 4, 2, 7][i]
            flight = 0.45 + 0.55 * (((weeks + phase) % period) < (period * 0.6))
            path = level * flight * season**0.4 * (
                1.0 + rng.normal(0, 0.18, n_weeks)
            )
        spends[channel] = np.maximum(path, 0.0)

    # Build revenue from the true response functions.
    #
    # The base is deliberately set so marketing accounts for roughly 40% of
    # revenue. That is higher than many real businesses, and it is a choice
    # about teachability rather than realism: with a very large base, the
    # multiplicative noise term alone exceeds the entire marketing signal and
    # no estimator can recover anything. Lowering the base keeps the
    # signal-to-noise ratio in a range where the collinearity lesson is the
    # thing you are seeing, rather than noise swamping everything.
    base = 800_000.0
    trend = 1.0 + 0.0012 * weeks
    revenue = base * trend * season

    contributions: dict[str, np.ndarray] = {}
    for channel in MMM_CHANNELS:
        p = MMM_TRUTH[channel]
        adstocked = geometric_adstock(spends[channel], p["alpha"])
        contribution = p["beta"] * hill_saturation(adstocked, p["k"], p["s"])
        contributions[channel] = contribution
        revenue = revenue + contribution

    revenue = revenue * (1.0 + rng.normal(0.0, noise_frac, n_weeks))

    df = pd.DataFrame({"week": weeks, "revenue": revenue})
    for channel in MMM_CHANNELS:
        df[f"{channel}_spend"] = spends[channel]

    total_contribution = {c: float(contributions[c].sum()) for c in MMM_CHANNELS}
    total_spend = {c: float(spends[c].sum()) for c in MMM_CHANNELS}
    truth = {
        "params": {c: dict(MMM_TRUTH[c]) for c in MMM_CHANNELS},
        "channels": list(MMM_CHANNELS),
        "contribution": total_contribution,
        "spend": total_spend,
        "roi": {c: total_contribution[c] / total_spend[c] for c in MMM_CHANNELS},
        "contribution_share": {
            c: total_contribution[c] / sum(total_contribution.values())
            for c in MMM_CHANNELS
        },
        "base_revenue": float((base * trend * season).sum()),
        "total_revenue": float(revenue.sum()),
        "collinear": collinear,
        "n_weeks": n_weeks,
        "seed": seed,
    }
    return df, truth


def simulate_channel_experiment(
    channel: str,
    df: pd.DataFrame,
    truth: dict,
    test_weeks: int = 8,
    noise_frac: float = 0.18,
    seed: int = 55,
) -> dict:
    """
    Simulate a geo holdout on one channel, to be converted into a prior.

    This is the Chapter 11/12 experiment, run inside the simulation. We know
    the true response function, so we can compute exactly what switching the
    channel off for `test_weeks` would cost in revenue - the true incremental
    ROAS over that window. Then we add measurement noise, because a real
    experiment returns an estimate with an interval, not a number.

    `noise_frac` is the relative standard error of the experiment. 0.18 means
    a reasonably well-powered geo test: roughly a +/-35% interval on iROAS,
    which is honest for 8 weeks of holdout.

    Returns the point estimate, standard error and interval, in iROAS terms.
    """
    rng = np.random.default_rng(seed)
    p = truth["params"][channel]
    spend = df[f"{channel}_spend"].to_numpy()

    # Counterfactual: zero spend from the start of the test window onward.
    test_start = len(spend) - test_weeks
    suppressed = spend.copy()
    suppressed[test_start:] = 0.0

    with_channel = p["beta"] * hill_saturation(
        geometric_adstock(spend, p["alpha"]), p["k"], p["s"]
    )
    without_channel = p["beta"] * hill_saturation(
        geometric_adstock(suppressed, p["alpha"]), p["k"], p["s"]
    )

    incremental_revenue = float(
        with_channel[test_start:].sum() - without_channel[test_start:].sum()
    )
    test_spend = float(spend[test_start:].sum())
    true_iroas = incremental_revenue / test_spend

    observed = true_iroas * (1.0 + rng.normal(0.0, noise_frac))
    se = abs(true_iroas) * noise_frac

    return {
        "channel": channel,
        "true_iroas": true_iroas,
        "observed_iroas": float(observed),
        "se": float(se),
        "ci_low": float(observed - 1.96 * se),
        "ci_high": float(observed + 1.96 * se),
        "test_weeks": test_weeks,
        "test_spend": test_spend,
    }


# ---------------------------------------------------------------------------
# Chapter 15: identity resolution
# ---------------------------------------------------------------------------

_ROOTS = [
    "Northgate", "Summit", "Ironwood", "Clearwater", "Redstone", "Brightpath",
    "Granite", "Maplewood", "Silverline", "Eastbrook", "Fairmont", "Harbour",
    "Kingsway", "Lakeshore", "Meridian", "Oakfield", "Pinecrest", "Riverton",
    "Stonebridge", "Thornhill", "Vanguard", "Westbury", "Ashford", "Blackwell",
    "Cedarcrest", "Dunmore", "Elmhurst", "Foxridge", "Glenmoor", "Hawthorne",
    "Inglewood", "Juniper", "Kestrel", "Langford", "Montrose", "Norbrook",
    "Overton", "Pembroke", "Quarry", "Rosewood", "Sandhill", "Tamarack",
    "Underhill", "Balmoral", "Wexford", "Yarrow", "Ashcroft", "Birchwood",
]

# A middle word, which is what makes the names distinctive enough that two
# different companies rarely collide by accident. Without it the name space is
# small enough that genuine duplicates swamp the matching problem and every
# precision figure looks terrible for the wrong reason.
_MODIFIERS = [
    "", "", "Atlantic", "Pacific", "Central", "National", "Regional", "Global",
    "Premier", "United", "Allied", "Continental", "Dominion", "Imperial",
    "Pioneer", "Standard", "General", "Superior", "Crown", "Heritage",
    "Cascade", "Beacon", "Keystone", "Landmark",
]
_SECTORS = [
    "Logistics", "Industrial", "Holdings", "Partners", "Systems", "Solutions",
    "Freight", "Manufacturing", "Distribution", "Technologies", "Capital",
    "Services", "Supply", "Resources", "Group", "Enterprises",
]
_SUFFIXES = ["Inc", "Incorporated", "Ltd", "Limited", "LLC", "Corp", "Corporation", ""]
_STATES = ["ON", "QC", "BC", "AB", "MB", "NS", "SK", "NB"]
_INDUSTRIES = ["transport", "manufacturing", "retail", "energy", "finance"]


def _corrupt_name(name: str, rng: np.random.Generator, severity: float = 1.0) -> str:
    """
    Produce a realistic variant of a company name.

    These are the corruptions that actually show up when two systems have been
    collecting names independently for a decade: different legal suffixes,
    abbreviated words, ampersands, dropped words, transposed characters and
    ordinary typos. Nothing exotic - just enough drift that an exact join
    fails.
    """
    out = name

    # Legal suffix drift: Inc / Incorporated / Inc. / nothing.
    if rng.random() < 0.55 * severity:
        parts = out.split()
        if parts and parts[-1].rstrip(".") in [s.rstrip(".") for s in _SUFFIXES if s]:
            parts = parts[:-1]
        replacement = _SUFFIXES[rng.integers(len(_SUFFIXES))]
        if replacement:
            parts.append(replacement + ("." if rng.random() < 0.3 else ""))
        out = " ".join(parts)

    # Abbreviate a leading direction word.
    if rng.random() < 0.18 * severity:
        for long, short in [("North", "N"), ("South", "S"), ("East", "E"), ("West", "W")]:
            if out.startswith(long):
                out = short + out[len(long):]
                break

    # Leading article drift: "The Northgate Group" vs "Northgate Group".
    # This one matters out of proportion to how often it happens, because it
    # changes the FIRST character - and a great many blocking schemes key on
    # the first character. A corruption set that never touches position zero
    # makes first-letter blocking look far better than it is in practice.
    if rng.random() < 0.09 * severity:
        out = out[4:] if out.startswith("The ") else "The " + out

    # "and" <-> "&"
    if rng.random() < 0.12 * severity:
        out = out.replace(" and ", " & ") if " and " in out else out.replace(" & ", " and ")

    # Drop a middle word entirely.
    words = out.split()
    if len(words) > 2 and rng.random() < 0.14 * severity:
        drop = 1 + int(rng.integers(max(len(words) - 2, 1)))
        out = " ".join(words[:drop] + words[drop + 1 :])

    # Character-level noise: transpose, delete or duplicate.
    if rng.random() < 0.22 * severity and len(out) > 5:
        i = int(rng.integers(1, len(out) - 2))
        kind = rng.random()
        if kind < 0.4:
            out = out[:i] + out[i + 1] + out[i] + out[i + 2 :]
        elif kind < 0.7:
            out = out[:i] + out[i + 1 :]
        else:
            out = out[:i] + out[i] + out[i:]

    # Case and punctuation drift.
    if rng.random() < 0.3 * severity:
        out = out.upper() if rng.random() < 0.5 else out.title()
    if rng.random() < 0.15 * severity:
        out = out.replace(",", "").replace(".", "")

    return out.strip()


def make_entity_data(
    n_entities: int = 3_000,
    present_a: float = 0.78,
    present_b: float = 0.82,
    seed: int = 404,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Two systems holding records about the same companies, under different names.

    This is the Chapter 8 telecom problem: a wireless account system and a
    third-party business directory, each with its own spelling of every company
    name, and a question from leadership about which companies appear in both.

    The generator deliberately reuses root words across different entities, so
    the data contains genuinely hard negatives - "Northgate Logistics" and
    "Northgate Holdings" are different companies that any string-similarity
    measure will think look alike. Those pairs are what make the threshold
    decision matter. A dataset of easy cases would make any method look good.

    Returns
    -------
    (system_a, system_b, truth)
        system_a : record_id, entity_id, name, state, industry
        system_b : same shape, independently corrupted names
        truth    : counts, and the set of entity_ids present in both
    """
    rng = np.random.default_rng(seed)

    entities = []
    for entity_id in range(n_entities):
        root = _ROOTS[rng.integers(len(_ROOTS))]
        modifier = _MODIFIERS[rng.integers(len(_MODIFIERS))]
        sector = _SECTORS[rng.integers(len(_SECTORS))]
        suffix = _SUFFIXES[rng.integers(len(_SUFFIXES))]
        canonical = " ".join(x for x in [root, modifier, sector, suffix] if x)
        entities.append(
            {
                "entity_id": entity_id,
                "canonical_name": canonical,
                "state": _STATES[rng.integers(len(_STATES))],
                "industry": _INDUSTRIES[rng.integers(len(_INDUSTRIES))],
            }
        )

    rows_a, rows_b = [], []
    for e in entities:
        if rng.random() < present_a:
            rows_a.append(
                {
                    "record_id": f"A{len(rows_a):06d}",
                    "entity_id": e["entity_id"],
                    "name": _corrupt_name(e["canonical_name"], rng),
                    # State is occasionally wrong too - head office moves, data
                    # entry errors. This is what breaks naive blocking.
                    "state": (
                        e["state"]
                        if rng.random() > 0.04
                        else _STATES[rng.integers(len(_STATES))]
                    ),
                    "industry": e["industry"],
                }
            )
        if rng.random() < present_b:
            rows_b.append(
                {
                    "record_id": f"B{len(rows_b):06d}",
                    "entity_id": e["entity_id"],
                    "name": _corrupt_name(e["canonical_name"], rng),
                    "state": (
                        e["state"]
                        if rng.random() > 0.04
                        else _STATES[rng.integers(len(_STATES))]
                    ),
                    "industry": e["industry"],
                }
            )

    system_a = pd.DataFrame(rows_a)
    system_b = pd.DataFrame(rows_b)

    shared = set(system_a["entity_id"]) & set(system_b["entity_id"])
    truth = {
        "n_entities": n_entities,
        "n_a": len(system_a),
        "n_b": len(system_b),
        "n_matchable": len(shared),
        "shared_entity_ids": shared,
        "all_pairs": len(system_a) * len(system_b),
        "seed": seed,
    }
    return system_a, system_b, truth
