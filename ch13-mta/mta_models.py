"""
Multi-touch attribution model implementations.

Four families, all operating on the same path data:

  - Heuristics      : last touch, first touch, linear, time decay, position based
  - Markov          : removal effects from a fitted transition graph
  - Shapley (exact) : cooperative game theory over channel coalitions
  - Shapley (sampled): Monte Carlo approximation of the same thing

Every one of them returns a share of credit per channel, summing to 1.
Chapter 13 compares those shares to what the channels actually caused.

Imported by the numbered scripts in this directory.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Heuristic rules
# ---------------------------------------------------------------------------


def heuristic_credit(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
    rule: str = "last_touch",
    half_life: float = 1.0,
) -> pd.Series:
    """
    Distribute conversion credit across touchpoints by a fixed rule.

    Each rule is a claim about how marketing works, expressed as arithmetic.
    None of them consults the data about whether the claim is true - that is
    the whole objection to this family.

    rule
    ----
    last_touch     : all credit to the final touchpoint
    first_touch    : all credit to the first
    linear         : split evenly
    time_decay     : geometric weighting toward the end of the path
    position_based : 40% first, 40% last, 20% shared among the middle
    """
    credit: dict[str, float] = {c: 0.0 for c in channels}

    for path, conv in zip(paths, converted):
        if not conv or len(path) == 0:
            continue
        n = len(path)

        if rule == "last_touch":
            weights = np.zeros(n)
            weights[-1] = 1.0
        elif rule == "first_touch":
            weights = np.zeros(n)
            weights[0] = 1.0
        elif rule == "linear":
            weights = np.full(n, 1.0 / n)
        elif rule == "time_decay":
            # Later touches get geometrically more credit. `half_life` of 1.0
            # means each step back halves the weight.
            raw = np.array([0.5 ** ((n - 1 - i) / half_life) for i in range(n)])
            weights = raw / raw.sum()
        elif rule == "position_based":
            if n == 1:
                weights = np.array([1.0])
            elif n == 2:
                weights = np.array([0.5, 0.5])
            else:
                weights = np.full(n, 0.2 / (n - 2))
                weights[0] = 0.4
                weights[-1] = 0.4
        else:
            raise ValueError(f"unknown rule: {rule}")

        for channel, w in zip(path, weights):
            credit[channel] += float(w)

    series = pd.Series(credit).reindex(channels)
    return series / series.sum()


# ---------------------------------------------------------------------------
# Markov chain removal effects
# ---------------------------------------------------------------------------


def _build_transition_matrix(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    First-order transition probabilities over states
    [START, *channels, CONV, NULL].

    Each journey contributes START -> t1 -> t2 -> ... -> (CONV or NULL).
    Journeys with no touchpoints contribute START -> CONV or START -> NULL
    directly, which matters: those are the conversions that happened with no
    marketing at all, and dropping them would inflate every channel's credit.
    """
    states = ["START"] + list(channels) + ["CONV", "NULL"]
    index = {s: i for i, s in enumerate(states)}
    counts = np.zeros((len(states), len(states)))

    for path, conv in zip(paths, converted):
        end = "CONV" if conv else "NULL"
        sequence = ["START"] + list(path) + [end]
        for a, b in zip(sequence[:-1], sequence[1:]):
            counts[index[a], index[b]] += 1

    # Row-normalise. CONV and NULL are absorbing.
    matrix = np.zeros_like(counts)
    for i, state in enumerate(states):
        if state in ("CONV", "NULL"):
            matrix[i, i] = 1.0
            continue
        total = counts[i].sum()
        matrix[i] = counts[i] / total if total > 0 else 0.0
        if total == 0:
            matrix[i, index["NULL"]] = 1.0

    return matrix, states


def _conversion_probability(matrix: np.ndarray, states: list[str]) -> float:
    """
    Probability of reaching CONV from START in an absorbing Markov chain.

    Solves (I - Q) x = R directly, where Q holds transitions among the
    transient states and R the transitions into CONV. Seven states here, so a
    direct solve is instant; the same formulation scales to hundreds.
    """
    index = {s: i for i, s in enumerate(states)}
    transient = [i for i, s in enumerate(states) if s not in ("CONV", "NULL")]

    q = matrix[np.ix_(transient, transient)]
    r = matrix[np.ix_(transient, [index["CONV"]])].flatten()

    absorb = np.linalg.solve(np.eye(len(transient)) - q, r)
    return float(absorb[transient.index(index["START"])])


def markov_removal_credit(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
) -> tuple[pd.Series, pd.Series, float]:
    """
    Removal effects: how much does conversion probability fall if a channel
    is taken out of the graph?

    To remove a channel, every transition into it is redirected to NULL -
    journeys that would have passed through it now end without converting.
    Recomputing the conversion probability gives the removal effect, and
    normalising those across channels gives credit shares.

    This is the most defensible model in this file. It handles sequence and
    interaction natively, and its question ("what if this channel were gone?")
    is at least the right shape of question.

    The catch, which Chapter 3 laid out: the counterfactual is simulated on
    the observed transition graph. It asks what happens if you delete a
    channel from a graph estimated from data that the channel's own targeting
    helped produce. That is not the same as removing the channel from the
    world, and the gap between the two is this chapter's subject.

    Returns (credit_shares, raw_removal_effects, baseline_conversion_prob).
    """
    matrix, states = _build_transition_matrix(paths, converted, channels)
    baseline = _conversion_probability(matrix, states)

    index = {s: i for i, s in enumerate(states)}
    effects: dict[str, float] = {}

    for channel in channels:
        modified = matrix.copy()
        col = index[channel]
        null_col = index["NULL"]

        # Redirect everything that pointed at this channel to NULL.
        for row in range(len(states)):
            if states[row] in ("CONV", "NULL"):
                continue
            mass = modified[row, col]
            if mass > 0:
                modified[row, col] = 0.0
                modified[row, null_col] += mass

        # The removed channel's own row no longer matters; make it absorbing
        # into NULL so the chain stays well formed.
        modified[col, :] = 0.0
        modified[col, null_col] = 1.0

        without = _conversion_probability(modified, states)
        effects[channel] = (baseline - without) / baseline if baseline > 0 else 0.0

    raw = pd.Series(effects).reindex(channels)
    total = raw.sum()
    shares = raw / total if total > 0 else raw
    return shares, raw, baseline


# ---------------------------------------------------------------------------
# Shapley values
# ---------------------------------------------------------------------------


def _coalition_values(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
    mode: str = "rate",
) -> dict[int, float]:
    """
    v(S) for every coalition S, as a bitmask-keyed dict.

    THE CHOICE OF v() DECIDES EVERYTHING, and it is the part of a Shapley
    attribution that vendors almost never state. Two natural definitions:

    mode="rate" (the default, and what practitioners mean)
        v(S) = conversion RATE among users whose exposure set is a subset of
        S - the conversion rate you would see in a world where only the
        channels in S existed. v(empty) is the conversion rate of users no
        campaign touched. Marginal contributions then reflect how much adding
        a channel moves the rate, which is a question about interaction.

    mode="count" (a trap)
        v(S) = NUMBER of conversions from journeys whose channel set is a
        subset of S. This looks just as reasonable and it is mathematically
        degenerate: each converting journey becomes a unanimity game on its
        own channel set, whose Shapley value is provably an equal split among
        its members. Summed over journeys, Shapley with this v() is EXACTLY
        linear attribution - the same model, at 2^n times the cost.

    That degeneracy is worth knowing about. "We use Shapley values" tells you
    nothing on its own; ask what the characteristic function is.
    """
    bit = {c: 1 << i for i, c in enumerate(channels)}
    n = len(channels)

    # Conversions and user counts by exact channel set.
    conv_exact: dict[int, float] = defaultdict(float)
    user_exact: dict[int, float] = defaultdict(float)
    for path, conv in zip(paths, converted):
        mask = 0
        for channel in path:
            mask |= bit[channel]
        user_exact[mask] += 1.0
        if conv:
            conv_exact[mask] += 1.0

    def subset_sum(table: dict[int, float], mask: int) -> float:
        total = 0.0
        sub = mask
        while True:
            total += table.get(sub, 0.0)
            if sub == 0:
                break
            sub = (sub - 1) & mask
        return total

    values: dict[int, float] = {}
    for mask in range(1 << n):
        conversions = subset_sum(conv_exact, mask)
        if mode == "count":
            values[mask] = conversions
        elif mode == "rate":
            users = subset_sum(user_exact, mask)
            values[mask] = conversions / users if users > 0 else 0.0
        else:
            raise ValueError(f"unknown mode: {mode}")
    return values


def shapley_credit_exact(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
    mode: str = "rate",
) -> pd.Series:
    """
    Exact Shapley values over channel coalitions.

    For each channel, average its marginal contribution across every possible
    coalition it could join, weighted so that every ordering of the channels
    counts equally. It is the unique allocation satisfying efficiency,
    symmetry, dummy and additivity - which is a genuinely strong fairness
    claim, and the reason Shapley is attractive here.

    Cost is 2^n coalitions. Five channels is 32 and instant; twenty channels
    is a million and still feasible; beyond that you sample (below).

    Fairness is not accuracy. Shapley divides credit among channels that were
    PRESENT, perfectly fairly, using data in which presence is confounded with
    intent. A perfectly fair split of a biased quantity is still biased.
    """
    import math

    n = len(channels)
    values = _coalition_values(paths, converted, channels, mode=mode)

    # Precompute the Shapley weights: |S|! (n-|S|-1)! / n!
    factorial = [float(math.factorial(k)) for k in range(n + 1)]
    weight = {
        size: factorial[size] * factorial[n - size - 1] / factorial[n]
        for size in range(n)
    }

    credit: dict[str, float] = {}
    for i, channel in enumerate(channels):
        others = [j for j in range(n) if j != i]
        total = 0.0
        for size in range(n):
            for combo in itertools.combinations(others, size):
                mask = 0
                for j in combo:
                    mask |= 1 << j
                gain = values[mask | (1 << i)] - values[mask]
                total += weight[size] * gain
        credit[channel] = total

    series = pd.Series(credit).reindex(channels)
    # Efficiency guarantees these sum to v(full) - v(empty); normalise to
    # shares of the marketing-attributable total.
    total = series.sum()
    return series / total if total != 0 else series


def shapley_credit_sampled(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
    n_permutations: int = 2000,
    seed: int = 0,
    mode: str = "rate",
) -> pd.Series:
    """
    Monte Carlo Shapley: average marginal contributions over random orderings.

    Draw a random permutation of the channels, add them one at a time, and
    record how much each one increases v(). Repeat and average. This converges
    to the exact value and is how you handle more channels than 2^n allows.

    Useful here as a check: if the sampled version does not match the exact
    version on five channels, the implementation is wrong.
    """
    rng = np.random.default_rng(seed)
    n = len(channels)
    values = _coalition_values(paths, converted, channels, mode=mode)

    totals = np.zeros(n)
    for _ in range(n_permutations):
        order = rng.permutation(n)
        mask = 0
        current = values[0]
        for j in order:
            new_mask = mask | (1 << j)
            new_value = values[new_mask]
            totals[j] += new_value - current
            mask, current = new_mask, new_value

    series = pd.Series(totals / n_permutations, index=channels)
    return series / series.sum()


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def all_models(
    df: pd.DataFrame,
    channels: list[str],
    include_sampled: bool = True,
    include_continuous: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Run every model on the same data and return credit shares side by side.

    Four families: heuristics, Markov removal effects (exact and simulated),
    discrete Shapley (exact and sampled), and Aumann-Shapley over continuous
    exposure volume.

    `include_continuous` needs the <channel>_count columns from
    make_journey_data; set it False for binary-only path data.
    """
    paths = df["path"].tolist()
    converted = df["converted"].to_numpy()

    out: dict[str, pd.Series] = {}
    for rule in [
        "last_touch",
        "first_touch",
        "linear",
        "time_decay",
        "position_based",
    ]:
        out[rule] = heuristic_credit(paths, converted, channels, rule=rule)

    out["markov_removal"], _, _ = markov_removal_credit(paths, converted, channels)
    if include_sampled:
        out["markov_approx"], _, _ = markov_removal_credit_approx(
            paths, converted, channels, seed=seed
        )
    out["shapley_exact"] = shapley_credit_exact(paths, converted, channels)
    if include_sampled:
        out["shapley_sampled"] = shapley_credit_sampled(
            paths, converted, channels, seed=seed
        )
    if include_continuous:
        out["aumann_shapley"] = aumann_shapley_credit(df, channels)

    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------
# Aumann-Shapley: the continuous analogue
# ---------------------------------------------------------------------------


def aumann_shapley_credit(
    df: pd.DataFrame,
    channels: list[str],
    n_steps: int = 64,
    return_diagnostics: bool = False,
):
    """
    Aumann-Shapley values over continuous exposure VOLUME.

    This is a different estimand from the discrete Shapley value, and the two
    get conflated constantly. Discrete Shapley asks "was this channel
    present?" and divides credit across coalitions of binary players.
    Aumann-Shapley asks "what did the marginal unit of this channel's volume
    contribute?" - it is the Shapley value for infinitely divisible inputs,
    and it is the right tool when the thing you control is a spend level or a
    frequency rather than an on/off switch.

    (Monte Carlo permutation sampling - shapley_credit_sampled above - is NOT
    this. That approximates the discrete value; it converges to the same
    number shapley_credit_exact computes. Aumann-Shapley answers a different
    question.)

    The diagonal formula:

        phi_i = x_i * integral from 0 to 1 of  dv/dx_i (t * x)  dt

    Walk from the origin out to the observed volume vector along a straight
    ray, accumulate each channel's marginal contribution along the way, and
    scale by its volume. Efficiency holds by construction: the values sum to
    v(x) - v(0).

    Because v() has to be evaluable at volumes you never observed, this
    method needs a RESPONSE MODEL, not just the raw data. Here that is a
    logistic regression of conversion on log1p(frequency) per channel - which
    makes the result as good as that specification and no better. Fitting the
    response surface on observational data is also exactly where the
    confounding gets in.

    Returns credit shares, or (shares, diagnostics) with return_diagnostics.
    """
    import statsmodels.api as sm

    count_cols = [f"{c}_count" for c in channels]
    missing = [c for c in count_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Aumann-Shapley needs exposure counts; missing columns: {missing}. "
            "Regenerate the data with make_journey_data()."
        )

    volumes = df[count_cols].to_numpy(dtype=float)
    y = df["converted"].to_numpy(dtype=float)

    # Response surface: logit P(convert) = b0 + sum_j b_j * log1p(volume_j)
    design = sm.add_constant(np.log1p(volumes))
    fitted = sm.Logit(y, design).fit(disp=0)
    intercept = float(fitted.params[0])
    betas = np.asarray(fitted.params[1:], dtype=float)

    # Midpoint rule over t in (0, 1].
    t_grid = (np.arange(n_steps) + 0.5) / n_steps

    totals = np.zeros(len(channels))
    # Chunk over users to keep memory flat on large datasets.
    chunk = 20_000
    for start in range(0, len(volumes), chunk):
        x = volumes[start : start + chunk]
        acc = np.zeros_like(x)
        for t in t_grid:
            z = t * x
            linpred = intercept + np.log1p(z) @ betas
            p = 1.0 / (1.0 + np.exp(-linpred))
            slope = (p * (1.0 - p))[:, None]
            # d/dx_i log1p(t*x_i) * dv/d(linpred) = slope * beta_i / (1 + t*x_i)
            acc += slope * betas[None, :] / (1.0 + z)
        totals += (x * acc / n_steps).sum(axis=0)

    series = pd.Series(totals, index=channels)

    if return_diagnostics:
        # Efficiency check: sum of values should equal total v(x) - v(0).
        base = 1.0 / (1.0 + np.exp(-intercept))
        linpred_full = intercept + np.log1p(volumes) @ betas
        p_full = 1.0 / (1.0 + np.exp(-linpred_full))
        target = float((p_full - base).sum())
        diagnostics = {
            "allocated": float(series.sum()),
            "v_x_minus_v_0": target,
            "efficiency_error": abs(float(series.sum()) - target),
            "coefficients": dict(zip(channels, betas.round(4))),
            "baseline_rate": base,
        }
        return series / series.sum(), diagnostics

    return series / series.sum()


# ---------------------------------------------------------------------------
# Markov removal effects by simulation (the approximate version)
# ---------------------------------------------------------------------------


def markov_removal_credit_approx(
    paths: list[tuple[str, ...]],
    converted: np.ndarray,
    channels: list[str],
    n_walks: int = 200_000,
    seed: int = 0,
) -> tuple[pd.Series, pd.Series, float]:
    """
    The same removal effects as markov_removal_credit, estimated by simulating
    random walks instead of solving the chain.

    markov_removal_credit solves (I - Q)x = R exactly. That is the right
    approach whenever you can build the matrix: it is instant, deterministic
    and has no sampling error. This function exists because the exact solve
    needs an explicit transition matrix over the full state space, and a
    higher-order chain - where a state is the last two or three touchpoints
    rather than the last one - makes that space large enough that building
    and inverting it becomes impractical. Then you simulate.

    Included here as a calibration exercise: it should agree with the exact
    solve to within sampling error. If it does not, one of the two is wrong.

    Returns (credit_shares, raw_removal_effects, baseline_conversion_prob).
    """
    rng = np.random.default_rng(seed)
    matrix, states = _build_transition_matrix(paths, converted, channels)
    index = {s: i for i, s in enumerate(states)}
    conv_idx, null_idx = index["CONV"], index["NULL"]

    def simulate(mat: np.ndarray) -> float:
        current = np.full(n_walks, index["START"], dtype=np.int64)
        done = np.zeros(n_walks, dtype=bool)
        converted_walks = np.zeros(n_walks, dtype=bool)

        # Journeys are short; the cap is a guard against a malformed matrix.
        for _ in range(len(states) * 4):
            active = ~done
            if not active.any():
                break
            probs = mat[current[active]]
            draws = rng.random(active.sum())[:, None]
            nxt = (probs.cumsum(axis=1) < draws).sum(axis=1)
            nxt = np.clip(nxt, 0, len(states) - 1)
            current[active] = nxt
            newly = active.copy()
            newly[active] = (nxt == conv_idx) | (nxt == null_idx)
            converted_walks |= newly & (current == conv_idx)
            done |= newly
        return float(converted_walks.mean())

    baseline = simulate(matrix)

    effects: dict[str, float] = {}
    for channel in channels:
        modified = matrix.copy()
        col = index[channel]
        for row in range(len(states)):
            if states[row] in ("CONV", "NULL"):
                continue
            mass = modified[row, col]
            if mass > 0:
                modified[row, col] = 0.0
                modified[row, null_idx] += mass
        modified[col, :] = 0.0
        modified[col, null_idx] = 1.0

        without = simulate(modified)
        effects[channel] = (baseline - without) / baseline if baseline > 0 else 0.0

    raw = pd.Series(effects).reindex(channels)
    total = raw.sum()
    shares = raw / total if total > 0 else raw
    return shares, raw, baseline
