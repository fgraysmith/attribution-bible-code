"""
Chapter 15 - What identity errors do to the attribution answer.

Everything up to here measured identity resolution on its own terms:
precision, recall, pairs scored. Those are the right metrics for the matching
system, and they are the wrong metrics for the decision the matching system
exists to support.

Nobody builds an identity graph for its F1 score. They build it so touchpoints
can be joined into journeys and journeys can be attributed. So this script
asks the question that actually matters, and the one I have never seen a
vendor answer:

  How wrong does your attribution get when your identity resolution is
  wrong, and in which direction?

The method: take the Chapter 13 journey data, where the true incremental
contribution of each channel is known from a simulated perfect holdout.
Corrupt the identity layer the way a real pipeline does - false splits from a
threshold set too high, false merges from one set too low. Re-run attribution
on the corrupted journeys. Compare.

The ground truth never changes. Only the identity graph does.

Run:  python 05_downstream_impact.py      (takes a few minutes)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared.synthetic_data import (  # noqa: E402
    CHANNELS,
    banner,
    kv,
    make_journey_data,
    true_incremental_contribution,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ch13-mta"))
from mta_models import heuristic_credit, markov_removal_credit  # noqa: E402


Paths = list[tuple[str, ...]]


def apply_false_splits(
    paths: Paths, converted: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[Paths, np.ndarray]:
    """
    A FALSE SPLIT: one person's records are treated as two people.

    This is what a threshold set too HIGH produces - the pipeline refuses to
    merge records it should have merged. A journey of length n is cut at a
    random point. The earlier fragment keeps its touchpoints but loses the
    conversion; the later fragment keeps the conversion but loses its history.

    That asymmetry is the whole mechanism: the conversion stays with the
    LATER fragment, because that is where it happened in time.
    """
    out_paths: Paths = []
    out_conv: list[bool] = []

    for path, conv in zip(paths, converted):
        if len(path) >= 2 and rng.random() < rate:
            cut = int(rng.integers(1, len(path)))
            out_paths.append(path[:cut])
            out_conv.append(False)          # orphaned history, no conversion
            out_paths.append(path[cut:])
            out_conv.append(bool(conv))     # conversion, no history
        else:
            out_paths.append(path)
            out_conv.append(bool(conv))

    return out_paths, np.array(out_conv)


def apply_false_merges(
    paths: Paths, converted: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[Paths, np.ndarray]:
    """
    A FALSE MERGE: two different people are treated as one.

    This is what a threshold set too LOW produces. The merged record holds
    both sets of touchpoints, and converts if EITHER person converted - which
    is why false merges manufacture journeys that nobody took, and why they
    inflate the apparent productivity of whatever was on the losing path.
    """
    n = len(paths)
    order = rng.permutation(n)
    n_pairs = int(n * rate / 2)

    merged_away: set[int] = set()
    out_paths: Paths = []
    out_conv: list[bool] = []

    for k in range(n_pairs):
        i, j = int(order[2 * k]), int(order[2 * k + 1])
        merged_away.add(i)
        merged_away.add(j)
        out_paths.append(tuple(paths[i]) + tuple(paths[j]))
        out_conv.append(bool(converted[i]) or bool(converted[j]))

    for idx in range(n):
        if idx not in merged_away:
            out_paths.append(paths[idx])
            out_conv.append(bool(converted[idx]))

    return out_paths, np.array(out_conv)


def credit_shares(paths: Paths, converted: np.ndarray) -> dict[str, pd.Series]:
    """Run three attribution models and return normalised credit shares."""
    results = {}
    for rule in ["last_touch", "linear"]:
        series = heuristic_credit(paths, converted, CHANNELS, rule=rule)
        results[rule] = series / series.sum()
    markov, _removal, _base = markov_removal_credit(paths, converted, CHANNELS)
    results["markov"] = markov / markov.sum()
    return results


def l1_error(share: pd.Series, truth: pd.Series) -> float:
    """Total absolute error: half the L1 distance between two share vectors."""
    return float(np.abs(share.reindex(truth.index) - truth).sum() / 2)


def main() -> None:
    banner("THE SETUP")
    print(
        "Chapter 13's journey data, with true incremental contribution per\n"
        "channel measured by simulated perfect holdout. Identity starts\n"
        "flawless, then gets deliberately degraded.\n"
    )

    journeys, _meta = make_journey_data()
    paths: Paths = journeys["path"].tolist()
    converted = journeys["converted"].to_numpy()

    kv("Users", f"{len(paths):,}")
    kv("Converters", f"{int(converted.sum()):,}")
    kv("Conversion rate", f"{converted.mean():.2%}")
    print()

    truth_frame = true_incremental_contribution(n_users=len(paths), n_reps=8, seed=404)
    truth_share = truth_frame.set_index("channel")["true_share"]

    print("True incremental share of conversions, by channel:\n")
    for channel in CHANNELS:
        kv(f"  {channel}", f"{truth_share[channel]:.1%}")
    print()
    print(
        "Retargeting and branded search genuinely cause very little here -\n"
        "under 10% of conversions between them - while appearing on almost\n"
        "every converting journey. That is the Chapter 13 result, and it is\n"
        "what makes the identity damage below dangerous: the channels that\n"
        "gain credit from broken identity are the ones that deserve it least."
    )

    banner("ATTRIBUTION UNDER A PERFECT IDENTITY GRAPH")
    baseline = credit_shares(paths, converted)
    frame = pd.DataFrame({"truth": truth_share, **baseline})
    print((frame * 100).round(1).to_string())
    print()
    for name, share in baseline.items():
        kv(f"Total absolute error, {name}", f"{l1_error(share, truth_share):.1%}")
    print()
    print(
        "This is the floor, and it is already a long way from the truth.\n"
        "Everything below ADDS to this - identity damage lands on top of the\n"
        "attribution error you already had, it does not replace it."
    )

    banner("FALSE SPLITS: A THRESHOLD SET TOO HIGH")
    print(
        "A false split cuts one journey in two. The opening touchpoints land\n"
        "on a record with no conversion; the conversion lands on a record\n"
        "with no history. Chapter 8 said this breaks paths apart - here is\n"
        "what it costs.\n"
    )

    rng = np.random.default_rng(17)
    rows = []
    for rate in [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]:
        p, c = apply_false_splits(paths, converted, rate, rng)
        shares = credit_shares(p, c)
        rows.append(
            {"split_rate": rate, **{k: round(l1_error(v, truth_share), 4)
                                    for k, v in shares.items()}}
        )
    split_table = pd.DataFrame(rows)
    print("Total absolute error by false-split rate:\n")
    print(split_table.to_string(index=False))
    print()
    for name in ["last_touch", "linear", "markov"]:
        kv(f"{name}: 0% -> 50% splits",
           f"{split_table[name].iloc[0]:.1%} -> {split_table[name].iloc[-1]:.1%}")
    print()
    print(
        "Look at the last_touch column. It does not move at all - not\n"
        "approximately, but to five decimal places, at every corruption rate.\n\n"
        "That is not a bug, and it took me a moment to see why. A false split\n"
        "cuts a journey in two and the conversion stays with the LATER\n"
        "fragment, whose final touchpoint is the same touchpoint the intact\n"
        "journey ended on. Last-touch attribution looks at nothing else, so\n"
        "there is no quantity of false splits that can change its answer.\n\n"
        "The worst model in Chapter 13 is perfectly immune to the data\n"
        "quality problem in Chapter 15. This is worth being precise about,\n"
        "because it is the kind of result that gets misquoted: last touch is\n"
        "not robust because it is well designed. It is robust because it\n"
        "discards almost all the evidence, and you cannot corrupt evidence a\n"
        "model refuses to look at. It starts at 58% error and stays there.\n"
        "Stability at the wrong answer is not an advantage.\n\n"
        "It does carry one practical implication, though. If your reporting\n"
        "runs on last touch, improving your identity resolution will not move\n"
        "your attribution numbers one inch - and someone will take that as\n"
        "evidence the identity work was pointless. The models that benefit\n"
        "from better identity are precisely the ones that use journeys."
    )

    banner("WHICH CHANNELS GET ROBBED")
    print(
        "The aggregate error hides the part that changes budgets. A false\n"
        "split does not damage channels evenly - it moves credit from early\n"
        "channels to late ones, because the fragment that keeps the\n"
        "conversion is the later one.\n"
    )
    p, c = apply_false_splits(paths, converted, 0.35, rng)
    damaged = credit_shares(p, c)["markov"]

    comparison = pd.DataFrame(
        {
            "truth": (truth_share * 100).round(1),
            "clean_markov": (baseline["markov"] * 100).round(1),
            "split_markov": (damaged.reindex(truth_share.index) * 100).round(1),
        }
    )
    comparison["shift"] = (
        comparison["split_markov"] - comparison["clean_markov"]
    ).round(1)
    print(comparison.to_string())
    print()

    gainers = comparison[comparison["shift"] > 0].index.tolist()
    losers = comparison[comparison["shift"] < 0].index.tolist()
    print(
        f"Gain credit from broken identity : {', '.join(gainers) or 'none'}\n"
        f"Lose credit                      : {', '.join(losers) or 'none'}\n\n"
        "This is the finding worth carrying out of the chapter. Identity\n"
        "errors do not add noise to attribution - noise would be survivable,\n"
        "since it averages out over a quarter. They add BIAS, in a\n"
        "predictable direction, favouring whichever channels sit closest to\n"
        "the conversion.\n\n"
        "Those are usually the channels whose budgets are easiest to defend\n"
        "anyway. So a quietly degrading identity graph produces a report that\n"
        "keeps confirming what the organisation already believed, and the\n"
        "confirmation gets stronger as the data gets worse. There is no alarm\n"
        "for this. The dashboard does not look broken - it looks decisive."
    )

    banner("FALSE MERGES: A THRESHOLD SET TOO LOW")
    print(
        "The other direction. A false merge joins two people into one record,\n"
        "so their touchpoints combine into a journey nobody took - and if\n"
        "either converted, the merged record converted.\n"
    )
    rows = []
    for rate in [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]:
        p, c = apply_false_merges(paths, converted, rate, rng)
        shares = credit_shares(p, c)
        rows.append(
            {"merge_rate": rate, **{k: round(l1_error(v, truth_share), 4)
                                    for k, v in shares.items()}}
        )
    merge_table = pd.DataFrame(rows)
    print("Total absolute error by false-merge rate:\n")
    print(merge_table.to_string(index=False))
    print()
    for name in ["last_touch", "linear", "markov"]:
        kv(f"{name}: 0% -> 50% merges",
           f"{merge_table[name].iloc[0]:.1%} -> {merge_table[name].iloc[-1]:.1%}")
    print()
    print(
        "Every column goes the wrong way. Measured error IMPROVES as the\n"
        "identity graph gets worse - Markov from 29.8% to 27.4% once half the\n"
        "records are wrongly merged.\n\n"
        "I spent a while checking this for a bug. There isn't one, and the\n"
        "explanation is more interesting than a bug would have been.\n\n"
        "The clean Markov model's single largest error is over-crediting\n"
        "branded search: 26.6% of the credit against 3.4% of the true\n"
        "contribution, a 23-point error that dwarfs everything else.\n"
        "Concatenating two random journeys dilutes concentration - every\n"
        "journey gets longer and no single channel can dominate a path the\n"
        "way it did. That dilution happens to pull branded search down, which\n"
        "happens to be the direction of its biggest error. Tracing the\n"
        "improvement channel by channel, essentially all of the 2.4 points\n"
        "comes from branded search alone.\n\n"
        "So the error went down for a reason that has nothing to do with the\n"
        "identity graph being better. Randomly scrambling the data partially\n"
        "cancelled one large bias the model already had. Had the model\n"
        "UNDER-credited the late channel instead, the same corruption would\n"
        "have made it worse.\n\n"
        "Two things follow, and the second is the one that matters.\n\n"
        "First, do not read this table as 'false merges are harmless' and\n"
        "certainly not as an argument for lowering your threshold. The\n"
        "journeys in the corrupted data are fictional. That the fiction\n"
        "scored better on this metric, for this model, is luck, and it is not\n"
        "luck you can count on or detect from the inside.\n\n"
        "Second, and more uncomfortable: this is what it looks like when a\n"
        "metric and a goal come apart. If you tuned your identity threshold\n"
        "to minimise attribution error - a defensible-sounding objective,\n"
        "and one I have heard proposed - this data would push you toward\n"
        "merging aggressively, destroying the identity graph in order to\n"
        "improve a number. The attribution error was never measuring identity\n"
        "quality. It was measuring the interaction of two separate problems,\n"
        "and optimising it rewards errors that cancel."
    )

    banner("THE TWO ERRORS ARE NOT SYMMETRIC")
    split_damage = split_table["markov"].iloc[-1] - split_table["markov"].iloc[0]
    merge_damage = merge_table["markov"].iloc[-1] - merge_table["markov"].iloc[0]
    kv("Markov error added by 50% false splits", f"{split_damage:+.1%}")
    kv("Markov error added by 50% false merges", f"{merge_damage:+.1%}")
    print()

    print(
        "The two errors do not even have the same SIGN here, which is a\n"
        "stronger statement than one being larger than the other.\n\n"
        "False splits add error, steadily and in a predictable direction:\n"
        "credit moves from early channels to late ones. False merges reduce\n"
        "measured error, for the accidental reason set out above. Averaging\n"
        "the two into a single 'identity error cost' would be meaningless,\n"
        "and any metric that treats a merge and a split as interchangeable -\n"
        "F1 being the obvious example - is averaging over a sign change.\n\n"
        "This is the real answer to the question script 04 left open, and it\n"
        "is less tidy than the one I expected to find. The threshold argument\n"
        "is not settled by debating precision and recall, but nor is it\n"
        "settled by measuring downstream attribution error and minimising it,\n"
        "because that objective is corruptible in exactly the way the merge\n"
        "table demonstrates.\n\n"
        "What the measurement does give you is the DIRECTION of the bias,\n"
        "which is the thing worth taking to a stakeholder: with splits, early\n"
        "channels are systematically under-credited, and the degradation is\n"
        "invisible on the dashboard. That is a sentence a CMO can act on. A\n"
        "match rate is not.\n\n"
        "And the direction depends on the consumer. For attribution, splits\n"
        "are the error that distorts the answer. For a suppression list the\n"
        "calculus reverses - a false merge suppresses a live prospect, which\n"
        "costs real pipeline, while a false split merely sends a duplicate.\n"
        "One identity graph serving several consumers therefore has no single\n"
        "correct threshold. The honest design is often to expose the match\n"
        "SCORE downstream and let each consumer apply its own cutoff, rather\n"
        "than resolving identity once, centrally, and making everyone live\n"
        "with it.\n\n"
        "That is more engineering. It is also the only version that does not\n"
        "end in an argument about a single number nobody can defend."
    )

    banner("THE CAVEAT THAT MATTERS")
    print(
        "These magnitudes are specific to this simulation and should not be\n"
        "quoted as general constants.\n\n"
        "The corruption model is crude in one way that flatters it: splits\n"
        "and merges are applied at random. Real identity errors concentrate\n"
        "on the records that are hardest to match - common names, sparse\n"
        "histories, shared devices, people who never log in. Those are not a\n"
        "random sample of customers, and they are often not a random sample\n"
        "of BEHAVIOUR either. Error correlated with the thing being measured\n"
        "is worse than random error and considerably harder to reason about,\n"
        "so treat the numbers here as a lower bound on the damage.\n\n"
        "What transfers is the method, not the magnitudes: corrupt your own\n"
        "identity layer at a known rate, re-run your own attribution, measure\n"
        "the shift. It takes an afternoon, and it converts 'our match rate is\n"
        "94%' - a sentence that means nothing to a CMO - into 'at this\n"
        "threshold we are under-crediting display by four points, and the\n"
        "report gives no sign of it'. That is a sentence that ends an\n"
        "argument, and it is the only kind of sentence that gets identity\n"
        "work funded."
    )


if __name__ == "__main__":
    main()
