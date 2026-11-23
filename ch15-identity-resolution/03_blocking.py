"""
Chapter 15 - Blocking: why you cannot score every pair, and what it costs.

Scoring a pair is cheap. Scoring every pair is not, because the number of
pairs grows with the product of the two record counts. Two systems of a few
thousand records each produce millions of pairs. Two systems of a few million
records each produce trillions, and no amount of engineering makes that
tractable.

Blocking is the standard answer: before scoring anything, partition the
records on some cheap key, and only compare records that share a key. Same
state. Same first letter. Same last word.

The part that gets skipped in most write-ups is that blocking is lossy, and
it is lossy in a specific and unforgiving way. Any genuine pair whose records
disagree on the blocking key is never scored, and therefore never found - no
matter how good the classifier downstream is. Blocking sets a hard ceiling on
recall, and nothing later in the pipeline can lift it.

That makes the choice of blocking key one of the highest-leverage decisions in
the whole system, and one of the least examined.

Run:  python 03_blocking.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idr_matching import block_candidates, normalise, score_pair  # noqa: E402
from shared.synthetic_data import banner, kv, make_entity_data  # noqa: E402


STRATEGIES = [
    "state",
    "initial",
    "state_and_initial",
    "sorted_neighbourhood",
    "last_token",
    "multi_pass",
]


def main() -> None:
    system_a, system_b, truth = make_entity_data()
    n_a, n_b = len(system_a), len(system_b)
    all_pairs = n_a * n_b
    matchable = truth["n_matchable"]

    banner("THE SCALE PROBLEM")
    kv("Records in system A", f"{n_a:,}")
    kv("Records in system B", f"{n_b:,}")
    kv("Possible pairs", f"{all_pairs:,}")
    kv("Pairs that are genuine matches", f"{matchable:,}")
    kv("Share of pairs worth finding", f"{matchable / all_pairs:.6%}")
    print()

    # Time a sample of scorings to extrapolate honestly rather than guess.
    sample = [
        (system_a.at[i, "name"], system_b.at[j, "name"])
        for i, j in zip(system_a.index[:400], system_b.index[:400])
    ]
    start = time.perf_counter()
    for a, b in sample:
        score_pair(normalise(a), normalise(b))
    per_pair = (time.perf_counter() - start) / len(sample)

    kv("Seconds to score one pair", f"{per_pair:.6f}")
    kv("Hours to score all pairs here", f"{all_pairs * per_pair / 3600:.2f}")
    print()
    print(
        "Tolerable at this size. Now hold that per-pair cost fixed and scale\n"
        "the inputs, which is the situation anyone doing this for real is in:\n"
    )
    for size in [10_000, 100_000, 1_000_000, 10_000_000]:
        pairs = size * size
        years = pairs * per_pair / (3600 * 24 * 365)
        if years < 1 / 365:
            label = f"{pairs * per_pair / 3600:.2f} hours"
        elif years < 1:
            label = f"{years * 365:.1f} days"
        else:
            label = f"{years:,.0f} years"
        print(f"  {size:>12,} x {size:<12,} = {pairs:>22,} pairs   {label}")
    print()
    print(
        "Two systems of a million records each is an unremarkable size for a\n"
        "customer database, and it is already out of reach on a single\n"
        "machine. This is not a problem you optimise your way out of by\n"
        "writing the distance function in C - the exponent is the problem.\n\n"
        "Note also the ratio at the top: fewer than one pair in thirty\n"
        "thousand here is a genuine match. Almost all the work is spent\n"
        "confirming that two unrelated companies are unrelated."
    )

    banner("WHAT EACH BLOCKING STRATEGY COSTS AND MISSES")
    print(
        "Each strategy below proposes a set of candidate pairs. Two numbers\n"
        "matter: how many pairs you have to score, and what fraction of the\n"
        "genuine matches are still reachable afterwards.\n\n"
        "That second number is a CEILING. A pair excluded here cannot be\n"
        "recovered by any classifier or threshold downstream.\n"
    )

    ent_a = system_a["entity_id"].to_dict()
    ent_b = system_b["entity_id"].to_dict()

    rows = []
    for strategy in STRATEGIES:
        start = time.perf_counter()
        candidates = block_candidates(system_a, system_b, strategy)
        elapsed = time.perf_counter() - start
        pairs = set(candidates)
        reachable = sum(1 for i, j in pairs if ent_a[i] == ent_b[j])
        rows.append(
            {
                "strategy": strategy,
                "pairs_to_score": len(pairs),
                "pct_of_all": round(100 * len(pairs) / all_pairs, 2),
                "recall_ceiling": round(100 * reachable / matchable, 1),
                "reduction": f"{all_pairs / max(len(pairs), 1):,.0f}x",
                "block_secs": round(elapsed, 2),
            }
        )

    table = pd.DataFrame(rows).sort_values("pairs_to_score")
    print(table.to_string(index=False))
    print()

    cheapest = table.iloc[0]
    best_recall = table.sort_values("recall_ceiling").iloc[-1]

    print(
        f"Read this as a frontier, not a ranking. {cheapest['strategy']} scores "
        f"only\n{cheapest['pct_of_all']}% of all pairs, a {cheapest['reduction']} "
        f"reduction - and throws away\n"
        f"{100 - cheapest['recall_ceiling']:.1f}% of the matches before scoring "
        "begins.\n\n"
        "The single-key strategies each fail for a reason you can name:\n\n"
        "  state       - loses every pair where one system has a stale or\n"
        "                wrong state. In this data 4% of records do, and that\n"
        "                4% is enough to cap recall below 94%.\n"
        "  initial     - loses every pair where the first character differs:\n"
        "                'The Northgate Group' against 'Northgate Group',\n"
        "                abbreviations, a dropped leading word.\n"
        "  last_token  - loses every pair where the legal suffix drifted,\n"
        "                which is the single most common corruption there is.\n"
        "  sorted_\n"
        "   neighbourhood - sorts both systems into one list and compares\n"
        "                within a sliding window. Cheapest of all, and the\n"
        "                recall shows why: anything that perturbs the start of\n"
        "                the string moves a record far away in sort order.\n\n"
        "Combining keys with AND makes things cheaper and strictly worse:\n"
        "state_and_initial needs BOTH to agree, so it inherits both failure\n"
        "modes at once.\n\n"
        f"The way out is to combine with OR instead. {best_recall['strategy']}\n"
        "runs several passes with different keys and unions the candidates, so\n"
        "a pair only has to survive ONE pass to be scored. A record with a\n"
        "wrong state is still caught by its first letter; a record with a\n"
        "changed first letter is still caught by its state.\n"
    )

    multi = table[table["strategy"] == "multi_pass"].iloc[0]
    initial = table[table["strategy"] == "initial"].iloc[0]
    print(
        f"The comparison worth sitting with: multi_pass reaches "
        f"{multi['recall_ceiling']}% recall\nwhile scoring "
        f"{multi['pairs_to_score']:,} pairs. First-letter blocking alone reaches\n"
        f"{initial['recall_ceiling']}% while scoring {initial['pairs_to_score']:,}. "
        "Better recall, for fewer pairs scored.\n"
        "Unioning several cheap, imperfect keys beats trying to find one good\n"
        "one, and it beats intersecting them outright."
    )

    banner("THE PART NOBODY PUTS IN THE SLIDE DECK")
    ceiling = multi["recall_ceiling"]
    print(
        f"Even the best strategy here tops out at {ceiling}%. Which means\n"
        f"{100 - ceiling:.1f}% of the genuine matches in this dataset are\n"
        "unreachable before the matching logic runs at all.\n\n"
        "If you report pipeline recall measured against the pairs that\n"
        "survived blocking, you will report a number far better than the\n"
        "truth, because you are measuring against a population you already\n"
        "filtered. The denominator has to be all genuine matches, including\n"
        "the ones blocking discarded - which means you need labelled data\n"
        "drawn from the full cross product, not from your candidate set.\n\n"
        "This is the most common way I have seen identity resolution\n"
        "accuracy overstated, and it is nearly invisible once the pipeline is\n"
        "running, because every number on the dashboard is computed on the\n"
        "post-blocking population. The blocking step is upstream of the\n"
        "metrics, so its losses never appear in them."
    )


if __name__ == "__main__":
    main()
