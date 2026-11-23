"""
Chapter 15 - The similarity measures, and why you need more than one.

Script 01 established that exact matching, even after aggressive
normalisation, finds under half the genuine pairs. The fix is to stop asking
"are these the same string?" and start asking "how similar are these
strings?" - which requires deciding what similar means.

There are several answers, and they disagree. That disagreement is the
useful part. Each measure has a characteristic blind spot, and the blind
spots do not overlap, so a pair that fools one measure usually does not fool
the others. This is the entire argument for scoring a pair on several
measures rather than picking a favourite.

  LEVENSHTEIN   : edit distance. Sensitive to word order, good on typos.
  JACCARD (tok) : shared words. Ignores order, blind to spelling.
  JACCARD (3gr) : shared character triples. A middle ground.
  JARO-WINKLER  : edit-like, with a bonus for a shared prefix.
  SOUNDEX       : phonetic. Catches names that sound alike, spelled wrong.

Run:  python 02_similarity_measures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idr_matching import (  # noqa: E402
    FEATURES,
    block_candidates,
    jaccard_ngrams,
    jaccard_tokens,
    jaro_winkler,
    levenshtein_ratio,
    normalise,
    score_pair,
    soundex,
    soundex_similarity,
)
from shared.synthetic_data import banner, kv, make_entity_data  # noqa: E402


# Hand-picked pairs, each chosen to isolate one failure mode. The label says
# whether the pair is genuinely the same company.
DEMO_PAIRS: list[tuple[str, str, bool, str]] = [
    ("Northgate Logistics Inc", "Northgate Logistics Incorporated", True,
     "suffix drift only"),
    ("Northgate Logistics Inc", "Northgate Holdings Inc", False,
     "shared prefix, different company"),
    ("Clearwater Pacific Group", "The Clearwater Pacific Group", True,
     "leading article"),
    ("Summit Freight Systems", "Sumit Freight Systems", True,
     "single-character typo"),
    ("Granite Capital Partners", "Partners Granite Capital", True,
     "word order reversed"),
    ("Meridian Analytics LLC", "Meridian Analitics LLC", True,
     "phonetic misspelling"),
    ("Redstone Media Group", "Redstone Metal Group", False,
     "one word differs, same shape"),
]


def main() -> None:
    banner("THE FIVE MEASURES ON SEVEN AWKWARD PAIRS")
    print(
        "Each row is a pair of names. The last column says whether they are\n"
        "really the same company. Read down each measure's column and ask:\n"
        "could I separate the True rows from the False rows using this number\n"
        "alone?\n"
    )

    rows = []
    for a, b, same, note in DEMO_PAIRS:
        scores = score_pair(normalise(a), normalise(b))
        rows.append(
            {
                "name_a": a[:28],
                "name_b": b[:30],
                **{k: round(v, 2) for k, v in scores.items()},
                "same?": same,
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print()

    print(
        "The answer is no, and the failures are specific.\n\n"
        "JARO-WINKLER scores 'Northgate Logistics' against 'Northgate\n"
        "Holdings' very highly, because its prefix bonus was designed for\n"
        "person names, where a shared first few characters is strong evidence.\n"
        "For company names it is actively misleading: shared prefixes are how\n"
        "corporate families are NAMED. Jaro-Winkler's strength on 'Jon' vs\n"
        "'John' is the same mechanism as its weakness here.\n\n"
        "TOKEN JACCARD is the only measure that handles the reversed word\n"
        "order, because it throws order away. That same blindness means it\n"
        "cannot see the typo in 'Sumit' - to token Jaccard, 'Sumit' and\n"
        "'Summit' are simply two different words with nothing in common.\n\n"
        "LEVENSHTEIN is the reverse. It catches the typo easily and is badly\n"
        "confused by reordering, because moving a word costs as many edits as\n"
        "the word is long.\n\n"
        "SOUNDEX is the only one that treats 'Analitics' and 'Analytics' as\n"
        "the same thing, which is exactly what you want when the data was\n"
        "entered by someone hearing the name over a phone. It also scores the\n"
        "two genuinely different companies highly, because it is coarse by\n"
        "design.\n\n"
        "No single column separates the classes. Several columns together\n"
        "do - which is the whole idea, and the reason script 04 hands all\n"
        "five to a classifier rather than picking one."
    )

    banner("THE SOUNDEX CODE ITSELF")
    print(
        "Worth seeing directly, because its behaviour surprises people. It\n"
        "keeps the first letter, then encodes the next consonants by\n"
        "articulation group and drops the vowels.\n"
    )
    for word in ["Analytics", "Analitics", "Clearwater", "Clearwatter",
                 "Logistics", "Holdings", "Smith", "Smyth", "Smythe"]:
        kv(word, soundex(word))
    print()
    print(
        "Smith, Smyth and Smythe collapse to one code. So do Analytics and\n"
        "Analitics. That is the point of the algorithm - and also its\n"
        "limitation, since a code that coarse will happily merge names that\n"
        "merely rhyme."
    )

    banner("HOW THE MEASURES BEHAVE ACROSS THE WHOLE DATASET")
    print(
        "Anecdotes about seven pairs are suggestive, not evidence. Here are\n"
        "all five measures over a large sample of genuine matches and genuine\n"
        "non-matches.\n\n"
        "The non-matches are deliberately HARD ones - pairs that survived\n"
        "blocking, so they already share a state and a first letter. Scoring\n"
        "against randomly chosen pairs would flatter every measure, because a\n"
        "random pair of company names is obviously unrelated and all five\n"
        "measures reject it in unison. Those pairs never reach a classifier in\n"
        "production, so measuring on them tells you nothing about the decision\n"
        "you actually have to make.\n"
    )

    system_a, system_b, truth = make_entity_data()
    rng = np.random.default_rng(99)

    # Genuine pairs: same entity_id present in both systems.
    by_entity_b: dict[int, int] = {}
    for idx, ent in zip(system_b.index, system_b["entity_id"]):
        by_entity_b.setdefault(int(ent), idx)

    positives: list[tuple[str, str]] = []
    for idx, ent in zip(system_a.index, system_a["entity_id"]):
        j = by_entity_b.get(int(ent))
        if j is not None:
            positives.append((system_a.at[idx, "name"], system_b.at[j, "name"]))
    rng.shuffle(positives)
    positives = positives[:1500]

    # Non-pairs. This sampling choice matters more than it looks.
    #
    # The obvious approach is to draw random cross-system pairs. Do that and
    # every measure looks superb, because a random pair of company names has
    # nothing whatsoever in common and all five measures say "no" in unison.
    # It also makes the measures look near-perfectly correlated, for the same
    # reason: agreement on easy cases is not agreement.
    #
    # A real pipeline never sees those pairs. It only scores pairs that
    # survived blocking, which are by construction the pairs that already
    # resemble each other. So the negatives here are drawn from blocked
    # candidates - the hard cases, which are the only ones a threshold has to
    # adjudicate.
    candidates = block_candidates(system_a, system_b, "state_and_initial")
    ent_a = system_a["entity_id"].to_dict()
    ent_b = system_b["entity_id"].to_dict()
    hard = [(i, j) for i, j in candidates if ent_a[i] != ent_b[j]]
    rng.shuffle(hard)
    negatives = [
        (system_a.at[i, "name"], system_b.at[j, "name"]) for i, j in hard[:1500]
    ]

    def mean_scores(pairs: list[tuple[str, str]]) -> dict[str, float]:
        acc = {f: 0.0 for f in FEATURES}
        for a, b in pairs:
            s = score_pair(normalise(a), normalise(b))
            for f in FEATURES:
                acc[f] += s[f]
        return {f: acc[f] / len(pairs) for f in FEATURES}

    pos_mean = mean_scores(positives)
    neg_mean = mean_scores(negatives)

    summary = pd.DataFrame(
        [
            {"measure": f,
             "mean_if_match": round(pos_mean[f], 3),
             "mean_if_not": round(neg_mean[f], 3),
             "gap": round(pos_mean[f] - neg_mean[f], 3)}
            for f in FEATURES
        ]
    ).sort_values("gap", ascending=False)
    print(summary.to_string(index=False))
    print()

    best = summary.iloc[0]
    worst = summary.iloc[-1]
    print(
        f"{best['measure']} separates the two populations best on its own\n"
        f"(gap {best['gap']}), and {worst['measure']} worst (gap {worst['gap']}).\n\n"
        "But a gap between means is not separation. Both distributions are\n"
        "wide and they overlap, which is why no single threshold on any\n"
        "single measure does the job - and why the measure with the smallest\n"
        "gap is still worth keeping, as long as it is wrong about DIFFERENT\n"
        "pairs than the others."
    )

    banner("WHICH IS WHY: ARE THE MEASURES ACTUALLY INDEPENDENT?")
    print(
        "If all five measures agreed with each other, combining them would\n"
        "add nothing. Here is their correlation across the sampled pairs.\n"
    )
    all_pairs = positives + negatives
    frame = pd.DataFrame(
        [score_pair(normalise(a), normalise(b)) for a, b in all_pairs]
    )
    corr = frame.corr().round(2)
    print(corr.to_string())
    print()

    off_diag = corr.to_numpy()[~np.eye(len(FEATURES), dtype=bool)]
    kv("Mean pairwise correlation", f"{off_diag.mean():.2f}")
    kv("Lowest pair", f"{off_diag.min():.2f}")
    print()
    print(
        "That is high. High enough that I should be careful about what I claim.\n\n"
        "The five measures are not five independent opinions. They are five\n"
        "views of the same underlying thing - how much do these two strings\n"
        "overlap - and they mostly agree. Anyone telling you that stacking\n"
        "string measures gives you five times the signal is selling something.\n\n"
        "What the demo pairs showed is still true, though, and it is a\n"
        "different claim: the measures fail on DIFFERENT pairs. Jaro-Winkler's\n"
        "false positive on 'Northgate Logistics' vs 'Northgate Holdings' is a\n"
        "pair that n-gram Jaccard rejects easily. Token Jaccard's blindness to\n"
        "'Sumit' is a pair Levenshtein handles without difficulty. Correlation\n"
        "of 0.91 across the bulk of pairs is compatible with sharp\n"
        "disagreement on the minority of pairs that are actually hard - and\n"
        "the hard minority is where every costly matching error lives.\n\n"
        "So the honest position is: combining them should help, by less than\n"
        "the number of measures suggests, and the size of the gain is an\n"
        "empirical question rather than something to assert. Script 04\n"
        "measures it directly by fitting the classifier on one measure at a\n"
        "time and then on all five, and reports whatever it finds."
    )


if __name__ == "__main__":
    main()
