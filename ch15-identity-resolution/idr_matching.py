"""
Identity resolution: normalisation, similarity measures, blocking, scoring.

The four similarity measures are implemented from scratch rather than imported.
In production you would use `rapidfuzz` and `jellyfish`, which are faster by a
large margin and better tested. They are written out here because the point of
the chapter is to understand what each one actually measures and why you need
more than one of them.

Pipeline:
    normalise -> block -> score on several measures -> combine with a
    classifier trained on labelled pairs -> choose a threshold

Imported by the numbered scripts in this directory.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_LEGAL_SUFFIXES = {
    "inc", "incorporated", "ltd", "limited", "llc", "corp", "corporation",
    "co", "company", "plc", "lp", "llp",
}


def normalise(name: str, drop_suffix: bool = True) -> str:
    """
    Standardise a company name before comparing anything.

    Uppercase, strip punctuation, collapse whitespace, expand the ampersand,
    and optionally drop the legal suffix. Suffix removal is the single highest
    value step here: "Acme Inc" and "Acme Limited" are usually the same
    company, and leaving the suffix in makes every measure treat them as
    meaningfully different.

    It is also occasionally wrong - "Smith Holdings" and "Smith Group" are
    sometimes genuinely distinct entities - which is a good illustration of
    the general shape of this problem. Every step that improves recall costs
    you some precision.
    """
    text = name.upper()
    text = text.replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    tokens = text.split()
    if drop_suffix:
        tokens = [t for t in tokens if t.lower() not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Similarity measures, all returning a score in [0, 1]
# ---------------------------------------------------------------------------


def levenshtein_ratio(a: str, b: str) -> float:
    """
    Edit distance, converted to a similarity ratio.

    Counts the insertions, deletions and substitutions needed to turn one
    string into the other, then normalises by the longer length. Good at
    catching typos: "GRNAITE" and "GRANITE" differ by one transposition.

    Weak when a word is missing entirely, because every character of the
    missing word counts against the score.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return 1.0 - previous[-1] / max(len(a), len(b))


def jaccard_tokens(a: str, b: str) -> float:
    """
    Token-level Jaccard: shared words over total distinct words.

    Order-insensitive, which is its advantage - "LOGISTICS NORTHGATE" and
    "NORTHGATE LOGISTICS" score 1.0 here and poorly on edit distance.

    Blind to spelling. One typo inside a word makes that token a complete
    mismatch, so a single character error can cost half the score on a
    two-word name.
    """
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def jaccard_ngrams(a: str, b: str, n: int = 3) -> float:
    """
    Character n-gram Jaccard. A middle ground between the two above:
    tolerant of both word order and small spelling differences, because a
    typo only destroys the handful of n-grams that overlap it.
    """
    def grams(text: str) -> set[str]:
        padded = f"  {text}  "
        return {padded[i : i + n] for i in range(len(padded) - n + 1)}

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def jaro_winkler(a: str, b: str, prefix_weight: float = 0.1) -> float:
    """
    Jaro-Winkler similarity, which boosts pairs sharing a leading prefix.

    Designed for personal and company names, where the start of the string
    carries most of the identifying information and errors cluster toward the
    end. It is the measure most likely to spot that "Northgate Logistics
    Inc" and "Northgate Logistic" are the same thing.

    The prefix boost is also its weakness: it will rate "Northgate
    Logistics" and "Northgate Holdings" generously, and those are exactly the
    different-company pairs you most need to reject.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    window = max(len(a), len(b)) // 2 - 1
    window = max(window, 0)

    a_flags = [False] * len(a)
    b_flags = [False] * len(b)
    matches = 0

    for i, ca in enumerate(a):
        start, end = max(0, i - window), min(i + window + 1, len(b))
        for j in range(start, end):
            if not b_flags[j] and b[j] == ca:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    # Count transpositions among the matched characters.
    a_matched = [ca for ca, f in zip(a, a_flags) if f]
    b_matched = [cb for cb, f in zip(b, b_flags) if f]
    transpositions = sum(ca != cb for ca, cb in zip(a_matched, b_matched)) // 2

    jaro = (
        matches / len(a) + matches / len(b) + (matches - transpositions) / matches
    ) / 3.0

    prefix = 0
    for ca, cb in zip(a[:4], b[:4]):
        if ca != cb:
            break
        prefix += 1

    return jaro + prefix * prefix_weight * (1 - jaro)


def soundex(token: str) -> str:
    """
    Soundex phonetic code: first letter plus three consonant-group digits.

    Catches names that sound alike but are spelled differently, which matters
    for anything transcribed by ear. It is crude - it only looks at the first
    four sounds - and it is not a similarity measure on its own, which is why
    the function below turns it into one.
    """
    if not token:
        return ""
    codes = {
        **dict.fromkeys("BFPV", "1"),
        **dict.fromkeys("CGJKQSXZ", "2"),
        **dict.fromkeys("DT", "3"),
        **dict.fromkeys("L", "4"),
        **dict.fromkeys("MN", "5"),
        **dict.fromkeys("R", "6"),
    }
    first, rest = token[0].upper(), token[1:].upper()
    digits, previous = "", codes.get(first, "")
    for char in rest:
        code = codes.get(char, "")
        if code and code != previous:
            digits += code
        if char not in "HW":
            previous = code
        if len(digits) == 3:
            break
    return (first + digits + "000")[:4]


def soundex_similarity(a: str, b: str) -> float:
    """
    Share of tokens whose Soundex codes match, best-aligned between the two
    names. Turns a phonetic code into something usable as a 0-1 feature.
    """
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    codes_a = [soundex(t) for t in ta]
    codes_b = [soundex(t) for t in tb]
    shared = len(set(codes_a) & set(codes_b))
    return shared / max(len(set(codes_a)), len(set(codes_b)))


FEATURES = ["levenshtein", "jaccard_token", "jaccard_ngram", "jaro_winkler", "soundex"]


def score_pair(a: str, b: str) -> dict[str, float]:
    """All five similarity features for one pair, each already in [0, 1]."""
    return {
        "levenshtein": levenshtein_ratio(a, b),
        "jaccard_token": jaccard_tokens(a, b),
        "jaccard_ngram": jaccard_ngrams(a, b),
        "jaro_winkler": jaro_winkler(a, b),
        "soundex": soundex_similarity(a, b),
    }


# ---------------------------------------------------------------------------
# Blocking
# ---------------------------------------------------------------------------


def block_candidates(
    system_a: pd.DataFrame,
    system_b: pd.DataFrame,
    strategy: str = "state_and_initial",
) -> list[tuple[int, int]]:
    """
    Generate candidate pairs without comparing everything to everything.

    Comparing every record in A to every record in B is quadratic, and at any
    real scale it is simply not an option. Blocking restricts comparison to
    records sharing some cheap key, which turns the problem from quadratic to
    roughly linear in the number of blocks.

    Every blocking key also throws away true matches - any pair that disagrees
    on the key is never even considered, so it cannot be recovered later no
    matter how good your classifier is. Blocking sets a ceiling on recall
    before any modelling happens, and that ceiling is rarely measured.

    Strategies, in increasing order of recall and cost:
        none           : every pair. Correct, and infeasible past a few
                         thousand records a side.
        state          : same state.
        initial        : same first character of the normalised name.
        state_and_initial : both. Tightest and cheapest, and most lossy.
        sorted_neighbourhood : sort both sides by normalised name and compare
                         within a sliding window. Robust to a wrong state,
                         which fixed-key blocking is not.
    """
    a_norm = system_a["name"].map(normalise)
    b_norm = system_b["name"].map(normalise)

    if strategy == "none":
        return [(i, j) for i in range(len(system_a)) for j in range(len(system_b))]

    if strategy == "multi_pass":
        # The practical answer. No single key survives every corruption:
        # a wrong state defeats state blocking, a mangled first word defeats
        # initial blocking, and a mangled first word also defeats sorted
        # neighbourhood. Run several cheap passes and take the union, and a
        # pair only escapes if EVERY key disagrees.
        #
        # Cost is additive across passes; recall is not. That asymmetry is
        # what makes multi-pass blocking the standard approach.
        combined: set[tuple[int, int]] = set()
        for pass_strategy in ("state_and_initial", "sorted_neighbourhood", "last_token"):
            combined.update(block_candidates(system_a, system_b, pass_strategy))
        return sorted(combined)

    if strategy == "last_token":
        # Key on the final word of the normalised name. Survives corruption of
        # the leading characters, which is exactly where the other keys fail.
        keys: dict[str, list[int]] = defaultdict(list)
        for j, norm in enumerate(b_norm):
            tokens = norm.split()
            if tokens:
                keys[tokens[-1]].append(j)
        pairs = []
        for i, norm in enumerate(a_norm):
            tokens = norm.split()
            if tokens:
                pairs.extend((i, j) for j in keys.get(tokens[-1], []))
        return pairs

    if strategy == "sorted_neighbourhood":
        # Standard sorted-neighbourhood: merge BOTH sides into one list,
        # sort by the normalised name, then slide a window over the merged
        # sequence and pair up any A and B records that fall inside it.
        #
        # Merging is what makes this work. Sorting each side separately and
        # matching by rank assumes the two lists line up positionally, which
        # they do not when one side holds more records than the other.
        window = 12
        merged = [(name, 0, i) for i, name in enumerate(a_norm)]
        merged += [(name, 1, j) for j, name in enumerate(b_norm)]
        merged.sort(key=lambda item: item[0])

        pairs = set()
        for position, (_, side, index) in enumerate(merged):
            if side != 0:
                continue
            lo = max(position - window, 0)
            hi = min(position + window + 1, len(merged))
            for other in range(lo, hi):
                if merged[other][1] == 1:
                    pairs.add((index, merged[other][2]))
        return sorted(pairs)

    keys: dict[str, list[int]] = defaultdict(list)
    for j, (norm, state) in enumerate(zip(b_norm, system_b["state"])):
        if strategy == "state":
            key = state
        elif strategy == "initial":
            key = norm[:1]
        else:
            key = f"{state}|{norm[:1]}"
        keys[key].append(j)

    pairs = []
    for i, (norm, state) in enumerate(zip(a_norm, system_a["state"])):
        if strategy == "state":
            key = state
        elif strategy == "initial":
            key = norm[:1]
        else:
            key = f"{state}|{norm[:1]}"
        pairs.extend((i, j) for j in keys.get(key, []))
    return pairs


def build_pair_features(
    system_a: pd.DataFrame,
    system_b: pd.DataFrame,
    pairs: list[tuple[int, int]],
) -> pd.DataFrame:
    """Score every candidate pair and label it from the known entity ids."""
    a_norm = system_a["name"].map(normalise).to_numpy()
    b_norm = system_b["name"].map(normalise).to_numpy()
    a_entity = system_a["entity_id"].to_numpy()
    b_entity = system_b["entity_id"].to_numpy()
    a_state = system_a["state"].to_numpy()
    b_state = system_b["state"].to_numpy()

    rows = []
    for i, j in pairs:
        scores = score_pair(a_norm[i], b_norm[j])
        scores.update(
            {
                "a_index": i,
                "b_index": j,
                "same_state": float(a_state[i] == b_state[j]),
                "is_match": int(a_entity[i] == b_entity[j]),
            }
        )
        rows.append(scores)
    return pd.DataFrame(rows)
