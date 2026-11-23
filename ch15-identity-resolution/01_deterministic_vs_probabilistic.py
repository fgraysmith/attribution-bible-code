"""
Chapter 15 - Why deterministic matching is not enough.

The cleanest way to link two systems is a shared identifier: a customer
number, a hashed email, a login. When it matches, you can be confident it is
right. That is deterministic matching, and where it is available you should
use it and stop.

This script is about what happens when it is not available - which, for the
B2B account-matching problem in Chapter 8, is most of the time. Two systems
have been collecting company names independently for a decade, and the only
thing they share is the name itself.

Run:  python 01_deterministic_vs_probabilistic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.synthetic_data import banner, kv, make_entity_data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from idr_matching import normalise


def main() -> None:
    system_a, system_b, truth = make_entity_data()

    banner("THE DATA")
    kv("Records in system A", f"{truth['n_a']:,}")
    kv("Records in system B", f"{truth['n_b']:,}")
    kv("Companies genuinely in both", f"{truth['n_matchable']:,}")
    kv("All possible pairs", f"{truth['all_pairs']:,}")
    print()
    print("A sample of the same companies, as each system holds them:\n")
    merged = system_a.merge(system_b, on="entity_id", suffixes=("_a", "_b"))
    for _, row in merged.sample(n=10, random_state=5).iterrows():
        print(f"  {row['name_a']:<38}  ::  {row['name_b']}")

    banner("ATTEMPT 1: EXACT MATCH ON THE RAW NAME")
    raw_a: dict[str, set[int]] = {}
    for name, entity in zip(system_a["name"], system_a["entity_id"]):
        raw_a.setdefault(name, set()).add(entity)

    raw_found, raw_correct = 0, 0
    for name, entity in zip(system_b["name"], system_b["entity_id"]):
        if name in raw_a:
            raw_found += 1
            if entity in raw_a[name]:
                raw_correct += 1

    kv("Matches found", f"{raw_found:,}")
    kv("Of those, genuinely the same company", f"{raw_correct:,}")
    kv("Precision", f"{raw_correct / max(raw_found, 1):.1%}")
    kv("Recall against matchable", f"{raw_correct / truth['n_matchable']:.1%}")
    print()
    print(
        "Barely a third, and that is the BEST case for precision - when two\n"
        "raw strings are byte-identical they are usually the same company.\n"
        "Case, punctuation and legal suffixes differ on most records, so most\n"
        "genuine pairs never get compared favourably at all."
    )

    banner("ATTEMPT 2: EXACT MATCH AFTER NORMALISATION")
    print(
        "Uppercase, strip punctuation, collapse whitespace, expand the\n"
        "ampersand, drop the legal suffix.\n"
    )
    for raw in ["Redstone Group Inocrporated.", "N Gate Logistics Ltd", "ASHFORD SYSTEMS LIMITED"]:
        print(f"  {raw:<32} ->  {normalise(raw)}")
    print()

    norm_a: dict[str, set[int]] = {}
    for name, entity in zip(system_a["name"], system_a["entity_id"]):
        norm_a.setdefault(normalise(name), set()).add(entity)

    found, correct = 0, 0
    for name, entity in zip(system_b["name"], system_b["entity_id"]):
        key = normalise(name)
        if key in norm_a:
            found += 1
            if entity in norm_a[key]:
                correct += 1

    kv("Matches found", f"{found:,}")
    kv("Of those, genuinely the same company", f"{correct:,}")
    kv("Precision", f"{correct / max(found, 1):.1%}")
    kv("Recall against matchable", f"{correct / truth['n_matchable']:.1%}")
    print()
    print(
        "Normalisation is worth doing and it is nowhere near sufficient. It\n"
        "finds the pairs that differ only in formatting, and formatting is the\n"
        "easy part of the problem.\n\n"
        "Notice also that precision is already below 100%. Dropping legal\n"
        "suffixes means 'Summit Holdings Inc' and 'Summit Holdings Ltd' now\n"
        "collide - and sometimes those really are two different companies."
    )

    banner("WHAT EXACT MATCHING LEAVES BEHIND")
    missed = []
    for _, row in merged.iterrows():
        if normalise(row["name_a"]) != normalise(row["name_b"]):
            missed.append((row["name_a"], row["name_b"]))
    print(f"{len(missed):,} genuine pairs that normalisation does not catch. A sample:\n")
    rng = np.random.default_rng(7)
    for index in rng.choice(len(missed), size=10, replace=False):
        left, right = missed[index]
        print(f"  {left:<38}  ::  {right}")
    print()
    print(
        "Every one of these is the same company. A human sees it instantly.\n"
        "A string equality test sees two different strings, and no amount of\n"
        "additional normalisation rules will close the gap - there is always\n"
        "another typo.\n\n"
        "This is the point at which you stop trying to make the strings equal\n"
        "and start measuring how SIMILAR they are. That is probabilistic\n"
        "matching, and it brings a problem with it: similarity is a number, and\n"
        "somebody now has to decide how much of it counts as a match."
    )

    banner("THE TRADE YOU ARE MAKING")
    print(
        "DETERMINISTIC matching is high precision and low coverage. When it\n"
        "fires, it is right. It simply does not fire often enough.\n\n"
        "PROBABILISTIC matching reaches much further and is wrong sometimes,\n"
        "in two different directions:\n\n"
        "  FALSE SPLIT  - a real pair scores below the threshold and is missed.\n"
        "                 One company appears as two.\n"
        "  FALSE MERGE  - a non-pair scores above it and is joined.\n"
        "                 Two companies appear as one.\n\n"
        "There is no threshold that avoids both. There is only a choice about\n"
        "which error you would rather have, and that choice depends entirely\n"
        "on what the data is for. Script 04 is about making it deliberately\n"
        "instead of by default."
    )


if __name__ == "__main__":
    main()
