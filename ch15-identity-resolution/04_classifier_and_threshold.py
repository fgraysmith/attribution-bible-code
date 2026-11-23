"""
Chapter 15 - Learning the weights, and choosing the threshold.

Scripts 02 and 03 leave us with a set of candidate pairs and five similarity
scores for each. Two decisions remain, and they are usually made badly.

  1. How are the five scores combined into one?
  2. Where is the cutoff?

The common answer to the first is a hand-tuned weighted average, with weights
set by whoever built the pipeline. That is a model with parameters fitted by
intuition. If you are going to fit parameters, fit them to data: label a
sample of pairs by hand, and let a logistic regression learn the weights.

The common answer to the second is "0.8, it looked about right". This script
argues the threshold is not a modelling parameter at all. It is a business
decision about which error you would rather make, and it should be set by
someone who understands what each error costs - which means the modeller's
job is to quantify the trade-off, not to resolve it.

Run:  python 04_classifier_and_threshold.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idr_matching import (  # noqa: E402
    FEATURES,
    block_candidates,
    build_pair_features,
)
from shared.synthetic_data import banner, kv, make_entity_data  # noqa: E402


def main() -> None:
    system_a, system_b, truth = make_entity_data()
    matchable = truth["n_matchable"]

    banner("THE LABELLED SAMPLE")
    print(
        "A classifier needs labels, and labels mean somebody reads pairs of\n"
        "names and decides. That is the expensive, unglamorous, entirely\n"
        "unavoidable part of identity resolution, and there is no substitute\n"
        "for it - including an LLM, which will give you labels that are\n"
        "confident, fast and wrong in correlated ways.\n\n"
        "Here the simulation knows the truth, so labelling is free. Treat the\n"
        "label counts below as the realistic constraint: this is roughly how\n"
        "many pairs one person can review carefully in a day or two.\n"
    )

    candidates = block_candidates(system_a, system_b, "multi_pass")
    # build_pair_features scores each pair and labels it from the known
    # entity ids, so is_match comes back on the frame already.
    features = build_pair_features(system_a, system_b, candidates)

    kv("Candidate pairs after blocking", f"{len(features):,}")
    kv("Of those, genuine matches", f"{int(features['is_match'].sum()):,}")
    kv("Base rate among candidates", f"{features['is_match'].mean():.2%}")
    print()

    # Stratified sample for hand labelling. Labelling a uniform random sample
    # of candidates would be mostly non-matches, which is wasteful: you want
    # the positives represented well enough to fit on.
    rng = np.random.default_rng(7)
    pos = np.array(features.index[features["is_match"] == 1], copy=True)
    neg = np.array(features.index[features["is_match"] == 0], copy=True)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos, n_neg = min(900, len(pos)), 2700
    labelled = features.loc[np.concatenate([pos[:n_pos], neg[:n_neg]])].copy()

    kv("Pairs hand-labelled", f"{len(labelled):,}")
    kv("  positives", f"{n_pos:,}")
    kv("  negatives", f"{n_neg:,}")
    print()
    print(
        "The sample is stratified, not uniform. A uniform sample of candidates\n"
        "would be overwhelmingly non-matches and would waste most of the\n"
        "labelling effort. Stratifying changes the base rate the model sees,\n"
        "so the fitted intercept no longer reflects the true prevalence - the\n"
        "RANKING stays valid, which is what the threshold sweep below needs,\n"
        "but treating a predicted probability as a calibrated probability of\n"
        "being a match would be wrong."
    )

    X = labelled[FEATURES].to_numpy()
    y = labelled["is_match"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.35, random_state=42, stratify=y
    )

    banner("FITTED WEIGHTS")
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X_train, y_train)

    coefs = pd.DataFrame(
        {"measure": FEATURES, "coefficient": model.coef_[0].round(2)}
    ).sort_values("coefficient", ascending=False)
    print(coefs.to_string(index=False))
    kv("intercept", f"{model.intercept_[0]:.2f}")
    print()
    spread = coefs["coefficient"].max() / max(coefs["coefficient"].min(), 0.01)
    print(
        "These are not importance scores and should not be read as a ranking\n"
        "of the measures. The inputs are correlated at around 0.9, so the\n"
        "weights get split between them in a way that is partly arbitrary -\n"
        f"here the largest coefficient is {spread:.0f}x the smallest, and the\n"
        "ablation in the next section shows the measures are nowhere near\n"
        f"{spread:.0f}x apart in usefulness.\n\n"
        "This is the same problem Chapter 4 raised about MMM, in a smaller\n"
        "and more tractable form: when predictors move together, the fit is\n"
        "fine and the individual coefficients cannot be interpreted one at a\n"
        "time. Refit on a different labelled sample and they shuffle. If you\n"
        "want to know which measure is carrying the work, you have to remove\n"
        "it and refit - which is what the next section does."
    )

    # Prior correction. The model was fitted on a stratified sample whose
    # positive rate is far above the true base rate among candidates, which
    # inflates every predicted probability. Logistic regression's intercept
    # absorbs the base rate, so it can be corrected analytically: subtract
    # the log-odds of the sampled rate and add the log-odds of the true one.
    #
    # Without this, a "probability" of 0.9 does not mean 0.9, and the
    # threshold sweep below would be sweeping over a meaningless scale.
    p_train = float(y_train.mean())
    p_true = float(features["is_match"].mean())
    shift = np.log(p_train / (1 - p_train)) - np.log(p_true / (1 - p_true))

    banner("CORRECTING FOR THE STRATIFIED SAMPLE")
    kv("Positive rate in training sample", f"{p_train:.2%}")
    kv("True base rate among candidates", f"{p_true:.2%}")
    kv("Intercept as fitted", f"{model.intercept_[0]:.2f}")
    kv("Intercept after correction", f"{model.intercept_[0] - shift:.2f}")
    print()
    print(
        "Stratified labelling is the right call - it puts the labelling\n"
        "effort where the information is - but it leaves the model believing\n"
        "matches are about forty times more common than they are. The fix is\n"
        "one line, because the intercept is exactly where logistic regression\n"
        "keeps the base rate: subtract the log-odds of the sampled rate, add\n"
        "the log-odds of the true one.\n\n"
        "Skip this and the scores still RANK correctly, so the AUC and the\n"
        "shape of the precision-recall curve are unaffected. What breaks is\n"
        "the meaning of the number: 0.9 stops being a probability, and anyone\n"
        "who reads the threshold as 'we merge when we are 90% sure' is being\n"
        "misled by a factor of forty."
    )
    model.intercept_[0] -= shift

    banner("DOES COMBINING THE MEASURES ACTUALLY HELP?")
    print(
        "Script 02 promised to test this rather than assert it. Each row\n"
        "fits the same classifier on a different feature set, and reports\n"
        "average precision on the held-out pairs.\n"
    )
    rows = []
    for name, feats in (
        [(f, [f]) for f in FEATURES]
        + [("ALL FIVE", FEATURES)]
    ):
        idx = [FEATURES.index(f) for f in feats]
        m = LogisticRegression(max_iter=2000).fit(X_train[:, idx], y_train)
        p = m.predict_proba(X_test[:, idx])[:, 1]
        rows.append(
            {
                "features": name,
                "avg_precision": round(average_precision_score(y_test, p), 4),
                "roc_auc": round(roc_auc_score(y_test, p), 4),
            }
        )
    ablation = pd.DataFrame(rows)
    print(ablation.to_string(index=False))
    print()

    best_single = ablation.iloc[:-1].sort_values("avg_precision").iloc[-1]
    combined = ablation.iloc[-1]
    gain = combined["avg_precision"] - best_single["avg_precision"]
    kv("Best single measure", f"{best_single['features']} ({best_single['avg_precision']})")
    kv("All five together", f"{combined['avg_precision']}")
    kv("Improvement", f"{gain:+.4f}")
    print()
    if gain < 0.01:
        print(
            "So: a real improvement, and a small one. Smaller than the five\n"
            "measures might lead you to expect, which is exactly what the\n"
            "0.91 correlation in script 02 predicted.\n\n"
            "I am reporting it this way round on purpose. The honest summary\n"
            f"is that {best_single['features']} alone gets you most of the way,\n"
            "and the other four buy a modest amount on top. If your pipeline\n"
            "is simple and you want it to stay simple, one good measure and a\n"
            "well-chosen threshold is a defensible design - and considerably\n"
            "better than five measures combined by guesswork.\n\n"
            "Where the extra measures earn their keep is the tail. Average\n"
            "precision is an average over all pairs, and most pairs are easy.\n"
            "The hard pairs - the corporate-family false positives, the\n"
            "phonetic misspellings - are a small enough share of the total to\n"
            "barely move this number, and a large enough share of your\n"
            "escalations and complaints to matter a great deal."
        )
    else:
        print(
            f"A gain of {gain:.4f} in average precision from combining, which\n"
            "is worth having. Note it is still far less than five times the\n"
            "signal of one measure - the measures are correlated, so they\n"
            "overlap heavily, and the gain comes from the hard tail rather\n"
            "than from the bulk of easy pairs."
        )

    banner("THE THRESHOLD IS A BUSINESS DECISION")
    print(
        "One fitted model. Every row below is the SAME model - only the\n"
        "cutoff moves, and the scores are the base-rate-corrected ones, so a\n"
        "threshold of 0.9 really does mean 'the model puts this pair at 90%'.\n\n"
        "Recall is measured against all genuine matches in the data,\n"
        "including those blocking discarded, so these are end-to-end pipeline\n"
        "numbers rather than flattering post-blocking ones.\n"
    )

    scores_all = model.predict_proba(features[FEATURES].to_numpy())[:, 1]
    labels_all = features["is_match"].to_numpy()

    rows = []
    for threshold in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.8]:
        predicted = scores_all >= threshold
        tp = int((predicted & (labels_all == 1)).sum())
        fp = int((predicted & (labels_all == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall_pipeline = tp / matchable
        f1 = (
            2 * precision * recall_pipeline / (precision + recall_pipeline)
            if (tp + fp) and precision + recall_pipeline > 0
            else float("nan")
        )
        rows.append(
            {
                "threshold": threshold,
                "merges_made": tp + fp,
                "false_merges": fp,
                "missed_matches": matchable - tp,
                "precision": round(precision, 3),
                "recall": round(recall_pipeline, 3),
                "f1": round(f1, 3),
            }
        )
    sweep = pd.DataFrame(rows)
    print(sweep.to_string(index=False))
    print()

    low = sweep.iloc[0]
    high = sweep.iloc[-1]

    # The precision plateau is worth naming explicitly, because it is the
    # most important limitation in the whole pipeline and it is easy to miss
    # in a table.
    plateau = sweep[sweep["threshold"] >= 0.2]
    irreducible = int(plateau["false_merges"].min())
    print(
        f"Before the trade-off, notice what does NOT change. Past a threshold\n"
        f"of about 0.2, precision stops improving - it sits around\n"
        f"{plateau['precision'].max():.2f} however far the cutoff is raised, and\n"
        f"roughly {irreducible:,} false merges survive at ANY threshold.\n\n"
        "Those pairs are not a tuning failure. 98% of them are byte-identical\n"
        "after normalisation while belonging to different companies, and the\n"
        "rest differ by a single character. No string measure can separate\n"
        "them, because the strings carry no information that distinguishes\n"
        "them - a subsidiary named after its parent, two unrelated firms that\n"
        "chose the same words. Raising the threshold past this point buys\n"
        "nothing and costs recall on every row.\n\n"
        "The only fix is more evidence: address, domain, phone, tax id. This\n"
        "is the practical form of Chapter 8's argument - the limit on an\n"
        "identity graph is usually the fields you collect, not the algorithm\n"
        "you run on them. A team tuning thresholds to fix this is optimising\n"
        "the wrong parameter.\n"
    )
    print(
        f"At a threshold of {low['threshold']} the pipeline makes\n"
        f"{int(low['false_merges']):,} false merges and misses\n"
        f"{int(low['missed_matches']):,} genuine ones. At {high['threshold']} it\n"
        f"makes {int(high['false_merges']):,} false merges and misses\n"
        f"{int(high['missed_matches']):,}.\n\n"
        "Same model, same data, same code. The only thing that changed is one\n"
        "number, and it moved the error profile of the whole system from one\n"
        "extreme to the other.\n\n"
        "Which is why 'what threshold should we use?' has no technical\n"
        "answer. The two errors are not interchangeable, and which one hurts\n"
        "depends entirely on what the identity graph feeds:\n\n"
        "  A FALSE MERGE joins two different companies into one record. The\n"
        "  merged entity inherits both histories. In attribution terms you\n"
        "  have invented a customer journey that nobody took - touchpoints\n"
        "  from two different buyers, stitched into one path. Worse, it is\n"
        "  invisible: the record looks complete and plausible.\n\n"
        "  A FALSE SPLIT leaves one company as two records. Its journey is\n"
        "  cut in half. Early touchpoints sit on one record and the\n"
        "  conversion on the other, so the channels that opened the\n"
        "  relationship are credited to nothing and the closing channel\n"
        "  looks self-sufficient.\n\n"
        "A suppression list wants precision: wrongly suppressing a live\n"
        "prospect costs real pipeline. A fraud screen wants recall: a missed\n"
        "link is a missed fraud. An attribution model wants - and this is the\n"
        "uncomfortable part - something that depends on which direction your\n"
        "particular errors bias the answer, which is not knowable from the\n"
        "matching metrics alone. Script 05 measures it."
    )

    banner("WHY F1 IS THE WRONG PLACE TO STOP")
    best_f1 = sweep.loc[sweep["f1"].idxmax()]
    print(
        f"The F1-maximising threshold here is {best_f1['threshold']}, giving\n"
        f"precision {best_f1['precision']} and recall {best_f1['recall']}.\n\n"
        "It is a reasonable default and a poor decision. F1 is the harmonic\n"
        "mean of precision and recall, which embeds a specific assumption:\n"
        "that a false merge and a false split cost the same. For an\n"
        "attribution pipeline that assumption is not merely unexamined, it is\n"
        "close to certainly false - the two errors distort the answer in\n"
        "different directions and by different amounts.\n\n"
        "Reporting the F1-optimal threshold is how a modelling team hands a\n"
        "business decision back to itself disguised as a technical result. The\n"
        "better move is to bring the table above to the people who own the\n"
        "consequences and ask which column they want to be wrong in.\n\n"
        "I have seen the alternative. Set the threshold without that\n"
        "conversation and you get the argument anyway - just later, with\n"
        "less data, and with one group insisting it is too high while another\n"
        "insists it is too low. Both are right, because they are using the\n"
        "same graph for different jobs. The threshold was never one number;\n"
        "it was a question about priorities that nobody had asked out loud."
    )


if __name__ == "__main__":
    main()
