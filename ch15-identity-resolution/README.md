# Chapter 15 — Implementing Identity Resolution

Probabilistic record matching built from scratch: five similarity measures, blocking, a learned classifier, a threshold, and the part almost nobody measures — what identity errors do to the attribution answer downstream.

No external matching library. Every measure is implemented directly so the behaviour is inspectable rather than taken on trust.

```bash
pip install -r ../requirements.txt

python 01_deterministic_vs_probabilistic.py
python 02_similarity_measures.py
python 03_blocking.py
python 04_classifier_and_threshold.py
python 05_downstream_impact.py        # a few minutes
```

## The scripts

| Script | What it covers |
|---|---|
| `idr_matching.py` | Normalisation, five similarity measures, seven blocking strategies, feature construction |
| `01_deterministic_vs_probabilistic.py` | Why exact matching fails, and how far normalisation gets you |
| `02_similarity_measures.py` | What each measure catches and misses; why no single one works |
| `03_blocking.py` | The scale problem, and the hard recall ceiling blocking imposes |
| `04_classifier_and_threshold.py` | Logistic regression on hand-labelled pairs, base-rate correction, the threshold as a business decision |
| `05_downstream_impact.py` | Identity errors propagated into MTA — the bias, its direction, and why it is invisible |

## What the data looks like

`make_entity_data()` builds two systems holding corrupted variants of the same ~3,000 companies, as two directories that have been collecting names independently for a decade would. Roughly 2,400 records each, 5.9 million possible pairs, about 1,900 genuinely matchable.

The corruptions are the ones that actually occur: legal suffix drift (`Inc` / `Incorporated` / nothing), leading article drift (`The Northgate Group` / `Northgate Group`), direction abbreviation, ampersands, dropped words, transposed and deleted characters, case and punctuation. 4% of records carry a wrong state, which is what breaks naive blocking.

Two deliberate design choices matter for the conclusions:

- **Root words are reused across entities.** `Northgate Logistics` and `Northgate Holdings` are different companies. Without hard negatives like these, any matching approach looks excellent, because every non-match is obviously a non-match.
- **The name vocabulary is large enough that accidental collisions are rare but not absent.** About 200 pairs end up byte-identical after normalisation while belonging to different companies. That residue sets a precision ceiling no string measure can beat, which is the point of the plateau in script 04.

## Findings worth knowing before you read the code

Each of these came out of running it, and several are not what I expected going in.

**Exact matching is worse than it looks, and normalisation helps less than it looks.** Raw string equality recovers 7.6% of genuine pairs. Normalising case, punctuation and legal suffixes takes that to 38.5% at 86.6% precision — a fivefold gain that still leaves nearly two thirds of the genuine pairs unfound.

**Jaro-Winkler's prefix bonus is a liability on company names.** It scores `Northgate Logistics` against `Northgate Holdings` at 0.90. The bonus exists because a shared prefix is strong evidence for *person* names; shared prefixes are how corporate families are named, so the same mechanism that makes it good at `Jon`/`John` makes it actively misleading here.

**Combining five measures helps, by much less than five measures suggests.** The measures correlate at about 0.91 on hard pairs. Average precision from the best single measure is 0.9705; from all five, 0.9719. The gain is real, small, and concentrated in the hard tail — which is where the expensive errors live, so it is still worth having. Anyone claiming five measures gives five times the signal is selling something.

**Blocking sets a hard ceiling on recall, upstream of every metric you report.** No single blocking key here exceeds 93.2% recall. Multi-pass blocking — several cheap keys unioned, so a pair need survive only one pass — reaches 95.1% while scoring *fewer* pairs than first-letter blocking alone. Intersecting keys with AND is cheaper and strictly worse: it inherits every failure mode at once.

**Precision plateaus, and the plateau is not a tuning failure.** Past a threshold of about 0.2, precision stops improving at roughly 0.80 and about 200 false merges survive at any threshold. 98% of those are byte-identical after normalisation. The fix is more evidence — address, domain, phone — not a better threshold.

**Last-touch attribution is perfectly immune to false splits.** Not approximately: identical to five decimal places at every corruption rate. A split leaves the conversion with the later fragment, whose final touchpoint is the one the intact journey ended on, and last touch looks at nothing else. It is robust because it discards the evidence, and it sits at 58% error throughout. The practical consequence: if your reporting runs on last touch, improving identity resolution will not move your numbers at all, and somebody will read that as proof the work was pointless.

**False merges *reduced* measured attribution error in this simulation**, from 29.8% to 27.4% at a 50% merge rate. This is not a bug and not an argument for lowering your threshold. The Markov model's largest single error is over-crediting branded search by 23 points; concatenating random journeys dilutes concentration, which happens to pull branded search in the direction of its error. Essentially all of the improvement is that one channel. It is a cancellation of two separate biases, and it is the clearest demonstration I have of why "tune the identity threshold to minimise attribution error" is a corruptible objective.

**False splits add bias, not noise, and it favours the late channels.** At a 35% split rate, credit moves away from display (−4.2 points) and toward branded search (+5.0). Noise would average out over a quarter; bias does not. The channels that gain are usually the ones whose budgets were easiest to defend already, so a quietly degrading identity graph produces a report that keeps confirming what the organisation already believed. Nothing on the dashboard looks broken.

## Caveats

The corruption model in script 05 applies splits and merges at random. Real identity errors concentrate on the hardest-to-match records — common names, sparse histories, shared devices — which are not a random sample of customers or of behaviour. Error correlated with the thing being measured is worse than random error, so treat script 05's magnitudes as a lower bound.

The magnitudes throughout are specific to this synthetic data. The methods transfer; the numbers do not.
