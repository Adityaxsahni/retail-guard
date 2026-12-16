# Step 7 NLP evaluation

All test sets are hand-written examples of kirana bills and questions (made up, small).
The dev pair set was used to tune the rules, so its numbers are optimistic; use the unseen set
and, better, pairs from your own shop's bills (`--pairs`).

## NER on 52 bill lines (52 fully right)

| Entity | Precision | Recall | F1 |
|---|---|---|---|
| BRAND | 1.00 | 1.00 | 1.00 |
| PRODUCT | 1.00 | 1.00 | 1.00 |
| SIZE | 1.00 | 1.00 | 1.00 |
| all | 1.00 | 1.00 | 1.00 |

## Camera label vs bill line, dev (rules tuned on it) set (87 pairs, threshold 0.6)

| Matcher | Accuracy | Precision | Recall | F1 | False match | Missed match | ms / pair |
|---|---|---|---|---|---|---|---|
| Step 6 SimpleMatcher | 0.52 | 0.96 | 0.40 | 0.56 | 1 | 41 | 0.00 |
| rapidfuzz WRatio only | 0.56 | 0.92 | 0.49 | 0.63 | 3 | 35 | 0.01 |
| Step 7 FuzzyMatcher | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 0 | 0.05 |

## Camera label vs bill line, unseen set (50 pairs, threshold 0.6)

| Matcher | Accuracy | Precision | Recall | F1 | False match | Missed match | ms / pair |
|---|---|---|---|---|---|---|---|
| Step 6 SimpleMatcher | 0.56 | 1.00 | 0.46 | 0.63 | 0 | 22 | 0.00 |
| rapidfuzz WRatio only | 0.56 | 0.91 | 0.51 | 0.66 | 2 | 20 | 0.00 |
| Step 7 FuzzyMatcher | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 0 | 0.05 |

## Question reading (dev 32 questions, unseen 16)

| Slot | Dev | Unseen |
|---|---|---|
| **every slot right** | **100%** | **100%** |
| target | 100% | 100% |
| op | 100% | 100% |
| kinds | 100% | 100% |
| severity | 100% | 100% |
| status | 100% | 100% |
| customer | 100% | 100% |
| bill | 100% | 100% |
| product | 100% | 100% |
| window | 100% | 100% |

## Mistakes (Step 7)

None on these sets.
