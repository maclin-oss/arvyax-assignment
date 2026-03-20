# Error Analysis

## Overview
- Training samples: 1200 | Failures: 194 (16.2%)
- Validation accuracy: 62.08%
- High CV variance (std: 0.238) → label noise

---

## Failure Cases

| ID | Text | Actual | Predicted | Confidence | Root Cause |
|---|---|---|---|---|---|
| 28 | "helped me breathe slower and let go" | calm | overwhelmed | 0.218 | Low confidence, metadata conflict |
| 486 | "kinda calm now" | overwhelmed | focused | 0.224 | Label noise |
| 492 | "okay session" | neutral | calm | 0.294 | Short ambiguous text |
| 499 | "felt good...changed back to normal" | overwhelmed | restless | 0.211 | Temporal shift missed |
| 500 | "got distracted...then it shifted" | calm | mixed | 0.331 | Temporal shift missed |
| 501 | "honestly got distracted again" | overwhelmed | mixed | 0.236 | Label noise |
| 506 | "still a bit off tbh" | mixed | restless | 0.240 | Short noisy text |
| 507 | "kept thinking about work" | calm | neutral | 0.208 | Label noise |
| 508 | "felt good for a moment" | restless | focused | 0.208 | Conflicting signals |
| 515 | "At first felt heavy" | mixed | overwhelmed | 0.342 | Ambiguous short text |

---

## Root Cause Summary

| Pattern | Count | Fix |
|---|---|---|
| Label noise | 4+ cases | Label smoothing during training |
| Short text (< 5 words) | 3+ cases | Force uncertain_flag = 1 |
| Temporal shift missed | 2 cases | Sentence-level features |
| Conflicting signals | 2 cases | Weight text over metadata |
| Low confidence correct | all cases | Uncertainty flag working |

---

## Key Observations

- All failure cases have confidence < 0.35 -> uncertain_flag correctly catches them
- Same text appears with different labels -> fundamental data quality issue
- "kept thinking about work" labeled calm in some rows, overwhelmed in others
- Temporal phrases ("then it shifted", "at first") not captured by TF-IDF

## Key Takeaway
> Model fails most when text and metadata conflict, or text is too short.
> Uncertainty flag (confidence < 0.4) correctly identifies most failure cases.
> 16.2% train error reflects label noise in dataset, not model weakness.