# Comparative Analysis

Approaches compared: **Opus 4.8 (advanced)** vs **Haiku 4.5 (advanced)**

## Average scores (10 scenarios)

| Metric | Opus 4.8 (advanced) | Haiku 4.5 (advanced) |
|---|---|---|
| Fact Coverage | 99.0 | 100.0 |
| Tone Accuracy | 93.2 | 91.7 |
| Conciseness & Fluency | 94.5 | 91.3 |
| **Composite** | 95.5 | 94.3 |

## Per-metric winner

- **Fact Coverage:** Haiku 4.5 (advanced) (+1.0)
- **Tone Accuracy:** Opus 4.8 (advanced) (+1.5)
- **Conciseness & Fluency:** Opus 4.8 (advanced) (+3.2)

## Biggest failure mode of the lower-performing approach

The lower-performing approach was **Haiku 4.5 (advanced)** (composite 94.3 vs 95.5).

Its weakest metric was **Conciseness & Fluency** (avg 91.3). 
The starkest single example was scenario 9 ("Remind a client of an overdue invoice firmly but courteously"), where Haiku 4.5 (advanced) scored 85.6 vs Opus 4.8 (advanced)'s 97.0 on Conciseness & Fluency.

## Recommendation

Based on the composite custom-metric score, **Opus 4.8 (advanced)** is the recommended approach for production (composite 95.5 vs 94.3, a 1.2-point margin). See the report for the cost/quality trade-off discussion.
