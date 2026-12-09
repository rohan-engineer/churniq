# ChurnIQ | Four decisions before rollout

Run `python portfolio_audit.py` from the repository root with Python 3.10+. The [audit](portfolio_audit.py) imports the existing logistic regression baseline. It shuffles 7,043 unique customers with seed 73, fits on 5,000 and holds out 2,043. This split is independent of the earlier decision lab protocol.

## Which input deserves the strongest data checks?

Removing tenure caused the largest deterioration in Brier score, a measure of squared probability error where lower is better. Monitor missing tenure first. Each row represents a separate refit with one input zeroed. Correlated features can substitute for one another, so these differences describe this model and split.

| Input removed | Increase over 0.13722 baseline |
| --- | ---: |
| Tenure | 0.01190 |
| Contract type | 0.00235 |
| Fiber service | 0.00211 |
| Monthly charges | 0.00071 |

## How reliable is a 200-account queue?

161 of the top 200 customers churned (80.5%). Across 500 bootstrap samples of the held-out rows, the approximate 95% percentile interval for precision was **75% to 86%**. Each sample is ranked again. The fitted model stays fixed, so this interval excludes training variability. Estimating the benefit of a call would require an intervention study.

## What changes when the customer mix shifts?

| Monthly contract share | Weighted Brier |
| ---: | ---: |
| 25% | 0.09399 |
| 50% | 0.13083 |
| 75% | 0.16768 |

These hypothetical scenarios hold within-group errors fixed. A change in the aggregate score can arise entirely from the contract mix. Track segment errors alongside the overall score before deciding to retrain.

## Can the team interpret a churn score as a probability?

The table groups the same 2,043 held-out accounts into five fixed probability bands. Each band includes its lower boundary. The last includes 100%. The signed difference is mean forecast minus observed churn, in percentage points.

| Predicted risk | Accounts | Churn events | Mean forecast | Observed churn | Difference (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–<20% | 1,020 | 72 | 6.82% | 7.06% | −0.24 |
| 20–<40% | 485 | 142 | 29.96% | 29.28% | +0.68 |
| 40–<60% | 260 | 116 | 50.91% | 44.62% | +6.30 |
| 60–<80% | 278 | 213 | 65.38% | 76.62% | −11.24 |
| 80–100% | 0 | 0 | — | — | — |

The count-weighted mean absolute gap was **2.61 percentage points**. That aggregate hides an **11.24-point underprediction** among the 278 customers in the 60–80% band. A team using those scores to forecast calls or staffing should inspect that band separately. Performance beyond 80% is unmeasured on this split. The weighted gap depends on the chosen boundaries and customer mix.

Reproduce with `python portfolio_audit.py`. Run the three boundary, weighting and input-validation tests with `python -m unittest -v test_audit_reliability`.
