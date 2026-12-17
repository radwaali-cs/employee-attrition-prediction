# Insights

## Business value (illustrative assumptions)
Replacing a leaver costs 1 unit, a retention action costs 0.1, and it saves 30% of leavers.
On the 294 test employees (units of one replacement cost):

- Act on nobody: 0.0
- Act on everyone: -15.3
- Act on model's flagged employees (threshold 0.36): 3.5
- Best threshold under these assumptions (0.34): 3.5

## Calibration
Brier score 0.098 (predicting the base rate gives 0.134).

## Drivers
Red raises attrition risk, green lowers it. See `drivers.png`.

## Fairness audit
| Group | n | Flagged | Recall | False-alarm rate |
|---|---|---|---|---|
| Gender=Female | 116 | 11% | 56% | 4% |
| Gender=Male | 178 | 15% | 52% | 7% |
| AgeGroup=31-40 | 126 | 13% | 71% | 5% |
| AgeGroup=41+ | 91 | 5% | 20% | 3% |
| AgeGroup=<=30 | 77 | 25% | 67% | 12% |

Small groups make these numbers noisy. Large gaps would justify dropping the attribute.