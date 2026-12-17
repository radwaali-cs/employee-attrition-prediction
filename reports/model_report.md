# Model evaluation (held-out test set)

| Model | CV PR-AUC | ROC-AUC | PR-AUC |
|---|---|---|---|
| logistic_regression | 0.654 | 0.822 | 0.588 |
| random_forest | 0.565 | 0.785 | 0.484 |
| xgboost | 0.609 | 0.789 | 0.547 |
| neural_network | 0.605 | 0.743 | 0.481 |

Selected by CV: **logistic_regression**, threshold 0.36

- accuracy: 0.874
- precision: 0.625
- recall: 0.532
- f1: 0.575
- roc_auc: 0.822
- baseline_accuracy: 0.840

## Top features (permutation importance)
- OverTime: 0.230
- JobLevel: 0.216
- IncomeToPerformance: 0.146
- YearsSinceLastPromotion: 0.102
- JobSatisfaction: 0.077
- NumCompaniesWorked: 0.059
- TotalWorkingYears: 0.056
- IncomePerJobLevel: 0.055
- EnvironmentSatisfaction: 0.044
- JobRole: 0.037

![](confusion_matrix.png)