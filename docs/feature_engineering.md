# Feature engineering summary

| Feature | Definition | Why it may matter |
|---|---|---|
| IncomePerJobLevel | MonthlyIncome / JobLevel | Pay relative to seniority |
| IncomeToPerformance | MonthlyIncome / PerformanceRating | Pay relative to rated performance |
| PromotionGapRatio | YearsSinceLastPromotion / (YearsAtCompany + 1) | Feeling stuck in a role |
| TenureGroup | short (0-2 yrs), medium (3-7), long (8+) | New joiners leave most |

Dropped: EmployeeCount, StandardHours, Over18 (constant) and EmployeeNumber (ID).
Numeric features are standardised and categoricals one-hot encoded inside the model pipeline, so test data never
influences the scaling. Several engineered features correlate with their inputs, so individual coefficients should
not be over-interpreted.
