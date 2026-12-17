# Employee Attrition: from prediction to decision

![CI](../../actions/workflows/ci.yml/badge.svg)

Predicting who might leave is easy to get wrong in two ways: reporting a flattering metric, or ignoring what the
prediction costs and who it affects. This project tries to do neither. It uses the public IBM HR Analytics sample
dataset (1,470 fictional employees, 16% attrition; [Kaggle source](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)) and is a rebuild of a DEPI AI & Data Science team capstone.

## Key findings (held-out test set of 294 employees)
| ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| 0.82 | 0.63 | 0.53 | 0.57 | 0.87 |

- **Accuracy is a trap.** Predicting "stays" for everyone scores 84%. Models are selected by PR-AUC with repeated
  5-fold cross-validation on the training set only, and the test set is touched once.
- **Simple beat complex.** Logistic regression beat random forest, XGBoost and a neural network
  (test ROC-AUC 0.82 vs 0.79, 0.79 and 0.74). With about 1,200 training rows, extra model capacity mostly fits noise.
- **What raises risk:** overtime, frequent travel, long gaps since promotion, and sales representative and
  laboratory technician roles. Higher job level lowers it. Coefficients of correlated features (income, level)
  should not be read in isolation.
- **Business value (illustrative assumptions in `reports/insights.md`):** if a retention action costs 10% of a
  replacement and saves 30% of leavers, acting on everyone loses value (-15.3 units on the test set) while acting
  only on flagged employees gains +3.5.
- **Fairness audit found a gap:** recall is 71% for ages 31-40 but only 20% for ages 41+, so the model
  misses older leavers. Treat age (and gender, marital status) as inputs to audit or remove before real use.

![drivers](reports/drivers.png)
![value](reports/business_value.png)

## Explore it
- **Interactive EDA:** [`notebooks/eda.ipynb`](notebooks/eda.ipynb), best viewed on
  [nbviewer](https://nbviewer.org/github/radwaali-cs/employee-attrition-prediction/blob/main/notebooks/eda.ipynb)
  (GitHub does not draw Plotly charts) or by downloading `notebooks/eda.html`.
- **Dashboard:** `streamlit run app/dashboard.py` for filters, segment comparisons, a held-out risk watchlist and
  what-if scoring.
- **Reports:** `reports/` (analysis, model evaluation, insights), `docs/feature_engineering.md`.

## Pipeline
`data/` raw + cleaned CSV, `src/features.py` cleaning and engineered features (income per level, income to
performance, promotion gap, tenure groups), `src/train.py` EDA, Welch t-tests and chi-squared tests, SMOTE as a
tuned option, randomized search, MLflow tracking, `src/insights.py` business, calibration and fairness analysis,
`src/monitor.py` drift check (PSI), `api/` FastAPI service, `app/` Streamlit dashboard, `tests/`, `Dockerfile`,
GitHub Actions CI.

## Run (Python 3.12+)
    pip install -r requirements.txt
    python -m src.train && python -m src.insights
    python -m pytest
    uvicorn api.main:app --reload        # docs at /docs
    streamlit run app/dashboard.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Monitoring and retraining
`python -m src.monitor new.csv` flags numeric features with PSI above 0.2. Retrain quarterly, on drift, or when
PR-AUC on newly labelled data falls by more than 0.05, and promote a new model only if it wins on the same holdout.

## License
MIT. The dataset belongs to its original publishers.

## Limitations
Fictional, undated data (no trends over time); one random split; the cost assumptions are examples; scores should
start retention conversations and must never be used against an employee. Next: cloud deployment, live alerting,
a model without age and gender.
