"""Run from the project root: python -m src.train"""
import json
import joblib, matplotlib, mlflow
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, RepeatedStratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from src.features import engineer, load

SEED = 42


def eda(df):
    y = df["Attrition"]
    rows = []
    for c in df.columns.drop("Attrition"):
        if df[c].dtype.kind in "if":
            p = ttest_ind(df[c][y == "Yes"], df[c][y == "No"], equal_var=False).pvalue
            rows.append((c, "Welch t-test", p))
        else:
            rows.append((c, "chi-squared", chi2_contingency(__import__("pandas").crosstab(df[c], y))[1]))
    rows.sort(key=lambda r: r[2])
    table = "\n".join(f"| {c} | {t} | {p:.2e} |" for c, t, p in rows)
    open("reports/analysis_report.md", "w").write(
        f"# Data analysis\n\nRows: {len(df)}. Missing values: {int(df.isna().sum().sum())}. "
        f"Attrition rate: {(y == 'Yes').mean():.1%}.\n\n![](overview.png)\n\n"
        f"| Feature | Test | p-value |\n|---|---|---|\n{table}\n\n"
        "p-values are not corrected for multiple tests and do not show causation.\n")
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    sns.countplot(data=df, x="OverTime", hue="Attrition", ax=ax[0, 0])
    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", ax=ax[0, 1])
    sns.histplot(data=df, x="YearsAtCompany", hue="Attrition", multiple="stack", ax=ax[1, 0])
    sns.heatmap(df.select_dtypes("number").corr(), cmap="coolwarm", center=0, ax=ax[1, 1])
    fig.tight_layout(); fig.savefig("reports/overview.png", dpi=110); plt.close(fig)


def main():
    import os
    os.makedirs("reports", exist_ok=True); os.makedirs("models", exist_ok=True)
    df = engineer(load())
    df.to_csv("data/hr_clean.csv", index=False)
    eda(df)
    X, y = df.drop(columns="Attrition"), (df["Attrition"] == "Yes").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    prep = ColumnTransformer([
        ("num", StandardScaler(), selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore"), selector(dtype_exclude="number"))])
    candidates = {
        "logistic_regression": (LogisticRegression(max_iter=3000), {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3], "smote": ["passthrough", SMOTE(random_state=SEED)]}),
        "random_forest": (RandomForestClassifier(random_state=SEED),
                          {"model__n_estimators": [200, 400], "model__max_depth": [4, 8, None],
                           "model__min_samples_leaf": [1, 5, 10]}),
        "xgboost": (XGBClassifier(random_state=SEED, eval_metric="logloss"),
                    {"model__n_estimators": [100, 200, 400], "model__max_depth": [2, 3, 4],
                     "model__learning_rate": [0.01, 0.05, 0.1], "model__subsample": [0.7, 1.0]}),
        "neural_network": (MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=500,
                                         random_state=SEED),
                           {"model__alpha": [0.001, 0.01, 0.1, 1.0], "model__learning_rate_init": [0.001, 0.003],
                            "smote": ["passthrough", SMOTE(random_state=SEED)]}),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("attrition")
    results = {}
    for name, (model, grid) in candidates.items():
        pipe = Pipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("model", model)])
        s = RandomizedSearchCV(pipe, grid, n_iter=12, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1), scoring="average_precision",
                               random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
        results[name] = s
        with mlflow.start_run(run_name=name):
            mlflow.log_params(s.best_params_); mlflow.log_metric("cv_pr_auc", s.best_score_)
    best = max(results, key=lambda n: results[n].best_score_)
    model = results[best].best_estimator_

    # Threshold comes from out-of-fold training predictions, never from the test set.
    oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(ytr, oof)
    threshold = float(t[(2 * p * r / (p + r + 1e-9))[:-1].argmax()])

    lines = ["# Model evaluation (held-out test set)", "",
             "| Model | CV PR-AUC | ROC-AUC | PR-AUC |", "|---|---|---|---|"]
    for name, s in results.items():
        pr = s.predict_proba(Xte)[:, 1]
        lines.append(f"| {name} | {s.best_score_:.3f} | {roc_auc_score(yte, pr):.3f} | "
                     f"{average_precision_score(yte, pr):.3f} |")
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = dict(accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred),
                   recall=recall_score(yte, pred), f1=f1_score(yte, pred),
                   roc_auc=roc_auc_score(yte, proba), baseline_accuracy=1 - yte.mean())
    imp = permutation_importance(model, Xte, yte, scoring="average_precision", n_repeats=5, random_state=SEED)
    top = sorted(zip(X.columns, imp.importances_mean), key=lambda v: -v[1])[:10]
    lines += ["", f"Selected by CV: **{best}**, threshold {threshold:.2f}", "",
              *[f"- {k}: {v:.3f}" for k, v in metrics.items()], "",
              "## Top features (permutation importance)", *[f"- {f}: {v:.3f}" for f, v in top],
              "", "![](confusion_matrix.png)"]
    open("reports/model_report.md", "w").write("\n".join(lines))
    ConfusionMatrixDisplay.from_predictions(yte, pred)
    plt.savefig("reports/confusion_matrix.png"); plt.close()
    joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns),
                 "reference": Xtr, "best_name": best, "example": load().drop(columns="Attrition").iloc[0].to_dict()},
                "models/model.joblib")
    print(best, json.dumps({k: round(float(v), 3) for k, v in metrics.items()}))


if __name__ == "__main__":
    main()
