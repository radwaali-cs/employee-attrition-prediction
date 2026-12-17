"""Business, explainability and fairness analysis: python -m src.insights"""
import joblib, matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split
from src.features import engineer, load

b = joblib.load("models/model.joblib")
df = engineer(load())
X, y = df.drop(columns="Attrition"), (df["Attrition"] == "Yes").astype(int)
_, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
p = b["model"].predict_proba(Xte)[:, 1]
out = ["# Insights", ""]

# 1. Business value. Assumptions are examples: change them to match a real company.
COST, ACTION, SUCCESS = 1.0, 0.10, 0.30  # leaver cost = 1 unit; retention action = 0.1; works 30% of the time
def value(flag):
    return float((flag * (y.loc[Xte.index].values * SUCCESS * COST - ACTION)).sum())
thr = np.linspace(0.05, 0.9, 50)
vals = [value(p >= t) for t in thr]
best_t = float(thr[int(np.argmax(vals))])
out += ["## Business value (illustrative assumptions)",
        f"Replacing a leaver costs 1 unit, a retention action costs {ACTION}, and it saves {SUCCESS:.0%} of leavers.",
        f"On the {len(yte)} test employees (units of one replacement cost):", "",
        f"- Act on nobody: 0.0", f"- Act on everyone: {value(np.ones(len(p))):.1f}",
        f"- Act on model's flagged employees (threshold {b['threshold']:.2f}): {value(p >= b['threshold']):.1f}",
        f"- Best threshold under these assumptions ({best_t:.2f}): {max(vals):.1f}", ""]
plt.figure(figsize=(6, 4)); plt.plot(thr, vals); plt.axhline(0, c="grey", ls="--")
plt.xlabel("Risk threshold"); plt.ylabel("Net value (replacement-cost units)"); plt.tight_layout()
plt.savefig("reports/business_value.png", dpi=110); plt.close()

# 2. Calibration
frac, mean = calibration_curve(yte, p, n_bins=6, strategy="quantile")
plt.figure(figsize=(4.5, 4)); plt.plot(mean, frac, "o-"); plt.plot([0, 1], [0, 1], "--", c="grey")
plt.xlabel("Predicted risk"); plt.ylabel("Observed attrition rate"); plt.tight_layout()
plt.savefig("reports/calibration.png", dpi=110); plt.close()
out += [f"## Calibration\nBrier score {brier_score_loss(yte, p):.3f} "
        f"(predicting the base rate gives {brier_score_loss(yte, np.full(len(yte), y.mean())):.3f}).", ""]

# 3. Drivers (logistic regression only: odds ratios)
pipe = b["model"]
if b["best_name"] == "logistic_regression":
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(pipe.named_steps["model"].coef_[0], index=names).sort_values()
    top = pd.concat([coef.head(8), coef.tail(8)])
    plt.figure(figsize=(7, 5)); plt.barh([n.split("__")[1] for n in top.index], top.values,
                                         color=["tab:green" if v < 0 else "tab:red" for v in top.values])
    plt.xlabel("Log-odds per 1 SD (numeric) or category present"); plt.tight_layout()
    plt.savefig("reports/drivers.png", dpi=110); plt.close()
    out += ["## Drivers", "Red raises attrition risk, green lowers it. See `drivers.png`.", ""]

# 4. Fairness audit on protected attributes
res = []
for col, groups in [("Gender", Xte["Gender"]), ("AgeGroup", pd.cut(Xte["Age"], [0, 30, 40, 100], labels=["<=30", "31-40", "41+"]))]:
    for g in sorted(groups.dropna().unique()):
        m = (groups == g).values
        tn, fp, fn, tp = confusion_matrix(yte[m], (p[m] >= b["threshold"]).astype(int), labels=[0, 1]).ravel()
        res.append(f"| {col}={g} | {m.sum()} | {(tp + fp) / m.sum():.0%} | {tp / max(tp + fn, 1):.0%} | {fp / max(fp + tn, 1):.0%} |")
out += ["## Fairness audit", "| Group | n | Flagged | Recall | False-alarm rate |", "|---|---|---|---|---|", *res,
        "", "Small groups make these numbers noisy. Large gaps would justify dropping the attribute."]
open("reports/insights.md", "w").write("\n".join(out))
print("\n".join(out))
