"""Drift check: python -m src.monitor new_data.csv   (exit code 1 = review/retrain)"""
import sys
import numpy as np
from src.features import engineer, load
from src.predict import bundle


def psi(ref, new, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a, b = [np.clip(np.histogram(v, edges)[0] / len(v), 1e-4, None) for v in (ref, new)]
    return float(np.sum((b - a) * np.log(b / a)))


if __name__ == "__main__":
    ref, new = bundle["reference"], engineer(load(sys.argv[1]))
    drift = {c: psi(ref[c], new[c]) for c in ref.select_dtypes("number")}
    bad = {c: round(v, 2) for c, v in drift.items() if v > 0.2}
    print("ALERT drift:" if bad else "No major drift.", bad or "")
    sys.exit(1 if bad else 0)
