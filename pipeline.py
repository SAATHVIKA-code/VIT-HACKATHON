"""Runs steps 1-7 and compares systems A, B and C at the same target recall."""
import argparse
import os

import numpy as np
import pandas as pd

from generate_data import generate
from src.adaptive import add_adaptive_threshold
from src.behaviour import add_personal_features
from src.network_analysis import add_network_features
from src import risk_engine as re


def build(seed):
    df = generate(seed)
    return add_network_features(add_adaptive_threshold(add_personal_features(df)))


def split(df):
    day = (df["timestamp"] - pd.Timestamp("2026-01-01")).dt.days
    return df[day < 36], df[(day >= 36) & (day < 48)], df[day >= 48]


def threshold_for_recall(y, s, target):
    """Highest cut-off that still catches `target` of the fraud (chosen on validation)."""
    fraud = np.sort(s[y == 1])[::-1]
    return fraud[int(np.ceil(target * len(fraud))) - 1]


def metrics(y, flag):
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return dict(alerts=tp + fp, fraud_caught=tp, fraud_missed=fn, false_alerts=fp,
                false_positive_rate=round(fp / int((y == 0).sum()), 4),
                precision=round(precision, 3), recall=round(recall, 3), f1=round(f1, 3))


def main(target, seed, test_seed):
    data = build(seed)
    tr, va, te = split(data)
    other = split(build(test_seed))[2]

    systems = {
        "A: fixed amount rule": None,
        "B: personal baseline": None,
        "Model without network": re.BEHAVIOUR,
        "C: UPI Sentinel": re.BEHAVIOUR + re.NETWORK,
    }
    table, final = [], None
    for name, cols in systems.items():
        if cols is None:
            col = "amount" if name.startswith("A") else "personal_zscore"
            scorer = lambda d, col=col: d[col].to_numpy()
        else:
            model = re.train(tr[cols], tr["is_fraud"])
            scorer = lambda d, m=model, c=cols: re.score(m, d[c])
        cut = threshold_for_recall(va["is_fraud"].to_numpy(), scorer(va), target)
        for label, part in (("test", te), (f"new seed {test_seed}", other)):
            flag = scorer(part) >= cut
            table.append(dict(system=name, data=label, **metrics(part["is_fraud"].to_numpy(), flag)))
        if name.startswith("C"):
            final = (model, cols, cut, scorer)

    results = pd.DataFrame(table)
    model, cols, cut, scorer = final
    out = te.copy()
    out["risk_probability"] = scorer(te)
    out["flagged"] = out["risk_probability"] >= cut
    out["reason"] = re.explain(model, te[cols], tr[cols], out["flagged"].to_numpy())
    out = re.prioritise(out)

    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/comparison.csv", index=False)
    out.to_csv("outputs/scored_alerts.csv", index=False)

    print(f"Model: {'XGBoost' if re.xgb is not None else 'Random Forest (xgboost not installed)'}")
    print(f"Thresholds chosen on validation for {target:.0%} recall\n")
    print(results.to_string(index=False))
    print("\nTest alerts by scenario (share flagged by C):")
    print(out.groupby("scenario")["flagged"].agg(["size", "mean"]).round(3).to_string())
    print("\nTop alerts:")
    for _, x in out.head(3).iterrows():
        print(f"{x.transaction_id} Rs {x.amount:,.0f} score {x.risk_score}: {x.reason}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--recall", type=float, default=0.8)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--test-seed", type=int, default=7)
    args = a.parse_args()
    main(args.recall, args.seed, args.test_seed)
