"""
evaluate.py (v2)  -  four detectors, tested honestly on future months.

Detectors
  1. rule         flag if declared price < 60% of the reference median
  2. z-score      flag if the price is more than 2 "normal spreads" below the median
  3. ML (price)   gradient boosting using price features only
  4. ML + history gradient boosting that also sees the importer's PAST pricing behaviour

How the test is kept honest
  * time split: train on early months, test on later months
  * importer history uses only declarations from EARLIER months, and no labels
  * importer_id is never given to the model (it cannot memorise names)
  * the importer size group is used only to CHECK fairness, never as a feature

Outputs (in data/)
  results.csv, fairness.csv, flagged_examples.csv, recall_vs_budget.png

Usage:
    python evaluate.py
    python evaluate.py --budget 0.03 --train-until 18
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


# ----------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------
def add_price_features(df, ref):
    df = df.merge(ref, on=["product", "origin"], how="left")
    if df["median_price_per_kg"].isna().any():
        raise ValueError("Some product/origin pairs are missing from reference_prices.csv")
    df["ratio"] = df["declared_price_per_kg"] / df["median_price_per_kg"]
    df["log_ratio"] = np.log(df["ratio"])
    df["z"] = df["log_ratio"] / df["log_sd"]  # distance from normal, in "normal spreads"
    df["log_weight"] = np.log(df["weight_kg"])
    return df


def add_importer_history(df):
    """Importer's average past z-score, using ONLY earlier months and NO labels."""
    g = (
        df.groupby(["importer_id", "month"])["z"]
        .agg(z_sum="sum", n="size")
        .reset_index()
        .sort_values(["importer_id", "month"])
    )
    g["past_z_sum"] = g.groupby("importer_id")["z_sum"].cumsum() - g["z_sum"]
    g["hist_n"] = g.groupby("importer_id")["n"].cumsum() - g["n"]
    g["hist_z"] = np.where(g["hist_n"] > 0, g["past_z_sum"] / g["hist_n"].clip(lower=1), 0.0)
    return df.merge(g[["importer_id", "month", "hist_n", "hist_z"]], on=["importer_id", "month"], how="left")


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def top_k(score, k):
    return np.argsort(-np.asarray(score), kind="stable")[:k]


def point_metrics(y, score, flag, budget):
    y, flag = np.asarray(y), np.asarray(flag)
    k = max(1, int(len(y) * budget))
    top = top_k(score, k)
    return {
        "catch_rate": flag[y == 1].mean(),
        "false_alarm": flag[y == 0].mean(),
        "catch_at_budget": y[top].sum() / y.sum(),
        "precision_at_budget": y[top].mean(),
    }


def bootstrap_catch_at_budget(y, score, budget, rng, n_boot=300):
    y, score = np.asarray(y), np.asarray(score)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, sb = y[idx], score[idx]
        if yb.sum() == 0:
            continue
        k = max(1, int(len(yb) * budget))
        vals.append(yb[top_k(sb, k)].sum() / yb.sum())
    return np.percentile(vals, [2.5, 97.5])


def pct(x):
    return f"{100 * x:.1f}%"


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/declarations.csv")
    ap.add_argument("--ref", default="reference_prices.csv")
    ap.add_argument("--budget", type=float, default=0.05, help="share of shipments officers can inspect")
    ap.add_argument("--train-until", type=int, default=18, help="train on months up to this one; test on later months")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    raw = pd.read_csv(args.data)
    ref = pd.read_csv(args.ref)

    df = add_price_features(raw, ref)
    df = add_importer_history(df)

    train = df[df["month"] <= args.train_until].copy()
    test = df[df["month"] > args.train_until].copy().reset_index(drop=True)
    y = test["is_fraud"].values
    print(f"\nTrain: months 1-{args.train_until} ({len(train):,} rows) | "
          f"Test: months {args.train_until + 1}+ ({len(test):,} rows, {y.mean():.1%} under-invoiced)")

    scores, flags = {}, {}

    scores["rule (<60% of median)"] = -test["ratio"].values
    flags["rule (<60% of median)"] = (test["ratio"] < 0.60).values

    scores["z-score (< -2)"] = -test["z"].values
    flags["z-score (< -2)"] = (test["z"] < -2).values

    def design(d, feats):
        X = pd.concat([d[feats], pd.get_dummies(d[["product", "origin"]])], axis=1)
        return X.astype(float)

    for name, feats in [
        ("ML (price only)", ["z", "log_ratio", "log_weight"]),
        ("ML + importer history", ["z", "log_ratio", "log_weight", "hist_z", "hist_n"]),
    ]:
        Xtr, Xte = design(train, feats), design(test, feats)
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        model = HistGradientBoostingClassifier(random_state=0).fit(Xtr, train["is_fraud"])
        prob = model.predict_proba(Xte)[:, 1]
        scores[name], flags[name] = prob, prob > 0.5

    # ---- main table --------------------------------------------------------
    bname = f"{int(args.budget * 100)}%"
    rows = []
    for name in scores:
        m = point_metrics(y, scores[name], flags[name], args.budget)
        lo, hi = bootstrap_catch_at_budget(y, scores[name], args.budget, rng)
        rows.append({
            "detector": name,
            "catch_rate": pct(m["catch_rate"]),
            "false_alarm": pct(m["false_alarm"]),
            f"catch@{bname}": pct(m["catch_at_budget"]),
            f"catch@{bname} 95% range": f"{100 * lo:.0f}-{100 * hi:.0f}%",
            f"precision@{bname}": pct(m["precision_at_budget"]),
        })
    res = pd.DataFrame(rows).set_index("detector")
    print("\n=== Main results (test months only) ===\n")
    print(res.to_string())

    # ---- fairness: do honest traders get flagged unequally? ----------------
    honest = test["is_fraud"] == 0
    fair = {}
    for name in scores:
        f = pd.Series(flags[name], index=test.index)
        fair[name] = f[honest].groupby(test.loc[honest, "importer_size"]).mean()
    fair = pd.DataFrame(fair).T[["small", "medium", "large"]]
    print("\n=== Fairness check: honest declarations wrongly flagged, by importer size ===\n")
    print(fair.map(pct).to_string())

    # ---- reasons: why was each shipment flagged? ---------------------------
    best = "ML + importer history"
    t = test.copy()
    t["ml_score"] = scores[best]
    t["normal_low"] = t["median_price_per_kg"] * np.exp(-2 * t["log_sd"])
    t["normal_high"] = t["median_price_per_kg"] * np.exp(2 * t["log_sd"])
    t["pct_below_median"] = (1 - t["ratio"]) * 100
    t["inspect"] = False
    t.loc[top_k(t["ml_score"], max(1, int(len(t) * args.budget))), "inspect"] = True
    flagged = t[t["inspect"]].sort_values("ml_score", ascending=False).copy()

    def reason(r):
        parts = [
            f"declared {r.declared_price_per_kg:.2f}/kg vs normal {r.normal_low:.2f}-{r.normal_high:.2f}/kg "
            f"for {r['product']} from {r.origin} ({r.pct_below_median:.0f}% below the typical price)"
        ]
        if r.hist_n >= 5 and r.hist_z < -0.5:
            parts.append("importer has a history of low declared prices")
        return "; ".join(parts)

    flagged["reason"] = flagged.apply(reason, axis=1)
    cols = ["declaration_id", "importer_id", "product", "origin", "declared_price_per_kg",
            "normal_low", "normal_high", "pct_below_median", "ml_score", "reason", "is_fraud"]
    os.makedirs("data", exist_ok=True)
    flagged[cols].to_csv("data/flagged_examples.csv", index=False)
    print("\n=== Example flags with reasons (top 3) ===\n")
    for _, r in flagged.head(3).iterrows():
        print(f"- declaration {int(r.declaration_id)}: {r.reason}")

    # ---- plot --------------------------------------------------------------
    budgets = np.linspace(0.005, 0.20, 40)
    plt.figure(figsize=(7, 4.5))
    for name in scores:
        curve = [y[top_k(scores[name], max(1, int(len(y) * b)))].sum() / y.sum() for b in budgets]
        plt.plot(budgets * 100, np.array(curve) * 100, label=name, linewidth=2)
    plt.xlabel("Share of shipments inspected (%)")
    plt.ylabel("Under-invoiced declarations caught (%)")
    plt.title("How much fraud is caught for a given inspection effort")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("data/recall_vs_budget.png", dpi=150)

    res.to_csv("data/results.csv")
    fair.to_csv("data/fairness.csv")
    print("\nSaved: data/results.csv, data/fairness.csv, data/flagged_examples.csv, data/recall_vs_budget.png\n")


if __name__ == "__main__":
    main()
