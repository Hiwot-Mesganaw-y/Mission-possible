"""
generate_data.py (v2)  -  synthetic customs declarations with known labels.

What is new in v2
  * 24 months of declarations, so detectors can be tested on the FUTURE
    (train on early months, test on later months, like real life)
  * a few importers file most declarations (realistic), so importer history is meaningful
  * importers have a size group (small / medium / large) for fairness checks
  * a small group of "fraud-prone" importers does most of the cheating

IMPORTANT: results on synthetic data only show that a method works under the
assumptions written here. They do not prove it works on real fraud.

Usage:
    python generate_data.py
    python generate_data.py --n 50000 --fraud-rate 0.03 --cut-min 0.1 --cut-max 0.3
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30000, help="number of declarations")
    p.add_argument("--fraud-rate", type=float, default=0.05, help="overall share of under-invoiced rows")
    p.add_argument("--importers", type=int, default=300, help="number of importers")
    p.add_argument("--prone-share", type=float, default=0.10, help="share of importers that are fraud-prone")
    p.add_argument("--prone-boost", type=float, default=6.0, help="how many times more often prone importers cheat")
    p.add_argument("--cut-min", type=float, default=0.30, help="smallest price cut (0.30 = 30%% lower)")
    p.add_argument("--cut-max", type=float, default=0.70, help="largest price cut")
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--ref", default="reference_prices.csv")
    p.add_argument("--out", default="data/declarations.csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    ref = pd.read_csv(args.ref)

    # --- importers: a few are very active, most are small -------------------
    activity = rng.lognormal(mean=0.0, sigma=1.2, size=args.importers)
    prob = activity / activity.sum()
    rank = activity.argsort().argsort() / (args.importers - 1)  # 0 = smallest, 1 = largest
    size = np.where(rank >= 0.90, "large", np.where(rank >= 0.60, "medium", "small"))
    prone = rng.random(args.importers) < args.prone_share

    # --- declarations --------------------------------------------------------
    pick = rng.integers(0, len(ref), size=args.n)
    df = ref.iloc[pick].reset_index(drop=True)
    df["importer_id"] = rng.choice(args.importers, size=args.n, p=prob)
    df["importer_size"] = size[df["importer_id"]]
    df["month"] = rng.integers(1, args.months + 1, size=args.n)

    base = np.where(prone[df["importer_id"]], args.prone_boost, 1.0)
    p_fraud = np.clip(base / base.mean() * args.fraud_rate, 0, 0.95)
    df["is_fraud"] = (rng.random(args.n) < p_fraud).astype(int)

    df["weight_kg"] = np.exp(rng.normal(np.log(20000), 1.0, size=args.n)).round(0)

    true_price = df["median_price_per_kg"] * np.exp(rng.normal(0, df["log_sd"]))
    cut = rng.uniform(args.cut_min, args.cut_max, size=args.n)
    declared = np.where(df["is_fraud"] == 1, true_price * (1 - cut), true_price)

    df["declared_price_per_kg"] = declared.round(4)
    df["declared_value"] = (df["declared_price_per_kg"] * df["weight_kg"]).round(2)

    # chronological order, then ids
    df = df.sort_values("month", kind="stable").reset_index(drop=True)
    df.insert(0, "declaration_id", np.arange(1, args.n + 1))

    # Only what a real record would contain, plus the label and the size group.
    # (The true price is dropped on purpose so detectors cannot cheat.)
    out = df[[
        "declaration_id", "month", "importer_id", "importer_size", "product", "origin",
        "weight_kg", "declared_price_per_kg", "declared_value", "is_fraud",
    ]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"Saved {len(out):,} declarations to {args.out}")
    print(f"Overall under-invoiced share: {out['is_fraud'].mean():.2%}")
    print(f"Importers: {args.importers} ({prone.sum()} fraud-prone)")
    print("Declarations by importer size:", out["importer_size"].value_counts().to_dict())


if __name__ == "__main__":
    main()
