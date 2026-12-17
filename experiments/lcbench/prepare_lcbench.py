"""Build HARIBO tasks from LCBench (Zimmer et al. 2021; figshare data_2k_lw.json).

35 OpenML datasets x the same 2000 MLP configurations (7 hyperparameters), 50 epochs each.
  y        final validation accuracy
  is_hit   top 5% of the pool (y >= 95th percentile), as for proteins / antibodies
  Xp       7 hyperparameters scaled to [0, 1] on the search space (log for batch size, learning
           rate, weight decay, max units) + squares + pairwise products = 35 features
  batch    20 per round (10 rounds = 10% of the pool: the realistic-budget setting)
A dataset is excluded when ties make the "top 5%" more than 150 configs (accuracy saturated).

Writes hroot/data/lcbench/<dataset>.npz and hroot/data/lcbench_meta.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "..", "raw", "lcbench"))
OUT = os.path.join(HERE, "hroot", "data", "lcbench")

# name, low, high, log  (LCBench search space)
SPACE = [("batch_size", 16, 512, True), ("learning_rate", 1e-4, 1e-1, True),
         ("momentum", 0.1, 0.99, False), ("weight_decay", 1e-5, 1e-1, True),
         ("num_layers", 1, 4, False), ("max_units", 64, 1024, True),
         ("max_dropout", 0.0, 1.0, False)]


def unit(name, v):
    _, lo, hi, lg = next(s for s in SPACE if s[0] == name)
    if lg:
        return (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (v - lo) / (hi - lo)


def quad(U):
    d = U.shape[1]
    cols = [U, U ** 2] + [U[:, [i]] * U[:, [j]] for i in range(d) for j in range(i + 1, d)]
    return np.hstack(cols).astype(np.float32)


def main(batch=20, max_ties=150):
    d = json.load(open(os.path.join(RAW, "data_2k_lw.json")))
    mf = json.load(open(os.path.join(RAW, "metafeatures.json")))
    os.makedirs(OUT, exist_ok=True)
    meta = {"space": SPACE, "batch": batch, "datasets": {}, "excluded": {}}
    for ds, runs in d.items():
        ids = sorted(runs, key=int)
        raw = np.array([[runs[i]["config"][s[0]] for s in SPACE] for i in ids], float)
        U = np.column_stack([unit(s[0], raw[:, j]) for j, s in enumerate(SPACE)])
        y = np.array([runs[i]["results"]["final_val_accuracy"] for i in ids], np.float32)
        hit = y >= np.quantile(y, 0.95)
        r0 = runs[ids[0]]["results"]
        info = {"instances": r0["instances"], "features": r0["features"], "classes": r0["classes"],
                "majority_pct": mf.get(ds, {}).get("MajorityClassPercentage"),
                "missing_pct": mf.get(ds, {}).get("PercentageOfMissingValues"),
                "numeric_features": mf.get(ds, {}).get("NumberOfNumericFeatures"),
                "symbolic_features": mf.get(ds, {}).get("NumberOfSymbolicFeatures"),
                "n_hit": int(hit.sum()), "y_median": float(np.median(y)), "y_max": float(y.max())}
        if hit.sum() > max_ties:
            meta["excluded"][ds] = info
            continue
        np.savez(os.path.join(OUT, f"{ds}.npz"), Xp=quad(U), y=y, is_hit=hit,
                 names=np.array(ids), batch=batch, hp_raw=raw, hp_unit=U.astype(np.float32))
        meta["datasets"][ds] = info
    json.dump(meta, open(os.path.join(HERE, "hroot", "data", "lcbench_meta.json"), "w"), indent=1)
    print(f"{len(meta['datasets'])} tasks, excluded {sorted(meta['excluded'])}")


if __name__ == "__main__":
    main()
