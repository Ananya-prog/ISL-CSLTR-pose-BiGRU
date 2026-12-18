"""
Validation and test accuracy of the Transformer depth and head runs
(Reviewer M5: validation accuracy for Fig. 6, best Transformer on validation).
Reads existing results only; nothing is retrained.

    python val_depth_heads.py

Writes results/depth_heads_val.csv
"""

import json
import os

import numpy as np
import pandas as pd

import config as C


def load(tag):
    path = os.path.join(C.RESULTS_DIR, tag, "metrics.json")
    if not os.path.exists(path):           # L2 / H4 reuse the default Transformer runs
        fold = tag.rsplit("_f", 1)[1]
        path = os.path.join(C.RESULTS_DIR, f"kpmainhs_f{fold}_s42", "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


rows = []
for kind, values, prefix in (("layers", [1, 2, 4, 6], "kpdepth2_L"), ("heads", [2, 4, 8, 16], "kpheads2_H")):
    for v in values:
        ms = [load(f"{prefix}{v}_f{f}") for f in range(5)]
        ms = [m for m in ms if m is not None]
        if not ms:
            continue
        val = [100 * m["best_val_acc"] for m in ms]
        test = [100 * m["test_video"]["accuracy"] for m in ms]
        rows.append({"setting": kind, "value": v, "folds": len(ms),
                     "val_mean": round(np.mean(val), 2), "val_std": round(np.std(val, ddof=1), 2),
                     "test_mean": round(np.mean(test), 2), "test_std": round(np.std(test, ddof=1), 2)})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(C.RESULTS_DIR, "depth_heads_val.csv"), index=False)
print(df.to_string(index=False))
print("Saved", os.path.join(C.RESULTS_DIR, "depth_heads_val.csv"))
