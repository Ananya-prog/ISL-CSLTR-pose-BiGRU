"""
Experiments for the improved keypoint model.

    python run_kp_experiments.py quick      # fold 0 only: final model + all ablations
    python run_kp_experiments.py main       # full model, 5 folds x 3 seeds
    python run_kp_experiments.py main_hs    # full model + hand-shape features, 5 folds x 3 seeds
    python run_kp_experiments.py ablation   # 5 folds, each removes one part of the final (hand-shape) model
    python run_kp_experiments.py depth      # 1 / 2 / 4 / 6 layers
    python run_kp_experiments.py heads      # 2 / 4 / 8 / 16 heads
    python run_kp_experiments.py final <variant>   # chosen variant, 5 folds x 3 seeds
    python run_kp_experiments.py summary

Writes results/kp_summary_<group>.csv (mean +/- std over runs, test videos).
Finished runs are skipped, so an interrupted group can be restarted.
"""

import os
import sys
import json
import glob

import pandas as pd

import config as C
from train_kp import parse_args, run

FOLDS = range(C.NUM_FOLDS)

# All ablations start from the FINAL model (keypoints + hand shape) and remove
# or replace one part. "full_hs" re-uses the main_hs seed-42 runs.
HS = ["--handshape"]

VARIANTS = [
    ("full_hs", HS),
    ("minus_handshape", []),
    ("no_aug", HS + ["--no_aug"]),
    ("no_velocity", HS + ["--no_velocity"]),
    ("no_pe", HS + ["--no_pe"]),
    ("lstm_meanpool_linear", HS + ["--temporal", "lstm", "--pooling", "mean", "--head", "linear"]),
    ("bigru", HS + ["--temporal", "bigru"]),
    ("tcn", HS + ["--temporal", "tcn"]),
    ("mean_pooling", HS + ["--pooling", "mean"]),
    ("linear_head", HS + ["--head", "linear"]),
    ("rgb_efficientvit", ["--backbone", "efficientvit_b0"]),
    # component ablation of the FINAL model (BiGRU): remove one part at a time
    ("bigru_minus_handshape", ["--temporal", "bigru"]),
    ("bigru_no_aug", HS + ["--temporal", "bigru", "--no_aug"]),
    ("bigru_no_velocity", HS + ["--temporal", "bigru", "--no_velocity"]),
    ("bigru_mean_pooling", HS + ["--temporal", "bigru", "--pooling", "mean"]),
    ("bigru_linear_head", HS + ["--temporal", "bigru", "--head", "linear"]),
]

GROUPS = {
    "quick": [(f"kpq2_{n}_f0", a + ["--fold", "0"]) for n, a in VARIANTS],
    "main": [(f"kpmain_f{f}_s{s}", ["--fold", str(f), "--seed", str(s)])
             for f in FOLDS for s in (42, 7, 123)],
    "main_hs": [(f"kpmainhs_f{f}_s{s}", HS + ["--fold", str(f), "--seed", str(s)])
                for f in FOLDS for s in (42, 7, 123)],
    "ablation": [(f"kpabl2_{n}_f{f}", a + ["--fold", str(f)]) for f in FOLDS for n, a in VARIANTS],
    "depth": [(f"kpdepth2_L{L}_f{f}", HS + ["--layers", str(L), "--fold", str(f)])
              for f in FOLDS for L in (1, 2, 4, 6)],
    "heads": [(f"kpheads2_H{H}_f{f}", HS + ["--heads", str(H), "--fold", str(f)])
              for f in FOLDS for H in (2, 4, 8, 16)],
}

def final_group(variant):
    args = dict(VARIANTS)[variant]
    return [(f"kpfinal_{variant}_f{f}_s{s}", args + ["--fold", str(f), "--seed", str(s)])
            for f in FOLDS for s in (42, 7, 123)]


PREFIX = {"final": "kpfinal_", "quick": "kpq2_", "main": "kpmain_", "main_hs": "kpmainhs_", "ablation": "kpabl2_",
          "depth": "kpdepth2_", "heads": "kpheads2_"}


def reuse_source(tag):
    """Runs identical to an existing seed-42 run are copied, not retrained."""
    import re
    m = re.match(r"kp(?:q2_full_hs|abl2_full_hs|depth2_L2|heads2_H4)_f(\d+)$", tag)
    if m:
        return os.path.join(C.RESULTS_DIR, f"kpmainhs_f{m.group(1)}_s42")
    m = re.match(r"kpfinal_(.+)_f(\d+)_s42$", tag)
    if m:
        return os.path.join(C.RESULTS_DIR, f"kpabl2_{m.group(1)}_f{m.group(2)}")
    return None


def summarise(group):

    rows = []
    for path in glob.glob(os.path.join(C.RESULTS_DIR, PREFIX[group] + "*", "metrics.json")):
        with open(path) as f:
            m = json.load(f)
        tag = m["tag"]
        if group in ("main", "main_hs"):
            variant = "full_model"
        elif group == "final":
            variant = tag[len(PREFIX[group]):].rsplit("_f", 1)[0]
        else:
            variant = tag[len(PREFIX[group]):].rsplit("_f", 1)[0]
        t = m["test_video"]
        rows.append({"variant": variant, "fold": m["args"]["fold"], "seed": m["args"]["seed"],
                     "trainable_params": m["params"]["total_trainable"],
                     "best_epoch": m["best_epoch"],
                     "val_acc": 100 * m.get("best_val_acc", float("nan")),
                     "video_acc": 100 * t["accuracy"], "macro_f1": 100 * t["macro_f1"],
                     "macro_precision": 100 * t["macro_precision"],
                     "macro_recall": 100 * t["macro_recall"], "top3": 100 * t.get("top3", float("nan"))})

    if not rows:
        print("No results for", group)
        return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, f"kp_runs_{group}.csv"), index=False)

    cols = ["val_acc", "video_acc", "macro_f1", "macro_precision", "macro_recall", "top3"]
    agg = df.groupby("variant").agg(
        runs=("fold", "size"), trainable_params=("trainable_params", "first"),
        **{f"{c}_mean": (c, "mean") for c in cols},
        **{f"{c}_std": (c, "std") for c in cols}).round(2)
    agg.to_csv(os.path.join(C.RESULTS_DIR, f"kp_summary_{group}.csv"))

    print(f"\n===== {group}: sorted by VALIDATION accuracy (use this column to choose) =====")
    for v, r in agg.sort_values("val_acc_mean", ascending=False).iterrows():
        std = r["video_acc_std"] if r["runs"] > 1 else 0.0
        print(f"{v:24s} n={int(r['runs']):2d}  params={int(r['trainable_params']):>8,}  "
              f"VAL {r['val_acc_mean']:6.2f}   test {r['video_acc_mean']:6.2f} +/- {std:5.2f}   "
              f"macro-F1 {r['macro_f1_mean']:6.2f}   top-3 {r['top3_mean']:6.2f}")


def run_group(group):
    import shutil
    for tag, argv in GROUPS[group]:
        dst = os.path.join(C.RESULTS_DIR, tag)
        if os.path.exists(os.path.join(dst, "metrics.json")):
            print("skip (done):", tag)
            continue
        src = reuse_source(tag)
        if src and os.path.exists(os.path.join(src, "metrics.json")):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            with open(os.path.join(dst, "metrics.json")) as f:
                m = json.load(f)
            m["tag"], m["reused_from"] = tag, os.path.basename(src)
            with open(os.path.join(dst, "metrics.json"), "w") as f:
                json.dump(m, f, indent=2, default=float)
            print("reused:", tag, "<-", os.path.basename(src))
            continue
        run(parse_args(argv + ["--tag", tag]))
    summarise(group)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "quick"
    if what == "summary":
        for g in list(GROUPS) + ["final"]:
            summarise(g)
    elif what == "final":
        # python run_kp_experiments.py final bigru   (variant chosen on VALIDATION accuracy)
        GROUPS["final"] = final_group(sys.argv[2])
        run_group("final")
    else:
        run_group(what)
