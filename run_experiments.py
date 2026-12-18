"""
Step 5: run every experiment the revised paper needs, then summarise.

    python run_experiments.py main        # full model, 5 folds x 3 seeds
    python run_experiments.py ablation    # component ablation + no-PE, 5 folds
    python run_experiments.py depth       # 1 / 2 / 4 / 6 layers, 5 folds
    python run_experiments.py heads       # 2 / 4 / 8 / 16 heads, 5 folds
    python run_experiments.py lr          # learning-rate sweep, 5 folds
    python run_experiments.py all
    python run_experiments.py summary     # only rebuild the tables

Writes results/summary_<group>.csv with mean +/- std over runs. Use these
CSVs directly for Tables III/VII and Figs. 14-17, so text and figures agree.

Needs: saved_features/efficientvit_b0.pt and (for the ablation baseline)
saved_features/resnet18.pt.
"""

import os
import sys
import json
import glob

import pandas as pd

import config as C
from train import parse_args, run

FOLDS = range(C.NUM_FOLDS)

FULL = ["--backbone", "efficientvit_b0", "--temporal", "transformer",
        "--pooling", "attention", "--head", "residual"]

GROUPS = {

    "main": [(f"main_f{f}_s{s}", FULL + ["--fold", str(f), "--seed", str(s)])
             for f in FOLDS for s in (42, 7, 123)],

    "ablation": [(f"abl_{name}_f{f}", a + ["--fold", str(f)])
                 for f in FOLDS
                 for name, a in [
                     ("1_resnet18_lstm", ["--backbone", "resnet18", "--temporal", "lstm",
                                          "--pooling", "mean", "--head", "linear"]),
                     ("2_effvit_lstm", ["--backbone", "efficientvit_b0", "--temporal", "lstm",
                                        "--pooling", "mean", "--head", "linear"]),
                     ("3_effvit_transformer", ["--backbone", "efficientvit_b0", "--pooling", "mean",
                                               "--head", "linear"]),
                     ("4_plus_attnpool", ["--backbone", "efficientvit_b0", "--head", "linear"]),
                     ("5_full_model", FULL),
                     ("6_full_no_pe", FULL + ["--no_pe"]),
                 ]],

    "depth": [(f"depth_L{L}_f{f}", FULL + ["--layers", str(L), "--fold", str(f)])
              for f in FOLDS for L in (1, 2, 4, 6)],

    "heads": [(f"heads_H{H}_f{f}", FULL + ["--heads", str(H), "--fold", str(f)])
              for f in FOLDS for H in (2, 4, 8, 16)],

    "lr": [(f"lr_{lr:g}_f{f}", FULL + ["--lr", str(lr), "--fold", str(f)])
           for f in FOLDS for lr in (1e-5, 1e-4, 3e-4, 1e-3)],
}


def variant_name(tag):
    """'abl_2_effvit_lstm_f3' -> 'abl_2_effvit_lstm'"""
    return tag.rsplit("_f", 1)[0] if tag.startswith(("abl_", "depth_", "heads_", "lr_")) else "main"


def summarise(group):

    rows = []

    for path in glob.glob(os.path.join(C.RESULTS_DIR, "*", "metrics.json")):

        with open(path) as f:
            m = json.load(f)

        tag = m["tag"]

        if group == "main" and not tag.startswith("main_"):
            continue
        if group != "main" and not tag.startswith({"ablation": "abl_", "depth": "depth_",
                                                   "heads": "heads_", "lr": "lr_"}[group]):
            continue

        rows.append({
            "variant": variant_name(tag),
            "fold": m["args"]["fold"], "seed": m["args"]["seed"],
            "trainable_params": m["params"]["total_trainable"],
            "clip_acc": 100 * m["test_clip"]["accuracy"],
            "clip_macro_f1": 100 * m["test_clip"]["macro_f1"],
            "clip_macro_p": 100 * m["test_clip"]["macro_precision"],
            "clip_macro_r": 100 * m["test_clip"]["macro_recall"],
            "clip_top3": 100 * m["test_clip"].get("top3", float("nan")),
            "video_acc": 100 * m["test_video"]["accuracy"],
            "video_macro_f1": 100 * m["test_video"]["macro_f1"],
        })

    if not rows:
        print("No results for", group)
        return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, f"runs_{group}.csv"), index=False)

    metrics = [c for c in df.columns if c not in ("variant", "fold", "seed", "trainable_params")]
    agg = df.groupby("variant").agg(
        runs=("fold", "size"),
        trainable_params=("trainable_params", "first"),
        **{f"{c}_mean": (c, "mean") for c in metrics},
        **{f"{c}_std": (c, "std") for c in metrics},
    ).round(2)

    agg.to_csv(os.path.join(C.RESULTS_DIR, f"summary_{group}.csv"))

    print(f"\n===== {group} (test set, mean +/- std over runs) =====")
    for v, r in agg.iterrows():
        print(f"{v:28s} n={int(r['runs']):2d}  params={int(r['trainable_params']):>9,}  "
              f"clip acc {r['clip_acc_mean']:6.2f} +/- {r['clip_acc_std']:5.2f}   "
              f"video acc {r['video_acc_mean']:6.2f} +/- {r['video_acc_std']:5.2f}")


def run_group(group):

    for tag, argv in GROUPS[group]:

        if os.path.exists(os.path.join(C.RESULTS_DIR, tag, "metrics.json")):
            print("skip (done):", tag)
            continue

        run(parse_args(argv + ["--tag", tag]))

    summarise(group)


if __name__ == "__main__":

    what = sys.argv[1] if len(sys.argv) > 1 else "main"

    if what == "summary":
        for g in GROUPS:
            summarise(g)
    elif what == "all":
        for g in GROUPS:
            run_group(g)
    else:
        run_group(what)
