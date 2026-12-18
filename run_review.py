"""
All additional experiments requested in the pre-submission review.

    python run_review.py            # run everything still missing, then summarise
    python run_review.py summary    # only rebuild the summary

Runs (seed 42, finished runs are skipped):
  M6  RGB EfficientViT-B0 features + BiGRU, 5 video-disjoint splits     (5)
  M7  ST-GCN skeleton baseline, 5 video-disjoint splits                  (5)
  M8  BiGRU without face landmarks (pose 0-10), 5 splits                 (5)
  M3  Leave-one-folder-out (7 folds): BiGRU, TCN, Transformer, ST-GCN,
      RGB + BiGRU                                                        (35)
Writes results/review_summary.csv (validation and test, mean +/- std).
Afterwards run:  python reproduce_leaky.py ; python stats_pervideo.py ;
                 python diagnose_folders.py ; python folder_contact_sheet.py
"""

import os
import sys
import json
import glob

import pandas as pd

import config as C
from train_kp import parse_args, run

LOFO = os.path.join(C.EXPANDED_DATASET, "clips_split_lofo.csv")
HS = ["--handshape"]
BIGRU = HS + ["--temporal", "bigru"]

JOBS = []
for f in range(5):
    JOBS += [(f"kprev_rgb_bigru_f{f}", ["--backbone", "efficientvit_b0", "--temporal", "bigru", "--fold", str(f)]),
             (f"kprev_stgcn_f{f}", HS + ["--temporal", "stgcn", "--fold", str(f)]),
             (f"kprev_bigru_noface_f{f}", BIGRU + ["--no_face", "--fold", str(f)])]
for f in range(7):
    JOBS += [(f"lofo_bigru_f{f}", BIGRU + ["--splits", LOFO, "--fold", str(f)]),
             (f"lofo_tcn_f{f}", HS + ["--temporal", "tcn", "--splits", LOFO, "--fold", str(f)]),
             (f"lofo_transformer_f{f}", HS + ["--splits", LOFO, "--fold", str(f)]),
             (f"lofo_stgcn_f{f}", HS + ["--temporal", "stgcn", "--splits", LOFO, "--fold", str(f)]),
             (f"lofo_rgb_bigru_f{f}", ["--backbone", "efficientvit_b0", "--temporal", "bigru",
                                       "--splits", LOFO, "--fold", str(f)])]

GROUPS = [("kprev_rgb_bigru", "RGB EfficientViT-B0 + BiGRU (video-disjoint)"),
          ("kprev_stgcn", "ST-GCN, keypoints (video-disjoint)"),
          ("kprev_bigru_noface", "BiGRU without face landmarks (video-disjoint)"),
          ("kpabl2_bigru", "BiGRU, final configuration (video-disjoint, seed 42)"),
          ("lofo_bigru", "BiGRU (leave-one-folder-out)"),
          ("lofo_tcn", "TCN (leave-one-folder-out)"),
          ("lofo_transformer", "Transformer (leave-one-folder-out)"),
          ("lofo_stgcn", "ST-GCN (leave-one-folder-out)"),
          ("lofo_rgb_bigru", "RGB EfficientViT-B0 + BiGRU (leave-one-folder-out)")]


def summarise():
    rows = []
    for prefix, name in GROUPS:
        for path in sorted(glob.glob(os.path.join(C.RESULTS_DIR, f"{prefix}_f*", "metrics.json"))):
            with open(path) as f:
                m = json.load(f)
            t = m["test_video"]
            rows.append({"model": name, "fold": m["args"]["fold"], "params": m["params"]["total_trainable"],
                         "val_acc": 100 * m["best_val_acc"], "test_acc": 100 * t["accuracy"],
                         "macro_f1": 100 * t["macro_f1"], "top3": 100 * t.get("top3", float("nan")),
                         "test_videos": t["n"]})
    if not rows:
        print("no results yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "review_runs.csv"), index=False)
    agg = df.groupby("model", sort=False).agg(
        folds=("fold", "size"), params=("params", "first"), test_videos=("test_videos", "sum"),
        val_mean=("val_acc", "mean"), test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
        f1_mean=("macro_f1", "mean"), top3_mean=("top3", "mean")).round(2)
    agg.to_csv(os.path.join(C.RESULTS_DIR, "review_summary.csv"))
    print(agg.to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarise()
        sys.exit()
    if not os.path.exists(LOFO):
        raise SystemExit("Run  python make_splits_lofo.py  first.")
    for tag, argv in JOBS:
        if os.path.exists(os.path.join(C.RESULTS_DIR, tag, "metrics.json")):
            print("skip (done):", tag)
            continue
        run(parse_args(argv + ["--tag", tag]))
    summarise()
