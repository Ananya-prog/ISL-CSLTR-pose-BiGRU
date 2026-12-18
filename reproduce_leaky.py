"""
Reproduce the ORIGINAL clip-level evaluation protocol on purpose and compare it
with the video-disjoint protocol, over FIVE splits each (Reviewer M1).

    python reproduce_leaky.py

Clip-level protocol: every class is brought to 300 clips by sampling with
replacement (one fixed oversampled set), then the 29,100 rows are split
80/10/10 at random with five different seeds (split_f0 ... split_f4).
Video-disjoint protocol: the five rotating video-disjoint splits.
The same 16-frame clip models (RGB EfficientViT-B0 and keypoints, Transformer
encoder) are trained under both protocols.

Writes Expanded_Dataset/clips_leaky.csv, results/leaky_comparison.csv
(mean +/- std over 5 splits), results/leaky_runs.csv and results/leaky_stats.json
"""

import os
import json

import numpy as np
import pandas as pd

import config as C
from train import parse_args, run

TARGET_PER_CLASS = 300
LEAKY_CSV = os.path.join(C.EXPANDED_DATASET, "clips_leaky.csv")
SPLIT_SEEDS = [42, 7, 123, 2024, 99]


def build_leaky_csv():

    df = pd.read_csv(C.CLIPS_CSV)
    parts = []
    for label, g in df.groupby("label"):
        if len(g) >= TARGET_PER_CLASS:
            parts.append(g.sample(n=TARGET_PER_CLASS, random_state=C.SEED))
        else:
            extra = g.sample(n=TARGET_PER_CLASS - len(g), replace=True, random_state=C.SEED)
            parts.append(pd.concat([g, extra]))
    leaky = pd.concat(parts).sample(frac=1, random_state=C.SEED).reset_index(drop=True)

    n = len(leaky)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    per_split = []
    for f, seed in enumerate(SPLIT_SEEDS):
        perm = np.random.default_rng(seed).permutation(n)
        split = np.empty(n, dtype=object)
        split[perm[:n_tr]] = "train"
        split[perm[n_tr:n_tr + n_va]] = "val"
        split[perm[n_tr + n_va:]] = "test"
        leaky[f"split_f{f}"] = split

        tr = leaky[leaky[f"split_f{f}"] == "train"]
        te = leaky[leaky[f"split_f{f}"] == "test"]
        per_split.append({
            "test_rows_with_identical_clip_in_train_pct": 100 * te["clip_id"].isin(set(tr["clip_id"])).mean(),
            "test_rows_whose_video_is_in_train_pct": 100 * te["video_id"].isin(set(tr["video_id"])).mean()})

    leaky.to_csv(LEAKY_CSV, index=False)

    all_clips = set(df["clip_id"])
    used = set(leaky["clip_id"])
    stats = {
        "distinct_clips_generated": len(all_clips),
        "rows_after_oversampling": n,
        "distinct_clips_in_rows": len(used),
        "clips_dropped_by_downsampling_large_classes": len(all_clips - used),
        "duplicate_rows_pct": 100 * (1 - len(used) / n),
        "identical_clip_in_train_pct_mean": float(np.mean([s["test_rows_with_identical_clip_in_train_pct"] for s in per_split])),
        "identical_clip_in_train_pct_min": float(np.min([s["test_rows_with_identical_clip_in_train_pct"] for s in per_split])),
        "video_in_train_pct_mean": float(np.mean([s["test_rows_whose_video_is_in_train_pct"] for s in per_split])),
        "note": "identical = same clip_id, i.e. the same frame indices of the same video, hence identical features",
    }
    print(json.dumps(stats, indent=2))
    return stats


def get_or_run(tag, argv):
    path = os.path.join(C.RESULTS_DIR, tag, "metrics.json")
    if not os.path.exists(path):
        run(parse_args(argv + ["--tag", tag]))
    with open(path) as f:
        return json.load(f)


def main():

    stats = build_leaky_csv()
    rows = []
    for backbone, name in [("efficientvit_b0", "RGB EfficientViT-B0 (frozen)"), ("keypoints", "Keypoints")]:
        for protocol, extra in [("Clip-level, random split", ["--splits_csv", LEAKY_CSV]),
                                ("Video-disjoint", [])]:
            for f in range(5):
                tag = f"leak5_{backbone}_{'old' if extra else 'new'}_f{f}"
                m = get_or_run(tag, ["--backbone", backbone, "--fold", str(f), "--patience", "10",
                                     "--epochs", "60"] + extra)
                rows.append({"features": name, "protocol": protocol, "split": f,
                             "test_clip_acc": 100 * m["test_clip"]["accuracy"],
                             "test_video_acc": 100 * m["test_video"]["accuracy"]})

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(C.RESULTS_DIR, "leaky_runs.csv"), index=False)
    agg = runs.groupby(["features", "protocol"], sort=False).agg(
        splits=("split", "size"),
        clip_acc_mean=("test_clip_acc", "mean"), clip_acc_std=("test_clip_acc", "std"),
        video_acc_mean=("test_video_acc", "mean"), video_acc_std=("test_video_acc", "std")).round(2).reset_index()
    agg.to_csv(os.path.join(C.RESULTS_DIR, "leaky_comparison.csv"), index=False)
    with open(os.path.join(C.RESULTS_DIR, "leaky_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("\n" + agg.to_string(index=False))


if __name__ == "__main__":
    main()
