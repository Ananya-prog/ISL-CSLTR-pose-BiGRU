"""
Step 2: video-disjoint splits.  REPLACES balance_dataset.py (do not use it:
it copied clips to reach 300 per class, so 74.5% of rows were duplicates
and the same clip landed in train and validation).

For each fold f and each sentence class with n videos (shuffled once):
    test  = video (f)     mod n
    val   = video (f + 1) mod n
    train = all other videos
Classes with only 2 videos: one train, one test (no val video).
Classes with only 1 video: train only (reported, cannot be tested).

All clips inherit the split of their source video.
"""

import numpy as np
import pandas as pd

from config import CLIPS_CSV, SPLITS_CSV, NUM_FOLDS, SEED


def make_splits():

    df = pd.read_csv(CLIPS_CSV)
    rng = np.random.default_rng(SEED)

    video_split = {f: {} for f in range(NUM_FOLDS)}
    train_only = []

    for label, group in df.groupby("label"):

        videos = sorted(group["video_id"].unique())
        videos = list(rng.permutation(videos))
        n = len(videos)

        for f in range(NUM_FOLDS):

            if n >= 3:
                test_v = videos[f % n]
                val_v = videos[(f + 1) % n]
            elif n == 2:
                test_v = videos[f % 2]
                val_v = None
            else:
                test_v = val_v = None
                if f == 0:
                    train_only.append(label)

            for v in videos:
                if v == test_v:
                    video_split[f][v] = "test"
                elif v == val_v:
                    video_split[f][v] = "val"
                else:
                    video_split[f][v] = "train"

    for f in range(NUM_FOLDS):
        df[f"split_f{f}"] = df["video_id"].map(video_split[f])

    df.to_csv(SPLITS_CSV, index=False)

    print("=" * 60)
    print("Video-disjoint splits")
    print("=" * 60)

    for f in range(NUM_FOLDS):

        col = f"split_f{f}"
        clips = df[col].value_counts()
        vids = df.drop_duplicates("video_id")[col].value_counts()

        # Sanity check: no video appears in two partitions
        assert df.groupby("video_id")[col].nunique().max() == 1

        print(f"Fold {f}: videos train/val/test = "
              f"{vids.get('train', 0)}/{vids.get('val', 0)}/{vids.get('test', 0)}   "
              f"clips = {clips.get('train', 0)}/{clips.get('val', 0)}/{clips.get('test', 0)}")

    if train_only:
        print("Classes with a single video (train only):", train_only)

    print("Saved at:", SPLITS_CSV)
    print("=" * 60)


if __name__ == "__main__":
    make_splits()
