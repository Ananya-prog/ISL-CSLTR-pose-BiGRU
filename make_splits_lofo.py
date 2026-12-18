"""
Leave-one-folder-out (LOFO) splits: a proxy for signer/session-independent
evaluation (Reviewer M2, M3).

    python make_splits_lofo.py

ISL-CSLTR stores the recordings of each sentence in folders 1..7, and folder k
appears to be the same recording session (probably the same signer) across
sentences. In LOFO fold k:
    test       = every video in folder k (all sentences)
    validation = every video in folder k+1 (wrapping 7 -> 1)
    train      = all other folders
So every video is tested exactly once over the 7 folds, and no video from the
test session is ever used for training or model selection.
The sentence with a single usable video is always kept in training.

Writes Expanded_Dataset/clips_split_lofo.csv with columns split_f0 ... split_f6.
"""

import os
import pandas as pd

from config import CLIPS_CSV, EXPANDED_DATASET

LOFO_CSV = os.path.join(EXPANDED_DATASET, "clips_split_lofo.csv")


def folder_of(video_id):
    return str(video_id).split("_", 1)[1]


def main():

    df = pd.read_csv(CLIPS_CSV)
    df["folder"] = df["video_id"].map(folder_of)
    folders = sorted(df["folder"].unique(), key=lambda s: (len(s), s))

    videos_per_class = df.drop_duplicates("video_id").groupby("label").size()
    single = set(videos_per_class[videos_per_class < 2].index)

    for k, test_f in enumerate(folders):
        val_f = folders[(k + 1) % len(folders)]
        split = df["folder"].map(lambda f: "test" if f == test_f else ("val" if f == val_f else "train"))
        split[df["label"].isin(single)] = "train"
        df[f"split_f{k}"] = split

    df.to_csv(LOFO_CSV, index=False)

    print("=" * 60)
    print("Leave-one-folder-out splits")
    print("=" * 60)
    v = df.drop_duplicates("video_id")
    for k, f in enumerate(folders):
        c = v[f"split_f{k}"].value_counts()
        print(f"Fold {k} (test folder {f}): videos train/val/test = "
              f"{c.get('train', 0)}/{c.get('val', 0)}/{c.get('test', 0)}")
    tested = sum((v[f"split_f{k}"] == "test").sum() for k in range(len(folders)))
    print(f"Folders: {folders}; each video tested once: {tested} of {len(v)} videos "
          f"({len(single)} single-video sentence(s) kept in training)")
    print("Saved", LOFO_CSV)


if __name__ == "__main__":
    main()
