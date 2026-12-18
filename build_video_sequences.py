"""
Rebuild one full per-frame sequence per video from the cached clip features.
No new MediaPipe / backbone run is needed: every frame index used by any clip
already has its vector in saved_features/<backbone>.pt.

    python build_video_sequences.py                       # keypoints
    python build_video_sequences.py --backbone efficientvit_b0   # RGB comparison

Saves saved_features/<backbone>_videos.pt with
    videos : {video_id: tensor [T_video, D]}
    labels : {video_id: label}
Frames that no clip covered (a few at the end of some videos) are filled
from the nearest covered frame; coverage is printed.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch

from config import CLIPS_CSV, FEATURE_DIR


def main(backbone):

    blob = torch.load(os.path.join(FEATURE_DIR, f"{backbone}.pt"),
                      map_location="cpu", weights_only=False)
    feats = blob["features"]
    row_of = {int(c): i for i, c in enumerate(blob["clip_ids"].tolist())}

    df = pd.read_csv(CLIPS_CSV)
    videos, labels, coverage, lengths = {}, {}, [], []

    for vid, g in df.groupby("video_id"):

        T = int(g["total_frames"].iloc[0])
        seq = torch.zeros(T, feats.shape[-1], dtype=feats.dtype)
        filled = np.zeros(T, bool)

        for r in g.itertuples():
            idx = list(map(int, str(r.indices).split()))
            seq[idx] = feats[row_of[int(r.clip_id)]]
            filled[idx] = True

        covered = np.where(filled)[0]
        for t in np.where(~filled)[0]:
            seq[t] = seq[covered[np.argmin(np.abs(covered - t))]]

        videos[vid] = seq
        labels[vid] = int(g["label"].iloc[0])
        coverage.append(filled.mean())
        lengths.append(T)

    path = os.path.join(FEATURE_DIR, f"{backbone}_videos.pt")
    torch.save({"videos": videos, "labels": labels, "backbone": backbone}, path)

    print(f"Videos: {len(videos)}   frames per video: mean {np.mean(lengths):.1f}, "
          f"min {min(lengths)}, max {max(lengths)}")
    print(f"Frames covered by clips: {100 * np.mean(coverage):.1f}% (rest filled from neighbours)")
    print("Saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="keypoints")
    main(p.parse_args().backbone)
