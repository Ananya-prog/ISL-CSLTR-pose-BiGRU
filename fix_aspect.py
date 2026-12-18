"""
Aspect-ratio correction of the stored keypoints (Reviewer 2, point 3.1).

MediaPipe returns x as a fraction of image WIDTH and y as a fraction of image
HEIGHT. The standing signers (folders 1-2) are in portrait frames and the
seated signers in landscape frames, so the same body is stretched differently.
This script rescales x by width/height (so x and y are in the same unit),
then re-normalises every frame by its corrected shoulder width.
MediaPipe is NOT re-run: the stored features are transformed in seconds.

    python fix_aspect.py

Reads   saved_features/keypoints_videos.pt
Writes  saved_features/keypoints_ar_videos.pt   (use --backbone keypoints_ar)
"""

import os

import cv2
import numpy as np
import pandas as pd
import torch

from config import CLIPS_CSV, FEATURE_DIR
from extract_keypoints import sorted_frames

N_PTS = 67                     # 25 pose + 2 x 21 hand landmarks
L_SH, R_SH = 11, 12            # shoulder landmarks


def image_ratio(video_path):
    first = sorted_frames(video_path)[0]
    h, w = cv2.imread(os.path.join(video_path, first)).shape[:2]
    return w / h, (w, h)


def correct(seq, ratio):
    """seq: [T, 136] shoulder-normalised keypoints in MediaPipe units."""
    x = seq.clone().float()
    xy = x[:, :2 * N_PTS].reshape(len(x), N_PTS, 2)
    present = (xy.abs().sum(-1, keepdim=True) > 0).float()
    xy[..., 0] *= ratio                                   # same unit for x and y
    sh = xy[:, L_SH] - xy[:, R_SH]
    width = sh.norm(dim=-1)
    pose_ok = (present[:, L_SH, 0] * present[:, R_SH, 0]) > 0
    valid = width[pose_ok]
    fallback = float(valid.mean()) if len(valid) else 1.0
    factor, last = torch.empty(len(x)), fallback
    for t in range(len(x)):                               # reuse last width if body missing
        if pose_ok[t] and width[t] > 1e-6:
            last = float(width[t])
        factor[t] = last
    xy = xy / factor[:, None, None] * present             # missing points stay zero
    x[:, :2 * N_PTS] = xy.reshape(len(x), -1)
    return x


def main():
    src = os.path.join(FEATURE_DIR, "keypoints_videos.pt")
    blob = torch.load(src, map_location="cpu", weights_only=False)
    paths = pd.read_csv(CLIPS_CSV).drop_duplicates("video_id").set_index("video_id")["video_path"]

    out, sizes = {}, {}
    for vid, seq in blob["videos"].items():
        ratio, wh = image_ratio(paths[vid])
        out[vid] = correct(seq, ratio)
        sizes.setdefault(str(vid).split("_", 1)[1], set()).add(wh)

    dst = os.path.join(FEATURE_DIR, "keypoints_ar_videos.pt")
    torch.save({"videos": out, "labels": blob["labels"], "backbone": "keypoints_ar"}, dst)
    print("Frame sizes (width x height) per recording folder:")
    for folder in sorted(sizes, key=lambda s: (len(s), s)):
        print(f"  folder {folder}: {sorted(sizes[folder])}")
    print(f"Saved {dst} ({len(out)} videos)")


if __name__ == "__main__":
    main()
