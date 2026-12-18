"""
Keypoint features (MediaPipe Holistic) as an alternative to frozen RGB features.

    python extract_keypoints.py

Saves saved_features/keypoints.pt in the SAME format as extract_features.py,
so every other script works unchanged:

    python train.py --backbone keypoints
    python train.py --backbone keypoints --fold 1

Per frame (136 values):
  * 25 upper-body pose landmarks (x, y)            -> 50
  * 21 left-hand + 21 right-hand landmarks (x, y)  -> 84
  * hand-present flags (left, right)               -> 2

Coordinates are normalised per frame: origin = mid-point of the shoulders,
scale = shoulder width. This removes the signer's position and size in the
image, and keypoints carry no clothing or background information.

Each video is processed once (all frames, with tracking), then clips are
gathered from the cached per-frame vectors.
"""

import os
import re
import numpy as np
import pandas as pd
import torch
import cv2
from tqdm import tqdm
import mediapipe as mp

from config import CLIPS_CSV, FEATURE_DIR

POSE_IDS = list(range(25))          # MediaPipe pose landmarks 0-24 (upper body)


def sorted_frames(video_path):

    files = [f for f in os.listdir(video_path)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    def num(f):
        n = re.findall(r"\d+", os.path.splitext(f)[0])
        return int(n[-1]) if n else 0

    return sorted(files, key=num)


def landmarks_xy(lm_list, ids=None):
    pts = lm_list.landmark
    ids = range(len(pts)) if ids is None else ids
    return np.array([[pts[i].x, pts[i].y] for i in ids], dtype=np.float32)


def frame_vector(res, prev_center, prev_scale):

    if res.pose_landmarks is not None:
        pose = landmarks_xy(res.pose_landmarks, POSE_IDS)
        l_sh, r_sh = pose[11], pose[12]
        center = (l_sh + r_sh) / 2
        scale = float(np.linalg.norm(l_sh - r_sh)) or prev_scale
    else:
        pose = np.zeros((25, 2), np.float32)
        center, scale = prev_center, prev_scale

    def norm(p):
        return (p - center) / max(scale, 1e-6)

    pose_n = norm(pose) if res.pose_landmarks is not None else pose

    out = [pose_n.ravel()]
    flags = []

    for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
        if hand is not None:
            out.append(norm(landmarks_xy(hand)).ravel())
            flags.append(1.0)
        else:
            out.append(np.zeros(42, np.float32))
            flags.append(0.0)

    out.append(np.array(flags, np.float32))

    return np.concatenate(out), center, scale


def video_keypoints(video_path):

    frames = sorted_frames(video_path)
    vecs = []
    center, scale = np.array([0.5, 0.5], np.float32), 0.25

    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                        min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5) as holistic:
        for f in frames:
            img = cv2.imread(os.path.join(video_path, f))
            res = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            v, center, scale = frame_vector(res, center, scale)
            vecs.append(v)

    return np.stack(vecs)


def main():

    os.makedirs(FEATURE_DIR, exist_ok=True)
    df = pd.read_csv(CLIPS_CSV)

    per_video = {}
    hand_seen = []

    for vp in tqdm(df["video_path"].unique(), ncols=100, desc="videos"):
        per_video[vp] = video_keypoints(vp)
        hand_seen.append(per_video[vp][:, -2:].max(1).mean())

    feats = np.stack([
        per_video[r.video_path][list(map(int, str(r.indices).split()))]
        for r in df.itertuples()
    ]).astype(np.float16)

    torch.save({"features": torch.from_numpy(feats),
                "clip_ids": torch.tensor(df["clip_id"].values),
                "backbone": "keypoints",
                "backbone_params": 0}, os.path.join(FEATURE_DIR, "keypoints.pt"))

    print("Saved", feats.shape, "to", os.path.join(FEATURE_DIR, "keypoints.pt"))
    print(f"Frames with at least one hand detected: {100 * np.mean(hand_seen):.1f}%")


if __name__ == "__main__":
    main()
